# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Ulysses adapters using the existing Turbo communication groups."""

import torch
import torch.distributed as dist
import torch.nn.functional as F


def causal_conv1d(self, x, weight, bias=None, activation=None, seq_idx=None):
    if seq_idx is not None:
        raise ValueError("Ulysses convolution requires unpacked sequences")
    output = conv_time_first(self, x.transpose(1, 2), weight, bias, activation)
    return output.transpose(1, 2).contiguous()


def conv_time_first(self, x, weight, bias, activation, cu_seqlens=None):
    from fsdp_turbo.ops.causal_conv1d import causal_conv1d as convolution

    channels = x.shape[-1]
    heads = channels // self.head_v_dim if channels % self.head_v_dim == 0 else 1
    while channels // heads > 4096 and channels % (heads * 2) == 0:
        heads *= 2
    inputs = {
        "x": x.contiguous(),
        "weight": weight.transpose(0, 1).contiguous(),
        "bias": bias,
        "activation": activation,
        "cu_seqlens": cu_seqlens,
    }
    if self.causal_conv1d_implementation == "triton_fp32":
        from fsdp_turbo.ops.triton.causal_conv1d import causal_conv1d_triton

        output, _ = causal_conv1d_triton(**inputs)
    else:
        output, _ = convolution(**inputs, head_num=heads)
    return output


def qsa_forward(self, hidden_states, position_embeddings, attention_mask, *, ulysses_group, **kwargs):
    from fsdp_turbo.distributed.context_parallel.kv_allgather.utils import kv_allgather
    from fsdp_turbo.distributed.context_parallel.ulysses.ulysses_attention import _gather_sequence
    from fsdp_turbo.distributed.context_parallel.ulysses.utils import ulysses_all_to_all
    from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_rotary_pos_emb

    from ..performance import npu_attention

    batch, local_length, _ = hidden_states.shape
    size, rank = dist.get_world_size(ulysses_group), dist.get_rank(ulysses_group)
    padded_length = local_length * size
    length = kwargs["cp_sequence_length"]
    if not 0 < length <= padded_length or attention_mask.shape != (batch, padded_length):
        raise ValueError("Ulysses QSA requires original sequence length and full padded validity")
    heads, kv_heads = self.config.num_attention_heads, self.config.num_key_value_heads
    padded_heads = ((heads + size - 1) // size) * size
    local_heads = padded_heads // size
    query, gate = self.q_proj(hidden_states).view(batch, local_length, heads, self.head_dim * 2).chunk(2, -1)
    gate = gate.reshape(batch, local_length, -1)
    query = self.q_norm(query).transpose(1, 2)
    key = self.k_norm(self.k_proj(hidden_states).view(batch, local_length, kv_heads, self.head_dim)).transpose(1, 2)
    value = self.v_proj(hidden_states).view(batch, local_length, kv_heads, self.head_dim).transpose(1, 2)
    query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
    if padded_heads != heads:
        query = F.pad(query, (0, 0, 0, 0, 0, padded_heads - heads))
    query = ulysses_all_to_all(query, ulysses_group, scatter_dim=1, gather_dim=2)[:, :, :length].contiguous()
    head_map = (
        torch.arange(rank * local_heads, (rank + 1) * local_heads, device=hidden_states.device) // (heads // kv_heads)
    ).clamp(max=kv_heads - 1)
    key = kv_allgather(key, ulysses_group, gather_dim=2)[:, :, :length].index_select(1, head_map)
    value = kv_allgather(value, ulysses_group, gather_dim=2)[:, :, :length].index_select(1, head_map)
    with torch.no_grad():
        full_hidden = _gather_sequence(hidden_states.detach(), ulysses_group)[:, :length]
        full_positions = tuple(_gather_sequence(x.detach(), ulysses_group)[:, :length] for x in position_embeddings)
        validity = attention_mask[:, :length].bool()
        mask = torch.ones((length, length), dtype=torch.bool, device=hidden_states.device).tril()
        mask = mask[None, None] & validity[:, None, None, :]
        mask = self.indexer(full_hidden, full_positions, mask) & mask
    dropout = self.attention_dropout if self.training else 0.0
    if self._relax_cp_npu_attention:
        output, _ = npu_attention(self, query, key, value, mask, dropout=dropout, scaling=self.scaling)
    else:
        output = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, dropout_p=dropout, scale=self.scaling
        ).transpose(1, 2)
    output = F.pad(output, (0, 0, 0, 0, 0, padded_length - length))
    output = ulysses_all_to_all(output.contiguous(), ulysses_group, scatter_dim=1, gather_dim=2)
    output = output[:, :, :heads].reshape(batch, local_length, -1) * torch.sigmoid(gate)
    return self.o_proj(output), None


def qsa_grouped_forward(
    self, hidden_states, position_embeddings, attention_mask, *, ulysses_group, packed_layout=None, **kwargs
):
    from fsdp_turbo.distributed.context_parallel.kv_allgather.utils import kv_allgather
    from fsdp_turbo.distributed.context_parallel.ulysses.ulysses_attention import _gather_sequence
    from fsdp_turbo.distributed.context_parallel.ulysses.utils import ulysses_all_to_all
    from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_rotary_pos_emb

    from .packed_attention import pack_rows, restore_rows
    from .qsa_grouped_ascendc import grouped_attention

    batch, local_length, _ = hidden_states.shape
    if batch != 1:
        raise ValueError("Grouped QSA currently requires the validated MBS=1 pipeline")

    size, rank = (
        (1, 0) if ulysses_group is None else (dist.get_world_size(ulysses_group), dist.get_rank(ulysses_group))
    )
    padded_length = local_length * size
    if packed_layout is None:
        length = kwargs["cp_sequence_length"]
        if not 0 < length <= padded_length or attention_mask.shape != (batch, padded_length):
            raise ValueError("Ulysses QSA requires original sequence length and full padded validity")
        offsets = (0, length)
    else:
        if (rank, size) != (packed_layout.cp_rank, packed_layout.cp_size):
            raise ValueError("Packed QSA layout does not match the Ulysses group")
        offsets = packed_layout.offsets
        length = offsets[-1]
    heads, kv_heads = self.config.num_attention_heads, self.config.num_key_value_heads
    padded_heads = ((heads + size - 1) // size) * size
    local_heads = padded_heads // size
    query, gate = self.q_proj(hidden_states).view(batch, local_length, heads, self.head_dim * 2).chunk(2, -1)
    gate = gate.reshape(batch, local_length, -1)
    query = self.q_norm(query).transpose(1, 2)
    key = self.k_norm(self.k_proj(hidden_states).view(batch, local_length, kv_heads, self.head_dim)).transpose(1, 2)
    value = self.v_proj(hidden_states).view(batch, local_length, kv_heads, self.head_dim).transpose(1, 2)
    query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
    if padded_heads != heads:
        query = F.pad(query, (0, 0, 0, 0, 0, padded_heads - heads))
    if size > 1:
        query = ulysses_all_to_all(query, ulysses_group, scatter_dim=1, gather_dim=2)
        key = kv_allgather(key, ulysses_group, gather_dim=2)
        value = kv_allgather(value, ulysses_group, gather_dim=2)

    def compact(tensor, dim):
        if packed_layout is None:
            return tensor.narrow(dim, 0, length)
        return pack_rows(tensor, packed_layout, dim)

    query = compact(query, 2).contiguous()
    key, value = compact(key, 2), compact(value, 2)
    with torch.no_grad():

        def gather(tensor):
            x = _gather_sequence(tensor.detach(), ulysses_group) if size > 1 else tensor.detach()
            return compact(x, 1)

        full_hidden = gather(hidden_states)
        full_positions = tuple(gather(x) for x in position_embeddings)
        if packed_layout is not None:
            if self.head_dim != 256:
                raise ValueError("Grouped QSA requires head_dim=256")
            carrier = self.indexer(full_hidden, full_positions, None, packed_lengths=packed_layout.lengths)
        else:
            validity = attention_mask[:, :length].bool()
            mask = torch.ones((length, length), dtype=torch.bool, device=hidden_states.device).tril()
            mask = mask[None, None] & validity[:, None, None, :]
            selected = self.indexer(full_hidden, full_positions, mask, return_block_ids=True)
            budget, block = self.indexer.token_budget, self.indexer.compress_ratio
            if block != 4 or self.head_dim != 256:
                raise ValueError("Grouped QSA requires block_size=4 and head_dim=256")
            prefix = min(length, budget + block - 1)
            slots = torch.arange(budget // block + 1, dtype=torch.int32, device=hidden_states.device)
            rows = torch.arange(prefix, dtype=torch.int32, device=hidden_states.device)
            dense = torch.where(slots[None, :] <= rows[:, None] // block, slots[None, :], -1)
            blocks = torch.cat((dense, selected[0]), dim=0)
            carrier = torch.where(blocks >= 0, blocks * block, -1).contiguous()
        cu = torch.tensor(offsets, dtype=torch.int64, device=hidden_states.device)
        row_ids = torch.arange(length, dtype=torch.int32, device=hidden_states.device).view(1, -1)
    if self.training and self.attention_dropout:
        raise ValueError("Grouped QSA requires dropout=0")
    if padded_heads != heads or heads % kv_heads:
        raise ValueError("Grouped QSA requires divisible Q/KV head geometry")
    # Keep the baseline Ulysses/all-gather autograd, without materializing repeated KV heads.
    chunks = []
    q_per_kv = heads // kv_heads
    start_head, end_head = rank * local_heads, (rank + 1) * local_heads
    for kv_head in range(kv_heads):
        lo, hi = max(start_head, kv_head * q_per_kv), min(end_head, (kv_head + 1) * q_per_kv)
        if lo >= hi:
            continue
        q = query[0, lo - start_head : hi - start_head].transpose(0, 1).contiguous()
        k = key[0, kv_head : kv_head + 1].transpose(0, 1).contiguous()
        v = value[0, kv_head : kv_head + 1].transpose(0, 1).contiguous()
        chunks.append(grouped_attention(q, k, v, carrier, row_ids, cu, cu, offsets, offsets, self.scaling))
    output = torch.cat(chunks, dim=1).unsqueeze(0)
    if packed_layout is None:
        output = F.pad(output, (0, 0, 0, 0, 0, padded_length - length))
    else:
        output = restore_rows(output, packed_layout)
    if size > 1:
        output = ulysses_all_to_all(output.contiguous(), ulysses_group, scatter_dim=1, gather_dim=2)
    output = output[:, :, :heads].reshape(batch, local_length, -1) * torch.sigmoid(gate)
    return self.o_proj(output), None
