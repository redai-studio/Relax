# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Ulysses adapters using the existing Turbo communication groups."""

import torch
import torch.distributed as dist
import torch.nn.functional as F


def causal_conv1d(self, x, weight, bias=None, activation=None, seq_idx=None):
    from fsdp_turbo.ops.causal_conv1d import causal_conv1d as convolution

    if seq_idx is not None:
        raise ValueError("Ulysses convolution requires unpacked sequences")
    channels = x.shape[1]
    heads = channels // self.head_v_dim if channels % self.head_v_dim == 0 else 1
    while channels // heads > 4096 and channels % (heads * 2) == 0:
        heads *= 2
    inputs = {
        "x": x.transpose(1, 2).contiguous(),
        "weight": weight.transpose(0, 1).contiguous(),
        "bias": bias,
        "activation": activation,
    }
    if self.causal_conv1d_implementation == "triton_fp32":
        from fsdp_turbo.ops.triton.causal_conv1d import causal_conv1d_triton

        output, _ = causal_conv1d_triton(**inputs)
    else:
        output, _ = convolution(**inputs, head_num=heads)
    return output.transpose(1, 2).contiguous()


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


def qsa_grouped_forward(self, hidden_states, position_embeddings, attention_mask, *, ulysses_group, **kwargs):
    from fsdp_turbo.distributed.context_parallel.kv_allgather.utils import kv_allgather
    from fsdp_turbo.distributed.context_parallel.ulysses.ulysses_attention import _gather_sequence
    from fsdp_turbo.distributed.context_parallel.ulysses.utils import ulysses_all_to_all
    from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_rotary_pos_emb

    from .qsa_grouped_ascendc import grouped_attention, validate_grouped_qsa

    batch, local_length, _ = hidden_states.shape
    if batch != 1:
        raise ValueError("Grouped QSA currently requires the validated MBS=1 pipeline")
    size, rank = dist.get_world_size(ulysses_group), dist.get_rank(ulysses_group)
    padded_length = local_length * size
    length = kwargs["cp_sequence_length"]
    if not 0 < length <= padded_length or attention_mask is None or attention_mask.shape != (batch, padded_length):
        raise ValueError("Ulysses QSA requires original sequence length and full padded validity")
    budget, block = self.indexer.token_budget, self.indexer.compress_ratio
    heads, kv_heads = self.config.num_attention_heads, self.config.num_key_value_heads
    validate_grouped_qsa(budget, block, self.head_dim, heads, kv_heads, size)
    if self.training and self.attention_dropout:
        raise ValueError("Grouped QSA requires dropout=0")
    torch._assert_async(attention_mask[:, :length].eq(1).all(), "Grouped QSA requires one unpadded causal sequence")
    local_heads = heads // size
    query, gate = self.q_proj(hidden_states).view(batch, local_length, heads, self.head_dim * 2).chunk(2, -1)
    gate = gate.reshape(batch, local_length, -1)
    query = self.q_norm(query).transpose(1, 2)
    key = self.k_norm(self.k_proj(hidden_states).view(batch, local_length, kv_heads, self.head_dim)).transpose(1, 2)
    value = self.v_proj(hidden_states).view(batch, local_length, kv_heads, self.head_dim).transpose(1, 2)
    query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
    query = ulysses_all_to_all(query, ulysses_group, scatter_dim=1, gather_dim=2)[:, :, :length].contiguous()
    key = kv_allgather(key, ulysses_group, gather_dim=2)[:, :, :length]
    value = kv_allgather(value, ulysses_group, gather_dim=2)[:, :, :length]
    with torch.no_grad():
        full_hidden = _gather_sequence(hidden_states.detach(), ulysses_group)[:, :length]
        full_positions = tuple(_gather_sequence(x.detach(), ulysses_group)[:, :length] for x in position_embeddings)
        selected = self.indexer(full_hidden, full_positions, None, return_block_ids=True)
        prefix = min(length, budget + block - 1)
        slots = torch.arange(budget // block + 1, dtype=torch.int32, device=hidden_states.device)
        rows = torch.arange(prefix, dtype=torch.int32, device=hidden_states.device)
        dense = torch.where(slots[None, :] <= rows[:, None] // block, slots[None, :], -1)
        blocks = torch.cat((dense, selected[0]), dim=0)
        carrier = torch.where(blocks >= 0, blocks * block, -1).contiguous()
        cu = torch.tensor([0, length], dtype=torch.int64, device=hidden_states.device)
        row_ids = torch.arange(length, dtype=torch.int32, device=hidden_states.device).view(1, -1)
    # A rank can own partial groups at either end of its contiguous Q slice.
    q_per_kv = heads // kv_heads
    start, end = rank * local_heads, (rank + 1) * local_heads
    first, stop = start // q_per_kv, (end - 1) // q_per_kv + 1
    q_splits = tuple(min(end, (i + 1) * q_per_kv) - max(start, i * q_per_kv) for i in range(first, stop))
    output = grouped_attention(
        query[0].transpose(0, 1),
        key[0, first:stop].transpose(0, 1),
        value[0, first:stop].transpose(0, 1),
        carrier,
        row_ids,
        cu,
        cu,
        (0, length),
        (0, length),
        self.scaling,
        q_splits=q_splits,
    ).unsqueeze(0)
    output = F.pad(output, (0, 0, 0, 0, 0, padded_length - length))
    output = ulysses_all_to_all(output.contiguous(), ulysses_group, scatter_dim=1, gather_dim=2)
    output = output.reshape(batch, local_length, -1) * torch.sigmoid(gate)
    return self.o_proj(output), None
