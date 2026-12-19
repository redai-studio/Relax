# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Grouped QSA for the unpadded MBS1, CP1 SFT pipeline."""

import torch


def _validate_causal_mask(mask, length):
    if mask is None or mask.shape != (1, 1, length, length) or length == 0:
        raise ValueError("Grouped QSA CP1 requires the full causal mask")
    # Compare in tiles to avoid allocating another sequence-square mask.
    keys = torch.arange(length, device=mask.device)
    checks = []
    for start in range(0, length, 256):
        rows = keys[start : start + 256]
        tile = mask[0, 0, start : start + 256]
        allowed = tile if tile.dtype == torch.bool else tile >= 0
        checks.append((allowed == (keys[None, :] <= rows[:, None])).all())
    torch._assert_async(torch.stack(checks).all(), "Grouped QSA requires one unpadded causal sequence")


def qsa_grouped_local_forward(
    self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs
):
    from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_rotary_pos_emb

    from .qsa_grouped_ascendc import grouped_attention, validate_grouped_qsa

    batch, length, _ = hidden_states.shape
    if batch != 1:
        raise ValueError("Grouped QSA currently requires the validated MBS=1 pipeline")
    if past_key_values is not None:
        raise ValueError("Grouped QSA CP1 supports full-sequence training without KV cache")
    budget, block = self.indexer.token_budget, self.indexer.compress_ratio
    heads, kv_heads = self.config.num_attention_heads, self.config.num_key_value_heads
    validate_grouped_qsa(budget, block, self.head_dim, heads, kv_heads)
    if self.training and self.attention_dropout:
        raise ValueError("Grouped QSA requires dropout=0")
    _validate_causal_mask(attention_mask, length)
    query, gate = self.q_proj(hidden_states).view(batch, length, heads, self.head_dim * 2).chunk(2, -1)
    gate = gate.reshape(batch, length, -1)
    query = self.q_norm(query).transpose(1, 2)
    key = self.k_norm(self.k_proj(hidden_states).view(batch, length, kv_heads, self.head_dim)).transpose(1, 2)
    value = self.v_proj(hidden_states).view(batch, length, kv_heads, self.head_dim).transpose(1, 2)
    query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
    with torch.no_grad():
        full_hidden = hidden_states.detach()
        full_positions = tuple(x.detach() for x in position_embeddings)
        selected = self.indexer(full_hidden, full_positions, None, return_block_ids=True)
        prefix = min(length, budget + block - 1)
        slots = torch.arange(budget // block + 1, dtype=torch.int32, device=hidden_states.device)
        rows = torch.arange(prefix, dtype=torch.int32, device=hidden_states.device)
        dense = torch.where(slots[None, :] <= rows[:, None] // block, slots[None, :], -1)
        blocks = torch.cat((dense, selected[0]), dim=0)
        carrier = torch.where(blocks >= 0, blocks * block, -1).contiguous()
        cu = torch.tensor([0, length], dtype=torch.int64, device=hidden_states.device)
        row_ids = torch.arange(length, dtype=torch.int32, device=hidden_states.device).view(1, -1)
    # All local KV heads share the same token selection and grouped plan.
    output = grouped_attention(
        query[0].transpose(0, 1),
        key[0].transpose(0, 1),
        value[0].transpose(0, 1),
        carrier,
        row_ids,
        cu,
        cu,
        (0, length),
        (0, length),
        self.scaling,
    )
    output = output.reshape(batch, length, -1) * torch.sigmoid(gate)
    return self.o_proj(output), None
