# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Adapted from MindSpeed-Bridge, Apache-2.0; pinned revision 1da5bf7.
"""Packed, per-row-exact grouped QSA for BF16 A3."""

from dataclasses import dataclass
from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable


@lru_cache(maxsize=1)
def binding():
    """Use the same QSA operator vendor as the Megatron backend."""
    from cann_ops_transformer import ops

    # Fail at backend startup if any of the four bindings is missing.
    for name in (
        "qsa_group_plan",
        "qsa_grouped_attention",
        "qsa_grouped_attention_metadata",
        "qsa_grouped_attention_grad",
    ):
        if not callable(getattr(ops, name, None)):
            raise ImportError(f"Qwen3.8 training operator {name} is unavailable")
    return ops


def validate_grouped_qsa(budget, block, head_dim, heads, kv_heads, cp_size=1):
    if heads <= 0 or kv_heads <= 0 or heads % kv_heads or heads % cp_size:
        raise ValueError("Grouped QSA requires Q heads divisible by KV heads and CP size")
    # Rank zero has the widest local overlap. Reject on all ranks before collectives.
    if min(heads // kv_heads, heads // cp_size) > 16:
        raise ValueError("Grouped QSA supports at most 16 local Q heads per KV head")
    if block != 4 or head_dim != 256:
        raise ValueError("Grouped QSA requires block_size=4 and head_dim=256")
    # QsaGroupPlan reads topK from the carrier width even for a fully dense prefix.
    if budget <= 0 or budget % block or budget > 2048:
        raise ValueError(f"Grouped QSA requires token_budget to be a positive multiple of 4 <= 2048, got {budget}")


@dataclass(frozen=True)
class Layout:
    descriptors: torch.Tensor
    cu_q: torch.Tensor
    used_q: torch.Tensor
    group_size: int
    max_q: int
    max_kv: int
    max_blocks: int
    capacity: int
    needs_capacity_check: bool
    tail_padding: int


@lru_cache(maxsize=24)
def layout(q_offsets, kv_offsets, topk, group_size, device):
    if len(q_offsets) != len(kv_offsets):
        raise ValueError("Q and KV must have the same number of continuous intervals")
    used, desc = [], []
    max_kv = max(b - a for a, b in zip(kv_offsets, kv_offsets[1:]))
    max_blocks = (max_kv + 3) // 4
    max_possible = min(max_blocks, (topk + 1) * group_size)
    capacity = min(4096, (max_possible + 63) // 64 * 64)
    for qa, qb, ka, kb in zip(q_offsets[:-1], q_offsets[1:], kv_offsets[:-1], kv_offsets[1:], strict=True):
        q_len, kv_len = qb - qa, kb - ka
        if not 0 < q_len <= kv_len:
            raise ValueError("Grouped QSA requires a right-aligned Q interval in its KV prefix")
        for first in range(qa, qb, group_size):
            n = min(group_size, qb - first)
            desc.append((first, n, kv_len - q_len + first - qa, (kv_len + 3) // 4))
        used.append(q_len)

    def npu(values, dtype):
        return torch.tensor(values, dtype=dtype, device=device)

    return Layout(
        npu(desc, torch.int32),
        npu(q_offsets, torch.int64),
        npu(used, torch.int32),
        group_size,
        max(used),
        max_kv,
        max_blocks,
        capacity,
        max_possible > capacity,
        (-(kv_offsets[-1] - kv_offsets[-2])) % 4,
    )


def prepare(carrier, rows, cfg):
    return binding().qsa_group_plan(
        carrier,
        rows,
        cfg.descriptors,
        cfg.group_size,
        cfg.capacity,
        cfg.max_blocks,
    )


def pad_kv(tensor, cfg):
    if cfg.tail_padding == 0:
        return tensor
    return torch.cat((tensor, tensor.new_zeros((cfg.tail_padding, *tensor.shape[1:]))), dim=0)


def forward(q, k, v, plan, cfg, cu_kv, scale, *, preserve_fp32_output=False):
    indices, sizes, mask = plan
    block_shape = [cfg.group_size, 4]
    packed = dict(
        cu_seqlens_q=cfg.cu_q,
        cu_seqlens_kv=cu_kv,
        seqused_q=cfg.used_q,
        layout_q="TND",
        layout_kv="TND",
    )
    metadata = binding().qsa_grouped_attention_metadata(
        indices,
        sizes,
        q.size(1),
        k.size(1),
        q.size(2),
        block_shape,
        max_seqlen_q=cfg.max_q,
        max_seqlen_kv=cfg.max_kv,
        softmax_precision=0,
        **packed,
    )
    return binding().qsa_grouped_attention(
        q,
        pad_kv(k, cfg),
        pad_kv(v, cfg),
        indices,
        sizes,
        block_shape,
        metadata=metadata,
        attn_mask=mask,
        softmax_scale=scale,
        softmax_precision=0,
        return_softmax_lse=True,
        attention_out_dtype=torch.float32 if preserve_fp32_output else None,
        **packed,
    )


def backward(q, k, v, dout, out, lse, plan, cfg, cu_q, cu_kv, scale):
    indices, sizes, mask = plan
    dq, dk, dv = binding().qsa_grouped_attention_grad(
        q,
        pad_kv(k, cfg),
        pad_kv(v, cfg),
        dout,
        out,
        lse,
        indices.unsqueeze(0),
        sizes.unsqueeze(0),
        [cfg.group_size, 4],
        attn_mask=mask,
        cu_seqlens_q=cu_q,
        cu_seqlens_kv=cu_kv,
        seqused_q=cfg.used_q,
        layout_sparse_pattern=0,
        softmax_scale=scale,
        residual_block_mode=0,
    )
    return dq, dk[: k.shape[0]], dv[: v.shape[0]]


def adaptive_plan(carrier, rows, q_offsets, kv_offsets, device, q_heads_per_kv):
    topk = carrier.size(-1) - 1
    # Keep at most 128 Q/head rows per task so Grad can use the 128-token KV tile.
    for group_size in (16, 8, 4):
        if group_size * q_heads_per_kv > 128:
            continue
        cfg = layout(q_offsets, kv_offsets, topk, group_size, device)
        # Select a provably sufficient capacity from CPU shape metadata.
        # Avoid a per-layer device-to-host capacity probe in training.
        if cfg.needs_capacity_check:
            continue
        plan = prepare(carrier, rows, cfg)
        if plan is not None:
            return cfg, plan
    return None, None


class _Grouped(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, indices, sizes, mask, cu_q, cu_kv, cfg, scale):
        out, lse = forward(q, k, v, (indices, sizes, mask), cfg, cu_kv, scale, preserve_fp32_output=True)
        # Save only the native output used in Delta. The BF16 result is needed
        # by the rest of the model, but must not also be retained by this op.
        ctx.save_for_backward(q, k, v, out, lse, indices, sizes, mask, cu_q, cu_kv)
        ctx.cfg = cfg
        ctx.scale = scale
        return out.to(dtype=q.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        q, k, v, out, lse, indices, sizes, mask, cu_q, cu_kv = ctx.saved_tensors
        dq, dk, dv = backward(
            q,
            k,
            v,
            dout.contiguous(),
            out,
            lse,
            (indices, sizes, mask),
            ctx.cfg,
            cu_q,
            cu_kv,
            ctx.scale,
        )
        return dq, dk, dv, None, None, None, None, None, None, None


def _apply_group(q, k, v, indices, sizes, mask, cu_q, cu_kv, cfg, scale):
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        return _Grouped.apply(q, k, v, indices, sizes, mask, cu_q, cu_kv, cfg, scale)
    # Activation checkpointing first runs a no-grad forward. Allocate saved
    # FP32 output only when the forward actually builds a backward graph.
    return forward(q, k, v, (indices, sizes, mask), cfg, cu_kv, scale)[0]


def grouped_attention(q, k, v, carrier, rows, cu_q, cu_kv, q_offsets, kv_offsets, scale, *, q_splits=None):
    kv_heads = k.size(1)
    if q_splits is None:
        q_splits = (q.size(1) // kv_heads,) * kv_heads
    cfg, plan = adaptive_plan(carrier, rows, q_offsets, kv_offsets, q.device, max(q_splits))
    if plan is None:
        raise RuntimeError("Grouped QSA could not construct a valid plan even with four Q rows per group")

    args = (*plan, cu_q, cu_kv, cfg, scale)
    if kv_heads == 1:
        return _apply_group(q, k, v, *args)

    # The QSA indexer shares its per-token selection across attention heads.
    # Each KV head uses the same plan with its contiguous slice of Q heads.
    return torch.cat(
        [
            _apply_group(qh, kh, vh, *args)
            for qh, kh, vh in zip(q.split(q_splits, dim=1), k.split(1, dim=1), v.split(1, dim=1), strict=True)
        ],
        dim=1,
    )
