# Adapted from SGLang ccb8d9cc (Apache-2.0) for Relax online weight updates.

from __future__ import annotations

import weakref

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.layernorm.hy4_ihc import _hy4_ihc_pre_stage1


@triton.jit
def _ihc_dot_partials(
    x_bf16,
    fn3_ptr,
    k_offs,
    base,
    t_mask,
    K_TOTAL: tl.constexpr,
    HC_MULT: tl.constexpr,
    HC_POW2: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """The 2 * HC_MULT hc_fn dot products of a [BLOCK_T, BLOCK_K] bf16 tile on
    tensor cores: hc_fn is pre-split into three bf16 terms ([3, K, 16], see
    `_split_hc_fn`), each product is exact in fp32."""
    n = tl.arange(0, 16)
    acc = tl.zeros((BLOCK_T, 16), dtype=tl.float32)
    for i in tl.static_range(3):
        w = tl.load(fn3_ptr + i * K_TOTAL * 16 + k_offs[:, None] * 16 + n[None, :])
        acc = tl.dot(x_bf16, w, acc)
    col = tl.where(n < HC_MULT, 1 + n, 1 + HC_POW2 + n - HC_MULT)
    tl.store(
        base[:, None] + col[None, :],
        acc,
        mask=t_mask[:, None] & (n < 2 * HC_MULT)[None, :],
    )


@triton.jit
def _hy4_ihc_pre_stage1_tokens(
    x_ptr,
    fn_ptr,
    part_ptr,
    T,
    K_TOTAL: tl.constexpr,
    HC_MULT: tl.constexpr,
    HC_POW2: tl.constexpr,
    NSPLIT: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    PART_STRIDE: tl.constexpr,
    fn3_ptr=None,
    USE_DOT: tl.constexpr = False,
):
    """Stage 1 for many tokens: BLOCK_T tokens share each hc_fn tile instead of
    every token re-reading it. Writes the same per-(token, tile) partials."""
    pid_t = tl.program_id(0)
    pid_s = tl.program_id(1)
    t_offs = (pid_t * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
    t_mask = t_offs < T
    k_offs = pid_s * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < K_TOTAL
    x_raw = tl.load(
        x_ptr + t_offs[:, None] * K_TOTAL + k_offs[None, :],
        mask=t_mask[:, None] & k_mask[None, :],
        other=0.0,
    )
    x_tile = x_raw.to(tl.float32)
    base = part_ptr + (t_offs * NSPLIT + pid_s) * PART_STRIDE
    tl.store(base, tl.sum(x_tile * x_tile, axis=1), mask=t_mask)
    if USE_DOT:
        _ihc_dot_partials(x_raw, fn3_ptr, k_offs, base, t_mask, K_TOTAL, HC_MULT, HC_POW2, BLOCK_T)
        return
    for m in tl.static_range(HC_MULT):
        w_pre = tl.load(fn_ptr + m * K_TOTAL + k_offs, mask=k_mask, other=0.0)
        w_post = tl.load(fn_ptr + (HC_MULT + m) * K_TOTAL + k_offs, mask=k_mask, other=0.0)
        tl.store(base + 1 + m, tl.sum(x_tile * w_pre[None, :], axis=1), mask=t_mask)
        tl.store(
            base + 1 + HC_POW2 + m,
            tl.sum(x_tile * w_post[None, :], axis=1),
            mask=t_mask,
        )


_IHC_TOKEN_BLOCKED_MIN_T = 64
_IHC_TOKEN_BLOCK_T = 32
_IHC_TOKEN_BLOCK_K = 256
_IHC_TOKEN_WARPS = 8


@triton.jit
def _hy4_ihc_post_stage1(
    out_ptr,
    res_ptr,
    post_ptr,
    new_res_ptr,
    fn_ptr,
    part_ptr,
    out_w_ptr,
    T,
    out_eps,
    HIDDEN: tl.constexpr,
    K_TOTAL: tl.constexpr,
    HC_MULT: tl.constexpr,
    HC_POW2: tl.constexpr,
    NSPLIT: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    PART_STRIDE: tl.constexpr,
    OUT_NORM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    fn3_ptr=None,
    USE_DOT: tl.constexpr = False,
):
    """Stage 1 with the previous block's iHC post folded in: builds the new
    residual tile `post * out + residual`, stores it, and reduces it. With
    OUT_NORM, `out` first goes through the block's output RMSNorm (each CTA
    re-reads the whole `out` row, so this is for small token counts)."""
    pid_t = tl.program_id(0)
    pid_s = tl.program_id(1)
    t_offs = (pid_t * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
    t_mask = t_offs < T
    k_offs = pid_s * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < K_TOTAL
    mask = t_mask[:, None] & k_mask[None, :]
    if HIDDEN % BLOCK_K == 0:
        # The tile lies in one stream: one post gate per token.
        stream = (pid_s * BLOCK_K) // HIDDEN
        d_offs = pid_s * BLOCK_K - stream * HIDDEN + tl.arange(0, BLOCK_K)
        gate = tl.load(post_ptr + t_offs * HC_MULT + stream, mask=t_mask, other=0.0)[:, None]
    else:
        stream = k_offs // HIDDEN
        d_offs = k_offs % HIDDEN
        gate = tl.load(post_ptr + t_offs[:, None] * HC_MULT + stream[None, :], mask=mask, other=0.0)
    out = tl.load(
        out_ptr + t_offs[:, None] * HIDDEN + d_offs[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    if OUT_NORM:
        h_offs = tl.arange(0, BLOCK_H)
        row = tl.load(
            out_ptr + t_offs[:, None] * HIDDEN + h_offs[None, :],
            mask=t_mask[:, None] & (h_offs < HIDDEN)[None, :],
            other=0.0,
        ).to(tl.float32)
        inv = tl.rsqrt(tl.sum(row * row, axis=1) / HIDDEN + out_eps)
        w = tl.load(out_w_ptr + d_offs, mask=k_mask, other=0.0).to(tl.float32)
        # The unfused norm writes bf16 before the post reads it.
        out = (out * inv[:, None] * w[None, :]).to(new_res_ptr.dtype.element_ty)
        out = out.to(tl.float32)
    res = tl.load(res_ptr + t_offs[:, None] * K_TOTAL + k_offs[None, :], mask=mask, other=0.0).to(tl.float32)
    new_res = (gate * out + res).to(new_res_ptr.dtype.element_ty)
    tl.store(new_res_ptr + t_offs[:, None] * K_TOTAL + k_offs[None, :], new_res, mask=mask)

    x_tile = new_res.to(tl.float32)
    base = part_ptr + (t_offs * NSPLIT + pid_s) * PART_STRIDE
    tl.store(base, tl.sum(x_tile * x_tile, axis=1), mask=t_mask)
    if USE_DOT:
        _ihc_dot_partials(new_res, fn3_ptr, k_offs, base, t_mask, K_TOTAL, HC_MULT, HC_POW2, BLOCK_T)
        return
    for m in tl.static_range(HC_MULT):
        w_pre = tl.load(fn_ptr + m * K_TOTAL + k_offs, mask=k_mask, other=0.0)
        w_post = tl.load(fn_ptr + (HC_MULT + m) * K_TOTAL + k_offs, mask=k_mask, other=0.0)
        tl.store(base + 1 + m, tl.sum(x_tile * w_pre[None, :], axis=1), mask=t_mask)
        tl.store(
            base + 1 + HC_POW2 + m,
            tl.sum(x_tile * w_post[None, :], axis=1),
            mask=t_mask,
        )


@triton.jit
def _hy4_ihc_pre_stage2_norm(
    x_ptr,
    part_ptr,
    scale_ptr,
    base_ptr,
    w_ptr,
    y_ptr,
    post_ptr,
    hidden_size: tl.constexpr,
    K_TOTAL: tl.constexpr,
    HC_MULT: tl.constexpr,
    HC_POW2: tl.constexpr,
    NSPLIT: tl.constexpr,
    PART_STRIDE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    magnitude: tl.constexpr,
    norm_eps: tl.constexpr,
    hc_eps: tl.constexpr,
    rms_eps: tl.constexpr,
):
    """Stage 2 over the whole hidden row, then the following RMSNorm."""
    pid_t = tl.program_id(0).to(tl.int64)
    m_idx = tl.arange(0, HC_POW2)
    m_mask = m_idx < HC_MULT

    row = part_ptr + pid_t * NSPLIT * PART_STRIDE
    sumsq = tl.zeros((), dtype=tl.float32)
    mix_pre = tl.zeros((HC_POW2,), dtype=tl.float32)
    mix_post = tl.zeros((HC_POW2,), dtype=tl.float32)
    for s in tl.static_range(NSPLIT):
        b = row + s * PART_STRIDE
        sumsq += tl.load(b)
        mix_pre += tl.load(b + 1 + m_idx, mask=m_mask, other=0.0)
        mix_post += tl.load(b + 1 + HC_POW2 + m_idx, mask=m_mask, other=0.0)

    rsqrt = tl.rsqrt(sumsq / K_TOTAL + norm_eps)
    scale_pre = tl.load(scale_ptr)
    scale_post = tl.load(scale_ptr + 1)
    base_pre = tl.load(base_ptr + m_idx, mask=m_mask, other=0.0)
    base_post = tl.load(base_ptr + HC_MULT + m_idx, mask=m_mask, other=0.0)
    pre = tl.sigmoid(mix_pre * rsqrt * scale_pre + base_pre) + hc_eps
    post = magnitude * tl.sigmoid(mix_post * rsqrt * scale_post + base_post) + hc_eps
    tl.store(post_ptr + pid_t * HC_MULT + m_idx, post, mask=m_mask)

    x_row = x_ptr + pid_t * K_TOTAL
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < hidden_size
    y = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for m in tl.static_range(HC_MULT):
        x_m = tl.load(x_row + m * hidden_size + d_offs, mask=d_mask, other=0.0)
        pre_m = tl.sum(tl.where(m_idx == m, pre, 0.0), axis=0)
        y += pre_m * x_m.to(tl.float32)
    # The unfused path rounds the iHC output before the norm reads it.
    y = y.to(y_ptr.dtype.element_ty).to(tl.float32)
    inv = tl.rsqrt(tl.sum(y * y, axis=0) / hidden_size + rms_eps)
    w = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    tl.store(
        y_ptr + pid_t * hidden_size + d_offs,
        (y * inv * w).to(y_ptr.dtype.element_ty),
        mask=d_mask,
    )


# Use tensor cores for stage 1 hc_fn dot products on large batches.
# Keep the reductions for smaller decode batches.
_IHC_DOT_MIN_T = 128
_IHC_DOT_BLOCK_T = 128
_IHC_DOT_BLOCK_K = 128
# The post-fused stage 1 also holds the residual tile: smaller tiles.
_IHC_DOT_POST_CONFIG = (64, 256, 8)  # (BLOCK_T, BLOCK_K, num_warps)
_fn3_cache: dict = {}


def _split_hc_fn(hc_fn: torch.Tensor) -> torch.Tensor:
    """hc_fn [2 * HC, K] fp32 as three bf16 terms whose sum is hc_fn to ~fp32
    precision, transposed and padded to [3, K, 16]."""
    key = (hc_fn.data_ptr(), hc_fn.shape, hc_fn.device)
    fn3 = _fn3_cache.get(key)
    if fn3 is None:
        rows, k = hc_fn.shape
        fn3 = torch.zeros((3, k, 16), dtype=torch.bfloat16, device=hc_fn.device)
        _write_hc_fn(hc_fn, fn3)
        _fn3_cache[key] = fn3
        weakref.finalize(hc_fn, _fn3_cache.pop, key, None)
    return fn3


def _write_hc_fn(hc_fn: torch.Tensor, fn3: torch.Tensor) -> None:
    rest = hc_fn.float()
    for i in range(3):
        term = rest.to(torch.bfloat16)
        fn3[i, :, : hc_fn.shape[0]] = term.t()
        rest = rest - term.float()


def refresh_hc_fn(hc_fn: torch.Tensor) -> None:
    """Update an existing prefill projection in place after online writes."""
    fn3 = _fn3_cache.get((hc_fn.data_ptr(), hc_fn.shape, hc_fn.device))
    if fn3 is not None:
        _write_hc_fn(hc_fn, fn3)


def ihc_fuses_out_norm(num_tokens: int) -> bool:
    """Whether `hy4_ihc_post_pre_norm` can take the output RMSNorm for this many
    tokens."""
    return num_tokens < _IHC_TOKEN_BLOCKED_MIN_T


def hy4_ihc_post_pre_norm(
    output: torch.Tensor | None,
    residual: torch.Tensor,
    post: torch.Tensor | None,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    magnitude: float,
    norm_eps: float,
    hc_eps: float,
    rms_weight: torch.Tensor,
    rms_eps: float,
    out_norm_weight: torch.Tensor | None = None,
    out_norm_eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """iHC post (when `output` is given) + iHC pre + RMSNorm in two launches.

    Returns (new residual, normalized block input, new post gates). Without
    `output` the residual is used as is and returned unchanged.
    `out_norm_weight` applies the previous block's output RMSNorm to `output`
    first; only for token counts where `ihc_fuses_out_norm` holds.
    """
    residual = residual.contiguous()
    T, hc_mult, hidden_size = residual.shape
    k_total = hc_mult * hidden_size
    assert hc_fn.dtype == torch.float32 and hc_fn.shape == (2 * hc_mult, k_total)
    y = torch.empty((T, hidden_size), dtype=residual.dtype, device=residual.device)
    next_post = torch.empty((T, hc_mult), dtype=torch.float32, device=residual.device)
    if T == 0:
        return residual, y, next_post

    token_blocked = T >= _IHC_TOKEN_BLOCKED_MIN_T
    if out_norm_weight is not None and (output is None or token_blocked):
        raise ValueError("the output RMSNorm is fused only into a small-batch post")
    dot_block_k = _IHC_DOT_POST_CONFIG[1] if output is not None else _IHC_DOT_BLOCK_K
    use_dot = (
        T >= _IHC_DOT_MIN_T and 2 * hc_mult <= 16 and residual.dtype == torch.bfloat16 and k_total % dot_block_k == 0
    )
    fn3 = _split_hc_fn(hc_fn) if use_dot else None
    if use_dot:
        block_k = dot_block_k
    else:
        block_k = _IHC_TOKEN_BLOCK_K if token_blocked else 1024
    hc_pow2 = triton.next_power_of_2(hc_mult)
    nsplit = triton.cdiv(k_total, block_k)
    part_stride = 1 + 2 * hc_pow2
    part = torch.empty((T, nsplit, part_stride), dtype=torch.float32, device=residual.device)
    common = dict(
        K_TOTAL=k_total,
        HC_MULT=hc_mult,
        HC_POW2=hc_pow2,
        NSPLIT=nsplit,
        BLOCK_K=block_k,
        PART_STRIDE=part_stride,
        enable_fp_fusion=False,
    )
    if output is not None:
        new_residual = torch.empty_like(residual)
        block_t = _IHC_DOT_POST_CONFIG[0] if use_dot else (_IHC_TOKEN_BLOCK_T if token_blocked else 1)
        warps = _IHC_DOT_POST_CONFIG[2] if use_dot else (_IHC_TOKEN_WARPS if token_blocked else 8)
        _hy4_ihc_post_stage1[(triton.cdiv(T, block_t), nsplit)](
            output.contiguous(),
            residual,
            post.contiguous(),
            new_residual,
            hc_fn,
            part,
            out_norm_weight if out_norm_weight is not None else hc_fn,
            T,
            out_norm_eps,
            HIDDEN=hidden_size,
            BLOCK_T=block_t,
            OUT_NORM=out_norm_weight is not None,
            BLOCK_H=triton.next_power_of_2(hidden_size),
            fn3_ptr=fn3,
            USE_DOT=use_dot,
            num_warps=warps,
            **common,
        )
    else:
        new_residual = residual
        if token_blocked:
            block_t = _IHC_DOT_BLOCK_T if use_dot else _IHC_TOKEN_BLOCK_T
            _hy4_ihc_pre_stage1_tokens[(triton.cdiv(T, block_t), nsplit)](
                residual,
                hc_fn,
                part,
                T,
                BLOCK_T=block_t,
                num_warps=_IHC_TOKEN_WARPS,
                fn3_ptr=fn3,
                USE_DOT=use_dot,
                **common,
            )
        else:
            _hy4_ihc_pre_stage1[(T, nsplit)](residual, hc_fn, part, num_warps=8, **common)
    _hy4_ihc_pre_stage2_norm[(T,)](
        new_residual,
        part,
        hc_scale,
        hc_base,
        rms_weight,
        y,
        next_post,
        hidden_size=hidden_size,
        K_TOTAL=k_total,
        HC_MULT=hc_mult,
        HC_POW2=hc_pow2,
        NSPLIT=nsplit,
        PART_STRIDE=part_stride,
        BLOCK_D=triton.next_power_of_2(hidden_size),
        magnitude=magnitude,
        norm_eps=norm_eps,
        hc_eps=hc_eps,
        rms_eps=rms_eps,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return new_residual, y, next_post
