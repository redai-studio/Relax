# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Fused Triton kernels for Score Centering log-probabilities and entropy.

Computes sampled token log-probabilities, saved candidate token log-probs,
and optional token entropy in a single streaming HBM pass over ``logits`` via
online softmax, and fuses the chunked recomputation + dense softmax/entropy +
sparse scatter backward into two Triton passes without materializing full
``[chunk, vocab]`` FP32 temporaries.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
import torch.distributed as dist


def _triton_available() -> bool:
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


def is_fused_score_centering_supported(logits: torch.Tensor, topk_k: int) -> bool:
    """Return True when the fused Triton Score Centering path is applicable."""
    return (
        topk_k == 0
        and logits.is_cuda
        and logits.ndim == 2
        and logits.stride(1) == 1
        and logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and _triton_available()
    )


def _select_block_v(width: int) -> tuple[int, int]:
    if width >= 4096:
        return 4096, 8
    if width >= 2048:
        return 2048, 8
    block = 16
    while block < width:
        block <<= 1
    return block, 4


def _build_row_indices(
    spans: list[tuple[int, int]],
    device: torch.device,
    rows: int,
    total_rows: int,
) -> tuple[torch.Tensor, bool]:
    full_coverage = len(spans) == 1 and spans[0] == (0, total_rows) and rows == total_rows
    if rows == 0:
        return torch.empty((0,), dtype=torch.int64, device=device), full_coverage
    if full_coverage:
        return torch.arange(rows, dtype=torch.int64, device=device), True
    if len(spans) == 1:
        start, stop = spans[0]
        return torch.arange(start, stop, dtype=torch.int64, device=device), False
    parts = [torch.arange(start, stop, dtype=torch.int64) for start, stop in spans if stop > start]
    indices = torch.cat(parts) if parts else torch.empty((0,), dtype=torch.int64)
    return indices.to(device=device, non_blocking=True), False


@lru_cache(maxsize=1)
def _load_triton_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def _sc_fwd_kernel(
        LOGITS,
        ROW_INDICES,
        IDS,
        M_OUT,
        Z_OUT,
        SD_OUT,
        T_OUT,
        stride_l,
        stride_ik,
        valid_width,
        K,
        vocab_start,
        temperature,
        WITH_ENTROPY: tl.constexpr,
        USE_TEMP: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        logit_row = tl.load(ROW_INDICES + row).to(tl.int64)
        row_base = logit_row * stride_l

        m = tl.full((), -float("inf"), tl.float32)
        z_sum = tl.zeros((), tl.float32)
        s_d = tl.zeros((), tl.float32)

        for v_start in range(0, valid_width, BLOCK_V):
            offs = v_start + tl.arange(0, BLOCK_V)
            mask = offs < valid_width
            z = tl.load(LOGITS + row_base + offs.to(tl.int64), mask=mask, other=-float("inf")).to(tl.float32)
            if USE_TEMP:
                z = tl.where(mask, z / temperature, -float("inf"))
            b_max = tl.max(z, axis=0)
            m_new = tl.maximum(m, b_max)
            safe_m_new = tl.where(m_new == -float("inf"), 0.0, m_new)
            delta_m = tl.where(m == -float("inf"), 0.0, m - safe_m_new)
            alpha = tl.where(m == -float("inf"), 0.0, tl.exp(delta_m))
            d_cur = tl.where(mask, z - safe_m_new, 0.0)
            e = tl.where(mask, tl.exp(d_cur), 0.0)
            if WITH_ENTROPY:
                safe_d_cur = tl.where(e > 0.0, d_cur, 0.0)
                ed = e * safe_d_cur
                safe_delta_m = tl.where(alpha > 0.0, delta_m, 0.0)
                prev_sd = tl.where(alpha > 0.0, alpha * (s_d + safe_delta_m * z_sum), 0.0)
                s_d = prev_sd + tl.sum(ed, axis=0)
            z_sum = alpha * z_sum + tl.sum(e, axis=0)
            m = m_new

        tl.store(M_OUT + row, m)
        tl.store(Z_OUT + row, z_sum)
        if WITH_ENTROPY:
            tl.store(SD_OUT + row, s_d)

        for k_start in range(0, K, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offs < K
            tid = tl.load(IDS + row * stride_ik + k_offs.to(tl.int64), mask=k_mask, other=-1).to(tl.int64)
            t_local = tid - vocab_start
            in_shard = k_mask & (t_local >= 0) & (t_local < valid_width)
            safe_t = tl.where(in_shard, t_local, 0)
            t_logit = tl.load(LOGITS + row_base + safe_t, mask=in_shard, other=0.0).to(tl.float32)
            if USE_TEMP:
                t_logit = tl.where(in_shard, t_logit / temperature, 0.0)
            tl.store(T_OUT + row * K + k_offs.to(tl.int64), t_logit, mask=k_mask)

    @triton.jit
    def _sc_bwd_dense_kernel(
        LOGITS,
        ROW_INDICES,
        M_GLOBAL,
        LOG_Z,
        NEG_GRAD_SUM,
        GRAD_ENT,
        MEANS,
        GRAD_LOGITS,
        stride_l,
        stride_g,
        width,
        valid_width,
        temperature,
        WITH_ENTROPY_GRAD: tl.constexpr,
        USE_TEMP: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tile_v = tl.program_id(1).to(tl.int64)
        offs = tile_v * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        col_mask = offs < width
        valid_mask = offs < valid_width

        logit_row = tl.load(ROW_INDICES + row).to(tl.int64)
        z = tl.load(LOGITS + logit_row * stride_l + offs, mask=valid_mask, other=-float("inf")).to(tl.float32)
        if USE_TEMP:
            z = tl.where(valid_mask, z / temperature, -float("inf"))

        m_val = tl.load(M_GLOBAL + row).to(tl.float32)
        log_z_val = tl.load(LOG_Z + row).to(tl.float32)
        ngs = tl.load(NEG_GRAD_SUM + row).to(tl.float32)

        d = z - m_val
        p = tl.where(valid_mask & (m_val != -float("inf")), tl.exp(d - log_z_val), 0.0)
        if WITH_ENTROPY_GRAD:
            ge = tl.load(GRAD_ENT + row).to(tl.float32)
            mean_val = tl.load(MEANS + row).to(tl.float32)
            safe_diff = tl.where(p > 0.0, mean_val - d, 0.0)
            g = p * (ngs + ge * safe_diff)
        else:
            g = p * ngs
        if USE_TEMP:
            g = g / temperature
        g = tl.where(valid_mask, g, 0.0)
        tl.store(GRAD_LOGITS + logit_row * stride_g + offs, g.to(GRAD_LOGITS.dtype.element_ty), mask=col_mask)

    @triton.jit
    def _sc_bwd_targets_kernel(
        LOGITS,
        ROW_INDICES,
        IDS,
        GRAD_VALID,
        M_GLOBAL,
        LOG_Z,
        NEG_GRAD_SUM,
        GRAD_ENT,
        MEANS,
        GRAD_LOGITS,
        stride_l,
        stride_g,
        stride_ik,
        valid_width,
        K,
        vocab_start,
        temperature,
        WITH_ENTROPY_GRAD: tl.constexpr,
        USE_TEMP: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        logit_row = tl.load(ROW_INDICES + row).to(tl.int64)
        row_l = logit_row * stride_l
        row_g = logit_row * stride_g

        m_val = tl.load(M_GLOBAL + row).to(tl.float32)
        log_z_val = tl.load(LOG_Z + row).to(tl.float32)
        ngs = tl.load(NEG_GRAD_SUM + row).to(tl.float32)
        ge = tl.load(GRAD_ENT + row).to(tl.float32) if WITH_ENTROPY_GRAD else 0.0
        mean_val = tl.load(MEANS + row).to(tl.float32) if WITH_ENTROPY_GRAD else 0.0

        for k_start in range(0, K, BLOCK_K):
            k_offs = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offs < K
            tid_k = tl.load(IDS + row * stride_ik + k_offs.to(tl.int64), mask=k_mask, other=-1).to(tl.int64)
            t_local = tid_k - vocab_start
            in_shard = k_mask & (t_local >= 0) & (t_local < valid_width)

            sum_gv = tl.zeros((BLOCK_K,), dtype=tl.float32)
            earlier_hits = tl.zeros((BLOCK_K,), dtype=tl.int32)
            for j_start in range(0, K, BLOCK_K):
                j_offs = j_start + tl.arange(0, BLOCK_K)
                j_mask = j_offs < K
                tid_j = tl.load(IDS + row * stride_ik + j_offs.to(tl.int64), mask=j_mask, other=-2).to(tl.int64)
                gv_j = tl.load(GRAD_VALID + row * K + j_offs.to(tl.int64), mask=j_mask, other=0.0).to(tl.float32)
                same = k_mask[:, None] & j_mask[None, :] & (tid_k[:, None] == tid_j[None, :])
                sum_gv += tl.sum(tl.where(same, gv_j[None, :], 0.0), axis=1)
                earlier = same & (j_offs[None, :] < k_offs[:, None])
                earlier_hits += tl.sum(tl.where(earlier, 1, 0), axis=1)

            should_store = in_shard & (earlier_hits == 0)
            safe_t = tl.where(should_store, t_local, 0)
            z = tl.load(LOGITS + row_l + safe_t, mask=should_store, other=0.0).to(tl.float32)
            if USE_TEMP:
                z = z / temperature
            d = z - m_val
            p = tl.where(should_store & (m_val != -float("inf")), tl.exp(d - log_z_val), 0.0)
            if WITH_ENTROPY_GRAD:
                safe_diff = tl.where(p > 0.0, mean_val - d, 0.0)
                g = p * (ngs + ge * safe_diff) + sum_gv
            else:
                g = p * ngs + sum_gv
            if USE_TEMP:
                g = g / temperature
            tl.store(GRAD_LOGITS + row_g + safe_t, g.to(GRAD_LOGITS.dtype.element_ty), mask=should_store)

    return _sc_fwd_kernel, _sc_bwd_dense_kernel, _sc_bwd_targets_kernel


def fused_score_centering_forward(
    logits: torch.Tensor,
    ids: torch.Tensor,
    spans: list[tuple[int, int]],
    process_group: Any,
    *,
    vocab_start: int,
    valid_width: int,
    vocab_size: int,
    temperature: float,
    with_entropy: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    bool,
]:
    """Compute Score Centering log-probs and optional entropy in Triton.

    Returns:
        Tuple ``(values, entropy, row_indices, m_global, log_z, means,
        full_coverage)``.
    """
    rows, num_targets = ids.shape
    device = logits.device
    ids_i64 = ids if ids.is_contiguous() and ids.dtype == torch.int64 else ids.to(torch.int64).contiguous()
    row_indices, full_coverage = _build_row_indices(spans, device, rows, logits.size(0))

    if rows == 0:
        empty_vals = torch.empty((0, num_targets), dtype=torch.float32, device=device)
        empty_ent = torch.empty((0,), dtype=torch.float32, device=device) if with_entropy else None
        empty_stats = torch.empty((0,), dtype=torch.float32, device=device)
        return empty_vals, empty_ent, row_indices, empty_stats, empty_stats, empty_ent, full_coverage

    if valid_width > 0:
        fwd_kernel, _, _ = _load_triton_kernels()
        m_local = torch.empty((rows,), dtype=torch.float32, device=device)
        z_local = torch.empty((rows,), dtype=torch.float32, device=device)
        sd_local = torch.empty((rows,), dtype=torch.float32, device=device) if with_entropy else m_local
        t_local = torch.empty((rows, num_targets), dtype=torch.float32, device=device)
        block_v, num_warps = _select_block_v(valid_width)
        fwd_kernel[(rows,)](
            logits,
            row_indices,
            ids_i64,
            m_local,
            z_local,
            sd_local,
            t_local,
            logits.stride(0),
            ids_i64.stride(0),
            valid_width,
            num_targets,
            vocab_start,
            float(temperature),
            WITH_ENTROPY=with_entropy,
            USE_TEMP=temperature != 1.0,
            BLOCK_V=block_v,
            BLOCK_K=64,
            num_warps=num_warps,
        )
    else:
        m_local = torch.full((rows,), float("-inf"), dtype=torch.float32, device=device)
        z_local = torch.zeros((rows,), dtype=torch.float32, device=device)
        sd_local = torch.zeros((rows,), dtype=torch.float32, device=device) if with_entropy else m_local
        t_local = torch.zeros((rows, num_targets), dtype=torch.float32, device=device)

    in_shard = (ids_i64 >= vocab_start) & (ids_i64 < vocab_start + valid_width)
    invalid = (ids_i64 < 0) | (ids_i64 >= vocab_size)
    world_size = 1 if process_group is None else dist.get_world_size(process_group)

    if world_size == 1:
        m_global = m_local
        log_z = torch.log(z_local)
        safe_m = torch.where(m_local == float("-inf"), torch.zeros_like(m_local), m_local)
        t_shifted = torch.where(in_shard, t_local - safe_m[:, None], -safe_m[:, None])
        values = (t_shifted - log_z[:, None]).masked_fill_(invalid, -torch.inf)
        if with_entropy:
            means = sd_local / z_local
            entropy = log_z - means
        else:
            means = None
            entropy = None
        return values, entropy, row_indices, m_global, log_z, means, full_coverage

    m_global = m_local.clone()
    dist.all_reduce(m_global, op=dist.ReduceOp.MAX, group=process_group)

    safe_m_global = torch.where(m_global == float("-inf"), torch.zeros_like(m_global), m_global)
    delta_m = torch.where(m_local == float("-inf"), torch.zeros_like(m_local), m_local - safe_m_global)
    alpha = torch.where(m_local == float("-inf"), torch.zeros_like(m_local), torch.exp(delta_m))
    z_scaled = z_local * alpha
    t_shifted = torch.where(in_shard, t_local - safe_m_global[:, None], torch.zeros_like(t_local))

    if with_entropy:
        safe_delta_m = torch.where(alpha > 0.0, delta_m, torch.zeros_like(delta_m))
        sd_scaled = torch.where(alpha > 0.0, alpha * (sd_local + safe_delta_m * z_local), torch.zeros_like(sd_local))
        packed = torch.cat((z_scaled[:, None], sd_scaled[:, None], t_shifted), dim=-1).contiguous()
        dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=process_group)
        z_global = packed[:, 0]
        sd_global = packed[:, 1]
        t_global_shifted = packed[:, 2:]
        log_z = torch.log(z_global)
        means = sd_global / z_global
        entropy = log_z - means
    else:
        packed = torch.cat((z_scaled[:, None], t_shifted), dim=-1).contiguous()
        dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=process_group)
        z_global = packed[:, 0]
        t_global_shifted = packed[:, 1:]
        log_z = torch.log(z_global)
        means = None
        entropy = None

    values = (t_global_shifted - log_z[:, None]).masked_fill_(invalid, -torch.inf)
    return values, entropy, row_indices, m_global, log_z, means, full_coverage


def fused_score_centering_backward(
    logits: torch.Tensor,
    ids: torch.Tensor,
    row_indices: torch.Tensor,
    m_global: torch.Tensor,
    log_z: torch.Tensor,
    means: torch.Tensor | None,
    grad_values: torch.Tensor | None,
    grad_entropy: torch.Tensor | None,
    *,
    vocab_start: int,
    valid_width: int,
    vocab_size: int,
    temperature: float,
    full_coverage: bool,
) -> torch.Tensor:
    """Compute gradients wrt ``logits`` for Score Centering in Triton."""
    rows, num_targets = ids.shape
    width = logits.size(-1)
    if rows == 0 or valid_width == 0:
        return torch.zeros_like(logits)

    import triton

    _, dense_kernel, targets_kernel = _load_triton_kernels()
    grad_logits = torch.empty_like(logits) if full_coverage else torch.zeros_like(logits)
    ids_i64 = ids if ids.is_contiguous() and ids.dtype == torch.int64 else ids.to(torch.int64).contiguous()

    if grad_values is not None:
        invalid = (ids_i64 < 0) | (ids_i64 >= vocab_size)
        grad_valid = grad_values.float().masked_fill(invalid, 0.0).contiguous()
        neg_grad_sum = -grad_valid.sum(dim=-1)
    else:
        grad_valid = torch.empty((0,), dtype=torch.float32, device=logits.device)
        neg_grad_sum = torch.zeros((rows,), dtype=torch.float32, device=logits.device)

    has_entropy_grad = bool(means is not None and grad_entropy is not None and grad_entropy.numel() > 0)
    grad_ent = grad_entropy.reshape(-1).float().contiguous() if has_entropy_grad else neg_grad_sum
    means_arg = means if means is not None else neg_grad_sum

    block_v, num_warps = _select_block_v(width)
    dense_kernel[(rows, triton.cdiv(width, block_v))](
        logits,
        row_indices,
        m_global,
        log_z,
        neg_grad_sum,
        grad_ent,
        means_arg,
        grad_logits,
        logits.stride(0),
        grad_logits.stride(0),
        width,
        valid_width,
        float(temperature),
        WITH_ENTROPY_GRAD=has_entropy_grad,
        USE_TEMP=temperature != 1.0,
        BLOCK_V=block_v,
        num_warps=num_warps,
    )

    if num_targets > 0 and grad_values is not None:
        targets_kernel[(rows,)](
            logits,
            row_indices,
            ids_i64,
            grad_valid,
            m_global,
            log_z,
            neg_grad_sum,
            grad_ent,
            means_arg,
            grad_logits,
            logits.stride(0),
            grad_logits.stride(0),
            ids_i64.stride(0),
            valid_width,
            num_targets,
            vocab_start,
            float(temperature),
            WITH_ENTROPY_GRAD=has_entropy_grad,
            USE_TEMP=temperature != 1.0,
            BLOCK_K=64,
            num_warps=2,
        )

    return grad_logits
