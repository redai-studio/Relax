# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Fused single-pass online-softmax log-probability and entropy kernel.

Computes vocabulary-parallel ``log_prob`` and Shannon ``entropy`` in a single
HBM read of ``logits`` without materializing any ``[seq_len, vocab]`` FP32
probability tensor in forward or backward.

Mathematical formulation (shift-invariant online recurrence):
    Let ``m = max_v z_v``, ``Z = sum_v exp(z_v - m)``, and
    ``S_d = sum_v exp(z_v - m) * (z_v - m)``.

    Then:
        LSE      = m + log(Z)
        log_prob = z_target - LSE
        H        = -sum_v p_v log(p_v) = log(Z) - S_d / Z

    When updating ``m_old -> m_new`` with ``delta = m_old - m_new <= 0`` and
    ``alpha = exp(delta)``:
        Z_new   = alpha * Z_old + sum_b exp(z_b - m_new)
        S_d_new = alpha * (S_d_old + delta * Z_old)
                  + sum_b exp(z_b - m_new) * (z_b - m_new)

    Keeping ``S_d`` centered around ``m`` eliminates catastrophic cancellation
    for large logit offsets in both local tiling and TP reductions.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
import torch.distributed as dist

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

_FUSED_LOGPROB_ENTROPY_LOGGED = False


def _get_group_rank_world(process_group: Any) -> tuple[int, int]:
    from relax.utils.training.ppo_utils import _get_vocab_parallel_rank_size

    rank, world_size = _get_vocab_parallel_rank_size(process_group)
    return int(rank), int(world_size)


def _triton_available() -> bool:
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


def is_fused_logprob_entropy_supported(
    vocab_parallel_logits: torch.Tensor,
    log_prob_keep_mask: torch.Tensor | None,
) -> bool:
    """Return True when the Triton fused kernel can execute this call."""
    return (
        log_prob_keep_mask is None
        and vocab_parallel_logits.is_cuda
        and vocab_parallel_logits.ndim == 2
        and vocab_parallel_logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and _triton_available()
    )


def _select_block_v(vocab_size: int) -> tuple[int, int]:
    """Pick Triton tile width and warp count for vocabulary dimension."""
    if vocab_size >= 4096:
        return 4096, 8
    if vocab_size >= 2048:
        return 2048, 8
    block = 16
    while block < vocab_size:
        block <<= 1
    return block, 4


@lru_cache(maxsize=1)
def _load_triton_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def _online_logprob_entropy_fwd_kernel(
        LOGITS,
        TARGET,
        M_OUT,
        Z_OUT,
        SD_OUT,
        T_OUT,
        stride_l,
        V,
        vocab_start,
        WITH_ENTROPY: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_base = row * stride_l

        m = tl.full((), -float("inf"), tl.float32)
        z_sum = tl.zeros((), tl.float32)
        s_d = tl.zeros((), tl.float32)

        for v_start in range(0, V, BLOCK_V):
            offs = v_start + tl.arange(0, BLOCK_V)
            mask = offs < V
            z = tl.load(LOGITS + row_base + offs.to(tl.int64), mask=mask, other=-float("inf")).to(tl.float32)
            b_max = tl.max(z, axis=0)
            m_new = tl.maximum(m, b_max)
            safe_m_new = tl.where(m_new == -float("inf"), 0.0, m_new)
            delta_m = tl.where(m == -float("inf"), 0.0, m - safe_m_new)
            alpha = tl.where(m == -float("inf"), 0.0, tl.exp(delta_m))
            d_cur = tl.where(mask, z - safe_m_new, 0.0)
            e = tl.where(mask, tl.exp(d_cur), 0.0)
            if WITH_ENTROPY:
                # Guard 0 * (-inf) when a logit is -inf or alpha underflows to 0.
                safe_d_cur = tl.where(e > 0.0, d_cur, 0.0)
                ed = e * safe_d_cur
                safe_delta_m = tl.where(alpha > 0.0, delta_m, 0.0)
                prev_sd = tl.where(alpha > 0.0, alpha * (s_d + safe_delta_m * z_sum), 0.0)
                s_d = prev_sd + tl.sum(ed, axis=0)
            z_sum = alpha * z_sum + tl.sum(e, axis=0)
            m = m_new

        t_global = tl.load(TARGET + row).to(tl.int64)
        t_local = t_global - vocab_start
        in_shard = (t_local >= 0) & (t_local < V)
        t_off = tl.where(in_shard, t_local, 0)
        t_logit = tl.load(LOGITS + row_base + t_off, mask=in_shard, other=0.0).to(tl.float32)

        tl.store(M_OUT + row, m)
        tl.store(Z_OUT + row, z_sum)
        if WITH_ENTROPY:
            tl.store(SD_OUT + row, s_d)
        tl.store(T_OUT + row, t_logit)

    @triton.jit
    def _online_logprob_entropy_bwd_kernel(
        LOGITS,
        TARGET,
        M_GLOBAL,
        LOG_Z,
        ENTROPY,
        GRAD_LP,
        GRAD_ENT,
        GRAD_IN,
        stride_l,
        stride_g,
        V,
        vocab_start,
        WITH_ENTROPY_GRAD: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tile_v = tl.program_id(1).to(tl.int64)
        offs = tile_v * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        mask = offs < V

        row_l = row * stride_l
        row_g = row * stride_g
        z = tl.load(LOGITS + row_l + offs, mask=mask, other=0.0).to(tl.float32)
        m_val = tl.load(M_GLOBAL + row).to(tl.float32)
        log_z_val = tl.load(LOG_Z + row).to(tl.float32)
        g_lp = tl.load(GRAD_LP + row).to(tl.float32)
        t_local = tl.load(TARGET + row).to(tl.int64) - vocab_start

        # Keep (z - m) centered before subtracting log_z for exact shift invariance.
        log_p = (z - m_val) - log_z_val
        p = tl.where(m_val == -float("inf"), 0.0, tl.exp(log_p))
        is_target = offs == t_local

        if WITH_ENTROPY_GRAD:
            g_ent = tl.load(GRAD_ENT + row).to(tl.float32)
            ent = tl.load(ENTROPY + row).to(tl.float32)
            # dH/dz_v = p_v * (-log_p - H) = p_v * (E[z] - z_v); guard 0 * (+inf) for -inf logits.
            safe_log_p = tl.where(p > 0.0, log_p, 0.0)
            ent_term = tl.where(p > 0.0, p * (-safe_log_p - ent), 0.0)
            dz = -g_lp * p + g_ent * ent_term + tl.where(is_target, g_lp, 0.0)
        else:
            dz = tl.where(is_target, g_lp * (1.0 - p), -g_lp * p)

        tl.store(GRAD_IN + row_g + offs, dz.to(GRAD_IN.dtype.element_ty), mask=mask)

    return _online_logprob_entropy_fwd_kernel, _online_logprob_entropy_bwd_kernel


def _reduce_tp_online_stats(
    m_local: torch.Tensor,
    z_local: torch.Tensor,
    sd_local: torch.Tensor | None,
    t_local_logit: torch.Tensor,
    target_in_shard: torch.Tensor,
    *,
    process_group: Any,
    world_size: int,
    with_entropy: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine per-rank ``(m, Z, S_d, z_target)`` into global ``(m_global,
    log_z, log_prob, entropy)``."""
    if world_size == 1:
        log_z = torch.log(z_local)
        safe_m_local = torch.where(m_local == float("-inf"), torch.zeros_like(m_local), m_local)
        t_shifted = torch.where(target_in_shard, t_local_logit - safe_m_local, torch.zeros_like(t_local_logit))
        log_prob = (t_shifted - log_z).unsqueeze(-1)
        if with_entropy:
            assert sd_local is not None
            entropy = log_z - sd_local / z_local
        else:
            entropy = m_local.new_zeros((0,))
        return m_local, log_z, log_prob, entropy

    m_global = m_local.clone()
    dist.all_reduce(m_global, op=dist.ReduceOp.MAX, group=process_group)

    safe_m_global = torch.where(m_global == float("-inf"), torch.zeros_like(m_global), m_global)
    delta_m = torch.where(m_local == float("-inf"), torch.zeros_like(m_local), m_local - safe_m_global)
    alpha = torch.where(m_local == float("-inf"), torch.zeros_like(m_local), torch.exp(delta_m))
    z_scaled = z_local * alpha
    t_shifted = torch.where(target_in_shard, t_local_logit - safe_m_global, torch.zeros_like(t_local_logit))

    if with_entropy:
        assert sd_local is not None
        safe_delta_m = torch.where(alpha > 0.0, delta_m, torch.zeros_like(delta_m))
        sd_scaled = torch.where(alpha > 0.0, alpha * (sd_local + safe_delta_m * z_local), torch.zeros_like(sd_local))
        packed = torch.stack((z_scaled, sd_scaled, t_shifted), dim=-1).contiguous()
        dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=process_group)
        z_global, sd_global, t_global_shifted = packed.unbind(dim=-1)
        log_z = torch.log(z_global)
        log_prob = (t_global_shifted - log_z).unsqueeze(-1)
        entropy = log_z - sd_global / z_global
    else:
        packed = torch.stack((z_scaled, t_shifted), dim=-1).contiguous()
        dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=process_group)
        z_global, t_global_shifted = packed.unbind(dim=-1)
        log_z = torch.log(z_global)
        log_prob = (t_global_shifted - log_z).unsqueeze(-1)
        entropy = m_local.new_zeros((0,))

    return m_global, log_z, log_prob, entropy


def _online_stats_torch_reference(
    vocab_parallel_logits: torch.Tensor,
    target: torch.Tensor,
    vocab_start: int,
    *,
    with_entropy: bool,
    block_v: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Pure-PyTorch tiled implementation of the exact Triton online recurrence.

    Used by CPU unit tests to verify shift-invariance, TP reductions, and
    backward formulas without requiring a CUDA GPU.
    """
    seq_len, vocab_local = vocab_parallel_logits.shape
    device = vocab_parallel_logits.device
    m = torch.full((seq_len,), float("-inf"), dtype=torch.float32, device=device)
    z_sum = torch.zeros((seq_len,), dtype=torch.float32, device=device)
    s_d = torch.zeros((seq_len,), dtype=torch.float32, device=device) if with_entropy else None

    for v_start in range(0, vocab_local, block_v):
        z = vocab_parallel_logits[:, v_start : v_start + block_v].float()
        b_max = z.max(dim=-1).values
        m_new = torch.maximum(m, b_max)
        safe_m_new = torch.where(m_new == float("-inf"), torch.zeros_like(m_new), m_new)
        delta_m = torch.where(m == float("-inf"), torch.zeros_like(m), m - safe_m_new)
        alpha = torch.where(m == float("-inf"), torch.zeros_like(m), torch.exp(delta_m))
        d_cur = z - safe_m_new.unsqueeze(-1)
        e = torch.exp(d_cur)
        if with_entropy and s_d is not None:
            safe_d_cur = torch.where(e > 0.0, d_cur, torch.zeros_like(d_cur))
            ed = e * safe_d_cur
            safe_delta_m = torch.where(alpha > 0.0, delta_m, torch.zeros_like(delta_m))
            prev_sd = torch.where(alpha > 0.0, alpha * (s_d + safe_delta_m * z_sum), torch.zeros_like(s_d))
            s_d = prev_sd + ed.sum(dim=-1)
        z_sum = alpha * z_sum + e.sum(dim=-1)
        m = m_new

    t_local = target.long() - vocab_start
    in_shard = (t_local >= 0) & (t_local < vocab_local)
    safe_t = torch.where(in_shard, t_local, torch.zeros_like(t_local))
    rows = torch.arange(seq_len, device=device)
    t_logit = torch.where(
        in_shard,
        vocab_parallel_logits[rows, safe_t].float(),
        torch.zeros((seq_len,), dtype=torch.float32, device=device),
    )
    return m, z_sum, s_d, t_logit


class FusedVocabParallelLogProbEntropy(torch.autograd.Function):
    """Single-pass Triton online-softmax log-prob and entropy autograd op."""

    @staticmethod
    def forward(
        ctx: Any,
        vocab_parallel_logits: torch.Tensor,
        target: torch.Tensor,
        process_group: Any,
        with_entropy: bool,
        with_entropy_grad: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        global _FUSED_LOGPROB_ENTROPY_LOGGED
        if not _FUSED_LOGPROB_ENTROPY_LOGGED:
            _FUSED_LOGPROB_ENTROPY_LOGGED = True
            logger.info("Fused Triton online-softmax log-prob & entropy enabled (RELAX_FUSED_LOGPROB_ENTROPY=1).")

        with_entropy_grad = bool(with_entropy and with_entropy_grad)
        seq_len, vocab_local = vocab_parallel_logits.shape
        device = vocab_parallel_logits.device

        if seq_len == 0 or vocab_local == 0:
            log_prob = torch.zeros((seq_len, 1), dtype=torch.float32, device=device)
            entropy = torch.zeros((seq_len,) if with_entropy else (0,), dtype=torch.float32, device=device)
            if not with_entropy_grad:
                ctx.mark_non_differentiable(entropy)
            ctx.vocab_start = 0
            ctx.with_entropy_grad = with_entropy_grad
            ctx.save_for_backward(
                vocab_parallel_logits,
                target,
                torch.empty((0,), dtype=torch.float32, device=device),
                torch.empty((0,), dtype=torch.float32, device=device),
                torch.empty((0,), dtype=torch.float32, device=device),
            )
            return log_prob, entropy

        logits_2d = (
            vocab_parallel_logits if vocab_parallel_logits.stride(-1) == 1 else vocab_parallel_logits.contiguous()
        )
        target_1d = target.reshape(-1).contiguous()
        rank, world_size = _get_group_rank_world(process_group)
        vocab_start = rank * vocab_local
        target_in_shard = (target_1d >= vocab_start) & (target_1d < vocab_start + vocab_local)

        if logits_2d.is_cuda and _triton_available():
            fwd_kernel, _ = _load_triton_kernels()
            m_local = torch.empty((seq_len,), dtype=torch.float32, device=device)
            z_local = torch.empty((seq_len,), dtype=torch.float32, device=device)
            sd_local = torch.empty((seq_len,), dtype=torch.float32, device=device) if with_entropy else m_local
            t_local_logit = torch.empty((seq_len,), dtype=torch.float32, device=device)
            block_v, num_warps = _select_block_v(vocab_local)
            fwd_kernel[(seq_len,)](
                logits_2d,
                target_1d,
                m_local,
                z_local,
                sd_local,
                t_local_logit,
                logits_2d.stride(0),
                vocab_local,
                vocab_start,
                WITH_ENTROPY=with_entropy,
                BLOCK_V=block_v,
                num_warps=num_warps,
            )
            sd_arg = sd_local if with_entropy else None
        else:
            m_local, z_local, sd_arg, t_local_logit = _online_stats_torch_reference(
                logits_2d,
                target_1d,
                vocab_start,
                with_entropy=with_entropy,
            )

        m_global, log_z, log_prob, entropy = _reduce_tp_online_stats(
            m_local,
            z_local,
            sd_arg,
            t_local_logit,
            target_in_shard,
            process_group=process_group,
            world_size=world_size,
            with_entropy=with_entropy,
        )

        if not with_entropy_grad:
            ctx.mark_non_differentiable(entropy)

        ctx.vocab_start = vocab_start
        ctx.with_entropy_grad = with_entropy_grad
        saved_entropy = entropy if with_entropy_grad else logits_2d.new_empty((0,), dtype=torch.float32)
        ctx.save_for_backward(logits_2d, target_1d, m_global, log_z, saved_entropy)
        return log_prob, entropy

    @staticmethod
    def backward(
        ctx: Any,
        grad_log_prob: torch.Tensor | None,
        grad_entropy: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None, None, None, None]:
        logits_2d, target_1d, m_global, log_z, entropy = ctx.saved_tensors
        if grad_log_prob is None:
            raise RuntimeError(
                "FusedVocabParallelLogProbEntropy expected a materialized grad_log_prob. "
                "Do not call ctx.set_materialize_grads(False)."
            )

        seq_len, vocab_local = logits_2d.shape
        if seq_len == 0 or vocab_local == 0:
            return torch.empty_like(logits_2d), None, None, None, None

        grad_lp_1d = grad_log_prob.reshape(-1).contiguous()
        has_ent_grad = bool(ctx.with_entropy_grad and grad_entropy is not None and grad_entropy.numel() > 0)
        grad_ent_1d = grad_entropy.reshape(-1).contiguous() if has_ent_grad else grad_lp_1d

        if logits_2d.is_cuda and _triton_available():
            import triton

            _, bwd_kernel = _load_triton_kernels()
            grad_in = torch.empty_like(logits_2d)
            block_v, num_warps = _select_block_v(vocab_local)
            grid = (seq_len, triton.cdiv(vocab_local, block_v))
            bwd_kernel[grid](
                logits_2d,
                target_1d,
                m_global,
                log_z,
                entropy if has_ent_grad else m_global,
                grad_lp_1d,
                grad_ent_1d,
                grad_in,
                logits_2d.stride(0),
                grad_in.stride(0),
                vocab_local,
                ctx.vocab_start,
                WITH_ENTROPY_GRAD=has_ent_grad,
                BLOCK_V=block_v,
                num_warps=num_warps,
            )
            return grad_in, None, None, None, None

        # Pure-PyTorch fallback (CPU unit tests).
        z = logits_2d.float()
        m_col = m_global.unsqueeze(-1)
        log_z_col = log_z.unsqueeze(-1)
        log_p = (z - m_col) - log_z_col
        p = torch.where(m_col == float("-inf"), torch.zeros_like(z), torch.exp(log_p))
        g_lp = grad_lp_1d.float().unsqueeze(-1)
        if has_ent_grad:
            g_ent = grad_ent_1d.float().unsqueeze(-1)
            ent_col = entropy.unsqueeze(-1)
            safe_log_p = torch.where(p > 0.0, log_p, torch.zeros_like(log_p))
            ent_term = torch.where(p > 0.0, p * (-safe_log_p - ent_col), torch.zeros_like(p))
            dz = -g_lp * p + g_ent * ent_term
        else:
            dz = -g_lp * p

        t_local = target_1d.long() - ctx.vocab_start
        in_shard = (t_local >= 0) & (t_local < vocab_local)
        rows = torch.nonzero(in_shard, as_tuple=False).squeeze(-1)
        if rows.numel() > 0:
            dz[rows, t_local[rows]] += grad_lp_1d.float()[rows]
        return dz.to(dtype=logits_2d.dtype), None, None, None, None


def fused_vocab_parallel_logprob_entropy(
    vocab_parallel_logits: torch.Tensor,
    target: torch.Tensor,
    process_group: Any,
    *,
    with_entropy: bool,
    with_entropy_grad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute vocabulary-parallel log-prob and optional entropy via online
    softmax."""
    log_prob, entropy = FusedVocabParallelLogProbEntropy.apply(
        vocab_parallel_logits,
        target,
        process_group,
        with_entropy,
        with_entropy_grad,
    )
    if not with_entropy:
        return log_prob, None
    return log_prob, entropy
