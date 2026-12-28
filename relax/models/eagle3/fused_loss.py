# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Fused EAGLE-3 distillation loss operators.

The Triton kernel computes ``forward_kl``, ``lk_alpha`` and ``lk_lambda``
token statistics over the vocabulary without materializing full-vocabulary
probability or intermediate loss tensors. ``forward_kl`` runs a single pass
over the draft and target logits; the LK losses use two passes for the draft
normalizer and acceptance statistics. The pure-PyTorch path in
:mod:`relax.models.eagle3.loss` stays the reference implementation for CPU
execution and non-Triton environments.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch


_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_LOSS_CODES = {"forward_kl": 0, "lk_alpha": 1, "lk_lambda": 2}


def _triton_available() -> bool:
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


def is_fused_eagle3_loss_available(*tensors: torch.Tensor | None) -> bool:
    """Return True when the Triton EAGLE-3 loss kernels can run for ``tensors``."""

    if not _triton_available():
        return False
    for tensor in tensors:
        if tensor is None:
            continue
        if not tensor.is_cuda or tensor.dtype not in _SUPPORTED_DTYPES:
            return False
    return True


def _select_block_v(vocab_size: int) -> tuple[int, int]:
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
    def _eagle3_loss_fwd_kernel(
        DRAFT,
        TARGET,
        TARGET_ARGMAX,
        VALID_IDX,
        ROW_LOSS,
        ROW_AUX,
        ROW_ALPHA,
        ROW_SELECT,
        ROW_TV_SIGN,
        ROW_CORRECT,
        LSE_DRAFT,
        LSE_TARGET,
        V,
        stride_d,
        stride_t_b,
        stride_t_s,
        TARGET_SEQ,
        target_is_3d: tl.constexpr,
        target_is_logprobs: tl.constexpr,
        has_target_argmax: tl.constexpr,
        LOSS_TYPE: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        row64 = row.to(tl.int64)
        draft_base = row64 * stride_d
        if target_is_3d:
            target_pos = tl.load(VALID_IDX + row).to(tl.int64)
            target_b = target_pos // TARGET_SEQ
            target_s = target_pos % TARGET_SEQ
            target_base = target_b * stride_t_b + target_s * stride_t_s
        else:
            target_base = row64 * stride_t_b

        m_d = tl.full((), -float("inf"), tl.float32)
        z_d = tl.zeros((), tl.float32)
        best_d_val = tl.full((), -float("inf"), tl.float32)
        best_d_idx = tl.full((), -1, tl.int32)

        m_t = tl.full((), -float("inf"), tl.float32)
        z_t = tl.zeros((), tl.float32)
        pz_acc = tl.zeros((), tl.float32)
        best_t_val = tl.full((), -float("inf"), tl.float32)
        best_t_idx = tl.full((), -1, tl.int32)

        for v_start in range(0, V, BLOCK_V):
            offs = v_start + tl.arange(0, BLOCK_V)
            mask = offs < V
            offs64 = offs.to(tl.int64)

            z = tl.load(DRAFT + draft_base + offs64, mask=mask, other=-float("inf")).to(tl.float32)
            tile_max = tl.max(tl.where(mask, z, -float("inf")), axis=0)
            tile_idx = tl.min(tl.where(mask & (z == tile_max), offs, V), axis=0)
            take = (best_d_idx < 0) | (tile_max > best_d_val) | ((tile_max == best_d_val) & (tile_idx < best_d_idx))
            best_d_val = tl.where(take, tile_max, best_d_val)
            best_d_idx = tl.where(take, tile_idx, best_d_idx)

            m_new = tl.maximum(m_d, tile_max)
            safe_m = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha_scale = tl.where(m_d == -float("inf"), 0.0, tl.exp(m_d - safe_m))
            e = tl.where(mask, tl.exp(z - safe_m), 0.0)
            z_d = alpha_scale * z_d + tl.sum(e, axis=0)
            m_d = m_new

            if not target_is_logprobs:
                t = tl.load(TARGET + target_base + offs64, mask=mask, other=-float("inf")).to(tl.float32)
                tile_t_max = tl.max(tl.where(mask, t, -float("inf")), axis=0)
                if not has_target_argmax:
                    tile_t_idx = tl.min(tl.where(mask & (t == tile_t_max), offs, V), axis=0)
                    take_t = (
                        (best_t_idx < 0)
                        | (tile_t_max > best_t_val)
                        | ((tile_t_max == best_t_val) & (tile_t_idx < best_t_idx))
                    )
                    best_t_val = tl.where(take_t, tile_t_max, best_t_val)
                    best_t_idx = tl.where(take_t, tile_t_idx, best_t_idx)
                m_new_t = tl.maximum(m_t, tile_t_max)
                safe_m_t = tl.where(m_new_t == -float("inf"), 0.0, m_new_t)
                alpha_scale_t = tl.where(m_t == -float("inf"), 0.0, tl.exp(m_t - safe_m_t))
                e_t = tl.where(mask, tl.exp(t - safe_m_t), 0.0)
                z_t = alpha_scale_t * z_t + tl.sum(e_t, axis=0)
                if LOSS_TYPE == 0:
                    pz_acc = alpha_scale_t * pz_acc + tl.sum(tl.where(mask, e_t * z, 0.0), axis=0)
                m_t = m_new_t
            else:
                if LOSS_TYPE == 0:
                    lp = tl.load(TARGET + target_base + offs64, mask=mask, other=-float("inf")).to(tl.float32)
                    if not has_target_argmax:
                        tile_t_max = tl.max(tl.where(mask, lp, -float("inf")), axis=0)
                        tile_t_idx = tl.min(tl.where(mask & (lp == tile_t_max), offs, V), axis=0)
                        take_t = (
                            (best_t_idx < 0)
                            | (tile_t_max > best_t_val)
                            | ((tile_t_max == best_t_val) & (tile_t_idx < best_t_idx))
                        )
                        best_t_val = tl.where(take_t, tile_t_max, best_t_val)
                        best_t_idx = tl.where(take_t, tile_t_idx, best_t_idx)
                    p = tl.where(mask, tl.exp(lp), 0.0)
                    pz_acc += tl.sum(tl.where(mask, p * z, 0.0), axis=0)

        lse_d = tl.where(z_d > 0.0, m_d + tl.log(z_d), -float("inf"))
        if target_is_logprobs:
            lse_t = tl.zeros((), tl.float32)
        else:
            lse_t = tl.where(z_t > 0.0, m_t + tl.log(z_t), -float("inf"))

        row_loss = tl.zeros((), tl.float32)
        row_aux = tl.zeros((), tl.float32)
        row_alpha = tl.zeros((), tl.float32)
        row_select = tl.zeros((), tl.float32)
        row_tv_sign = tl.zeros((), tl.float32)

        if LOSS_TYPE == 0:
            if target_is_logprobs:
                sum_pz = pz_acc
            else:
                sum_pz = tl.where(z_t > 0.0, pz_acc / z_t, 0.0)
            row_loss = lse_d - sum_pz
        else:
            alpha_sum = tl.zeros((), tl.float32)
            kl_sum = tl.zeros((), tl.float32)
            tv_sum = tl.zeros((), tl.float32)
            select_sum = tl.zeros((), tl.float32)
            tv_sign_sum = tl.zeros((), tl.float32)
            for v_start in range(0, V, BLOCK_V):
                offs = v_start + tl.arange(0, BLOCK_V)
                mask = offs < V
                offs64 = offs.to(tl.int64)
                z = tl.load(DRAFT + draft_base + offs64, mask=mask, other=0.0).to(tl.float32)
                logq = z - lse_d
                q = tl.where(mask, tl.exp(logq), 0.0)
                if target_is_logprobs:
                    lp = tl.load(TARGET + target_base + offs64, mask=mask, other=-float("inf")).to(tl.float32)
                    p = tl.where(mask, tl.exp(lp), 0.0)
                    if not has_target_argmax:
                        tile_t_max = tl.max(tl.where(mask, lp, -float("inf")), axis=0)
                        tile_t_idx = tl.min(tl.where(mask & (lp == tile_t_max), offs, V), axis=0)
                        take_t = (
                            (best_t_idx < 0)
                            | (tile_t_max > best_t_val)
                            | ((tile_t_max == best_t_val) & (tile_t_idx < best_t_idx))
                        )
                        best_t_val = tl.where(take_t, tile_t_max, best_t_val)
                        best_t_idx = tl.where(take_t, tile_t_idx, best_t_idx)
                else:
                    t = tl.load(TARGET + target_base + offs64, mask=mask, other=-float("inf")).to(tl.float32)
                    lp = t - lse_t
                    p = tl.where(mask, tl.exp(lp), 0.0)
                indicator = tl.where(q < p, 1.0, tl.where(q == p, 0.5, 0.0))
                alpha_sum += tl.sum(tl.minimum(p, q), axis=0)
                select_sum += tl.sum(q * indicator, axis=0)
                if LOSS_TYPE == 2:
                    safe_lp = tl.where(p > 0.0, p * (lp - logq), 0.0)
                    kl_sum += tl.sum(safe_lp, axis=0)
                    tv_sum += 0.5 * tl.sum(tl.abs(p - q), axis=0)
                    sign = tl.where(q > p, 1.0, tl.where(q < p, -1.0, 0.0))
                    tv_sign_sum += tl.sum(sign * q, axis=0)
            if LOSS_TYPE == 1:
                row_loss = -tl.log(tl.maximum(alpha_sum, 1e-8))
            else:
                row_loss = kl_sum
                row_aux = tv_sum
                row_tv_sign = tv_sign_sum
            row_alpha = alpha_sum
            row_select = select_sum

        if has_target_argmax:
            argmax_t = tl.load(TARGET_ARGMAX + row).to(tl.int32)
        else:
            argmax_t = best_t_idx
        correct = tl.where(best_d_idx == argmax_t, 1.0, 0.0)

        tl.store(ROW_LOSS + row, row_loss)
        tl.store(ROW_AUX + row, row_aux)
        tl.store(ROW_ALPHA + row, row_alpha)
        tl.store(ROW_SELECT + row, row_select)
        tl.store(ROW_TV_SIGN + row, row_tv_sign)
        tl.store(ROW_CORRECT + row, correct)
        tl.store(LSE_DRAFT + row, lse_d)
        tl.store(LSE_TARGET + row, lse_t)

    @triton.jit
    def _eagle3_loss_bwd_kernel(
        DRAFT,
        TARGET,
        VALID_IDX,
        LSE_DRAFT,
        LSE_TARGET,
        ALPHA_ROW,
        SELECT_ROW,
        TV_SIGN_ROW,
        GRAD_LOSS,
        GRAD_ALPHA,
        LAMBDA,
        GRAD_IN,
        V,
        stride_d,
        stride_g,
        stride_t_b,
        stride_t_s,
        TARGET_SEQ,
        target_is_3d: tl.constexpr,
        target_is_logprobs: tl.constexpr,
        HAS_LOSS_GRAD: tl.constexpr,
        WITH_ALPHA_GRAD: tl.constexpr,
        LOSS_TYPE: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        row64 = row.to(tl.int64)
        draft_base = row64 * stride_d
        grad_base = row64 * stride_g
        if target_is_3d:
            target_pos = tl.load(VALID_IDX + row).to(tl.int64)
            target_b = target_pos // TARGET_SEQ
            target_s = target_pos % TARGET_SEQ
            target_base = target_b * stride_t_b + target_s * stride_t_s
        else:
            target_base = row64 * stride_t_b

        lse_d = tl.load(LSE_DRAFT + row).to(tl.float32)
        lse_t = tl.load(LSE_TARGET + row).to(tl.float32)
        alpha_row = tl.load(ALPHA_ROW + row).to(tl.float32)
        select_row = tl.load(SELECT_ROW + row).to(tl.float32)
        tv_sign_row = tl.load(TV_SIGN_ROW + row).to(tl.float32)
        if HAS_LOSS_GRAD:
            g_loss = tl.load(GRAD_LOSS).to(tl.float32)
        else:
            g_loss = 0.0
        if WITH_ALPHA_GRAD:
            g_alpha = tl.load(GRAD_ALPHA).to(tl.float32)
        else:
            g_alpha = 0.0
        if LOSS_TYPE == 2:
            lam = tl.load(LAMBDA).to(tl.float32)
        else:
            lam = 1.0

        for v_start in range(0, V, BLOCK_V):
            offs = v_start + tl.arange(0, BLOCK_V)
            mask = offs < V
            offs64 = offs.to(tl.int64)
            z = tl.load(DRAFT + draft_base + offs64, mask=mask, other=0.0).to(tl.float32)
            logq = z - lse_d
            q = tl.where(mask, tl.exp(logq), 0.0)
            if target_is_logprobs:
                lp = tl.load(TARGET + target_base + offs64, mask=mask, other=-float("inf")).to(tl.float32)
                p = tl.where(mask, tl.exp(lp), 0.0)
            else:
                t = tl.load(TARGET + target_base + offs64, mask=mask, other=-float("inf")).to(tl.float32)
                p = tl.where(mask, tl.exp(t - lse_t), 0.0)

            if LOSS_TYPE == 0:
                dz = g_loss * (q - p)
            else:
                indicator = tl.where(q < p, 1.0, tl.where(q == p, 0.5, 0.0))
                alpha_grad = q * (indicator - select_row)
                if LOSS_TYPE == 1:
                    factor = tl.where(alpha_row > 1e-8, -1.0 / tl.maximum(alpha_row, 1e-8), 0.0)
                    dz = g_loss * factor * alpha_grad
                else:
                    sign = tl.where(q > p, 1.0, tl.where(q < p, -1.0, 0.0))
                    kl_grad = q - p
                    tv_grad = 0.5 * q * (sign - tv_sign_row)
                    dz = g_loss * (lam * kl_grad + (1.0 - lam) * tv_grad)
                if WITH_ALPHA_GRAD:
                    dz = dz + g_alpha * alpha_grad
            tl.store(GRAD_IN + grad_base + offs64, dz.to(GRAD_IN.dtype.element_ty), mask=mask)

    return _eagle3_loss_fwd_kernel, _eagle3_loss_bwd_kernel


def _resolve_target_layout(
    target: torch.Tensor,
    *,
    mask_shape: tuple[int, int] | None,
    valid_idx: torch.Tensor | None,
    n_rows: int,
) -> tuple[torch.Tensor, torch.Tensor | None, int, int, int, bool]:
    """Return ``(target, valid_idx, stride_b, stride_s, target_seq, indexed)``."""

    if target.ndim < 2:
        raise ValueError(f"target must have at least 2 dims, got shape {tuple(target.shape)}")
    if target.stride(-1) != 1:
        target = target.contiguous()
    if valid_idx is not None:
        if mask_shape is None:
            raise ValueError("mask_shape is required when valid_idx is provided")
        batch_size, seq_len = mask_shape
        valid_idx = valid_idx.reshape(-1).contiguous()
        if target.ndim == 3 and tuple(target.shape[:2]) == (batch_size, seq_len):
            stride_b, stride_s, _ = target.stride()
            return target, valid_idx, stride_b, stride_s, seq_len, True
        if target.ndim == 2 and target.shape[0] == batch_size * seq_len:
            return target, valid_idx, 0, target.stride(0), batch_size * seq_len, True
        raise ValueError(
            f"target shape {tuple(target.shape)} does not match indexed mask shape {mask_shape} for {n_rows} valid rows"
        )
    if target.ndim != 2 or target.shape[0] != n_rows:
        raise ValueError(f"selected target shape {tuple(target.shape)} must be [{n_rows}, V]")
    return target, None, target.stride(0), target.stride(1), 1, False


class _FusedEagle3Loss(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        draft_logits: torch.Tensor,
        target: torch.Tensor,
        valid_idx: torch.Tensor | None,
        target_argmax: torch.Tensor | None,
        mask_shape: tuple[int, int] | None,
        loss_type: str,
        lk_eta: float,
        target_is_logprobs: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        fwd_kernel, _ = _load_triton_kernels()
        if draft_logits.ndim != 2:
            raise ValueError(f"draft_logits must be [N, V], got shape {tuple(draft_logits.shape)}")
        if not draft_logits.is_cuda or draft_logits.dtype not in _SUPPORTED_DTYPES:
            raise ValueError("fused EAGLE-3 loss requires CUDA draft_logits with fp32/bf16/fp16 dtype")
        if not target.is_cuda or target.dtype not in _SUPPORTED_DTYPES or target.device != draft_logits.device:
            raise ValueError("fused EAGLE-3 loss requires target on the same CUDA device with fp32/bf16/fp16 dtype")
        if loss_type not in _LOSS_CODES:
            raise ValueError(f"Unknown loss_type={loss_type!r}")
        draft_logits = draft_logits.contiguous()
        n_rows, vocab_size = draft_logits.shape
        device = draft_logits.device
        if target.shape[-1] != vocab_size:
            raise ValueError(f"target last dim {target.shape[-1]} != draft_logits vocab size {vocab_size}")
        loss_code = _LOSS_CODES[loss_type]
        target, valid_idx, stride_b, stride_s, target_seq, indexed = _resolve_target_layout(
            target,
            mask_shape=mask_shape,
            valid_idx=valid_idx,
            n_rows=n_rows,
        )
        if valid_idx is not None and valid_idx.device != device:
            raise ValueError("valid_idx must be on the same CUDA device as draft_logits")

        row_loss = torch.empty((n_rows,), dtype=torch.float32, device=device)
        row_aux = torch.empty((n_rows,), dtype=torch.float32, device=device)
        row_alpha = torch.empty((n_rows,), dtype=torch.float32, device=device)
        row_select = torch.empty((n_rows,), dtype=torch.float32, device=device)
        row_tv_sign = torch.empty((n_rows,), dtype=torch.float32, device=device)
        row_correct = torch.empty((n_rows,), dtype=torch.float32, device=device)
        lse_draft = torch.empty((n_rows,), dtype=torch.float32, device=device)
        lse_target = torch.empty((n_rows,), dtype=torch.float32, device=device)

        dummy_idx = torch.empty((0,), dtype=torch.int64, device=device)
        dummy_argmax = torch.empty((0,), dtype=torch.int64, device=device)
        has_target_argmax = target_argmax is not None
        if has_target_argmax:
            if target_argmax.numel() != n_rows:
                raise ValueError(f"target_argmax has {target_argmax.numel()} entries for {n_rows} rows")
            if not target_argmax.is_cuda or target_argmax.device != device:
                raise ValueError("target_argmax must be on the same CUDA device as draft_logits")
            target_argmax = target_argmax.reshape(-1).contiguous()

        block_v, num_warps = _select_block_v(vocab_size)
        with torch.cuda.device(device):
            fwd_kernel[(n_rows,)](
                draft_logits,
                target,
                target_argmax if has_target_argmax else dummy_argmax,
                valid_idx if indexed else dummy_idx,
                row_loss,
                row_aux,
                row_alpha,
                row_select,
                row_tv_sign,
                row_correct,
                lse_draft,
                lse_target,
                vocab_size,
                draft_logits.stride(0),
                stride_b,
                stride_s,
                target_seq,
                target_is_3d=indexed,
                target_is_logprobs=target_is_logprobs,
                has_target_argmax=has_target_argmax,
                LOSS_TYPE=loss_code,
                BLOCK_V=block_v,
                num_warps=num_warps,
            )

        count = torch.full((), float(n_rows), dtype=torch.float32, device=device)
        correct_sum = row_correct.sum()
        alpha_row = row_alpha
        if loss_code == 0:
            loss_sum = row_loss.sum()
            alpha_sum = torch.zeros((), dtype=torch.float32, device=device)
            lam: torch.Tensor | None = None
        elif loss_code == 1:
            loss_sum = row_loss.sum()
            alpha_sum = row_alpha.sum()
            lam = None
        else:
            kl_sum = row_loss.sum()
            tv_sum = row_aux.sum()
            alpha_sum = row_alpha.sum()
            lam = torch.exp(-lk_eta * (alpha_sum.detach() / count))
            loss_sum = lam * kl_sum + (1.0 - lam) * tv_sum

        ctx.target_is_logprobs = target_is_logprobs
        ctx.target_is_3d = indexed
        ctx.stride_b = stride_b
        ctx.stride_s = stride_s
        ctx.target_seq = target_seq
        ctx.loss_code = loss_code
        ctx.save_for_backward(
            draft_logits,
            target,
            valid_idx if indexed else dummy_idx,
            lse_draft,
            lse_target,
            alpha_row,
            row_select,
            row_tv_sign,
            lam if lam is not None else count,
        )
        if loss_code == 0:
            ctx.mark_non_differentiable(correct_sum, count, alpha_sum)
        else:
            ctx.mark_non_differentiable(correct_sum, count)
        return loss_sum, correct_sum, count, alpha_sum

    @staticmethod
    def backward(
        ctx: Any,
        grad_loss: torch.Tensor | None,
        grad_correct: Any,
        grad_count: Any,
        grad_alpha: torch.Tensor | None,
    ):
        (
            draft_logits,
            target,
            valid_idx,
            lse_draft,
            lse_target,
            alpha_row,
            row_select,
            row_tv_sign,
            lam,
        ) = ctx.saved_tensors
        _, bwd_kernel = _load_triton_kernels()
        n_rows, vocab_size = draft_logits.shape
        device = draft_logits.device
        grad_in = torch.empty_like(draft_logits)
        has_loss_grad = grad_loss is not None
        with_alpha_grad = grad_alpha is not None and ctx.loss_code != 0
        loss_grad = (
            grad_loss.reshape(()).contiguous()
            if has_loss_grad
            else torch.zeros((), dtype=torch.float32, device=device)
        )
        alpha_grad = (
            grad_alpha.reshape(()).contiguous()
            if with_alpha_grad
            else torch.zeros((), dtype=torch.float32, device=device)
        )
        block_v, num_warps = _select_block_v(vocab_size)
        with torch.cuda.device(device):
            bwd_kernel[(n_rows,)](
                draft_logits,
                target,
                valid_idx,
                lse_draft,
                lse_target,
                alpha_row,
                row_select,
                row_tv_sign,
                loss_grad,
                alpha_grad,
                lam.contiguous(),
                grad_in,
                vocab_size,
                draft_logits.stride(0),
                grad_in.stride(0),
                ctx.stride_b,
                ctx.stride_s,
                ctx.target_seq,
                target_is_3d=ctx.target_is_3d,
                target_is_logprobs=ctx.target_is_logprobs,
                HAS_LOSS_GRAD=has_loss_grad,
                WITH_ALPHA_GRAD=with_alpha_grad,
                LOSS_TYPE=ctx.loss_code,
                BLOCK_V=block_v,
                num_warps=num_warps,
            )
        return grad_in, None, None, None, None, None, None, None


def fused_eagle3_loss_token_stats(
    draft_logits: torch.Tensor,
    target: torch.Tensor,
    *,
    loss_type: str,
    lk_eta: float,
    valid_idx: torch.Tensor | None = None,
    target_argmax: torch.Tensor | None = None,
    mask_shape: tuple[int, int] | None = None,
    target_is_logprobs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused token loss statistics for a single TTT depth.

    ``draft_logits`` is ``[N, V]`` selected rows. ``target`` is either ``[N, V]``
    selected rows, or a full target tensor indexed by ``valid_idx`` when
    ``mask_shape`` is provided. Returns ``(loss_sum, correct_sum, count, alpha_sum)``
    matching :func:`relax.models.eagle3.loss.loss_token_stats`.
    """

    if draft_logits.shape[0] == 0:
        zero = draft_logits.sum() * 0.0
        detached = torch.zeros((), dtype=torch.float32, device=draft_logits.device)
        return zero, detached, detached, detached
    return _FusedEagle3Loss.apply(
        draft_logits,
        target,
        valid_idx,
        target_argmax,
        mask_shape,
        loss_type,
        float(lk_eta),
        bool(target_is_logprobs),
    )
