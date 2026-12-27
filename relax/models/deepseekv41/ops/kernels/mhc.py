# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""FP32 post-mixing for the four residual streams of DeepSeek V4.1."""

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _post_mix_fwd_kernel(
    matrix,
    streams,
    weights,
    branch,
    result,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < WIDTH
    offset = row * (4 * WIDTH) + col

    if EVEN_WIDTH:
        s0 = tl.load(streams + offset + 0 * WIDTH).to(tl.float32)
        s1 = tl.load(streams + offset + 1 * WIDTH).to(tl.float32)
        s2 = tl.load(streams + offset + 2 * WIDTH).to(tl.float32)
        s3 = tl.load(streams + offset + 3 * WIDTH).to(tl.float32)
        x = tl.load(branch + row * WIDTH + col).to(tl.float32)
    else:
        s0 = tl.load(streams + offset + 0 * WIDTH, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(streams + offset + 1 * WIDTH, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(streams + offset + 2 * WIDTH, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(streams + offset + 3 * WIDTH, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(branch + row * WIDTH + col, mask=mask, other=0.0).to(tl.float32)

    m_base = row * 16
    w_base = row * 4
    # Keep the original FP32 FMA order and explicit post-multiply add.
    for out_stream in tl.static_range(4):
        acc = tl.zeros((BLOCK,), tl.float32)
        acc = tl.fma(s0, tl.load(matrix + m_base + 0 * 4 + out_stream).to(tl.float32), acc)
        acc = tl.fma(s1, tl.load(matrix + m_base + 1 * 4 + out_stream).to(tl.float32), acc)
        acc = tl.fma(s2, tl.load(matrix + m_base + 2 * 4 + out_stream).to(tl.float32), acc)
        acc = tl.fma(s3, tl.load(matrix + m_base + 3 * 4 + out_stream).to(tl.float32), acc)
        acc += x * tl.load(weights + w_base + out_stream).to(tl.float32)
        if EVEN_WIDTH:
            tl.store(result + offset + out_stream * WIDTH, acc.to(result.dtype.element_ty))
        else:
            tl.store(result + offset + out_stream * WIDTH, acc.to(result.dtype.element_ty), mask=mask)


@triton.jit
def _post_mix_bwd_kernel(
    matrix,
    streams,
    weights,
    branch,
    grad,
    grad_residual,
    grad_branch,
    partial_mw,
    grad_row_stride,
    num_col_blocks,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN_WIDTH: tl.constexpr,
    NEED_COEFF_GRADS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    bid = tl.program_id(1).to(tl.int64)
    col = bid * BLOCK + tl.arange(0, BLOCK)
    mask = col < WIDTH
    s_offset = row * (4 * WIDTH) + col
    g_offset = row * grad_row_stride + col

    if EVEN_WIDTH:
        dy0 = tl.load(grad + g_offset + 0 * WIDTH).to(tl.float32)
        dy1 = tl.load(grad + g_offset + 1 * WIDTH).to(tl.float32)
        dy2 = tl.load(grad + g_offset + 2 * WIDTH).to(tl.float32)
        dy3 = tl.load(grad + g_offset + 3 * WIDTH).to(tl.float32)
    else:
        dy0 = tl.load(grad + g_offset + 0 * WIDTH, mask=mask, other=0.0).to(tl.float32)
        dy1 = tl.load(grad + g_offset + 1 * WIDTH, mask=mask, other=0.0).to(tl.float32)
        dy2 = tl.load(grad + g_offset + 2 * WIDTH, mask=mask, other=0.0).to(tl.float32)
        dy3 = tl.load(grad + g_offset + 3 * WIDTH, mask=mask, other=0.0).to(tl.float32)

    w_base = row * 4
    w0 = tl.load(weights + w_base + 0).to(tl.float32)
    w1 = tl.load(weights + w_base + 1).to(tl.float32)
    w2 = tl.load(weights + w_base + 2).to(tl.float32)
    w3 = tl.load(weights + w_base + 3).to(tl.float32)

    db = dy0 * w0 + dy1 * w1 + dy2 * w2 + dy3 * w3
    if EVEN_WIDTH:
        tl.store(grad_branch + row * WIDTH + col, db.to(grad_branch.dtype.element_ty))
    else:
        tl.store(grad_branch + row * WIDTH + col, db.to(grad_branch.dtype.element_ty), mask=mask)

    m_base = row * 16
    for out_stream in tl.static_range(4):
        m_row = m_base + out_stream * 4
        dx = tl.fma(dy0, tl.load(matrix + m_row + 0).to(tl.float32), tl.zeros((BLOCK,), tl.float32))
        dx = tl.fma(dy1, tl.load(matrix + m_row + 1).to(tl.float32), dx)
        dx = tl.fma(dy2, tl.load(matrix + m_row + 2).to(tl.float32), dx)
        dx = tl.fma(dy3, tl.load(matrix + m_row + 3).to(tl.float32), dx)
        if EVEN_WIDTH:
            tl.store(grad_residual + s_offset + out_stream * WIDTH, dx.to(grad_residual.dtype.element_ty))
        else:
            tl.store(grad_residual + s_offset + out_stream * WIDTH, dx.to(grad_residual.dtype.element_ty), mask=mask)

    if NEED_COEFF_GRADS:
        if EVEN_WIDTH:
            s0 = tl.load(streams + s_offset + 0 * WIDTH).to(tl.float32)
            s1 = tl.load(streams + s_offset + 1 * WIDTH).to(tl.float32)
            s2 = tl.load(streams + s_offset + 2 * WIDTH).to(tl.float32)
            s3 = tl.load(streams + s_offset + 3 * WIDTH).to(tl.float32)
            b = tl.load(branch + row * WIDTH + col).to(tl.float32)
        else:
            s0 = tl.load(streams + s_offset + 0 * WIDTH, mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(streams + s_offset + 1 * WIDTH, mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(streams + s_offset + 2 * WIDTH, mask=mask, other=0.0).to(tl.float32)
            s3 = tl.load(streams + s_offset + 3 * WIDTH, mask=mask, other=0.0).to(tl.float32)
            b = tl.load(branch + row * WIDTH + col, mask=mask, other=0.0).to(tl.float32)

        pm_base = (row * num_col_blocks + bid) * 20
        for in_stream in tl.static_range(4):
            si = s0 if in_stream == 0 else (s1 if in_stream == 1 else (s2 if in_stream == 2 else s3))
            tl.store(partial_mw + pm_base + in_stream * 4 + 0, tl.sum(si * dy0, 0))
            tl.store(partial_mw + pm_base + in_stream * 4 + 1, tl.sum(si * dy1, 0))
            tl.store(partial_mw + pm_base + in_stream * 4 + 2, tl.sum(si * dy2, 0))
            tl.store(partial_mw + pm_base + in_stream * 4 + 3, tl.sum(si * dy3, 0))
        tl.store(partial_mw + pm_base + 16, tl.sum(dy0 * b, 0))
        tl.store(partial_mw + pm_base + 17, tl.sum(dy1 * b, 0))
        tl.store(partial_mw + pm_base + 18, tl.sum(dy2 * b, 0))
        tl.store(partial_mw + pm_base + 19, tl.sum(dy3 * b, 0))


def _kernel_config(width: int) -> tuple[int, int, bool]:
    block = 1024 if width >= 1024 else max(16, triton.next_power_of_2(width))
    num_warps = 8 if block >= 1024 else (4 if block >= 256 else 2)
    return block, num_warps, width % block == 0


class PostMix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, matrix: torch.Tensor, residual: torch.Tensor, weights: torch.Tensor, branch: torch.Tensor
    ) -> torch.Tensor:
        matrix_c = matrix if matrix.is_contiguous() else matrix.contiguous()
        residual_c = residual if residual.is_contiguous() else residual.contiguous()
        weights_c = weights if weights.is_contiguous() else weights.contiguous()
        branch_c = branch if branch.is_contiguous() else branch.contiguous()

        width = branch_c.size(-1)
        rows = branch_c.numel() // width if width > 0 else 0
        result = torch.empty_like(residual_c)
        if rows > 0 and width > 0:
            block, num_warps, even_width = _kernel_config(width)
            grid = (rows, triton.cdiv(width, block))
            _post_mix_fwd_kernel[grid](
                matrix_c,
                residual_c,
                weights_c,
                branch_c,
                result,
                WIDTH=width,
                BLOCK=block,
                EVEN_WIDTH=even_width,
                num_warps=num_warps,
                enable_fp_fusion=False,
            )
        ctx.save_for_backward(matrix_c, residual_c, weights_c, branch_c)
        return result

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        matrix, residual, weights, branch = ctx.saved_tensors
        width = branch.size(-1)
        rows = branch.numel() // width if width > 0 else 0
        need_coeff_grads = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[2])

        grad_residual = torch.empty_like(residual)
        grad_branch = torch.empty_like(branch)
        if rows == 0 or width == 0:
            grad_matrix = torch.zeros_like(matrix) if ctx.needs_input_grad[0] else None
            grad_weights = torch.zeros_like(weights) if ctx.needs_input_grad[2] else None
            return grad_matrix, grad_residual, grad_weights, grad_branch

        g_flat = grad.reshape(-1, 4 * width)
        if g_flat.stride(-1) != 1:
            g_flat = g_flat.contiguous()

        block, num_warps, even_width = _kernel_config(width)
        nblocks = triton.cdiv(width, block)
        partial_mw = (
            torch.empty((rows, nblocks, 20), dtype=torch.float32, device=branch.device)
            if need_coeff_grads
            else torch.empty((0,), dtype=torch.float32, device=branch.device)
        )
        _post_mix_bwd_kernel[(rows, nblocks)](
            matrix,
            residual,
            weights,
            branch,
            g_flat,
            grad_residual,
            grad_branch,
            partial_mw,
            g_flat.stride(0),
            nblocks,
            WIDTH=width,
            BLOCK=block,
            EVEN_WIDTH=even_width,
            NEED_COEFF_GRADS=need_coeff_grads,
            num_warps=num_warps,
            enable_fp_fusion=False,
        )
        if need_coeff_grads:
            summed = partial_mw.sum(dim=1)
            grad_matrix = (
                summed[:, :16].contiguous().to(matrix.dtype).view_as(matrix) if ctx.needs_input_grad[0] else None
            )
            grad_weights = (
                summed[:, 16:].contiguous().to(weights.dtype).view_as(weights) if ctx.needs_input_grad[2] else None
            )
        else:
            grad_matrix = None
            grad_weights = None
        return grad_matrix, grad_residual, grad_weights, grad_branch
