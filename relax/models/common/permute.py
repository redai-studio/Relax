# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Adapted from NVIDIA/Megatron-LM#8161, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.

"""Shared Triton row-permutation kernel and differentiable dim-permute op."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_rows_kernel(
    x_ptr,
    out_ptr,
    idx_ptr,
    num_rows,
    C: tl.constexpr,
    IS_EXACT_C: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_row = tl.program_id(0).to(tl.int64)
    pid_col = tl.program_id(1).to(tl.int64)

    num_rows_i64 = num_rows.to(tl.int64)
    row_offs = pid_row * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    row_mask = row_offs < num_rows_i64
    src_rows = tl.load(idx_ptr + row_offs, mask=row_mask, other=0).to(tl.int64)

    col_offs = tl.max_contiguous(
        tl.multiple_of(pid_col * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64), BLOCK_C),
        BLOCK_C,
    )
    if IS_EXACT_C:
        mask = row_mask[:, None]
    else:
        mask = row_mask[:, None] & (col_offs[None, :] < C)

    vals = tl.load(x_ptr + src_rows[:, None] * C + col_offs[None, :], mask=mask)
    tl.store(out_ptr + row_offs[:, None] * C + col_offs[None, :], vals, mask=mask)


def permute_dim0_triton(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    x_c = x if x.is_contiguous() else x.contiguous()
    idx_c = idx if idx.is_contiguous() else idx.contiguous()
    num_rows = idx_c.shape[0]
    if num_rows == 0 or x_c.numel() == 0:
        return x_c.new_empty((num_rows, *x_c.shape[1:]))
    c = x_c.numel() // x_c.shape[0]
    out = x_c.new_empty((num_rows, *x_c.shape[1:]))
    block_c = min(512, triton.next_power_of_2(max(16, c)))
    block_rows = 4 if block_c >= 512 else 8
    grid = (triton.cdiv(num_rows, block_rows), triton.cdiv(c, block_c))
    _gather_rows_kernel[grid](
        x_c,
        out,
        idx_c,
        num_rows,
        C=c,
        IS_EXACT_C=(c % block_c == 0),
        BLOCK_ROWS=block_rows,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out


class PermuteAlongDim(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, perm, inverse, dim):
        ctx.dim = dim
        ctx.save_for_backward(inverse)
        if x.is_cuda and (dim == 0 or dim == -x.ndim):
            return permute_dim0_triton(x, perm)
        return x.index_select(dim, perm)

    @staticmethod
    def backward(ctx, grad):
        (inverse,) = ctx.saved_tensors
        if grad.is_cuda and (ctx.dim == 0 or ctx.dim == -grad.ndim):
            return permute_dim0_triton(grad, inverse), None, None, None
        return grad.index_select(ctx.dim, inverse), None, None, None
