# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""FP32 pre-aggregation and post-mixing for the four residual streams of
DeepSeek V4.1."""

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _post_mix_kernel(
    matrix,
    streams,
    weights,
    branch,
    result,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offset = row * (4 * WIDTH) + col
    # Keep the original FP32 dot product separate from the post multiply and add.
    if BACKWARD:
        grad_branch = tl.zeros((BLOCK,), tl.float32)
    else:
        x = tl.load(branch + row * WIDTH + col).to(tl.float32)
    for out_stream in tl.static_range(4):
        acc = tl.zeros((BLOCK,), tl.float32)
        for in_stream in tl.static_range(4):
            index = out_stream * 4 + in_stream if BACKWARD else in_stream * 4 + out_stream
            coeff = tl.load(matrix + row * 16 + index)
            value = tl.load(streams + offset + in_stream * WIDTH).to(tl.float32)
            acc = tl.fma(value, coeff, acc)
        weight = tl.load(weights + row * 4 + out_stream)
        if BACKWARD:
            grad = tl.load(streams + offset + out_stream * WIDTH).to(tl.float32)
            grad_branch += grad * weight
        else:
            acc += x * weight
        tl.store(result + offset + out_stream * WIDTH, acc)
    if BACKWARD:
        tl.store(branch + row * WIDTH + col, grad_branch)


def _mix(
    matrix: torch.Tensor, streams: torch.Tensor, weights: torch.Tensor, branch: torch.Tensor, backward: bool
) -> torch.Tensor:
    width = branch.size(-1)
    block = 512
    grid = (branch.numel() // width, width // block)
    result = torch.empty_like(streams)
    _post_mix_kernel[grid](matrix, streams, weights, branch, result, width, block, backward, enable_fp_fusion=False)
    return result


class PostMix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, matrix: torch.Tensor, residual: torch.Tensor, weights: torch.Tensor, branch: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(matrix, residual, weights, branch)
        return _mix(matrix, residual, weights, branch, False)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, ...]:
        matrix, residual, weights, branch = ctx.saved_tensors
        grad = grad.contiguous()
        grad_branch = torch.empty_like(branch)
        grad_residual = _mix(matrix, grad, weights, grad_branch, True)

        # Use PyTorch's original FP32 reductions for the coefficient gradients.
        width = branch.size(-1)
        dy = grad.view(-1, 4, width).float()
        x = residual.view(-1, 4, width).float()
        grad_matrix = torch.bmm(dy, x.transpose(1, 2)).transpose(1, 2).view_as(matrix)
        grad_weights = (dy * branch.view(-1, 1, width).float()).sum(-1).view_as(weights)
        return grad_matrix, grad_residual, grad_weights, grad_branch


@triton.jit
def _pre_mix_kernel(
    x, weights, branch, dx, products, WIDTH: tl.constexpr, BLOCK: tl.constexpr, BACKWARD: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if BACKWARD:
        grad = tl.load(branch + row * WIDTH + col).to(tl.float32)
    else:
        acc = tl.zeros((BLOCK,), tl.float32)
    for stream in tl.static_range(4):
        idx = (row * 4 + stream) * WIDTH + col
        value = tl.load(x + idx).to(tl.float32)
        weight = tl.load(weights + row * 4 + stream)
        if BACKWARD:
            tl.store(dx + idx, weight * grad)
            tl.store(products + idx, value * grad)
        else:
            acc += weight * value
    if not BACKWARD:
        tl.store(branch + row * WIDTH + col, acc)


class PreMix(torch.autograd.Function):
    """Four-stream aggregation with the original FP32 product and sum
    rounding."""

    @staticmethod
    def forward(ctx: Any, streams: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        width = streams.shape[-1] // 4
        branch = streams.new_empty((*streams.shape[:-1], width))
        ctx.save_for_backward(streams, weights)
        ctx.grid = (branch.numel() // width, width // 512)
        _pre_mix_kernel[ctx.grid](streams, weights, branch, None, None, width, 512, False, enable_fp_fusion=False)
        return branch

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        streams, weights = ctx.saved_tensors
        dx = torch.empty_like(streams)
        products = torch.empty_like(streams, dtype=torch.float32)
        _pre_mix_kernel[ctx.grid](streams, weights, grad.contiguous(), dx, products, grad.shape[-1], 512, True)
        # Match the native reduction order across the hidden dimension.
        return dx, products.view(*weights.shape, -1).sum(dim=-1)
