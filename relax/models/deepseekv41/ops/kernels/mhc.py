# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""FP32 pre-aggregation and post-mixing for the four residual streams of
DeepSeek V4.1."""

import math
from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _projection_grad_kernel(X, L2, DL2, DPROJ_X, DX, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    idx = row * WIDTH + tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + idx).to(tl.float32)
    norm = tl.load(L2 + row)
    grad = tl.load(DL2 + row)
    linear = tl.load(DPROJ_X + idx)
    # Match vector_norm backward, including zero rows, then round once to BF16.
    unit = tl.where(norm == 0.0, 0.0, tl.div_rn(x, norm))
    tl.store(DX + idx, linear + unit * grad)


class _ReplayProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x, weight, proj, l2):
        ctx.save_for_backward(x, weight, l2)
        return proj, l2

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad_proj, grad_l2):
        x, weight, l2 = ctx.saved_tensors
        with torch.autocast(device_type="cuda", enabled=False):
            dw = grad_proj.t() @ x.float()
            linear = grad_proj @ weight
        dx = torch.empty_like(x)
        width = x.shape[1]
        _projection_grad_kernel[(len(x), width // 1024)](
            x, l2, grad_l2.contiguous(), linear, dx, width, 1024, enable_fp_fusion=False
        )
        return dx, dw, None, None


def checkpoint_projection(x: torch.Tensor, weight: torch.Tensor, eps: float, cache: dict, key: int):
    """Cache only the small FP32 projection and L2 norm for this microbatch."""
    with torch.autocast(device_type="cuda", enabled=False):
        if torch.is_grad_enabled():
            proj, l2 = _ReplayProjection.apply(x, weight, *cache.pop(key))
        else:
            xf = x.float()
            proj, l2 = xf @ weight.t(), xf.norm(dim=-1, keepdim=True)
            cache[key] = (proj, l2)
        return proj, 1.0 / (l2 / math.sqrt(x.shape[-1]) + eps)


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


@triton.jit
def _mix_dot_kernel(streams, branch, result, weights, dx, WIDTH: tl.constexpr):
    # One warp per (token, stream). Match vectorized FP32 sum: four
    # accumulators per lane, then a left fold and a warp reduction.
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    acc = tl.full((128,), 0.0, tl.float32)
    if dx is not None:
        weight = tl.load(weights + row)
    for tile in tl.range(0, WIDTH // 128, loop_unroll_factor=4):
        offset = tile * 128 + col
        x = tl.load(streams + row * WIDTH + offset).to(tl.float32)
        y = tl.load(branch + (row // 4) * WIDTH + offset).to(tl.float32)
        acc += x * y
        if dx is not None:
            tl.store(dx + row * WIDTH + offset, y * weight)
    even, odd = tl.split(tl.reshape(acc, (32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    tl.store(result + row, tl.sum(a + b + c + d, 0))


def _mix_dot(streams, branch, weights, dx=None):
    grad = torch.empty_like(weights)
    _mix_dot_kernel[(grad.numel(),)](
        streams, branch, grad, weights, dx, branch.shape[-1], num_warps=1, enable_fp_fusion=False
    )
    return grad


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

        # Keep the original FP32 batched GEMM for the mixing matrix.
        width = branch.size(-1)
        dy = grad.view(-1, 4, width).float()
        x = residual.view(-1, 4, width).float()
        grad_matrix = torch.bmm(dy, x.transpose(1, 2)).transpose(1, 2).view_as(matrix)
        if width == 5120 and weights.numel() >= 16:
            grad_weights = _mix_dot(grad, branch, weights)
        else:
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
        if grad.shape[-1] == 5120 and weights.numel() >= 16:
            return dx, _mix_dot(streams, grad.contiguous(), weights, dx)
        products = torch.empty_like(streams, dtype=torch.float32)
        _pre_mix_kernel[ctx.grid](streams, weights, grad.contiguous(), dx, products, grad.shape[-1], 512, True)
        # Match the native reduction order across the hidden dimension.
        return dx, products.view(*weights.shape, -1).sum(dim=-1)
