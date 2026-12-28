# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""FP32 pre-aggregation and post-mixing for the four residual streams of
DeepSeek V4.1."""

import math
from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _cast_norm_kernel(x, xf, l2):
    # Match the vectorized CUDA norm reduction (512 threads x four lanes).
    row = tl.program_id(0)
    col = tl.arange(0, 2048)
    acc = tl.full((2048,), 0.0, tl.float32)
    for block in tl.range(10, loop_unroll_factor=2):
        idx = row * 20480 + block * 2048 + col
        value = tl.load(x + idx).to(tl.float32)
        tl.store(xf + idx, value)
        acc += value * value
    even, odd = tl.split(tl.reshape(acc, (512, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    tl.store(l2 + row, tl.sqrt_rn(tl.sum(a + b + c + d, 0)))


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


@triton.jit
def _projection_dx_kernel(x, l2, dl2, grad, weight, result):
    # K=24. Accumulate in the FP32 GEMM order and add the norm term
    # before the only BF16 store, without materializing a full FP32 dX.
    m = tl.program_id(1) * 64 + tl.arange(0, 64)
    n = tl.program_id(0) * 64 + tl.arange(0, 64)
    idx = m[:, None] * 20480 + n[None, :]
    acc = tl.full((64, 64), 0.0, tl.float32)
    for j in tl.static_range(24):
        g = tl.load(grad + m * 24 + j)
        w = tl.load(weight + j * 20480 + n)
        acc = tl.fma(g[:, None], w[None, :], acc)
    values = tl.load(x + idx).to(tl.float32)
    norm = tl.load(l2 + m)[:, None]
    scale = tl.load(dl2 + m)[:, None]
    unit = tl.where(norm == 0.0, 0.0, tl.div_rn(values, norm))
    tl.store(result + idx, acc + unit * scale)


@triton.jit
def _projection_dw_kernel(x, grad, partial, rows):
    # Reproduce the SM90 FP32 GEMM split-K reduction. Seven partial
    # products consume interleaved groups of eight rows, in order.
    col = tl.program_id(0) * 128 + tl.arange(0, 128)
    out = tl.arange(0, 32)
    lane = tl.arange(0, 32)
    part = tl.program_id(1)
    acc = tl.full((128, 32), 0.0, tl.float32)
    for block in range(tl.cdiv(rows, 7 * 32)):
        k = (block * 4 + lane // 8) * 56 + part * 8 + lane % 8
        a = tl.load(x + k[None, :] * 20480 + col[:, None], k[None, :] < rows, 0.0).to(tl.float32)
        b = tl.load(grad + k[:, None] * 24 + out[None, :], (out[None, :] < 24) & (k[:, None] < rows), 0.0)
        acc = tl.dot(a, b, acc, input_precision="ieee")
    idx = (part * 24 + out[None, :]) * 20480 + col[:, None]
    tl.store(partial + idx, acc, out[None, :] < 24)


@triton.jit
def _projection_dw_reduce(partial, result):
    idx = tl.program_id(0) * 512 + tl.arange(0, 512)
    total = tl.load(partial + idx)
    for j in tl.static_range(1, 7):
        total += tl.load(partial + j * 24 * 20480 + idx)
    tl.store(result + idx, total)


class _ReplayProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x, weight, proj, l2):
        ctx.save_for_backward(x, weight, l2)
        return proj, l2

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad_proj, grad_l2):
        x, weight, l2 = ctx.saved_tensors
        rows, width = x.shape
        dx = torch.empty_like(x)
        # Use the validated SM90 GEMM layout. Short or unaligned inputs can
        # use a different split-K strategy and must retain the library path.
        if (
            width == 20480
            and weight.shape == (24, width)
            and weight.is_contiguous()
            and grad_proj.is_contiguous()
            and rows % 64 == 0
            and 4096 <= rows <= 32768
            and torch.cuda.get_device_capability(x.device) == (9, 0)
            and torch.cuda.get_device_properties(x.device).multi_processor_count == 132
            and not torch.backends.cuda.matmul.allow_tf32
        ):
            partial = weight.new_empty((7, 24, 20480))
            dw = torch.empty_like(weight)
            _projection_dw_kernel[(20480 // 128, 7)](x, grad_proj, partial, rows)
            _projection_dw_reduce[(dw.numel() // 512,)](partial, dw)
            _projection_dx_kernel[(20480 // 64, rows // 64)](
                x, l2, grad_l2.contiguous(), grad_proj, weight, dx, enable_fp_fusion=False
            )
            return dx, dw, None, None
        with torch.autocast(device_type="cuda", enabled=False):
            dw = grad_proj.t() @ x.float()
            linear = grad_proj @ weight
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
            if x.size(1) == 20480 and x.size(0) >= 1024 and torch.cuda.get_device_capability(x.device) == (9, 0):
                xf = torch.empty_like(x, dtype=torch.float32)
                l2 = xf.new_empty((len(x), 1))
                _cast_norm_kernel[(len(x),)](x, xf, l2, num_warps=16, enable_fp_fusion=False)
                proj = xf @ weight.t()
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


@triton.jit
def _mix_matrix_grad_kernel(dy, x, result):
    row = tl.program_id(0) // 2
    src = tl.arange(0, 4)
    dst = tl.program_id(0) % 2 * 2 + tl.arange(0, 2)
    lane = tl.arange(0, 16)
    # Match the FP32 4x4 strided batch GEMM: accumulate each lane within
    # 256-wide tiles, then across tiles, finally fold lanes in order.
    acc = tl.full((2, 4, 16), 0.0, tl.float32)
    for tile in tl.range(20):
        part = tl.full((2, 4, 16), 0.0, tl.float32)
        for j in tl.static_range(16):
            pos = row * 20480 + tile * 256 + j * 16 + lane
            a = tl.load(dy + dst[:, None] * 5120 + pos[None, :]).to(tl.float32)
            b = tl.load(x + src[:, None] * 5120 + pos[None, :]).to(tl.float32)
            part += a[:, None, :] * b[None, :, :]
        acc += part
    values = (acc,)
    for i in tl.static_range(4):
        even = ()
        odd = ()
        for k in tl.static_range(1 << i):
            e, o = tl.split(tl.reshape(values[k], (2, 4, 8 >> i, 2)))
            even += (e,)
            odd += (o,)
        values = even + odd
    total = tl.reshape(values[0], (2, 4))
    for i in tl.static_range(1, 16):
        total += tl.reshape(values[i], (2, 4))
    tl.store(result + row * 16 + dst[:, None] * 4 + src[None, :], total)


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

        width = branch.size(-1)
        rows = weights.numel() // 4
        # Other devices and short batches may use a different cuBLAS reduction tree.
        if (
            width == 5120
            and 64 <= rows <= 32768
            and torch.cuda.get_device_capability(grad.device) == (9, 0)
            and torch.cuda.get_device_properties(grad.device).multi_processor_count == 132
            and not torch.backends.cuda.matmul.allow_tf32
        ):
            product = matrix.new_empty((rows, 4, 4))
            _mix_matrix_grad_kernel[(2 * rows,)](grad, residual, product, num_warps=1, enable_fp_fusion=False)
        else:
            dy = grad.view(-1, 4, width).float()
            x = residual.view(-1, 4, width).float()
            product = torch.bmm(dy, x.transpose(1, 2))
        grad_matrix = product.transpose(1, 2).view_as(matrix)
        if width == 5120 and weights.numel() >= 16:
            grad_weights = _mix_dot(grad, branch, weights)
        else:
            branches = branch.view(-1, 1, width).float()
            grad_weights = (grad.view(-1, 4, width).float() * branches).sum(-1).view_as(weights)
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
