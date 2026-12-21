# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Tiled full-width RMSNorm without keeping an entire row in NPU UB."""

import torch
import triton
import triton.language as tl

from .qhc_triton import _num_cores


@triton.jit(do_not_specialize=["rows"])
def _forward(
    Y,
    X,
    W,
    R,
    rows,
    width: tl.constexpr,
    size: tl.constexpr,
    groups: tl.constexpr,
    eps: tl.constexpr,
    BLOCK: tl.constexpr,
):
    cols = tl.arange(0, BLOCK)
    for item in range(tl.program_id(0), rows * groups, tl.num_programs(0)):
        row = (item % rows).to(tl.int64)
        group = item // rows
        squared = tl.full((), 0, tl.float32)
        for start in range(tl.cdiv(size, BLOCK)):
            col = start * BLOCK + cols
            x = tl.load(X + row * width + group * size + col, col < size, 0).to(tl.float32)
            squared += tl.sum(x * x, 0)
        rstd = 1.0 / tl.sqrt(squared / size + eps)
        tl.store(R + group * rows + row, rstd)
        for start in range(tl.cdiv(size, BLOCK)):
            col = start * BLOCK + cols
            offset = row * width + group * size + col
            x = tl.load(X + offset, col < size, 0).to(tl.float32)
            w = tl.load(W + group * size + col, col < size, 0).to(tl.float32)
            tl.store(Y + offset, x * rstd * (1.0 + w), col < size)


@triton.jit(do_not_specialize=["rows"])
def _backward_input(
    DX, DY, X, W, R, rows, width: tl.constexpr, size: tl.constexpr, groups: tl.constexpr, BLOCK: tl.constexpr
):
    cols = tl.arange(0, BLOCK)
    for item in range(tl.program_id(0), rows * groups, tl.num_programs(0)):
        row = (item % rows).to(tl.int64)
        group = item // rows
        dot = tl.full((), 0, tl.float32)
        for start in range(tl.cdiv(size, BLOCK)):
            col = start * BLOCK + cols
            offset = row * width + group * size + col
            x = tl.load(X + offset, col < size, 0).to(tl.float32)
            dy = tl.load(DY + offset, col < size, 0).to(tl.float32)
            w = tl.load(W + group * size + col, col < size, 0).to(tl.float32)
            dot += tl.sum(dy * (1.0 + w) * x, 0)
        rstd = tl.load(R + group * rows + row)
        for start in range(tl.cdiv(size, BLOCK)):
            col = start * BLOCK + cols
            offset = row * width + group * size + col
            x = tl.load(X + offset, col < size, 0).to(tl.float32)
            dy = tl.load(DY + offset, col < size, 0).to(tl.float32)
            w = tl.load(W + group * size + col, col < size, 0).to(tl.float32)
            dx = rstd * dy * (1.0 + w) - x * dot * (rstd * rstd * rstd / size)
            tl.store(DX + offset, dx, col < size)


@triton.jit(do_not_specialize=["rows"])
def _backward_weight(
    PARTIAL,
    DY,
    X,
    R,
    rows,
    width: tl.constexpr,
    size: tl.constexpr,
    SPLITS: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    cols = tl.program_id(0) * BC + tl.arange(0, BC)
    split = tl.program_id(1)
    accum = tl.full((BC,), 0, tl.float32)
    for start in range(split * BR, rows, SPLITS * BR):
        row = (start + tl.arange(0, BR)).to(tl.int64)
        mask = (row[:, None] < rows) & (cols[None, :] < width)
        offset = row[:, None] * width + cols[None, :]
        x = tl.load(X + offset, mask, 0).to(tl.float32)
        dy = tl.load(DY + offset, mask, 0).to(tl.float32)
        rstd = tl.load(R + (cols[None, :] // size) * rows + row[:, None], mask, 0)
        accum += tl.sum(dy * x * rstd, 0)
    tl.store(PARTIAL + split * width + cols, accum, cols < width)


class WideRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, group_size, eps):
        x = x.contiguous()
        weight = weight.contiguous()
        width = x.shape[-1]
        rows = x.numel() // width
        groups = width // group_size
        output = torch.empty_like(x)
        rstd = torch.empty((groups, rows), dtype=torch.float32, device=x.device)
        if rows:
            programs = min(rows * groups, _num_cores(x.device))
            _forward[(programs,)](output, x, weight, rstd, rows, width, group_size, groups, eps, 1024)
        ctx.save_for_backward(x, weight, rstd)
        ctx.group_size = group_size
        return output

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, rstd = ctx.saved_tensors
        width = x.shape[-1]
        rows = x.numel() // width
        grad_x = torch.empty_like(x)
        if not rows:
            return grad_x, torch.zeros_like(weight), None, None
        grad_output = grad_output.contiguous()
        groups = width // ctx.group_size
        programs = min(rows * groups, _num_cores(x.device))
        _backward_input[(programs,)](grad_x, grad_output, x, weight, rstd, rows, width, ctx.group_size, groups, 1024)
        splits = min(8, triton.cdiv(rows, 16))
        partial = torch.empty((splits, width), dtype=torch.float32, device=x.device)
        _backward_weight[(triton.cdiv(width, 128), splits)](
            partial, grad_output, x, rstd, rows, width, ctx.group_size, splits, 16, 128
        )
        return grad_x, partial.sum(0).to(weight.dtype), None, None
