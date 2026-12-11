# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from collections.abc import Callable
from math import prod

import torch
import torch.nn.functional as F


def swiglu(x: torch.Tensor) -> torch.Tensor:
    gate, value = x.chunk(2, dim=-1)
    return F.silu(gate) * value


def capture_swiglu(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> Callable[[torch.Tensor], torch.Tensor | None]:
    from megatron.core.fusions.fused_bias_swiglu import swiglu_back

    rows, width = prod(shape[:-1]), shape[-1]
    x_static = torch.empty((rows, width), dtype=dtype, device=device)
    grad_static = torch.empty((rows, width // 2), dtype=dtype, device=device)
    x_static.zero_()
    grad_static.zero_()
    forward = torch.cuda.CUDAGraph()
    backward = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=device)
    caller_stream = torch.cuda.current_stream(device)
    stream.wait_stream(caller_stream)
    compiled = torch.compile(swiglu, fullgraph=True, dynamic=False)
    with torch.cuda.stream(stream):
        compiled(x_static)
        swiglu_back(grad_static, x_static)
    caller_stream.wait_stream(stream)
    with torch.cuda.graph(forward, stream=stream):
        y_static = compiled(x_static)
    with torch.cuda.graph(backward, stream=stream):
        dx_static = swiglu_back(grad_static, x_static)

    class CapturedSwiGLU(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor) -> torch.Tensor:
            n = prod(x.shape[:-1])
            ctx.save_for_backward(x)
            x_static[:n].copy_(x.view(n, width))
            forward.replay()
            return y_static[:n].clone().view(*x.shape[:-1], width // 2)

        @staticmethod
        def backward(ctx, gradient: torch.Tensor) -> torch.Tensor:
            (x,) = ctx.saved_tensors
            n = prod(x.shape[:-1])
            x_static[:n].copy_(x.view(n, width))
            grad_static[:n].copy_(gradient.reshape(n, width // 2))
            backward.replay()
            return dx_static[:n].clone().view_as(x)

    def run(x: torch.Tensor) -> torch.Tensor | None:
        if (
            x.shape[-1] != width
            or prod(x.shape[:-1]) > rows
            or x.dtype != dtype
            or x.device != device
            or torch.cuda.current_stream(device) != caller_stream
        ):
            return None
        return CapturedSwiGLU.apply(x)

    return run
