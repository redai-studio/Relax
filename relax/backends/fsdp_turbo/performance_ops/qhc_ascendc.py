# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Adapter for the specified CANN TextGatedResidual training wheel."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
from torch.autograd.function import once_differentiable


@lru_cache(maxsize=1)
def load_qhc():
    """Load the two CANN bindings for the shared QHC implementation."""
    try:
        from cann_ops_transformer.ops import text_gated_residual, text_gated_residual_grad
    except (ImportError, OSError) as exc:
        raise RuntimeError("AscendC QHC needs the Qwen3.8 training bindings in cann_ops_transformer.ops") from exc

    return text_gated_residual, text_gated_residual_grad


class _TextGatedResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_down, w_up, w_gate, gamma, channels, eps):
        forward_op, _ = load_qhc()
        mixed, inject, inv_rms, down_preact, up_preact = forward_op(
            x, w_down, w_up, w_gate, gamma, channels, eps, True
        )
        ctx.save_for_backward(x, w_down, w_up, w_gate, gamma, inv_rms, down_preact, up_preact, inject)
        ctx.channels = channels
        return mixed, inject

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_mixed, grad_inject):
        _, backward_op = load_qhc()
        x, w_down, w_up, w_gate, gamma, inv_rms, down_preact, up_preact, inject = ctx.saved_tensors
        gradients = backward_op(
            grad_mixed,
            x,
            w_down,
            w_up,
            inv_rms,
            down_preact,
            up_preact,
            grad_inject,
            w_gate,
            gamma,
            inject,
            ctx.channels,
        )
        return (*gradients, None, None)


def text_gated_residual(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor | None,
    gamma: torch.Tensor,
    channels: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Preserve token layout and links to the original FSDP parameters.

    The operator applies ``1 + gamma`` internally. Keep casts outside autograd.
    """
    if x.device.type not in ("npu", "privateuseone"):
        raise ValueError("AscendC QHC requires NPU input")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("AscendC QHC requires BF16 or FP16 input")
    if channels <= 0 or x.ndim < 2 or x.shape[-1] % channels:
        raise ValueError("AscendC QHC requires channels dividing the feature width")
    token_shape = x.shape[:-1]
    inputs = (
        x.reshape(1, -1, x.shape[-1]).contiguous(),
        w_down.contiguous(),
        w_up.contiguous(),
        w_gate.contiguous() if w_gate is not None else None,
        gamma.float().contiguous(),
    )
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in inputs):
        mixed, inject = _TextGatedResidual.apply(*inputs, channels, eps)
    else:
        forward_op, _ = load_qhc()
        mixed, inject, *_ = forward_op(*inputs, channels, eps, False)
    if w_gate is None:
        return mixed.reshape(*token_shape, x.shape[-1] // channels), None
    return (
        mixed.reshape(*token_shape, x.shape[-1] // channels),
        inject.reshape(*token_shape, channels),
    )


def qhc_forward(self: Any, hyper_input: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Drop-in Qwen4ExpTextGatedResidual.forward; bind with MethodType."""
    if hyper_input.shape[-1] != self.hc_count * self.hidden_size:
        raise ValueError("QHC input feature width does not match hc_count * hidden_size")
    gate = self.block_inject_weight
    mixed, inject = text_gated_residual(
        hyper_input,
        self.input_mix_weight_down.weight,
        self.input_mix_weight_up.weight,
        gate.weight if gate is not None else None,
        self.hc_norm.weight,
        self.hc_count,
        self.hc_norm.eps,
    )
    return (mixed, hyper_input, inject) if gate is not None else mixed
