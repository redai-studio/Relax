# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Serving shared gate/join with saved FP32 gates and native gradient
buffers."""

from __future__ import annotations

from typing import Any

import torch
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
from torch import Tensor


class SharedGateAdd(torch.autograd.Function):
    """Same public SG fused visible forward, saved same-kernel FP32 gate,
    analytic VJP."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: Tensor,
        gate_weight: Tensor,
        raw_shared: Tensor,
        routed: Tensor,
    ) -> Tensor:
        from sglang.kernels.ops.elementwise.elementwise import fused_gate_sigmoid_mul_add

        if hidden.dtype != torch.bfloat16 or raw_shared.dtype != hidden.dtype or routed.dtype != hidden.dtype:
            raise ValueError("Qwen4 shared join requires BF16 hidden/shared/routed")
        if hidden.shape != raw_shared.shape or routed.shape != hidden.shape or hidden.shape[-1] != 2048:
            raise ValueError("Qwen4 shared join requires matching [...,2048] tensors")
        if gate_weight.shape != (1, 2048) or gate_weight.dtype != hidden.dtype:
            raise ValueError("Qwen4 shared join requires original BF16 gate Parameter [1,2048]")
        if not (hidden.device == raw_shared.device == routed.device == gate_weight.device):
            raise ValueError("Qwen4 shared join inputs must share a device")
        if hidden.device.type != "cuda":
            raise ValueError("Qwen4 shared join qualifies CUDA only")
        x = hidden.reshape(-1, 2048).contiguous()
        s = raw_shared.reshape(-1, 2048).contiguous()
        w = gate_weight.reshape(-1).contiguous()
        result = routed.reshape(-1, 2048).contiguous().clone()
        gate = torch.empty((x.shape[0],), dtype=torch.float32, device=x.device)
        if x.shape[0]:
            fused_gate_sigmoid_mul_add(x, w, s, result, gate_cache=gate)
        ctx.save_for_backward(x, gate_weight, s, gate)
        ctx.input_shapes = (hidden.shape, raw_shared.shape, routed.shape)
        ctx.gate_parameter = gate_weight
        ctx.native_main_grad = hasattr(gate_weight, "main_grad")
        if ctx.native_main_grad:
            main = gate_weight.main_grad
            assert main.dtype == torch.float32 and main.device == gate_weight.device
            assert main.shape == gate_weight.shape and hasattr(gate_weight, "grad_added_to_main_grad")
        return result.reshape(routed.shape)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor | None, ...]:
        x, weight, shared, gate = ctx.saved_tensors
        need_hidden, need_weight, need_shared, need_routed = ctx.needs_input_grad
        dy = grad_output.reshape(-1, 2048).float()
        dshared = (dy * gate[:, None]).to(shared.dtype) if need_shared else None
        da = None
        if need_hidden or need_weight:
            da = (dy * shared.float()).sum(dim=-1) * gate * (1.0 - gate)
        dx = (da[:, None] * weight.float()).to(x.dtype) if need_hidden else None
        dw = None
        if need_weight:
            if x.shape[0]:
                # Keep actual gate cotangents FP32; do not round them to BF16.
                from transformer_engine.pytorch.cpp_extensions import general_gemm

                dw_fp32 = general_gemm(
                    x.float(),
                    da[:, None].contiguous(),
                    torch.float32,
                    layout="NT",
                    grad=True,
                )[0]
            else:
                dw_fp32 = torch.zeros_like(weight, dtype=torch.float32)
            if ctx.native_main_grad:
                from transformer_engine.pytorch.module.base import get_dummy_wgrad

                owner = ctx.gate_parameter
                assert owner.main_grad.dtype == torch.float32 and owner.main_grad.device == owner.device
                owner.main_grad.add_(dw_fp32)
                owner.grad_added_to_main_grad = True
                dw = get_dummy_wgrad(
                    list(owner.shape),
                    owner.dtype,
                    zero=getattr(owner, "zero_out_wgrad", False),
                )
            else:
                dw = dw_fp32.to(weight.dtype)
        hidden_shape, shared_shape, routed_shape = ctx.input_shapes
        return (
            None if dx is None else dx.reshape(hidden_shape),
            dw,
            None if dshared is None else dshared.reshape(shared_shape),
            grad_output.reshape(routed_shape) if need_routed else None,
        )


class Qwen4RawSharedExpertMLP(SharedExpertMLP):
    """Original constructor/registered gate_weight; raw MLP.forward still
    returns Tensor."""

    def forward(self, hidden_states: Tensor) -> Tensor:
        raw, bias = MLP.forward(self, hidden_states)
        assert bias is None
        return raw
