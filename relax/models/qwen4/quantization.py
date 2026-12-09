# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Qwen4's deployed FP4 K/V values with an identity straight-through
gradient."""

import torch


class _FP4KVRoundTrip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant import rope_tail_fake_quant_fp4

        return rope_tail_fake_quant_fp4(value, None, 0, compressed_kv=True)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        # Quantization scales are not differentiated. Attention sees the
        # rounded K/V in forward; its gradient passes through the round trip.
        return grad_output


def fp4_kv_roundtrip(value: torch.Tensor) -> torch.Tensor:
    """Round post-RoPE K/V in groups of 16 with E4M3 scales.

    Only the release Qwen4 attention spec selects this operation. It must use
    the same SGLang source as rollout, including Qwen4's no-RoPE helper
    support.
    """
    if value.dtype != torch.bfloat16 or not value.is_cuda:
        raise ValueError("Qwen4 FP4 K/V requires a CUDA BF16 tensor")
    if value.ndim < 2 or value.shape[-1] % 16:
        raise ValueError("Qwen4 FP4 K/V requires a final dimension divisible by 16")
    return _FP4KVRoundTrip.apply(value)
