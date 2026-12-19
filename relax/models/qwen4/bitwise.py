# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Bind the shared programs before Megatron enables batch-invariant mode.

Qwen4's provider binds shared modules and its policy scorer only after
Megatron's explicit BI mode has been enabled. The release model's FP4 KV round
trip also applies without BI; other model families keep their native path.
"""

import torch
from megatron.core.transformer.custom_layers import batch_invariant_kernels
from sgl_kernel import gemma_rmsnorm, rmsnorm
from sglang.srt.batch_invariant_ops import log_softmax, matmul_persistent

from relax.models.qwen4 import bridge


def _serving_rmsnorm(x, weight, eps, zero_centered_gamma):
    """Share the qualified BF16 program; retain native semantics otherwise."""
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    shape = x.shape
    rows = x.reshape(-1, shape[-1]).contiguous()
    if zero_centered_gamma and shape[-1] == 256:
        from relax.models.qwen4.rotary import qk_norm_forward

        return qk_norm_forward(x, weight, eps)
    norm = gemma_rmsnorm if zero_centered_gamma else rmsnorm
    return norm(rows, weight, eps).reshape(shape)


# SGLang imports above may have installed its inference config aliases.
bridge.register_release_config()


def enable_shared_kernels() -> None:
    """Bind the serving programs before MCore selects its GEMM backend."""
    batch_invariant_kernels.configure_batch_invariant_matmul(matmul_persistent)
    batch_invariant_kernels.configure_batch_invariant_log_softmax(log_softmax)
    batch_invariant_kernels.configure_batch_invariant_rmsnorm(_serving_rmsnorm)
    batch_invariant_kernels.enable_batch_invariant_mode(backend="triton")
    if batch_invariant_kernels.get_batch_invariant_backend() != "triton":
        raise RuntimeError("Qwen bitwise requires the shared Triton backend before model construction")
