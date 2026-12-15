# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Candidate Qwen4 RoPE program using selected native frequencies and SG public
kernel."""

from typing import Any

import torch
from torch import Tensor


class _ServingRotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, freqs: Tensor) -> Tensor:
        from sglang.kernels.ops.attention.rotary_triton import triton_mrope_fused

        if (
            x.ndim != 3
            or x.dtype != torch.bfloat16
            or not x.is_cuda
            or x.shape[-1] != 256
            or freqs.device != x.device
            or freqs.requires_grad
            or freqs.shape != (x.shape[0], 1, 1, 64)
        ):
            raise ValueError("Qwen4 shared RoPE requires CUDA BF16 THD and selected [T,1,1,64] frequencies")
        angles = freqs[:, 0, 0, :32]
        cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(x.dtype)
        # The public kernel loads padded phase lanes beyond rotary_dim; keep them in bounds.
        cache = torch.nn.functional.pad(cache, (0, 0, 0, 2))
        out = x.contiguous().clone()
        if x.shape[0]:
            positions = torch.arange(x.shape[0], device=x.device, dtype=torch.int64).expand(3, -1)
            axes = torch.zeros(32, device=x.device, dtype=torch.int64)
            triton_mrope_fused(
                out.reshape(x.shape[0], -1),
                out.new_empty((x.shape[0], 0)),
                cache,
                positions,
                [11, 11, 10],
                x.shape[-1],
                64,
                True,
                False,
                True,
                axes,
            )
        ctx.save_for_backward(cache[: x.shape[0]])
        return out

    @staticmethod
    def backward(ctx: Any, dy: Tensor) -> tuple[Tensor, None]:
        (cache,) = ctx.saved_tensors
        c = cache[:, :32].float()[:, None, :]
        s = cache[:, 32:].float()[:, None, :]
        first = dy[..., :32].float()
        second = dy[..., 32:64].float()
        rotated = torch.cat((first * c + second * s, second * c - first * s), dim=-1).to(dy.dtype)
        return torch.cat((rotated, dy[..., 64:]), dim=-1), None


def serving_rotary(x: Tensor, freqs: Tensor) -> Tensor:
    return _ServingRotary.apply(x, freqs)


def qk_norm_forward(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    from sglang.srt.models.utils import fused_qk_gemma_rmsnorm

    rows = x.reshape(-1, x.shape[-1]).contiguous()
    output, _ = fused_qk_gemma_rmsnorm(rows, rows.new_empty(0, rows.shape[-1]), weight, weight, eps, rows.shape[-1])
    return output.reshape_as(x)


def rotary_program(
    t: Tensor,
    freqs: Tensor,
    config: Any,
    cu_seqlens: Tensor | None,
    mscale: float,
    cp_group: Any,
    mla_rotary_interleaved: bool,
    inverse: bool,
    mla_output_remove_interleaving: bool,
    max_seqlen: int | None,
) -> Tensor | None:
    """Only the qualified main Q/K path; leave the D128 indexer unchanged."""
    if t.shape[-1] != 256:
        return None
    if (
        cu_seqlens is None
        or max_seqlen is None
        or cp_group.size() not in (1, 2)
        or config.tensor_model_parallel_size != 1
        or config.rotary_interleaved
        or mscale != 1.0
        or mla_rotary_interleaved
        or inverse
        or mla_output_remove_interleaving
    ):
        raise NotImplementedError("Qwen4 shared main RoPE requires TP1/CP1-or-2 NeoX packed THD")
    # The VLM producer already selects each CP rank's absolute multimodal
    # frequencies. Applying the THD CP permutation again would rotate wrong rows.
    if freqs.shape != (t.shape[0], 1, 1, 64):
        raise ValueError("Qwen4 shared main RoPE requires rank-local per-token frequencies")
    return serving_rotary(t, freqs)
