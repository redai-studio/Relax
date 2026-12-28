# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Copyright 2025-2026 RadixArk, Inc. (miles).
# SPDX-License-Identifier: Apache-2.0
# Adapted for native PLE parameters, packing and compiled rounding.
"""Compile PLE convolution, activation and add; keep TP halo exchange outside
the graph."""

import math
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F

from relax.utils.env import Envs


def convolution_values(
    extended: torch.Tensor,
    normed: torch.Tensor,
    gated: torch.Tensor,
    weight: torch.Tensor,
    positions: torch.Tensor,
    dilation: int,
) -> torch.Tensor:
    """Preserve per-tap FP32 accumulation and both BF16 roundings before the
    add."""
    kernel = weight.shape[-1]
    halo = (kernel - 1) * dilation
    result = torch.zeros_like(normed, dtype=torch.float32)
    weight = weight.squeeze(1).to(normed.dtype)
    for tap in range(kernel):
        offset = (kernel - 1 - tap) * dilation
        source = extended[halo - offset : halo - offset + normed.shape[0]]
        result = (
            result + torch.where((positions >= offset).unsqueeze(-1), source.float(), 0.0) * weight[:, tap].float()
        )
    return gated + F.silu(result.to(normed.dtype).float()).to(gated.dtype)


@lru_cache(maxsize=1)
def _compiled_conv() -> Callable:
    return torch.compile(
        convolution_values,
        dynamic=True,
        fullgraph=True,
        options={
            "emulate_precision_casts": True,
            # Torch 2.11 joint_graph.pointless_convert otherwise deletes the
            # required FP32 -> BF16 -> FP32 rounding before SiLU.
            "use_joint_graph_passes": False,
            "shape_padding": False,
            "unroll_reductions_threshold": 0,
        },
    )


def supported(self: Any, hidden: torch.Tensor) -> bool:
    from megatron.core import parallel_state

    return not (
        Envs.RELAX_QWEN38_PLE_STREAMED
        or not hidden.is_cuda
        or hidden.dtype != torch.bfloat16
        or parallel_state.get_context_parallel_world_size() > 1
        or getattr(self, "_cp_packed_seq_params", None) is not None
    )


def cp_convolution(self: Any, normed: torch.Tensor, gated: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Fuse only the convolution tail after native THD CP reconstruction.

    The caller owns TP/CP gathers and output slicing. The full causal stream
    needs left padding, never the TP halo used by the CP1 SP path.
    """
    if (
        normed.is_cuda
        and normed.dtype == torch.bfloat16
        and not Envs.RELAX_QWEN38_PLE_STREAMED
        and getattr(self, "_cp_packed_seq_params", None) is not None
    ):
        extended = F.pad(normed, (0, 0, 0, 0, self.halo, 0))
        return _compiled_conv()(extended, normed, gated, self.conv1d.weight, positions, self.conv_dilation)
    conv = self._causal_dilated_conv(normed, positions)
    return gated + F.silu(conv.float()).to(gated.dtype)


def gate_values(
    key_raw: torch.Tensor,
    hidden: torch.Tensor,
    value: torch.Tensor,
    key_weight: torch.Tensor,
    query_weight: torch.Tensor,
    conv_weight: torch.Tensor,
    streams: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Preserve the BF16 gate output consumed by both the residual and
    convolution."""
    from megatron.core.transformer.hyper_connection import gated_residual_group_rmsnorm

    key = gated_residual_group_rmsnorm(key_raw, key_weight, streams, eps)
    query = gated_residual_group_rmsnorm(hidden, query_weight, streams, eps)
    channels = value.shape[-1]
    key = key.unflatten(-1, (streams, channels))
    query = query.unflatten(-1, (streams, channels))
    dot = (key.float() * query.float()).sum(-1, keepdim=True) / math.sqrt(channels)
    score = (dot.abs().clamp_min(1e-6).sqrt() * dot.sign()).sigmoid()
    gated = (score * value.float().unsqueeze(-2)).to(value.dtype).flatten(-2)
    return gated, gated_residual_group_rmsnorm(gated, conv_weight, streams, eps)


@lru_cache(maxsize=1)
def _compiled_gate() -> Callable:
    return torch.compile(
        gate_values,
        dynamic=True,
        fullgraph=True,
        options={"emulate_precision_casts": True, "use_joint_graph_passes": False, "shape_padding": False},
    )


def _gate_for_training(
    key_raw: torch.Tensor,
    hidden: torch.Tensor,
    value: torch.Tensor,
    key_weight: torch.Tensor,
    query_weight: torch.Tensor,
    conv_weight: torch.Tensor,
    streams: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    gate = _compiled_gate()
    chunk_rows = 8192
    if not torch.is_grad_enabled() or key_raw.shape[0] <= chunk_rows:
        return gate(key_raw, hidden, value, key_weight, query_weight, conv_weight, streams, eps)

    # Bound backward workspace at 128K. Accumulate each chunk's norm weight gradients in FP32.
    from torch.utils.checkpoint import checkpoint

    weights = (key_weight.float(), query_weight.float(), conv_weight.float())
    # Keep the channel dimension static as in the original forward.
    for weight in weights:
        torch._dynamo.mark_static(weight, 0)
    outputs = [
        checkpoint(gate, k, q, v, *weights, streams, eps, use_reentrant=False, preserve_rng_state=False)
        for k, q, v in zip(key_raw.split(chunk_rows), hidden.split(chunk_rows), value.split(chunk_rows), strict=True)
    ]
    gated, normed = zip(*outputs, strict=True)
    return torch.cat(gated), torch.cat(normed)


def fused_forward(self: Any, hidden: torch.Tensor) -> torch.Tensor:

    if self._ngram_ids is None:
        raise RuntimeError("PerLayerEmbedding.prepare() must be called before forward().")
    from megatron.core.transformer.hyper_connection import gated_residual_group_rmsnorm as norm

    seq, batch, width = hidden.shape
    n, channels = self.n, self.hidden_size
    embeddings = self.ple_embedding(self._ngram_ids).to(hidden.dtype)
    if embeddings.shape[0] != seq:
        raise ValueError("PLE embedding rows do not match the local hidden sequence")
    key = norm(self.key_proj(embeddings), self.norm_key.weight, n, self.norm_eps)
    value = self.value_proj(embeddings)
    query = norm(hidden, self.norm_query.weight, n, self.norm_eps)
    gate = (key.float().view(seq, batch, n, channels) * query.float().view(seq, batch, n, channels)).sum(
        -1, keepdim=True
    ) / math.sqrt(channels)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated = (gate.sigmoid() * value.float().unsqueeze(-2)).to(hidden.dtype).view(seq, batch, width)
    normed = norm(gated, self.norm_conv.weight, n, self.norm_eps)
    positions = self._local_positions(seq)
    if self.halo and self.config.sequence_parallel and self.tp_group.size() > 1:
        from torch.distributed.nn.functional import all_gather

        if seq < self.halo:
            raise ValueError("PLE sequence-parallel chunk is shorter than its halo")
        tails = all_gather(normed[-self.halo :].contiguous(), group=self.tp_group)
        rank = self.tp_group.rank()
        # Rank zero must participate in the all-gather backward as well.
        previous = tails[rank - 1] if rank else tails[-1] * 0.0
        extended = torch.cat((previous, normed), dim=0)
    else:
        extended = F.pad(normed, (0, 0, 0, 0, self.halo, 0))
    return _compiled_conv()(extended, normed, gated, self.conv1d.weight, positions, self.conv_dilation)
