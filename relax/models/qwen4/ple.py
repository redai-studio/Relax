# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Qwen4 PLE serving-visible BF16 program, with trainable native parameters."""

import math
from copy import copy
from typing import Any

import torch
from megatron.core import parallel_state
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.per_layer_embedding import PerLayerEmbedding
from megatron.core.transformer.spec_utils import ModuleSpec
from torch import Tensor


class _GroupedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, weight: Tensor, group_size: int, eps: float) -> Tensor:
        from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import grouped_gemma_rmsnorm

        if (
            not x.is_cuda
            or x.dtype != torch.bfloat16
            or weight.dtype != x.dtype
            or weight.shape != x.shape[-1:]
            or x.device != weight.device
            or group_size <= 0
            or x.shape[-1] % group_size
        ):
            raise ValueError("Qwen4 PLE norm requires CUDA BF16 grouped input and matching weight")
        ctx.save_for_backward(x, weight)
        ctx.group_size, ctx.eps = group_size, eps
        return grouped_gemma_rmsnorm(x.contiguous(), weight.contiguous(), group_size, eps)

    @staticmethod
    def backward(ctx: Any, dy: Tensor) -> tuple[Tensor, Tensor, None, None]:
        x, weight = ctx.saved_tensors
        shape = x.shape
        xg = x.float().reshape(-1, shape[-1] // ctx.group_size, ctx.group_size)
        dg = dy.float().reshape_as(xg)
        gain = (1.0 + weight.float()).reshape(1, -1, ctx.group_size)
        rstd = torch.rsqrt(xg.square().mean(-1, keepdim=True) + ctx.eps)
        normed = xg * rstd
        grad_normed = dg * gain
        dx = rstd * (grad_normed - normed * (grad_normed * normed).mean(-1, keepdim=True))
        dw = (dg * normed).sum(0).reshape_as(weight)
        return dx.reshape(shape).to(x.dtype), dw.to(weight.dtype), None, None


def grouped_norm(x: Tensor, weight: Tensor, group_size: int, eps: float) -> Tensor:
    return _GroupedNorm.apply(x, weight, group_size, eps)


def gated_value(key: Tensor, query: Tensor, value: Tensor) -> Tensor:
    gate = (key * query).sum(-1, keepdim=True) / math.sqrt(key.shape[-1])
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    return gate.sigmoid() * value.unsqueeze(-2)


class Qwen4SharedPLE(PerLayerEmbedding):
    def forward(self, hidden_states: Tensor) -> Tensor:
        if parallel_state.get_context_parallel_world_size() != 1 or self.tp_group.size() != 1:
            raise NotImplementedError("Qwen4 shared PLE qualifies TP1/CP1 only")
        if self._ngram_ids is None:
            raise RuntimeError("PerLayerEmbedding.prepare must precede forward")
        if hidden_states.ndim != 3 or hidden_states.dtype != torch.bfloat16:
            raise ValueError("Qwen4 shared PLE requires BF16 [tokens,batch,streams*hidden]")
        tokens, batch, width = hidden_states.shape
        if width != self.n * self.hidden_size:
            raise ValueError("Qwen4 PLE stream width mismatch")
        embeddings = self.ple_embedding(self._ngram_ids).to(hidden_states.dtype)
        if embeddings.shape[:2] != hidden_states.shape[:2]:
            raise ValueError("Qwen4 PLE lookup and hidden token shapes differ")
        key = grouped_norm(self.key_proj(embeddings), self.norm_key.weight, self.hidden_size, self.norm_eps)
        query = grouped_norm(hidden_states, self.norm_query.weight, self.hidden_size, self.norm_eps)
        value = self.value_proj(embeddings)
        streams = (tokens, batch, self.n, self.hidden_size)
        gated = gated_value(key.reshape(streams), query.reshape(streams), value).reshape(tokens, batch, width)
        normed = grouped_norm(gated, self.norm_conv.weight, self.hidden_size, self.norm_eps)
        conv = self._causal_dilated_conv(normed, self._local_positions(tokens))
        return gated + torch.nn.functional.silu(conv.float()).to(hidden_states.dtype)


def bind_ple(spec: Any) -> None:
    """Select the shared program locally; retain original constructor and
    state."""
    for layer in spec.layer_specs:
        previous = layer.submodules.per_layer_embedding
        if previous is IdentityOp:
            continue
        if not isinstance(previous, ModuleSpec) or previous.module not in (PerLayerEmbedding, Qwen4SharedPLE):
            raise TypeError(f"Unexpected Qwen4 PLE specification: {previous}")
        selected = copy(previous)
        selected.module = Qwen4SharedPLE
        layer.submodules.per_layer_embedding = selected
