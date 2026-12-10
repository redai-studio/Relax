# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Qwen3.5 residual stream with serving arithmetic and native parameter
owners."""

from functools import partial
from typing import Any

import torch
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_block import Qwen3VLTransformerBlock
from megatron.core import tensor_parallel
from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear
from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
    BatchInvariantRMSNormFn,
    is_batch_invariant_mode_enabled,
)
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.utils import make_viewless_tensor
from torch import Tensor


class _ResidualNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, hidden: Tensor, residual: Tensor, weight: Tensor, eps: float):
        from sgl_kernel import gemma_fused_add_rmsnorm

        if hidden.shape != residual.shape or hidden.dtype != torch.bfloat16 or residual.dtype != hidden.dtype:
            raise ValueError("Qwen3.5 residual norm requires equal BF16 inputs")
        if weight.dtype != hidden.dtype or weight.shape != hidden.shape[-1:]:
            raise ValueError("Qwen3.5 residual norm requires the original BF16 offset weight")
        output = hidden.reshape(-1, hidden.shape[-1]).contiguous().clone()
        saved_residual = residual.reshape_as(output).contiguous().clone()
        gemma_fused_add_rmsnorm(output, saved_residual, weight, eps)
        ctx.save_for_backward(hidden, residual, weight)
        ctx.eps = eps
        ctx.set_materialize_grads(False)
        return output.reshape_as(hidden), saved_residual.reshape_as(residual)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor | None, grad_residual: Tensor | None):
        hidden, residual, weight = ctx.saved_tensors
        # Differentiate the unrounded sum used by the serving normalization.
        summed = hidden.float() + residual.float()
        inv = (summed.square().mean(dim=-1, keepdim=True) + ctx.eps).rsqrt()
        dy = torch.zeros_like(summed) if grad_output is None else grad_output.float()
        scaled = dy * (1 + weight.float())
        dx = scaled * inv - summed * inv.pow(3) * (scaled * summed).mean(dim=-1, keepdim=True)
        if grad_residual is not None:
            dx = dx + grad_residual.float()
        dw = (dy * summed * inv).reshape(-1, weight.numel()).sum(dim=0)
        return dx.to(hidden.dtype), dx.to(residual.dtype), dw.to(weight.dtype), None


def residual_norm(hidden: Tensor, residual: Tensor | None, weight: Tensor, eps: float):
    if residual is None:
        return BatchInvariantRMSNormFn.apply(hidden, weight, eps, True), hidden
    return _ResidualNorm.apply(hidden, residual, weight, eps)


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, hidden: Tensor, weight: Tensor):
        from sglang.srt.batch_invariant_ops import matmul_persistent

        rows = hidden.reshape(-1, hidden.shape[-1]).contiguous()
        ctx.save_for_backward(rows, weight)
        ctx.shape = hidden.shape
        ctx.weight_owner = weight
        ctx.fused = hasattr(weight, "main_grad")
        return matmul_persistent(rows, weight.t()).reshape(*hidden.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor):
        from transformer_engine.pytorch.cpp_extensions import general_gemm
        from transformer_engine.pytorch.module.base import get_dummy_wgrad

        hidden, weight = ctx.saved_tensors
        dy = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
        dx = general_gemm(weight, dy, hidden.dtype, layout="NN", grad=True)[0]
        if ctx.fused:
            weight = ctx.weight_owner
            if getattr(weight, "overwrite_main_grad", False):
                raise NotImplementedError("Qwen3.5 projection qualifies accumulating main gradients")
            if weight.main_grad.dtype != torch.float32 or not hasattr(weight, "grad_added_to_main_grad"):
                raise ValueError("Qwen3.5 projection requires native FP32 main_grad")
            general_gemm(hidden, dy, torch.float32, layout="NT", out=weight.main_grad, accumulate=True, grad=True)
            weight.grad_added_to_main_grad = True
            dw = get_dummy_wgrad(list(weight.shape), weight.dtype, zero=getattr(weight, "zero_out_wgrad", False))
        else:
            dw = general_gemm(hidden, dy, torch.float32, layout="NT", grad=True)[0].to(weight.dtype)
        return dx.reshape(ctx.shape), dw


class Qwen35PreNormalizedLayerNormColumnParallelLinear(TELayerNormColumnParallelLinear):
    """Keep fused-LN parameter names; the residual layer owns the norm call."""

    def forward(self, hidden: Tensor, *args, **kwargs):
        if args or kwargs or self.tp_size != 1 or self.sequence_parallel:
            raise NotImplementedError("Qwen3.5 pre-normalized projection qualifies plain TP1")
        if self.config.delay_wgrad_compute or self.te_quant_params is not None:
            raise NotImplementedError("Qwen3.5 projection qualifies immediate, unquantized gradients")
        if self.use_bias or not self.zero_centered_gamma:
            raise NotImplementedError("Qwen3.5 projection requires no bias and offset RMSNorm")
        return _Projection.apply(hidden, self.weight), None


class Qwen35ResidualLayer(TransformerLayer):
    def forward(
        self,
        hidden_states: Tensor,
        residual: Tensor | None,
        attention_mask=None,
        rotary_pos_emb=None,
        packed_seq_params=None,
        padding_mask=None,
    ):
        attention = self.self_attention
        projection = getattr(attention, "in_proj", None)
        if projection is None:
            projection = attention.linear_qkv
        if not isinstance(projection, Qwen35PreNormalizedLayerNormColumnParallelLinear):
            raise TypeError("Qwen3.5 residual layer requires a pre-normalized native projection")
        if not isinstance(self.input_layernorm, IdentityOp) or not isinstance(
            self.post_self_attn_layernorm, IdentityOp
        ):
            raise NotImplementedError("Qwen3.5 residual layer does not duplicate outer attention norms")
        normed, residual = residual_norm(
            hidden_states, residual, projection.layer_norm_weight, self.config.layernorm_epsilon
        )
        attended, bias = attention(
            hidden_states=normed,
            attention_mask=attention_mask,
            rotary_pos_emb=rotary_pos_emb,
            inference_context=None,
            packed_seq_params=packed_seq_params,
        )
        if bias is not None:
            raise NotImplementedError("Qwen3.5 residual layer requires bias-free attention")
        normed, residual = residual_norm(
            attended, residual, self.pre_mlp_layernorm.weight, self.config.layernorm_epsilon
        )
        output, bias = self.mlp(normed, padding_mask=padding_mask, packed_seq_params=packed_seq_params)
        if bias is not None:
            raise NotImplementedError("Qwen3.5 residual layer requires bias-free MoE")
        # Do not round the MLP + residual sum before the next normalization.
        return output, residual


class Qwen35ResidualBlock(Qwen3VLTransformerBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        c = self.config
        if not is_batch_invariant_mode_enabled() or (
            c.tensor_model_parallel_size,
            c.context_parallel_size,
            c.pipeline_model_parallel_size,
            c.expert_model_parallel_size,
        ) != (1, 1, 1, 4):
            raise NotImplementedError("Qwen3.5 residual block requires BI1 TP1/CP1/PP1/EP4")
        if (
            c.fp8
            or c.fp4
            or c.sequence_parallel
            or c.enable_hyper_connections
            or c.mtp_num_layers
            or c.hidden_dropout
            or c.attention_dropout
            or c.cpu_offloading
            or c.distribute_saved_activations
            or not self.pre_process
            or not self.post_process
        ):
            raise NotImplementedError("Qwen3.5 residual block qualifies the BF16, dropout-free local recipe")
        if c.recompute_granularity not in (None, "full") or (
            c.recompute_granularity == "full" and c.recompute_method != "uniform"
        ):
            raise NotImplementedError("Qwen3.5 residual block qualifies native uniform whole-layer recompute")

    def _layers(self, start: int, end: int, hidden: Tensor, residual: Tensor | None, rotary, **kwargs):
        for index in range(start, end):
            hidden, residual = self.layers[index](
                hidden_states=hidden, residual=residual, rotary_pos_emb=rotary, **kwargs
            )
        return hidden, residual

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask=None,
        context=None,
        context_mask=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        attention_bias=None,
        inference_context=None,
        packed_seq_params=None,
        sequence_len_offset=None,
        padding_mask=None,
        *,
        inference_params=None,
        visual_pos_masks=None,
        deepstack_visual_embeds=None,
    ):
        if (
            any(
                x is not None
                for x in (
                    context,
                    context_mask,
                    rotary_pos_cos,
                    rotary_pos_sin,
                    attention_bias,
                    inference_context,
                    sequence_len_offset,
                    inference_params,
                )
            )
            or deepstack_visual_embeds
        ):
            raise NotImplementedError("Qwen3.5 residual block qualifies packed teacher forcing without deepstack")
        if not isinstance(hidden_states, Tensor) or packed_seq_params is None:
            raise ValueError("Qwen3.5 residual block requires native packed tensor input")
        hidden_states = make_viewless_tensor(inp=hidden_states, requires_grad=True, keep_graph=True)
        residual = None
        layer_kwargs = dict(
            attention_mask=attention_mask, packed_seq_params=packed_seq_params, padding_mask=padding_mask
        )
        if self.config.recompute_granularity == "full" and self.training:
            chunk = self.config.recompute_num_layers
            for start in range(0, len(self.layers), chunk):
                forward = partial(self._layers, start, min(start + chunk, len(self.layers)), **layer_kwargs)
                # Both streams are explicit Tensor arguments/outputs of the native checkpoint.
                hidden_states, residual = tensor_parallel.checkpoint(
                    forward, False, hidden_states, residual, rotary_pos_emb
                )
        else:
            hidden_states, residual = self._layers(
                0, len(self.layers), hidden_states, residual, rotary_pos_emb, **layer_kwargs
            )
        output, _ = residual_norm(hidden_states, residual, self.final_layernorm.weight, self.config.layernorm_epsilon)
        return make_viewless_tensor(inp=output, requires_grad=True, keep_graph=True)
