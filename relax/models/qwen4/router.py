# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Serving router probabilities with native parameter ownership and gating."""

from __future__ import annotations

from typing import Any

import torch
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.custom_layers.batch_invariant_kernels import is_batch_invariant_mode_enabled
from megatron.core.transformer.moe.router import TopKRouter
from torch import Tensor


class SGSelectedSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, logits: Tensor) -> tuple[Tensor, Tensor]:
        from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate

        if logits.dtype != torch.float32 or logits.ndim != 2 or logits.shape[1] != 256:
            raise ValueError("Qwen4 shared router requires FP32 [rows,256] logits")
        probabilities, ids = moe_fused_gate(
            logits.contiguous(),
            None,
            8,
            scoring_func="softmax",
            renormalize=True,
        )
        ids = ids.to(torch.int64)
        ctx.save_for_backward(probabilities, ids)
        ctx.mark_non_differentiable(ids)
        dense = torch.zeros_like(logits).scatter_(1, ids, probabilities)
        return dense, ids

    @staticmethod
    def backward(ctx: Any, grad_dense: Tensor | None, grad_ids: Tensor | None) -> Tensor | None:
        if grad_dense is None:
            return None
        probabilities, ids = ctx.saved_tensors
        selected = grad_dense.gather(1, ids)
        centered = selected - (selected * probabilities).sum(dim=1, keepdim=True)
        grad_logits = torch.zeros_like(grad_dense)
        return grad_logits.scatter_(1, ids, probabilities * centered)


class Qwen4SharedTopKRouter(TopKRouter):
    # Existing AutoMapping fallback; no new global class registration.
    tensor_model_parallel = False

    def routing(
        self,
        logits: Tensor,
        padding_mask: Tensor | None = None,
        input_ids: Tensor | None = None,
        packed_seq_params: PackedSeqParams | None = None,
    ) -> tuple[Tensor, Tensor]:
        c = self.config
        assert is_batch_invariant_mode_enabled()
        assert (
            c.tensor_model_parallel_size,
            c.context_parallel_size,
            c.pipeline_model_parallel_size,
            c.expert_model_parallel_size,
        ) == (1, 1, 1, 4)
        assert c.hidden_size == 2048 and c.num_moe_experts == 256 and self.topk == 8
        assert c.moe_router_dtype == "fp32" and self.score_function == "softmax"
        assert c.moe_router_pre_softmax is False
        assert c.moe_router_num_groups is None and c.moe_router_group_topk is None
        assert c.moe_router_topk_scaling_factor is None
        assert not self.is_hash_layer and not self.use_quantile_balancing and not self.enable_expert_bias
        assert c.moe_router_load_balancing_type == "none"
        assert c.moe_aux_loss_coeff in (None, 0, 0.0) and c.moe_z_loss_coeff in (None, 0, 0.0)
        assert c.moe_expert_capacity_factor is None and c.moe_expert_rank_capacity_factor is None
        assert not c.moe_token_dropping and not c.moe_pad_expert_input_to_capacity
        assert not c.add_bias_linear and self.bias is None and self.expert_bias is None
        assert not c.moe_router_force_load_balancing and c.moe_router_force_biased is None
        assert not c.moe_enable_routing_replay and not c.moe_router_fusion
        assert c.moe_input_jitter_eps in (None, 0, 0.0)
        assert c.moe_token_dispatcher_type == "flex" and c.moe_flex_dispatcher_backend == "deepep"
        # Native DeepEP/capacity=None routes physical padding rows normally.
        # Do not pass num_token_non_padded, manufacture -1 IDs, or rerank the slots.
        return SGSelectedSoftmax.apply(logits.reshape(-1, 256))
