# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Use the checkpoint's modality-specific selection bias with Core's MoE
router."""

from __future__ import annotations

from typing import Any

import torch
from megatron.core.transformer.module import mark_keep_in_fp32
from megatron.core.transformer.moe.router import TopKRouter

from relax.utils.env import Envs

from .vision import load_frozen_weights


class V41VisionRouter(TopKRouter):
    def __init__(self, config: Any, *, layer_number: int | None = None, **kwargs: Any) -> None:
        if not hasattr(TopKRouter, "_routing_expert_bias"):
            raise RuntimeError("DeepSeek V4.1 visual routing requires the updated Megatron patch; rebuild the image.")
        # Newer Core calls set_layer_number during construction, older Core only stores the number.
        self._vision_bias_layer: int | None = None
        super().__init__(config=config, layer_number=layer_number, **kwargs)
        self.image_token_id = config.v41_image_token_id
        self.frozen_expert_bias = True
        if self._vision_bias_layer is None:
            self.register_buffer("vision_bias", None, persistent=False)
            if layer_number is not None:
                self.set_layer_number(layer_number)

    def set_layer_number(self, layer_number: int) -> None:
        super().set_layer_number(layer_number)
        if self.expert_bias is None:
            raise RuntimeError("V4.1 visual routing requires a text expert bias.")
        if self._vision_bias_layer == layer_number and self.vision_bias.device == self.expert_bias.device:
            return

        name = f"layers.{layer_number - 1}.ffn.gate.bias_vl"
        bias = load_frozen_weights(self.config.v41_hf_checkpoint, [name], self.expert_bias.device)[name]
        if bias.dtype != torch.float32 or bias.shape != self.expert_bias.shape:
            raise ValueError(f"Image router bias {name} must be an FP32 vector matching the text expert bias.")
        self.register_buffer("vision_bias", mark_keep_in_fp32(bias), persistent=False)
        self._vision_bias_layer = layer_number

    def gating(self, input: torch.Tensor) -> torch.Tensor:
        # Core's custom backward computes dW even for a frozen router.
        if (
            torch.is_grad_enabled()
            and not self.weight.requires_grad
            and self.bias is None
            and self.config.moe_router_dtype == "fp32"
            and input.is_cuda
            and self.weight.device == input.device
            and not torch.is_autocast_enabled()
            and not Envs.RELAX_QWEN38_ROUTER_SORTED_REPLAY
        ):
            logits = torch.mm(input.reshape(-1, input.size(-1)).float(), self.weight.float().t())
            return logits.view(*input.shape[:-1], self.weight.size(0))
        return super().gating(input)

    def _routing_expert_bias(self, logits: torch.Tensor, input_ids: torch.Tensor | None) -> torch.Tensor:
        if input_ids is None:
            return self.expert_bias
        if self.vision_bias is None or self._vision_bias_layer != self.layer_number:
            raise RuntimeError("Call set_layer_number() to load the current layer's bias before V4.1 visual routing.")
        if input_ids.shape != (logits.shape[1], logits.shape[0]):
            raise ValueError("V4.1 visual routing requires batch-first token IDs aligned with the router logits.")
        image = input_ids.transpose(0, 1).reshape(-1, 1) == self.image_token_id
        return torch.where(image, self.vision_bias, self.expert_bias)
