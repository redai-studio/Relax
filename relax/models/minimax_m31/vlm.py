# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

from inspect import signature
from typing import TYPE_CHECKING, Any

import torch
from megatron.bridge.models.minimax_m3.modeling_minimax_m3_vl import MiniMaxM3VisionAttention, MiniMaxM3VLModel


if TYPE_CHECKING:
    from megatron.core.inference.contexts import BaseInferenceContext
    from megatron.core.packed_seq_params import PackedSeqParams


_SEGMENTED_VISION = "segment_lengths" in signature(MiniMaxM3VisionAttention.forward).parameters


class MiniMaxM31VLModel(MiniMaxM3VLModel):
    """Adapt Relax packed batches and external loss to the Bridge model."""

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        inference_context: BaseInferenceContext | None = None,
        runtime_gather_output: bool | None = None,
        packed_seq_params: PackedSeqParams | None = None,
        extra_block_kwargs: dict[str, Any] | None = None,
        *,
        inference_params: BaseInferenceContext | None = None,
        loss_mask: torch.Tensor | None = None,
        grid_thws: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # Padding is at the end of each causal THD document. Relax already
        # excludes these rows in its rank-local loss mask. Bridge accepts only
        # global inputs here and has no padding_mask argument.
        del padding_mask
        if pixel_values_videos is not None or video_grid_thw is not None:
            raise ValueError("MiniMax-M3.1-Flash SFT supports text and image inputs.")
        # Bridge segments attention by image and reads grid dimensions on the host.
        if grid_thws is not None:
            image_grid_thw = grid_thws
        if image_grid_thw is not None and image_grid_thw.device.type != "cpu":
            raise ValueError("MiniMax requires the host image grid for vision encoding.")
        if not self.pre_process and self.config._pg_collection.cp.size() > 1:
            # Bridge needs a full-length reference on stages without embeddings.
            # THD RoPE derives positions from cu_seqlens.
            assert input_ids is not None and packed_seq_params is not None
            bounds = packed_seq_params.cu_seqlens_q_cpu
            positions = torch.arange(packed_seq_params.max_seqlen_q, device=input_ids.device)
            position_ids = torch.cat(
                [positions[: end - start] for start, end in zip(bounds[:-1], bounds[1:], strict=True)]
            ).unsqueeze(0)
        if labels is None:
            # Relax SFT consumes the batch mask when computing its external loss.
            loss_mask = None
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            labels=labels,
            inference_context=inference_context,
            runtime_gather_output=runtime_gather_output,
            packed_seq_params=packed_seq_params,
            extra_block_kwargs=extra_block_kwargs,
            inference_params=inference_params,
            loss_mask=loss_mask,
            **kwargs,
        )

    def _project_vision(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        project = super()._project_vision
        if _SEGMENTED_VISION or grid_thw.size(0) == 1:
            return project(pixel_values, grid_thw)
        # Older Bridge runs unmasked attention across the entire patch axis.
        counts = grid_thw.prod(dim=-1).tolist()
        return torch.cat(
            [
                project(pixels, grid.unsqueeze(0))
                for pixels, grid in zip(pixel_values.split(counts), grid_thw, strict=True)
            ]
        )

    @staticmethod
    def _scatter_features(
        inputs_embeds: torch.Tensor,
        input_ids: torch.Tensor | None,
        *,
        token_id: int,
        features: torch.Tensor | None,
        modality: str,
    ) -> torch.Tensor:
        if features is None:
            return inputs_embeds
        if input_ids is None:
            raise ValueError(f"input_ids are required for MiniMax {modality} features.")
        mask = input_ids == token_id
        torch._assert_async(
            mask.sum() == features.shape[0], f"MiniMax {modality} feature count does not match placeholder tokens."
        )
        return inputs_embeds.masked_scatter(mask.unsqueeze(-1), features.to(inputs_embeds))
