# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

from inspect import signature
from typing import TYPE_CHECKING, Any

import torch
from megatron.bridge.models.minimax_m3.modeling_minimax_m3_vl import MiniMaxM3VisionAttention, MiniMaxM3VLModel
from megatron.bridge.utils.common_utils import slice_batch_for_context_parallel
from megatron.core.tensor_parallel.mappings import scatter_to_sequence_parallel_region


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
        if pixel_values_videos is not None or video_grid_thw is not None:
            raise ValueError("MiniMax-M3.1-Flash SFT supports text and image inputs.")
        # Bridge segments attention by image and reads grid dimensions on the host.
        if grid_thws is not None:
            image_grid_thw = grid_thws
        if image_grid_thw is not None and image_grid_thw.device.type != "cpu":
            raise ValueError("MiniMax requires the host image grid for vision encoding.")
        groups = self.config._pg_collection
        if self.pre_process:
            if inputs_embeds is None:
                if input_ids is None:
                    raise ValueError("MiniMax requires input_ids or inputs_embeds on the first pipeline stage.")
                inputs_embeds = self.language_model.embedding(input_ids=input_ids, position_ids=None).transpose(0, 1)
            if pixel_values is not None:
                if input_ids is None or image_grid_thw is None:
                    raise ValueError("MiniMax requires input_ids and image_grid_thw with pixel_values.")
                features = self.get_image_features(pixel_values, image_grid_thw)
                mask = input_ids == self.config.image_token_id
                torch._assert_async(
                    mask.sum() == features.shape[0], "MiniMax image feature count does not match placeholder tokens."
                )
                inputs_embeds = inputs_embeds.masked_scatter(mask.unsqueeze(-1), features.to(inputs_embeds))
            inputs_embeds = inputs_embeds.transpose(0, 1).contiguous()
        if labels is None:
            # Relax SFT consumes the batch mask when computing its external loss.
            loss_mask = None
        # Later PP stages can have only a CP-local padding mask and no global
        # sequence tensors. THD RoPE uses the packed document boundaries.
        if inputs_embeds is not None or labels is not None or position_ids is not None:
            inputs_embeds, labels, loss_mask, position_ids, attention_mask = slice_batch_for_context_parallel(
                inputs_embeds=inputs_embeds,
                labels=labels,
                loss_mask=loss_mask,
                position_ids=position_ids,
                attention_mask=attention_mask,
                packed_seq_params=packed_seq_params,
                pg_collection=groups,
            )
        if self.config.sequence_parallel:
            if inputs_embeds is not None:
                inputs_embeds = scatter_to_sequence_parallel_region(inputs_embeds, group=groups.tp)
            if padding_mask is not None:
                # Relax already sliced this mask by CP. With decoder_input or
                # on later PP stages, GPT expects the local SP shard as well.
                padding_mask = padding_mask.chunk(groups.tp.size(), dim=1)[groups.tp.rank()].contiguous()

        output = self.language_model(
            input_ids=None,
            decoder_input=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            padding_mask=padding_mask,
            labels=labels,
            inference_context=inference_context,
            runtime_gather_output=runtime_gather_output,
            packed_seq_params=packed_seq_params,
            extra_block_kwargs=extra_block_kwargs,
            inference_params=inference_params,
            loss_mask=loss_mask,
            **kwargs,
        )
        return (output, loss_mask) if loss_mask is not None else output

    def _project_vision(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        project = super()._project_vision
        if _SEGMENTED_VISION or grid_thw.size(0) == 1:
            return project(pixel_values, grid_thw)
        # ROCm's Bridge 6862ee1 mixes images. Drop this fallback when all builds accept segment_lengths.
        counts = grid_thw.prod(dim=-1).tolist()
        return torch.cat(
            [
                project(pixels, grid.unsqueeze(0))
                for pixels, grid in zip(pixel_values.split(counts), grid_thw, strict=True)
            ]
        )
