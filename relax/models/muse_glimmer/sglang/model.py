# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Temporary SGLang v1.0.0 external model overrides for Muse-Glimmer 1.5.

Delete together with ``relax/models/muse_glimmer/sglang/`` once upstream SGLang
includes native Muse-Glimmer 1.5 support (see package docstring).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, List, Optional, Tuple

import torch
from sglang.srt.layers.attention.vision import prepare_vision_attention_metadata
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.managers.mm_utils import general_mm_embed_routine
from sglang.srt.models.muse_glimmer import (
    MuseGlimmerForCausalLM as _UpstreamMuseGlimmerForCausalLM,
)
from sglang.srt.models.muse_glimmer import (
    MuseGlimmerForConditionalGeneration as _UpstreamMuseGlimmerForConditionalGeneration,
)
from sglang.srt.models.muse_glimmer import (
    MuseGlimmerVisionAdapter as _UpstreamMuseGlimmerVisionAdapter,
)
from sglang.srt.models.muse_glimmer import (
    MuseGlimmerVisionModel as _UpstreamMuseGlimmerVisionModel,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_cpu
from transformers.vision_utils import (
    get_vision_cu_seqlens,
    get_vision_position_ids,
    get_vision_window_index,
)


if TYPE_CHECKING:
    from sglang.srt.layers.quantization.base_config import QuantizationConfig
    from sglang.srt.managers.req_types import MultimodalDataItem
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from torch import nn


def _muse_glimmer_bilinear_pos_embed_lookup(
    grid_thw: torch.Tensor,
    num_grid_per_side: int,
    use_ij_pos_encoding: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bilinear resample of the position-embedding grid; returns ``(indices, weights)``."""
    side = num_grid_per_side
    device = grid_thw.device
    idx_parts: List[List[torch.Tensor]] = [[] for _ in range(4)]
    weight_parts: List[List[torch.Tensor]] = [[] for _ in range(4)]

    for t, h, w in grid_thw.tolist():
        # 1.0 samples with `indexing="xy"` (H/W swapped); 1.5 (`use_ij_pos_encoding=True`) uses `"ij"`.
        if use_ij_pos_encoding:
            t, h, w = int(t), int(h), int(w)
        else:
            t, h, w = int(t), int(w), int(h)
        h_grid = (torch.arange(h, device=device).float() + 0.5) * (side / h) - 0.5
        w_grid = (torch.arange(w, device=device).float() + 0.5) * (side / w) - 0.5

        h_floor = torch.floor(h_grid).long().clamp(0, side - 1)
        w_floor = torch.floor(w_grid).long().clamp(0, side - 1)
        h_ceil = (h_floor + 1).clamp(max=side - 1)
        w_ceil = (w_floor + 1).clamp(max=side - 1)

        dh = (h_grid - h_floor.float()).clamp(0.0, 1.0)
        dw = (w_grid - w_floor.float()).clamp(0.0, 1.0)

        h0 = h_floor[:, None] * side
        h1 = h_ceil[:, None] * side
        w0 = w_floor[None, :]
        w1 = w_ceil[None, :]
        dh_col = dh[:, None]
        dw_row = dw[None, :]

        corners = (
            (h0 + w0, (1.0 - dh_col) * (1.0 - dw_row)),
            (h0 + w1, (1.0 - dh_col) * dw_row),
            (h1 + w0, dh_col * (1.0 - dw_row)),
            (h1 + w1, dh_col * dw_row),
        )
        for slot, (idx_2d, weight_2d) in enumerate(corners):
            idx_parts[slot].append(idx_2d.reshape(-1).repeat(t))
            weight_parts[slot].append(weight_2d.reshape(-1).repeat(t))

    indices = torch.stack([torch.cat(part) for part in idx_parts], dim=0)
    weights = torch.stack([torch.cat(part) for part in weight_parts], dim=0)
    return indices, weights


def _invert_permutation(perm: torch.Tensor) -> torch.Tensor:
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel(), device=perm.device, dtype=perm.dtype)
    return inv


class _MuseGlimmerVisionModel(_UpstreamMuseGlimmerVisionModel):
    """Muse-Glimmer 1.5 vision tower with ``ij`` pos emb, CPU ``max_seqlen``, and 16K chunking."""

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self.use_ij_pos_encoding = bool(getattr(config, "use_ij_pos_encoding", False))

    def _embed_patches(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        embeddings, _ = self.patch_embedder.patch_embedding(pixel_values)
        indices, weights = _muse_glimmer_bilinear_pos_embed_lookup(
            grid_thw,
            self.patch_embedder.num_grid_per_side,
            use_ij_pos_encoding=self.use_ij_pos_encoding,
        )
        indices = indices.to(embeddings.device)
        weights = weights.to(device=embeddings.device, dtype=torch.float32)
        pos_embeds = (self.patch_embedder.position_embedding_table(indices).float() * weights[:, :, None]).sum(0)
        return embeddings + pos_embeds.to(embeddings.dtype)

    def _forward_chunk(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)
        hidden_states = self._embed_patches(pixel_values, grid_thw)
        hidden_states = self.ln_pre(hidden_states)

        cu_seqlens_cpu = get_vision_cu_seqlens(grid_thw)
        cu_seqlens = cu_seqlens_cpu.to(self.device)
        window_index, cu_window_seqlens_cpu = get_vision_window_index(
            grid_thw,
            spatial_merge_size=1,
            window_size=self.window_size,
            patch_size=self.patch_size,
        )
        window_index = window_index.to(self.device)
        cu_window_seqlens = cu_window_seqlens_cpu.to(self.device)

        position_ids = get_vision_position_ids(grid_thw, spatial_merge_size=1)
        position_ids = (position_ids.flip(-1) + 1).to(self.device)

        hidden_states = hidden_states[window_index]
        cos, sin = self.rotary_emb(position_ids[window_index])
        position_embeddings = (cos.to(self.dtype), sin.to(self.dtype))

        full_max_seqlen = int((cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]).max().item())
        win_max_seqlen = int((cu_window_seqlens_cpu[1:] - cu_window_seqlens_cpu[:-1]).max().item())
        metadata_by_type = {
            "full_attention": prepare_vision_attention_metadata(
                cu_seqlens,
                device=self.device,
                max_seqlen=full_max_seqlen,
            ),
            "window_attention": prepare_vision_attention_metadata(
                cu_window_seqlens,
                device=self.device,
                max_seqlen=win_max_seqlen,
            ),
        }
        cu_seqlens_by_type = {
            "full_attention": cu_seqlens,
            "window_attention": cu_window_seqlens,
        }

        hidden_states = hidden_states.unsqueeze(0)
        for i, layer in enumerate(self.layers):
            attention_type = self.attention_types[i]
            hidden_states = layer(
                hidden_states,
                cu_seqlens=cu_seqlens_by_type[attention_type],
                position_embeddings=position_embeddings,
                forward_metadata=metadata_by_type[attention_type],
            )
        hidden_states = hidden_states.squeeze(0)

        hidden_states = hidden_states[_invert_permutation(window_index)]
        hidden_states = self.ln_post(hidden_states)
        return self.pixel_shuffle(hidden_states, grid_thw)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        max_patches_per_chunk = 16384
        total_patches = int(pixel_values.shape[0])
        if total_patches <= max_patches_per_chunk:
            return self._forward_chunk(pixel_values, grid_thw)

        # Each temporal group attends only to itself; chunk along temporal-group
        # boundaries to bound peak VRAM on long videos without altering math.
        outputs = []
        offset = 0
        for t, h, w in grid_thw.tolist():
            t, h, w = int(t), int(h), int(w)
            patches_per_group = h * w
            groups_per_chunk = max(1, max_patches_per_chunk // patches_per_group)
            rem = t
            while rem > 0:
                g = min(rem, groups_per_chunk)
                n = g * patches_per_group
                chunk_grid = torch.tensor([[g, h, w]], dtype=grid_thw.dtype)
                outputs.append(self._forward_chunk(pixel_values[offset : offset + n], chunk_grid))
                offset += n
                rem -= g
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)


class _MuseGlimmerVisionAdapter(_UpstreamMuseGlimmerVisionAdapter):
    """Vision adapter with unquantized TP divisibility guard."""

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        tp_size = get_parallel().tp_size
        if not is_cpu() and quant_config is None and config.projector_hidden_size % tp_size != 0:
            raise ValueError(
                f"MuseGlimmerVisionAdapter requires projector_hidden_size "
                f"({config.projector_hidden_size}) to be divisible by tp_size "
                f"({tp_size}) in unquantized mode."
            )
        super().__init__(config, quant_config=quant_config, prefix=prefix)


class _MuseGlimmerTextEmbedNorm:
    """Callable embedding view applying Muse ``embed_norm`` before vision scatter."""

    def __init__(self, embed_tokens: nn.Module, embed_norm: Optional[nn.Module]) -> None:
        self._embed_tokens = embed_tokens
        self._embed_norm = embed_norm
        self.num_embeddings = embed_tokens.num_embeddings

    @property
    def weight(self) -> torch.Tensor:
        return self._embed_tokens.weight

    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self._embed_tokens(input_ids)
        return self._embed_norm(out) if self._embed_norm is not None else out


class _MuseGlimmerEmbedRoutineLM:
    """Plain-Python LM view for ``general_mm_embed_routine`` (not an ``nn.Module``).

    Applies ``embed_norm`` strictly to text embeddings prior to vision feature
    scatter and skips re-applying ``embed_norm`` when ``input_embeds`` is
    already supplied.
    """

    def __init__(self, model) -> None:
        self._model = model

    def get_input_embeddings(self) -> _MuseGlimmerTextEmbedNorm:
        return _MuseGlimmerTextEmbedNorm(self._model.embed_tokens, self._model.embed_norm)

    def __getattr__(self, name: str):
        return getattr(self._model, name)

    def __call__(
        self,
        input_ids: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
        forward_batch: Optional[ForwardBatch] = None,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if input_embeds is None:
            return self._model(input_ids, positions, forward_batch, input_embeds=None)
        hidden_states = input_embeds
        aux_hidden_states = []
        layers_to_capture = getattr(self._model, "layers_to_capture", ())
        for i, layer in enumerate(self._model.layers):
            if i in layers_to_capture:
                aux_hidden_states.append(hidden_states)
            hidden_states = layer(positions, hidden_states, forward_batch)
        hidden_states = self._model.norm(hidden_states)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


class _MuseGlimmerWeightRestoreMixin:
    """Restore ``has_weight=False`` RMSNorm unit scales after ``torch_memory_saver`` resume."""

    def _restore_weightless_norms(self) -> None:
        for mod in self.modules():
            if isinstance(mod, RMSNorm) and not getattr(mod, "has_weight", True):
                weight = getattr(mod, "weight", None)
                if isinstance(weight, torch.Tensor):
                    weight.fill_(1.0)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        result = super().load_weights(weights)
        self._restore_weightless_norms()
        return result


class MuseGlimmerForCausalLM(_MuseGlimmerWeightRestoreMixin, _UpstreamMuseGlimmerForCausalLM):
    """Temporary SGLang v1.0.0 override for Muse-Glimmer causal LM."""


class MuseGlimmerForConditionalGeneration(
    _MuseGlimmerWeightRestoreMixin,
    _UpstreamMuseGlimmerForConditionalGeneration,
):
    """Temporary SGLang v1.0.0 override for Muse-Glimmer 1.5 multimodal VLM."""

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        # Call CausalLM init directly to avoid constructing the upstream 50-layer ViT twice.
        _UpstreamMuseGlimmerForCausalLM.__init__(self, config, quant_config=quant_config, prefix=prefix)
        self.language_model_only = bool(config.language_model_only)
        self._mm_lm_view = _MuseGlimmerEmbedRoutineLM(self.model)
        if self.language_model_only:
            self.builds_vision_tower = False
            self.vision_tower = None
            self.vision_adapter = None
            self.vision_projection = None
            self.perception_emb_norm = None
            return
        if config.vision_config is None:
            raise ValueError(
                "MuseGlimmerForConditionalGeneration needs a vision_config; a checkpoint "
                "with no vision tower should declare MuseGlimmerForCausalLM instead."
            )
        self.vision_tower = _MuseGlimmerVisionModel(
            config.vision_config,
            quant_config=quant_config,
            prefix=add_prefix("vision_tower", prefix),
        )
        self.vision_adapter = _MuseGlimmerVisionAdapter(
            config,
            quant_config=quant_config,
            prefix=add_prefix("vision_adapter", prefix),
        )
        self.vision_projection = ReplicatedLinear(
            config.projector_hidden_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("vision_projection", prefix),
        )
        self.perception_emb_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, has_weight=False)

    def get_video_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        pixel_values = torch.cat([item.feature for item in items], dim=0)
        video_grid_thw = torch.cat([item.video_grid_thw for item in items], dim=0).cpu()
        assert pixel_values.dim() == 2, pixel_values.dim()
        assert video_grid_thw.dim() == 2, video_grid_thw.dim()

        features = self.vision_tower(pixel_values, video_grid_thw)
        features = self.vision_adapter(features)
        features, _ = self.vision_projection(features)
        return self.perception_emb_norm(features)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ):
        if self.language_model_only:
            if input_embeds is None:
                input_embeds = self.get_input_embeddings()(input_ids)
                if forward_batch.input_embeds is not None:
                    forward_batch.input_embeds.copy_(input_embeds)
                    input_embeds = forward_batch.input_embeds
            hidden_states = self.model(None, positions, forward_batch, input_embeds)
        else:
            hidden_states = general_mm_embed_routine(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=self._mm_lm_view,
                multimodal_model=self,
                positions=positions,
            )

        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states

        return self.logits_processor(input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states)


EntryClass = [MuseGlimmerForConditionalGeneration, MuseGlimmerForCausalLM]
