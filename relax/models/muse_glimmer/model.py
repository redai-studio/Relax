# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Relax Megatron model extensions for Muse Glimmer 1.0 and 1.5."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from megatron.bridge.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerModel as _BaseMuseGlimmerModel,
)
from megatron.bridge.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerVisionAttention as _BaseMuseGlimmerVisionAttention,
)
from megatron.bridge.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerVisionEncoderLayer as _BaseMuseGlimmerVisionEncoderLayer,
)
from megatron.bridge.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerVisionModel as _BaseMuseGlimmerVisionModel,
)
from megatron.bridge.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerVisionPatchEmbedder as _BaseMuseGlimmerVisionPatchEmbedder,
)
from megatron.bridge.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerVisionRotaryEmbedding as _BaseMuseGlimmerVisionRotaryEmbedding,
)
from megatron.bridge.models.muse_glimmer.modeling_muse_glimmer import (
    _rotate_half,
    _vision_cu_seqlens,
    _vision_position_ids,
    _vision_window_index,
    get_muse_glimmer_hybrid_stack_spec,
)
from megatron.bridge.utils.common_utils import (
    hook_hf_module_setattr_for_tp_grad_sync,
    slice_batch_for_context_parallel,
)
from megatron.core.tensor_parallel.mappings import scatter_to_sequence_parallel_region
from torch import Tensor
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from .config import MuseGlimmerModelConfig, MuseGlimmerVisionConfig


if TYPE_CHECKING:
    from megatron.core.inference.contexts import BaseInferenceContext
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.spec_utils import ModuleSpec
    from megatron.core.transformer.transformer_config import TransformerConfig

_VISION_FA_CACHE: dict[tuple[int, int], tuple[Any, bool]] = {}


def _resolve_vision_flash_attn(device: torch.device) -> tuple[Any, bool]:
    """Lazily resolve FlashAttention varlen kernel (FA3 on Hopper SM90, FA2 fallback)."""
    capability = torch.cuda.get_device_capability(device)
    cached = _VISION_FA_CACHE.get(capability)
    if cached is not None:
        return cached

    if capability == (9, 0):
        for module_name in ("flash_attn_3.flash_attn_interface", "flash_attn_interface"):
            try:
                mod = __import__(module_name, fromlist=["flash_attn_varlen_func"])
                fn = getattr(mod, "flash_attn_varlen_func", None)
                if fn is not None:
                    _VISION_FA_CACHE[capability] = (fn, True)
                    return fn, True
            except ImportError:
                continue

    try:
        from flash_attn import flash_attn_varlen_func

        _VISION_FA_CACHE[capability] = (flash_attn_varlen_func, False)
        return flash_attn_varlen_func, False
    except ImportError:
        _VISION_FA_CACHE[capability] = (None, False)
        return None, False


def bilinear_indices_and_weights(
    grid_thw: Tensor,
    side: int,
    *,
    use_ij_pos_encoding: bool = False,
) -> tuple[Tensor, Tensor]:
    """Bilinear resample of the vision position table.

    Muse Glimmer 1.0 samples the learned grid with ``indexing="xy"`` (height and
    width swapped); Muse Glimmer 1.5 sets ``use_ij_pos_encoding=True`` and uses
    ``indexing="ij"`` (canonical height, width order).
    """
    index_parts: list[list[Tensor]] = [[] for _ in range(4)]
    weight_parts: list[list[Tensor]] = [[] for _ in range(4)]
    device = grid_thw.device
    for temporal, height, width in grid_thw.tolist():
        if use_ij_pos_encoding:
            t, h, w = int(temporal), int(height), int(width)
        else:
            t, h, w = int(temporal), int(width), int(height)
        h_grid = (torch.arange(h, device=device).float() + 0.5) * (side / h) - 0.5
        w_grid = (torch.arange(w, device=device).float() + 0.5) * (side / w) - 0.5
        h_floor = torch.floor(h_grid).long()
        w_floor = torch.floor(w_grid).long()
        h_ceil = h_floor + 1
        w_ceil = w_floor + 1
        h_frac = h_grid - h_floor.float()
        w_frac = w_grid - w_floor.float()
        h_floor_valid = (h_floor >= 0) & (h_floor < side)
        h_ceil_valid = (h_ceil >= 0) & (h_ceil < side)
        w_floor_valid = (w_floor >= 0) & (w_floor < side)
        w_ceil_valid = (w_ceil >= 0) & (w_ceil < side)
        h_floor = h_floor.clamp(0, side - 1)
        h_ceil = h_ceil.clamp(0, side - 1)
        w_floor = w_floor.clamp(0, side - 1)
        w_ceil = w_ceil.clamp(0, side - 1)
        corner_indices = [
            (h_floor[:, None] * side + w_floor[None, :]).flatten(),
            (h_floor[:, None] * side + w_ceil[None, :]).flatten(),
            (h_ceil[:, None] * side + w_floor[None, :]).flatten(),
            (h_ceil[:, None] * side + w_ceil[None, :]).flatten(),
        ]
        corner_weights = [
            (
                (1 - h_frac)[:, None] * (1 - w_frac)[None, :] * (h_floor_valid[:, None] & w_floor_valid[None, :])
            ).flatten(),
            ((1 - h_frac)[:, None] * w_frac[None, :] * (h_floor_valid[:, None] & w_ceil_valid[None, :])).flatten(),
            (h_frac[:, None] * (1 - w_frac)[None, :] * (h_ceil_valid[:, None] & w_floor_valid[None, :])).flatten(),
            (h_frac[:, None] * w_frac[None, :] * (h_ceil_valid[:, None] & w_ceil_valid[None, :])).flatten(),
        ]
        for corner in range(4):
            index_parts[corner].append(corner_indices[corner].repeat(t))
            weight_parts[corner].append(corner_weights[corner].repeat(t))
    return (
        torch.stack([torch.cat(part) for part in index_parts]),
        torch.stack([torch.cat(part) for part in weight_parts]),
    )


class MuseGlimmerVisionPatchEmbedder(_BaseMuseGlimmerVisionPatchEmbedder):
    """Patch embedder honoring ``use_ij_pos_encoding`` for Muse Glimmer 1.0/1.5."""

    def __init__(self, config: MuseGlimmerVisionConfig) -> None:
        super().__init__(config)
        self.use_ij_pos_encoding = bool(getattr(config, "use_ij_pos_encoding", False))

    def forward(self, pixel_values: Tensor, grid_thw: Tensor) -> Tensor:
        embeddings = self.patch_embedding(pixel_values.to(self.patch_embedding.weight.dtype)).reshape(
            pixel_values.shape[0], -1
        )
        indices, weights = bilinear_indices_and_weights(
            grid_thw,
            self.num_grid_per_side,
            use_ij_pos_encoding=self.use_ij_pos_encoding,
        )
        indices = indices.to(embeddings.device)
        weights = weights.to(device=embeddings.device, dtype=torch.float32)
        position_embeddings = (self.position_embedding_table(indices).float() * weights[:, :, None]).sum(dim=0)
        return embeddings + position_embeddings.to(embeddings.dtype)


class MuseGlimmerVisionRotaryEmbedding(_BaseMuseGlimmerVisionRotaryEmbedding):
    """Keep 2-D vision RoPE ``inv_freq`` in exact FP32 across BF16/FP16 casts."""

    def __init__(self, config: MuseGlimmerVisionConfig) -> None:
        super().__init__(config)
        self._rotary_base = float(config.rotary_base)
        self._spatial_dim = (config.hidden_size // config.num_attention_heads) // 2

    def _recompute_inv_freq(self, device: torch.device) -> Tensor:
        return 1.0 / (
            self._rotary_base
            ** (torch.arange(0, self._spatial_dim, 2, device=device, dtype=torch.float32) / self._spatial_dim)
        )

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        result = super()._apply(fn, recurse=recurse)
        if hasattr(self, "inv_freq") and self.inv_freq is not None:
            self.inv_freq = self._recompute_inv_freq(self.inv_freq.device)
        return result


class MuseGlimmerVisionAttention(_BaseMuseGlimmerVisionAttention):
    """Accelerated packed vision attention with exact fallback."""

    def forward(
        self,
        hidden_states: Tensor,
        cu_seqlens: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        max_seqlen: int | None = None,
    ) -> Tensor:
        sequence_length = hidden_states.shape[0]
        query = self.q_proj(hidden_states).reshape(sequence_length, self.num_heads, self.head_dim)
        key = self.k_proj(hidden_states).reshape(sequence_length, self.num_heads, self.head_dim)
        value = self.v_proj(hidden_states).reshape(sequence_length, self.num_heads, self.head_dim)
        cosine, sine = position_embeddings
        query_dtype, key_dtype = query.dtype, key.dtype
        cosine = cosine[:, None, :].float()
        sine = sine[:, None, :].float()
        query = ((query.float() * cosine) + (_rotate_half(query.float()) * sine)).to(query_dtype)
        key = ((key.float() * cosine) + (_rotate_half(key.float()) * sine)).to(key_dtype)

        if query.device.type == "cuda" and query.dtype in (torch.bfloat16, torch.float16):
            fa_fn, is_v3 = _resolve_vision_flash_attn(query.device)
            if fa_fn is not None:
                if max_seqlen is None:
                    cu_cpu = cu_seqlens.detach().cpu() if cu_seqlens.device.type == "cuda" else cu_seqlens
                    max_seqlen = int((cu_cpu[1:] - cu_cpu[:-1]).max().item())
                cu = (
                    cu_seqlens
                    if cu_seqlens.device == query.device and cu_seqlens.dtype == torch.int32
                    else cu_seqlens.to(device=query.device, dtype=torch.int32)
                )
                if is_v3:
                    attn_out = fa_fn(
                        query,
                        key,
                        value,
                        cu,
                        cu,
                        max_seqlen,
                        max_seqlen,
                        softmax_scale=self.scaling,
                        causal=False,
                    )
                    if isinstance(attn_out, tuple):
                        attn_out = attn_out[0]
                else:
                    attn_out = fa_fn(
                        query,
                        key,
                        value,
                        cu_seqlens_q=cu,
                        cu_seqlens_k=cu,
                        max_seqlen_q=max_seqlen,
                        max_seqlen_k=max_seqlen,
                        dropout_p=0.0,
                        softmax_scale=self.scaling,
                        causal=False,
                    )
                return self.proj(attn_out.reshape(sequence_length, -1))

        if query.device.type == "npu" and query.dtype in (torch.bfloat16, torch.float16):
            try:
                import torch_npu
            except ImportError:
                pass
            else:
                cu = cu_seqlens.detach().cpu().to(dtype=torch.int32)
                actual_seqlens = cu[1:].tolist()
                attn_out = torch_npu.npu_fusion_attention(
                    query,
                    key,
                    value,
                    self.num_heads,
                    "TND",
                    scale=self.scaling,
                    keep_prob=1.0,
                    pre_tockens=2147483647,
                    next_tockens=2147483647,
                    actual_seq_qlen=actual_seqlens,
                    actual_seq_kvlen=actual_seqlens,
                    sparse_mode=0,
                )[0]
                return self.proj(attn_out.reshape(sequence_length, -1))

        outputs = []
        boundaries = cu_seqlens.tolist()
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            q = query[start:end].transpose(0, 1).unsqueeze(0)
            k = key[start:end].transpose(0, 1).unsqueeze(0)
            v = value[start:end].transpose(0, 1).unsqueeze(0)
            attention_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scaling
            attention_weights = F.softmax(attention_weights, dim=-1, dtype=torch.float32).to(q.dtype)
            output = torch.matmul(attention_weights, v)
            outputs.append(output.squeeze(0).transpose(0, 1))
        return self.proj(torch.cat(outputs, dim=0).reshape(sequence_length, -1))


class MuseGlimmerVisionEncoderLayer(_BaseMuseGlimmerVisionEncoderLayer):
    """Vision encoder layer forwarding precomputed ``max_seqlen`` into FlashAttention."""

    def forward(
        self,
        hidden_states: Tensor,
        cu_seqlens: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        max_seqlen: int | None = None,
    ) -> Tensor:
        if isinstance(self.attn, MuseGlimmerVisionAttention):
            attn_out = self.attn(self.norm1(hidden_states), cu_seqlens, position_embeddings, max_seqlen=max_seqlen)
        else:
            attn_out = self.attn(self.norm1(hidden_states), cu_seqlens, position_embeddings)
        hidden_states = hidden_states + attn_out
        return hidden_states + self.mlp(self.norm2(hidden_states))


class MuseGlimmerVisionModel(_BaseMuseGlimmerVisionModel):
    """Muse vision tower with 1.5 ij-pos, FP32 RoPE, and accelerated packed attention."""

    def __init__(
        self,
        config: MuseGlimmerVisionConfig,
        transformer_config: TransformerConfig,
        *,
        recompute_layers: bool = False,
    ) -> None:
        super().__init__(config, transformer_config, recompute_layers=recompute_layers)
        self.patch_embedder = MuseGlimmerVisionPatchEmbedder(config)
        self.rotary_emb = MuseGlimmerVisionRotaryEmbedding(config)
        for idx, layer in enumerate(self.layers):
            if isinstance(layer, _BaseMuseGlimmerVisionEncoderLayer):
                layer.__class__ = MuseGlimmerVisionEncoderLayer
                layer.attn = MuseGlimmerVisionAttention(config)

    def _forward_chunk(
        self,
        pixel_values: Tensor,
        grid_thw: Tensor,
    ) -> Tensor:
        grid_thw_cpu = grid_thw.detach().cpu()
        full_cu_seqlens_cpu = _vision_cu_seqlens(grid_thw_cpu)
        window_index, window_cu_seqlens_cpu = _vision_window_index(
            grid_thw_cpu,
            window_size=self.config.pos_emb_height,
        )
        full_max_seqlen = int((full_cu_seqlens_cpu[1:] - full_cu_seqlens_cpu[:-1]).max().item())
        window_max_seqlen = int((window_cu_seqlens_cpu[1:] - window_cu_seqlens_cpu[:-1]).max().item())

        hidden_states = self.ln_pre(self.patch_embedder(pixel_values, grid_thw))
        window_index_dev = window_index.to(device=hidden_states.device)
        seqlen_device = torch.device("cpu") if hidden_states.device.type == "npu" else hidden_states.device
        full_cu_seqlens = full_cu_seqlens_cpu.to(device=seqlen_device, dtype=torch.int32)
        window_cu_seqlens = window_cu_seqlens_cpu.to(device=seqlen_device, dtype=torch.int32)

        hidden_states = hidden_states[window_index_dev]
        position_ids = _vision_position_ids(grid_thw_cpu)[window_index].to(device=hidden_states.device)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer_type, layer in zip(self.config.layer_types, self.layers):
            if layer_type == "full_attention":
                cu_seqlens, max_seqlen = full_cu_seqlens, full_max_seqlen
            else:
                cu_seqlens, max_seqlen = window_cu_seqlens, window_max_seqlen
            if self.recompute_layers and self.training:
                hidden_states = torch_checkpoint(
                    layer,
                    hidden_states,
                    cu_seqlens,
                    position_embeddings,
                    max_seqlen,
                    use_reentrant=False,
                )
            else:
                hidden_states = layer(hidden_states, cu_seqlens, position_embeddings, max_seqlen)
        hidden_states = hidden_states[torch.argsort(window_index_dev)]
        hidden_states = self.ln_post(hidden_states)
        return self._pixel_shuffle(hidden_states, grid_thw_cpu)

    def forward(
        self,
        pixel_values: Tensor,
        grid_thw: Tensor,
    ) -> Tensor:
        return self._forward_chunk(pixel_values, grid_thw)


class MuseGlimmerModel(_BaseMuseGlimmerModel):
    """Relax wrapper over Megatron-Bridge's MuseGlimmerModel.

    Declares ``uses_unsplit_forward = True`` so Relax passes unsplit global tokens
    and THD ``vlm_packed_seq_params``, lets the model scatter vision embeddings
    before CP/SP slicing, and always returns pure logits when ``labels is None``.
    """

    uses_unsplit_forward: bool = True

    def __init__(
        self,
        config: MuseGlimmerModelConfig,
        hybrid_stack_spec: ModuleSpec,
        vocab_size: int,
        pg_collection: ProcessGroupCollection,
        *,
        pre_process: bool,
        post_process: bool,
        vp_stage: int | None,
    ) -> None:
        super().__init__(
            config,
            hybrid_stack_spec,
            vocab_size,
            pg_collection,
            pre_process=pre_process,
            post_process=post_process,
            vp_stage=vp_stage,
        )
        # Expose vision_config on self.config so save_hf_model recognizes the built-in vision tower.
        self.config.vision_config = config.vision
        if pre_process:
            self.vision_tower = MuseGlimmerVisionModel(
                config.vision,
                config.transformer,
                recompute_layers=config.recompute_vision_layers,
            )
            self.vision_tower.to(dtype=config.transformer.params_dtype)
            # Keep RoPE inv_freq in FP32 after BF16 cast.
            if self.vision_tower.rotary_emb.inv_freq.dtype != torch.float32:
                self.vision_tower.rotary_emb.inv_freq = self.vision_tower.rotary_emb.inv_freq.float()
            hook_hf_module_setattr_for_tp_grad_sync(self.vision_tower)
            self.freeze(
                freeze_language_model=config.freeze_language_model,
                freeze_vision_model=config.freeze_vision_model,
                freeze_vision_projection=config.freeze_vision_projection,
            )

    def _vision_features(
        self,
        pixel_values: Tensor,
        grid_thw: Tensor,
    ) -> Tensor:
        if self.model_config.freeze_vision_model:
            with torch.no_grad():
                features = self.vision_tower(pixel_values, grid_thw)
        else:
            features = self.vision_tower(pixel_values, grid_thw)
        features = self.vision_projection(self.vision_adapter(features))
        return F.rms_norm(
            features,
            (features.shape[-1],),
            eps=self.config.layernorm_epsilon,
        )

    def forward(
        self,
        input_ids: Tensor | None = None,
        position_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        inputs_embeds: Tensor | None = None,
        pixel_values: Tensor | None = None,
        image_grid_thw: Tensor | None = None,
        pixel_values_videos: Tensor | None = None,
        video_grid_thw: Tensor | None = None,
        labels: Tensor | None = None,
        inference_context: BaseInferenceContext | None = None,
        runtime_gather_output: bool | None = None,
        packed_seq_params: PackedSeqParams | None = None,
        *,
        inference_params: BaseInferenceContext | None = None,
        loss_mask: Tensor | None = None,
        padding_mask: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if self.pre_process:
            if inputs_embeds is None:
                if input_ids is None:
                    raise ValueError("input_ids is required when inputs_embeds is not supplied.")
                multimodal_mask = (input_ids == self.model_config.image_token_id) | (
                    input_ids == self.model_config.video_token_id
                )
                llm_input_ids = input_ids.masked_fill(multimodal_mask, 0)
                inputs_embeds = self.embedding(input_ids=llm_input_ids, position_ids=None)
                inputs_embeds = F.rms_norm(
                    inputs_embeds,
                    (inputs_embeds.shape[-1],),
                    eps=self.config.layernorm_epsilon,
                )
                inputs_embeds = inputs_embeds.transpose(0, 1).contiguous()
            if pixel_values is not None:
                if image_grid_thw is None or input_ids is None:
                    raise ValueError("image_grid_thw and input_ids are required with pixel_values.")
                inputs_embeds = self._scatter_features(
                    inputs_embeds,
                    input_ids,
                    self._vision_features(pixel_values, image_grid_thw),
                    self.model_config.image_token_id,
                )
            if pixel_values_videos is not None:
                if video_grid_thw is None or input_ids is None:
                    raise ValueError("video_grid_thw and input_ids are required with pixel_values_videos.")
                inputs_embeds = self._scatter_features(
                    inputs_embeds,
                    input_ids,
                    self._vision_features(pixel_values_videos, video_grid_thw),
                    self.model_config.video_token_id,
                )
            inputs_embeds = inputs_embeds.transpose(0, 1).contiguous()

        # Relax computes loss outside the model from returned logits (labels=None).
        effective_loss_mask = loss_mask if labels is not None else None

        # Later PP stages can have only a CP-local padding_mask and no global
        # sequence tensors; skip THD CP slicing when nothing needs slicing.
        if inputs_embeds is not None or labels is not None or position_ids is not None:
            inputs_embeds, labels, effective_loss_mask, position_ids, attention_mask = (
                slice_batch_for_context_parallel(
                    inputs_embeds=inputs_embeds,
                    labels=labels,
                    loss_mask=effective_loss_mask,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    packed_seq_params=packed_seq_params,
                    pg_collection=self.pg_collection,
                )
            )
        if self.config.sequence_parallel:
            if inputs_embeds is not None:
                inputs_embeds = scatter_to_sequence_parallel_region(inputs_embeds, group=self.pg_collection.tp)
            if padding_mask is not None:
                # Relax already sliced padding_mask by CP; shard along TP for SP.
                tp_size = self.pg_collection.tp.size()
                tp_rank = self.pg_collection.tp.rank()
                padding_mask = padding_mask.chunk(tp_size, dim=1)[tp_rank].contiguous()

        output = super(_BaseMuseGlimmerModel, self).forward(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            decoder_input=inputs_embeds,
            labels=labels,
            inference_context=inference_context,
            runtime_gather_output=runtime_gather_output,
            packed_seq_params=packed_seq_params,
            inference_params=inference_params,
            loss_mask=effective_loss_mask,
            padding_mask=padding_mask,
        )
        if effective_loss_mask is not None:
            return output, effective_loss_mask
        return output


__all__ = [
    "MuseGlimmerModel",
    "MuseGlimmerVisionAttention",
    "MuseGlimmerVisionModel",
    "MuseGlimmerVisionPatchEmbedder",
    "MuseGlimmerVisionRotaryEmbedding",
    "bilinear_indices_and_weights",
    "get_muse_glimmer_hybrid_stack_spec",
]
