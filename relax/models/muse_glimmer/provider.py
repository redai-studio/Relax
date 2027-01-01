# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Relax ModelProvider adapter for Megatron-Bridge's builder-backed Muse Glimmer."""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from megatron.bridge.models.model_provider import ModelProviderMixin
from megatron.bridge.models.muse_glimmer.muse_glimmer_config import MuseGlimmerTransformerConfig
from megatron.core.pipeline_parallel.utils import is_pp_first_stage, is_pp_last_stage
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.training.vocab_utils import calculate_padded_vocab_size

from .config import MuseGlimmerModelConfig, MuseGlimmerVisionConfig
from .model import MuseGlimmerModel, get_muse_glimmer_hybrid_stack_spec


if TYPE_CHECKING:
    from argparse import Namespace


_MUSE_ARCHITECTURE_KEYS: tuple[str, ...] = (
    "num_layers",
    "hidden_size",
    "ffn_hidden_size",
    "num_attention_heads",
    "num_query_groups",
    "kv_channels",
    "normalization",
    "layernorm_epsilon",
    "layernorm_zero_centered_gamma",
    "gated_linear_unit",
    "activation_func",
    "add_bias_linear",
    "add_qkv_bias",
    "qk_layernorm",
    "attention_output_gate",
    "softmax_scale",
    "window_size",
    "window_attn_skip_freq",
    "no_rope_freq",
    "rotary_base",
    "rotary_percent",
    "position_embedding_type",
    "post_norm_epsilon",
    "output_multiplier",
    "final_logit_softcapping",
    "share_embeddings_and_output_weights",
    "vocab_size",
)


def _format_hybrid_pp_pattern(
    raw_pattern: str,
    pp_size: int,
    first_stage_layers: int | None,
    last_stage_layers: int | None,
) -> str:
    """Insert explicit ``|`` pipeline stage boundaries into a Muse hybrid pattern."""
    if pp_size <= 1 or "|" in raw_pattern:
        return raw_pattern
    total = len(raw_pattern)
    if first_stage_layers is None and last_stage_layers is None:
        if total % pp_size != 0:
            raise ValueError(
                f"num_layers={total} is not evenly divisible by PP={pp_size}; "
                "set --decoder-first-pipeline-num-layers / --decoder-last-pipeline-num-layers."
            )
        per = total // pp_size
        counts = [per] * pp_size
    else:
        first = int(first_stage_layers) if first_stage_layers is not None else None
        last = int(last_stage_layers) if last_stage_layers is not None else None
        if pp_size == 2:
            if first is not None and last is not None:
                counts = [first, last]
            elif first is not None:
                counts = [first, total - first]
            else:
                counts = [total - last, last]
        else:
            middle_stages = pp_size - (1 if first is not None else 0) - (1 if last is not None else 0)
            rem = total - (first or 0) - (last or 0)
            if rem <= 0 or middle_stages <= 0 or rem % middle_stages != 0:
                raise ValueError(
                    f"Cannot partition {total} layers across PP={pp_size} with first={first}, last={last}."
                )
            mid = [rem // middle_stages] * middle_stages
            counts = ([first] if first is not None else []) + mid + ([last] if last is not None else [])
    if sum(counts) != total or any(c <= 0 for c in counts):
        raise ValueError(f"Invalid PP stage layer counts {counts} for total={total}.")
    parts = []
    pos = 0
    for c in counts:
        parts.append(raw_pattern[pos : pos + c])
        pos += c
    return "|".join(parts)


@dataclass
class MuseGlimmerModelProvider(ModelProviderMixin[MuseGlimmerModel], MuseGlimmerTransformerConfig):
    """Provider interface bridging Relax's Megatron backend to MuseGlimmerModel."""

    # Architecture / multimodal fields (carried from MuseGlimmerModelConfig)
    vocab_size: int = 202_048
    should_pad_vocab: bool = False
    make_vocab_size_divisible_by: int = 128
    seq_length: int = 1_048_576
    parallel_output: bool = True
    share_embeddings_and_output_weights: bool = False
    hybrid_layer_pattern: str = "*" * 52
    position_embedding_type: str = "rope"
    rotary_percent: float = 1.0
    rotary_base: float = 500_000.0
    seq_len_interpolation_factor: float | None = None
    fp16_lm_cross_entropy: bool = False
    scatter_embedding_sequence_parallel: bool = False

    vision: MuseGlimmerVisionConfig = field(default_factory=MuseGlimmerVisionConfig)
    image_token_id: int = 200_092
    video_token_id: int = 200_091
    bos_token_id: int | None = 200_000
    eos_token_id: int | list[int] | None = 200_001
    pad_token_id: int | None = 200_018
    vision_output_size: int = 6_144
    projector_hidden_size: int = 4_096
    projector_hidden_activation: str = "gelu"

    freeze_language_model: bool = False
    freeze_vision_model: bool = False
    freeze_vision_projection: bool = False
    recompute_vision_layers: bool = False

    # Relax provider hooks
    relax_is_multimodal: bool = True
    relax_architecture_keys: tuple[str, ...] = _MUSE_ARCHITECTURE_KEYS

    @property
    def vision_config(self) -> MuseGlimmerVisionConfig:
        return self.vision

    @classmethod
    def from_model_config(cls, model_config: MuseGlimmerModelConfig) -> MuseGlimmerModelProvider:
        transformer_fields = {f.name for f in dataclasses.fields(MuseGlimmerTransformerConfig) if f.init}
        kwargs: dict[str, Any] = {
            name: getattr(model_config.transformer, name)
            for name in transformer_fields
            if hasattr(model_config.transformer, name)
        }
        kwargs.update(
            vocab_size=int(model_config.vocab_size),
            should_pad_vocab=bool(model_config.should_pad_vocab),
            make_vocab_size_divisible_by=int(model_config.make_vocab_size_divisible_by),
            seq_length=int(model_config.seq_length),
            parallel_output=bool(model_config.parallel_output),
            share_embeddings_and_output_weights=bool(model_config.share_embeddings_and_output_weights),
            hybrid_layer_pattern=str(model_config.hybrid_layer_pattern),
            position_embedding_type=str(model_config.position_embedding_type),
            rotary_percent=float(model_config.rotary_percent),
            rotary_base=float(model_config.rotary_base),
            seq_len_interpolation_factor=model_config.seq_len_interpolation_factor,
            fp16_lm_cross_entropy=bool(model_config.fp16_lm_cross_entropy),
            scatter_embedding_sequence_parallel=False,
            vision=model_config.vision,
            image_token_id=int(model_config.image_token_id),
            video_token_id=int(model_config.video_token_id),
            bos_token_id=model_config.bos_token_id,
            eos_token_id=model_config.eos_token_id,
            pad_token_id=model_config.pad_token_id,
            vision_output_size=int(model_config.vision_output_size),
            projector_hidden_size=int(model_config.projector_hidden_size),
            projector_hidden_activation=str(model_config.projector_hidden_activation),
            freeze_language_model=bool(model_config.freeze_language_model),
            freeze_vision_model=bool(model_config.freeze_vision_model),
            freeze_vision_projection=bool(model_config.freeze_vision_projection),
            recompute_vision_layers=bool(model_config.recompute_vision_layers),
        )
        if kwargs.get("linear_cp_mode") is None:
            kwargs["linear_cp_mode"] = "headwise"
        return cls(**kwargs)

    def to_model_config(self) -> MuseGlimmerModelConfig:
        transformer_fields = {f.name for f in dataclasses.fields(MuseGlimmerTransformerConfig) if f.init}
        transformer_kwargs = {name: getattr(self, name) for name in transformer_fields if hasattr(self, name)}
        if transformer_kwargs.get("pipeline_dtype") is None:
            transformer_kwargs["pipeline_dtype"] = self.params_dtype
        pp_size = int(transformer_kwargs.get("pipeline_model_parallel_size", 1) or 1)
        first_stage = transformer_kwargs.get("num_layers_in_first_pipeline_stage")
        last_stage = transformer_kwargs.get("num_layers_in_last_pipeline_stage")
        resolved_pattern = _format_hybrid_pp_pattern(
            self.hybrid_layer_pattern,
            pp_size,
            first_stage,
            last_stage,
        )
        if pp_size > 1 and "|" in resolved_pattern:
            # HybridModel uses explicit '|' separators in hybrid_layer_pattern; clear uneven scalar flags
            # to avoid MCore conflicts during TransformerConfig validation.
            transformer_kwargs["num_layers_in_first_pipeline_stage"] = None
            transformer_kwargs["num_layers_in_last_pipeline_stage"] = None
        transformer = MuseGlimmerTransformerConfig(**transformer_kwargs)
        # Preserve dynamic runtime attributes attached to the provider (e.g. NPU args
        # mounted by model_provider.py) without deepcopying or leaking provider-only fields.
        provider_fields = {f.name for f in dataclasses.fields(type(self))}
        for key, value in vars(self).items():
            if not key.startswith("_") and key not in provider_fields and not hasattr(transformer, key):
                setattr(transformer, key, value)
        from megatron.core.utils import init_method_normal, scaled_init_method_normal

        if transformer.init_method is None:
            transformer.init_method = self.init_method or init_method_normal(transformer.init_method_std)
        if transformer.embedding_init_method is None:
            transformer.embedding_init_method = transformer.init_method
        if transformer.output_layer_init_method is None:
            transformer.output_layer_init_method = self.output_layer_init_method or scaled_init_method_normal(
                transformer.init_method_std, transformer.num_layers
            )
        transformer.finalize()
        return MuseGlimmerModelConfig(
            transformer=transformer,
            vocab_size=self.vocab_size,
            make_vocab_size_divisible_by=self.make_vocab_size_divisible_by,
            should_pad_vocab=self.should_pad_vocab,
            seq_length=self.seq_length,
            parallel_output=self.parallel_output,
            share_embeddings_and_output_weights=self.share_embeddings_and_output_weights,
            hybrid_layer_pattern=resolved_pattern,
            position_embedding_type=self.position_embedding_type,
            rotary_percent=self.rotary_percent,
            rotary_base=self.rotary_base,
            seq_len_interpolation_factor=self.seq_len_interpolation_factor,
            fp16_lm_cross_entropy=self.fp16_lm_cross_entropy,
            vision=self.vision,
            image_token_id=self.image_token_id,
            video_token_id=self.video_token_id,
            bos_token_id=self.bos_token_id,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
            vision_output_size=self.vision_output_size,
            projector_hidden_size=self.projector_hidden_size,
            projector_hidden_activation=self.projector_hidden_activation,
            freeze_language_model=self.freeze_language_model,
            freeze_vision_model=self.freeze_vision_model,
            freeze_vision_projection=self.freeze_vision_projection,
            recompute_vision_layers=self.recompute_vision_layers,
        )

    def configure_runtime(self, args: Namespace) -> None:
        pattern = getattr(args, "hybrid_layer_pattern", None)
        if pattern and "|" in pattern and getattr(args, "loss_type", None) == "sft":
            pp_size = self.pipeline_model_parallel_size
            vp_size = self.virtual_pipeline_model_parallel_size or 1
            parts = pattern.split("|")
            if len(parts) != pp_size * vp_size or not all(parts) or "".join(parts) != "*" * self.num_layers:
                raise ValueError(f"Expected {pp_size * vp_size} nonempty Muse segments and {self.num_layers} stars")
            self.hybrid_layer_pattern = pattern
            self.num_layers_in_first_pipeline_stage = None
            self.num_layers_in_last_pipeline_stage = None
            if vp_size > 1:
                self.microbatch_group_size_per_vp_stage = (
                    getattr(args, "microbatch_group_size_per_vp_stage", None) or pp_size
                )
            if vp_size == 2 and getattr(args, "use_dynamic_batch_size", False):
                # to_model_config forwards public runtime attributes to each chunk.
                self.relax_min_vp_group = True
        # Use Transformer Engine backend by default so packed THD sequences,
        # FlashAttention sliding windows, and CP work at full speed.
        if os.environ.get("RELAX_MUSE_GLIMMER_LOCAL_IMPL") == "1":
            self.transformer_impl = "local"
        else:
            self.transformer_impl = "transformer_engine"
        self.scatter_embedding_sequence_parallel = False
        # Muse Glimmer has no linear-attention layers; avoid chunkwise+zigzag layout rejection in MCore.
        if getattr(self, "linear_cp_mode", None) in (None, "chunkwise"):
            resolved_mode = getattr(args, "linear_cp_mode", None)
            self.linear_cp_mode = resolved_mode if resolved_mode in ("headwise", "all_gather") else "headwise"
        self.freeze_language_model = bool(getattr(args, "freeze_language_model", False))
        self.freeze_vision_model = bool(getattr(args, "freeze_vision_model", False))
        self.freeze_vision_projection = bool(getattr(args, "freeze_vision_projection", False))
        if not self.freeze_vision_model and getattr(args, "recompute_granularity", None):
            self.recompute_vision_layers = True
        if self.tensor_model_parallel_size > self.num_query_groups:
            raise ValueError(
                f"Muse Glimmer has num_query_groups={self.num_query_groups}; "
                f"tensor_model_parallel_size={self.tensor_model_parallel_size} exceeds KV head count. "
                f"Use TP <= {self.num_query_groups} (e.g. TP=2 with PP=2/4 or CP=2/4)."
            )
        if getattr(args, "dynamic_context_parallel", False):
            raise ValueError("Muse Glimmer requires static context parallelism (disable --dynamic-context-parallel).")
        if self.context_parallel_size > 1:
            if args.qkv_format != "thd":
                raise ValueError("Muse Glimmer context parallelism requires --qkv-format thd.")
            if args.allgather_cp:
                raise ValueError(
                    "Muse Glimmer context parallelism requires zigzag THD packing (incompatible with --allgather-cp)."
                )
            if args.cp_partition_mode != "zigzag":
                raise ValueError("Muse Glimmer context parallelism requires per-document zigzag context parallelism.")
            if args.enable_mtp_training:
                raise ValueError("Muse Glimmer context parallelism requires training without MTP.")
            if self.window_size is not None:
                cp_comm = self.cp_comm_type
                comm_types = list(cp_comm) if isinstance(cp_comm, (list, tuple)) else [cp_comm or "p2p"]
                if any(ct not in ("all_gather", "a2a") for ct in comm_types):
                    raise ValueError(
                        f"Muse Glimmer sliding-window attention (window_size={self.window_size}) does not support "
                        f"cp_comm_type={cp_comm!r} in TransformerEngine; pass --cp-comm-type all_gather."
                    )
                if any(ct == "a2a" for ct in comm_types):
                    local_kv_groups = self.num_query_groups // self.tensor_model_parallel_size
                    if local_kv_groups < self.context_parallel_size:
                        raise ValueError(
                            f"Muse Glimmer cp_comm_type='a2a' requires per-TP KV heads ({local_kv_groups}) >= "
                            f"context_parallel_size ({self.context_parallel_size}); pass --cp-comm-type all_gather."
                        )
            args.global_packed_thd_cp = True
            args.uses_unsplit_forward = True

    def finalize(self) -> None:
        """Re-validate TransformerConfig fields and populate init callables."""
        from megatron.core.utils import init_method_normal, scaled_init_method_normal

        if self.pipeline_dtype is None:
            self.pipeline_dtype = self.params_dtype
        pp_size = int(self.pipeline_model_parallel_size or 1)
        if pp_size > 1 and "|" not in self.hybrid_layer_pattern:
            self.hybrid_layer_pattern = _format_hybrid_pp_pattern(
                self.hybrid_layer_pattern,
                pp_size,
                self.num_layers_in_first_pipeline_stage,
                self.num_layers_in_last_pipeline_stage,
            )
            self.num_layers_in_first_pipeline_stage = None
            self.num_layers_in_last_pipeline_stage = None

        if self.init_method is None:
            self.init_method = init_method_normal(self.init_method_std)
        if self.output_layer_init_method is None:
            self.output_layer_init_method = scaled_init_method_normal(self.init_method_std, self.num_layers)
        MuseGlimmerTransformerConfig.finalize(self)

    def provide(
        self,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> MuseGlimmerModel:
        pg_collection = getattr(self, "_pg_collection", None)
        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups()

        model_config = self.to_model_config()
        if model_config.should_pad_vocab:
            padded_vocab_size = calculate_padded_vocab_size(
                model_config.vocab_size,
                model_config.make_vocab_size_divisible_by,
                model_config.transformer.tensor_model_parallel_size,
            )
        else:
            padded_vocab_size = model_config.vocab_size

        resolved_pre = pre_process if pre_process is not None else is_pp_first_stage(pg_collection.pp)
        resolved_post = post_process if post_process is not None else is_pp_last_stage(pg_collection.pp)
        return MuseGlimmerModel(
            model_config,
            get_muse_glimmer_hybrid_stack_spec(model_config.transformer),
            padded_vocab_size,
            pg_collection,
            pre_process=resolved_pre,
            post_process=resolved_post,
            vp_stage=vp_stage,
        )


__all__ = ["MuseGlimmerModelProvider"]
