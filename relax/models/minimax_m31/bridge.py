# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from copy import deepcopy
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import ReplicatedMapping
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models.minimax_m3.minimax_m3_bridge import (
    MiniMaxM3Bridge,
    MiniMaxM3VLModelProvider,
    _promote_router_weights_to_float32,
)
from megatron.bridge.models.minimax_m3.modeling_minimax_m3_vl import MiniMaxM3VLModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules

from relax.utils.megatron_peft_utils import is_lora_enabled, is_lora_merge_mode

from .vlm import MiniMaxM31VLModel


def _get_msa_config(config: Any) -> dict[str, Any] | None:
    text_config = getattr(config, "text_config", None)
    if isinstance(text_config, dict):
        sparse = text_config.get("sparse_attention_config")
    else:
        sparse = getattr(text_config, "sparse_attention_config", None)
    # Mixed-attention M3 keeps its upstream block spec and checkpoint-only indexers.
    if not sparse or not sparse.get("sparse_attention_freq") or not all(sparse["sparse_attention_freq"]):
        return None
    return sparse


class _MiniMaxM3Provider(MiniMaxM3VLModelProvider):
    relax_architecture_keys: ClassVar[set[str]] = {"moe_router_dtype"}

    def __post_init__(self) -> None:
        super().__post_init__()
        # DDP calls provide() directly. Apply M3's promotion there so the
        # distributed wrapper cannot also promote M3.1's BF16 gates.
        self._pre_wrap_hooks.remove(_promote_router_weights_to_float32)

    def provide(
        self, pre_process: bool | None = None, post_process: bool | None = None, vp_stage: int | None = None
    ) -> MiniMaxM3VLModel:
        model = super().provide(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)
        _promote_router_weights_to_float32([model])
        return model


@dataclass
class MiniMaxM31ModelProvider(_MiniMaxM3Provider):
    msa_config: dict[str, Any] = field(default_factory=dict)

    def configure_runtime(self, args: Namespace) -> None:
        lora = is_lora_enabled(args)
        language_lora = lora and args.lora_scope == "language"
        frozen_vision = self.freeze_vision_model and self.freeze_vision_projection
        if args.loss_type not in ("sft", "policy_loss", "custom_loss"):
            raise ValueError(f"MiniMax-M3.1-Flash does not support loss type {args.loss_type}.")
        syncs_weights = args.loss_type != "sft" or args.sft_predict_interval is not None
        if syncs_weights and not (
            args.colocate or args.fully_async or args.debug_train_only or args.debug_rollout_only
        ):
            raise ValueError("MiniMax-M3.1-Flash synchronous weight sync requires --colocate, including SFT Predict.")
        if args.loss_type != "sft":
            if lora and not (language_lora and is_lora_merge_mode(args)):
                raise ValueError("MiniMax-M3.1-Flash policy training requires merged language LoRA.")
            if not lora and (not frozen_vision or self.freeze_language_model):
                raise ValueError(
                    "MiniMax-M3.1-Flash full-parameter policy training requires the vision tower and projection frozen "
                    "and the language model trainable."
                )
        if set(args.multimodal_keys or ()) - {"image"}:
            raise ValueError("MiniMax-M3.1-Flash supports text and image inputs.")
        if args.overlap_grad_reduce and not frozen_vision and not language_lora:
            raise ValueError("MiniMax SFT with trainable vision parameters requires overlap-grad-reduce off.")
        if args.qkv_format != "thd" or args.allgather_cp:
            raise ValueError("MiniMax-M3.1-Flash requires regular THD sequence packing.")
        if self.num_query_groups % args.tensor_model_parallel_size:
            raise ValueError("MiniMax-M3.1-Flash requires tensor parallel size to divide the number of query groups.")
        if args.apply_rope_fusion:
            raise ValueError("MiniMax-M3.1-Flash requires --no-rope-fusion.")
        if args.dynamic_context_parallel:
            raise ValueError("MiniMax-M3.1-Flash requires static context parallelism.")
        if args.context_parallel_size > 1:
            if args.cp_partition_mode != "zigzag":
                raise ValueError("MiniMax-M3.1-Flash requires per-document zigzag context parallelism.")
            if args.enable_mtp_training:
                raise ValueError("MiniMax-M3.1-Flash context parallelism requires training without MTP.")
            args.global_packed_thd_cp = True
            args.uses_unsplit_forward = True
        args.multimodal_input_key_map = {"image_grid_thw": "grid_thws"}

    def provide(
        self, pre_process: bool | None = None, post_process: bool | None = None, vp_stage: int | None = None
    ) -> MiniMaxM31VLModel:
        model = MiniMaxM31VLModel(
            self,
            pre_process=pre_process is not False,
            post_process=post_process is not False,
            vp_stage=vp_stage,
        )
        if self.freeze_language_model or self.freeze_vision_model or self.freeze_vision_projection:
            model.freeze(
                freeze_language_model=self.freeze_language_model,
                freeze_vision_model=self.freeze_vision_model,
                freeze_vision_projection=self.freeze_vision_projection,
            )
        return model


def minimax_m31_block_spec(
    config: MiniMaxM31ModelProvider,
    use_transformer_engine: bool = True,
    vp_stage: int | None = None,
    pp_rank: int | None = None,
) -> TransformerBlockSubmodules:
    from megatron.core.extensions.transformer_engine import TEColumnParallelLinear, TENorm

    from .attention import MiniMaxM31Attention, MiniMaxRMSNorm

    spec = get_gpt_decoder_block_spec(
        config, use_transformer_engine=use_transformer_engine, vp_stage=vp_stage, pp_rank=pp_rank
    )
    for layer_id, original in enumerate(spec.layer_specs):
        layer = deepcopy(original)
        attention = layer.submodules.self_attention
        attention.submodules.linear_qkv = TEColumnParallelLinear
        attention.submodules.q_layernorm = MiniMaxRMSNorm
        attention.submodules.k_layernorm = MiniMaxRMSNorm
        layer.submodules.input_layernorm = TENorm
        layer.submodules.self_attention = ModuleSpec(
            module=MiniMaxM31Attention, params=attention.params or {}, submodules=attention.submodules
        )
        spec.layer_specs[layer_id] = layer
    return spec


@MegatronModelBridge.register_bridge(
    source="MiniMaxM3SparseForConditionalGeneration",
    target=MiniMaxM3VLModel,
    provider=_MiniMaxM3Provider,
    model_type="minimax_m3_vl",
)
class MiniMaxM31Bridge(MiniMaxM3Bridge):
    """Use the M3.1 indexers in attention and retain upstream M3 conversion."""

    def provider_bridge(self, hf_pretrained: PreTrainedCausalLM) -> MiniMaxM3VLModelProvider:
        hf_config = hf_pretrained.config
        sparse = _get_msa_config(hf_config)
        provider = super().provider_bridge(hf_pretrained)
        if sparse is None and isinstance(provider, _MiniMaxM3Provider):
            return provider
        # Older Bridge factories instantiate the upstream class directly, bypassing the registered provider.
        provider_values = {f.name: getattr(provider, f.name) for f in fields(MiniMaxM3VLModelProvider) if f.init}
        if sparse is None:
            return _MiniMaxM3Provider(**provider_values)
        if getattr(hf_config, "quantization_config", None):
            raise ValueError(
                "MiniMax-M3.1-Flash requires a BF16 checkpoint. "
                "Run examples/models/minimax-m3.1-flash/tools/convert_to_bf16.py."
            )
        if (
            not sparse["use_sparse_attention"]
            or sparse["sparse_score_type"] != "max"
            or not all(sparse["sparse_disable_index_value"])
            or sparse["sparse_num_index_heads"] != provider.num_query_groups
        ):
            raise ValueError("Unsupported MiniMax-M3.1-Flash sparse-attention configuration.")
        provider_values["lightning_indexer_layers"] = []
        provider_values["transformer_layer_spec"] = minimax_m31_block_spec
        # The native 200064 rows divide evenly across TP 1/2/4. Extra rows change the policy softmax.
        provider_values["should_pad_vocab"] = False
        return MiniMaxM31ModelProvider(**provider_values, msa_config=dict(sparse))

    def mapping_registry(self) -> MegatronMappingRegistry:
        upstream = super().mapping_registry()
        if _get_msa_config(self.hf_config) is None:
            return upstream
        mappings = [
            mapping for mapping in upstream.mappings if not mapping.megatron_param.startswith("lightning_indexers.")
        ]
        for megatron_name, hf_name in (
            ("index_q_proj.weight", "index_q_proj.weight"),
            ("index_k_proj.weight", "index_k_proj.weight"),
            ("index_q_norm", "index_q_norm.weight"),
            ("index_k_norm", "index_k_norm.weight"),
        ):
            mappings.append(
                ReplicatedMapping(
                    f"language_model.decoder.layers.*.self_attention.indexer.{megatron_name}",
                    f"language_model.model.layers.*.self_attn.{hf_name}",
                )
            )
        return MegatronMappingRegistry(*mappings)
