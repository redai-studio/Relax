# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Map the published GLM-5.4 VLM onto Megatron-Bridge's GLM-5 Hybrid layers."""

from argparse import Namespace
from copy import copy
from dataclasses import dataclass
from typing import Any

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import ReplicatedMapping
from megatron.bridge.models.glm_moe_dsa.glm5_bridge import GLM5Bridge
from megatron.bridge.models.glm_moe_dsa.glm5_provider import GLM5ModelProvider, split_glm_pattern
from megatron.core.transformer.spec_utils import ModuleSpec

from relax.engine.sft.runtime import is_sft_mode
from relax.models.glm53_flash import validate_fused_projections
from relax.utils.env import Envs

from .config import GlmLoopConfig
from .model import GlmLoopModel, LoopAttention, LoopSelfAttention, LoopStack


@dataclass
class GlmLoopProvider(GLM5ModelProvider):
    relax_architecture_keys = ("num_layers", "moe_layer_freq")
    loop_prelude_layers: int = 0
    loop_layers: int = 0
    loop_coda_layers: int = 0
    loop_swa_window: int = 0
    vision_config: Any = None
    image_token_id: int = 0
    video_token_id: int = 0
    video_start_token_id: int = 0
    video_end_token_id: int = 0
    vision_dp_when_tp: bool = False
    freeze_vision_model: bool = False
    freeze_vision_projection: bool = False
    scatter_embedding_sequence_parallel: bool = False
    return_dict: bool = True

    def configure_runtime(self, args: Namespace) -> None:
        if self.pipeline_model_parallel_size not in (1, 3) or self.context_parallel_size != 1:
            raise ValueError("GLM-5.4 requires PP1 or PP3 with CP1 to keep recurrent KV local")
        if self.pipeline_model_parallel_size == 3:
            # One stage per region keeps both passes and the KV they share on the same rank.
            self.hybrid_layer_pattern = split_glm_pattern(
                self.hybrid_layer_pattern, [self.loop_prelude_layers, self.loop_layers, self.loop_coda_layers]
            )
        if args.qkv_format != "thd" or args.enable_mtp_training:
            raise ValueError("GLM-5.4 requires packed THD without MTP training")
        if is_sft_mode(args) and Envs.RELAX_GLM54_SHARED_EXPERT_WEIGHT_GATHER:
            from megatron.core.tensor_parallel import layers

            validate_fused_projections(args)
            # KPool > 1 would also switch the attention projections to the GLM Flash path.
            if self.dsa_indexer_kpool != 1 or not self.moe_shared_expert_overlap or not self.sequence_parallel:
                raise ValueError(
                    "GLM-5.4 weight gather requires KPool 1, shared expert overlap and sequence parallelism"
                )
            if not hasattr(layers, "GatheredWeightLinear"):
                raise ValueError("GLM-5.4 weight gather requires the GLM Flash Megatron patch")
            self._relax_tp_weight_gather = True
        if is_sft_mode(args) and Envs.RELAX_GLM54_LOCAL_MLA:
            if not (Envs.RELAX_GLM54_SHARED_EXPERT_WEIGHT_GATHER and Envs.RELAX_GLM54_DSA_QUERY_SPLIT):
                raise ValueError("GLM-5.4 local MLA requires weight gathering and query splitting")
            if not (self.calculate_per_token_loss and self.dsa_indexer_use_sparse_loss):
                raise ValueError("GLM-5.4 local MLA requires per-token loss and sparse indexer loss")
            self._relax_glm54_local_mla = True
        if is_sft_mode(args) and Envs.RELAX_GLM54_MOE_REPLAY:
            from megatron.core.transformer.moe import experts, fused_a2a, token_dispatcher

            if not (
                hasattr(fused_a2a, "_combine_scope")
                and hasattr(experts, "_ReplayFC2")
                and hasattr(token_dispatcher, "_ReplayRestore")
            ):
                raise ValueError("GLM-5.4 MoE replay requires the GLM Flash Megatron expert replay patch")
            validate_fused_projections(args)
            if (
                args.recompute_granularity != "full"
                or args.moe_token_dispatcher_type != "flex"
                or args.moe_flex_dispatcher_backend != "deepep"
                or not args.moe_grouped_gemm
                or not args.moe_permute_fusion
                or args.moe_use_grouped_tensor
                or args.moe_virtual_expert_load_balance
                or self.expert_tensor_parallel_size != 1
            ):
                raise ValueError("GLM-5.4 MoE replay requires full recomputation, DeepEP and fused TE grouped experts")
            self._relax_moe_reuse = True
        args.needs_cpu_image_grid = self.vision_dp_when_tp and self.tensor_model_parallel_size > 1
        args.hybrid_layer_pattern = self.hybrid_layer_pattern

    def _resolve_hybrid_stack_spec(self) -> ModuleSpec:
        spec = super()._resolve_hybrid_stack_spec()
        spec.module = LoopStack
        attention = spec.submodules.dsa_layer.submodules.self_attention
        attention.submodules.core_attention.module = LoopAttention
        if getattr(self, "_relax_glm54_local_mla", False):
            attention.module = LoopSelfAttention
        return spec

    def provide(
        self, pre_process: bool = True, post_process: bool = True, vp_stage: int | None = None
    ) -> GlmLoopModel:
        model = GlmLoopModel(
            self,
            pre_process=pre_process,
            post_process=post_process,
            build_language_model=super().provide,
            vp_stage=vp_stage,
        )
        model.freeze(False, self.freeze_vision_model, self.freeze_vision_projection)
        return model


@MegatronModelBridge.register_bridge(
    source="GlmLoopForConditionalGeneration", target=GlmLoopModel, provider=GlmLoopProvider, model_type="glm_loop"
)
class GlmLoopBridge(GLM5Bridge):
    MODEL_CONFIG_CLASS = None
    USE_MODEL_CONFIG_FOR_CONVERSION = False

    def hf_config_to_provider_kwargs(self, hf_config: GlmLoopConfig) -> dict[str, Any]:
        text = hf_config.text_config
        if (
            text.loop_cycles != 2
            or text.loop_prelude_layers + text.loop_layers + text.loop_coda_layers != text.num_hidden_layers
        ):
            raise ValueError("Expected a two-pass GLM-5.4 prelude, loop and coda")
        # Both official and reduced layouts begin with dense indexers, then share in groups of four.
        offset = text.indexer_types.index("shared")
        types = ["shared" if max(i + 1 - offset, 0) % 4 else "full" for i in range(text.num_hidden_layers)]
        if text.indexer_types != types:
            raise ValueError("Unexpected GLM-5.4 index sharing schedule")
        fields = super().hf_config_to_provider_kwargs(text)
        vision = copy(hf_config.vision_config)
        # The published vision config omits its axial RoPE type. Some Transformers imports infer "default".
        vision.rope_parameters = {"rope_theta": 10000.0, **(vision.rope_parameters or {}), "rope_type": "axial"}
        # Glm5Next's vision MLP clamps by default. The GLM-5.4 checkpoint uses unclipped SwiGLU.
        vision.swiglu_limit = float("inf")
        fields.update(
            loop_prelude_layers=text.loop_prelude_layers,
            loop_layers=text.loop_layers,
            loop_coda_layers=text.loop_coda_layers,
            loop_swa_window=text.loop_swa_window,
            mrope_section=text.rope_parameters["mrope_section"],
            rope_type="rope",
            dsa_indexer_topk_freq=4,
            dsa_indexer_skip_topk_offset=offset,
            dsa_indexer_rotate_activation=True,
            dsa_indexer_k_norm_fp32=True,
            dsa_indexer_weights_proj_use_quantization=False,
            dsa_indexer_weights_proj_output_dtype="fp32",
            dsa_kernel_backend="tilelang",
            vision_config=vision,
            image_token_id=hf_config.image_token_id,
            video_token_id=hf_config.video_token_id,
            video_start_token_id=hf_config.video_start_token_id,
            video_end_token_id=hf_config.video_end_token_id,
        )
        return fields

    def mapping_registry(self) -> MegatronMappingRegistry:
        text_bridge = copy(self)
        text_bridge.hf_config = self.hf_config.text_config
        registry = GLM5Bridge.mapping_registry(text_bridge)

        def rename(key: str) -> str:
            return key.replace("model.", "model.language_model.", 1)

        for mapping in registry.mappings:
            hf = mapping.hf_param
            mapping.hf_param = {k: rename(v) for k, v in hf.items()} if isinstance(hf, dict) else rename(hf)
        gates = [
            ReplicatedMapping(
                f"language_model.decoder.loop_gates.{cycle}.{leaf}", f"loop_region_gate_1_{cycle}.{leaf}"
            )
            for cycle in range(2)
            for leaf in ("weight", "bias")
        ]
        return self._prefix_mapping_registry(
            registry, "language_model.", ReplicatedMapping("visual.**", "model.visual.**"), *gates
        )
