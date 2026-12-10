# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Qwen3.5 MoE bindings to the shared serving programs; native parameter
ownership."""

from argparse import Namespace
from copy import copy
from functools import partial

from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.attention import Qwen3VLSelfAttention
from megatron.bridge.models.qwen_vl.qwen35_vl_provider import Qwen35VLMoEModelProvider
from megatron.core.transformer.custom_layers.batch_invariant_kernels import is_batch_invariant_mode_enabled


class Qwen35SharedSelfAttention(Qwen3VLSelfAttention):
    @staticmethod
    def _apply_rotary_pos_emb_absolute(t, freqs, *, config, cu_seqlens=None):
        from relax.models.qwen4.rotary import serving_rotary

        if (
            config.tensor_model_parallel_size != 1
            or config.context_parallel_size != 1
            or config.rotary_interleaved
            or config.apply_rope_fusion
            or cu_seqlens is None
        ):
            raise NotImplementedError("Qwen3.5 shared mRoPE requires unfused TP1/CP1 packed THD")
        return serving_rotary(t, freqs)


class Qwen35BitwiseModelProvider(Qwen35VLMoEModelProvider):
    def configure_runtime(self, args: Namespace) -> None:
        from relax.models.qwen4.policy_scores import uses_response_only_head

        # Existing shared scorer/head protocol retains its internal Qwen4 name.
        args._qwen4_shared_policy_scores = is_batch_invariant_mode_enabled()
        self._response_only_policy_scores = uses_response_only_head(args)
        if args._qwen4_shared_policy_scores:
            mapping = dict(getattr(args, "multimodal_input_key_map", None) or {})
            mapping["image_grid_thw"] = "grid_thws"
            args.multimodal_input_key_map = mapping

    def build_vision_encoder_spec(self):
        spec = super().build_vision_encoder_spec()
        if is_batch_invariant_mode_enabled():
            from relax.models.qwen4.vision import bind_vision

            spec = bind_vision(spec)
        return spec

    def build_language_spec(self, vp_stage=None, pp_rank=None):
        from relax.utils.training.ppo_utils import configure_policy_score_backend

        self._relax_qwen35_shared_residual = is_batch_invariant_mode_enabled()
        native = super().build_language_spec(vp_stage=vp_stage, pp_rank=pp_rank)
        if not is_batch_invariant_mode_enabled():
            configure_policy_score_backend(None)
            return native
        if (
            self.tensor_model_parallel_size != 1
            or self.context_parallel_size != 1
            or self.pipeline_model_parallel_size != 1
            or self.expert_model_parallel_size != 4
            or self.expert_tensor_parallel_size != 1
        ):
            raise NotImplementedError("Qwen3.5 shared training currently targets TP1/CP1/PP1/EP4/ETP1")

        from relax.models.qwen4.gdn import bind_gdn
        from relax.models.qwen4.moe import bind_moe
        from relax.models.qwen4.policy_scores import policy_scores

        spec = copy(native)
        spec.layer_specs = [copy(layer) for layer in native.layer_specs]
        for layer in spec.layer_specs:
            layer.submodules = copy(layer.submodules)
            attention = layer.submodules.self_attention
            if attention.module is Qwen3VLSelfAttention:
                attention = copy(attention)
                attention.module = Qwen35SharedSelfAttention
                # Keep native TE FA3 (BI num_splits=1); no QSA or FP4 roundtrip.
                layer.submodules.self_attention = attention
        bind_gdn(spec)
        bind_moe(spec)
        from megatron.core.extensions.transformer_engine import TELayerNormColumnParallelLinear
        from megatron.core.transformer.transformer_layer import TransformerLayer

        from relax.models.qwen3_5.residual import Qwen35PreNormalizedLayerNormColumnParallelLinear, Qwen35ResidualLayer

        for layer in spec.layer_specs:
            if layer.module is not TransformerLayer:
                raise TypeError("Unexpected Qwen3.5 layer owner")
            layer.module = Qwen35ResidualLayer
            attention = copy(layer.submodules.self_attention)
            attention.submodules = copy(attention.submodules)
            field = "in_proj" if hasattr(attention.submodules, "in_proj") else "linear_qkv"
            projection = getattr(attention.submodules, field)
            if projection is not TELayerNormColumnParallelLinear:
                raise TypeError(f"Unexpected Qwen3.5 input projection: {projection}")
            setattr(attention.submodules, field, Qwen35PreNormalizedLayerNormColumnParallelLinear)
            layer.submodules.self_attention = attention
        configure_policy_score_backend(
            partial(policy_scores, save_input_view=getattr(self, "_response_only_policy_scores", False))
        )
        return spec
