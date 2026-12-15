# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Release Qwen4 semantics and explicit shared programs on the native
provider."""

from argparse import Namespace
from copy import copy
from functools import partial

from megatron.bridge.models.qwen.qwen4_exp_vl_bridge import Qwen4ExpVLMoEModelProvider
from megatron.core.transformer.experimental_attention_variant.qsa import QSACoreAttention, QwenSparseSelfAttention
from torch import Tensor

from relax.models.qwen4.quantization import fp4_kv_roundtrip


class Qwen4FP4CoreAttention(QSACoreAttention):
    def forward(self, query: Tensor, key: Tensor, value: Tensor, *args, **kwargs) -> Tensor:
        # SelfAttention has already applied Q/K norm and RoPE at this boundary.
        return super().forward(query, fp4_kv_roundtrip(key), fp4_kv_roundtrip(value), *args, **kwargs)


class Qwen4MoeVLMoEModelProvider(Qwen4ExpVLMoEModelProvider):
    def configure_runtime(self, args: Namespace) -> None:
        from megatron.core.transformer.custom_layers.batch_invariant_kernels import is_batch_invariant_mode_enabled

        from relax.models.qwen4.policy_scores import uses_response_only_head

        args._qwen4_shared_policy_scores = is_batch_invariant_mode_enabled()
        self._response_only_policy_scores = uses_response_only_head(args)
        if args._qwen4_shared_policy_scores:
            # Existing training metadata path keeps grid_thws on the host.
            mapping = dict(getattr(args, "multimodal_input_key_map", None) or {})
            mapping["image_grid_thw"] = "grid_thws"
            args.multimodal_input_key_map = mapping
            if self.context_parallel_size == 2:
                from relax.utils.data.packing import padded_document_length, vl_cp_document_alignment

                # Dispatch sees CP-local rows, including a possibly over-budget
                # singleton. Cover both packing budgets and the padded context.
                alignment = vl_cp_document_alignment(args, 1, 2)
                context = max(args.seq_length, args.rollout_max_context_len or args.seq_length)
                self._dispatch_capacity = max(
                    args.max_tokens_per_gpu or 65536,
                    args.log_probs_max_tokens_per_gpu or args.max_tokens_per_gpu or 65536,
                    padded_document_length(context, alignment) // 2,
                )

    def build_vision_encoder_spec(self):
        from megatron.core.transformer.custom_layers.batch_invariant_kernels import is_batch_invariant_mode_enabled

        spec = super().build_vision_encoder_spec()
        if is_batch_invariant_mode_enabled():
            from relax.models.qwen4.vision import bind_vision

            spec = bind_vision(spec)
        return spec

    def build_language_spec(self, vp_stage=None, pp_rank=None):
        from megatron.core.transformer.custom_layers.batch_invariant_kernels import is_batch_invariant_mode_enabled

        from relax.utils.training.ppo_utils import configure_policy_score_backend

        native = super().build_language_spec(vp_stage=vp_stage, pp_rank=pp_rank)
        # The native factory shares specs across layers and builds. Keep every
        # model-specific selection local to the model being constructed.
        spec = copy(native)
        spec.layer_specs = [copy(layer) for layer in native.layer_specs]
        for layer in spec.layer_specs:
            layer.submodules = copy(layer.submodules)
        core_type = Qwen4FP4CoreAttention
        indexer_type = None
        if is_batch_invariant_mode_enabled():
            if (
                self.tensor_model_parallel_size != 1
                or self.context_parallel_size not in (1, 2)
                or self.pipeline_model_parallel_size != 1
            ):
                raise NotImplementedError("Qwen4 shared training requires TP1/CP1-or-2/PP1")
            from relax.models.qwen4.gdn import bind_gdn
            from relax.models.qwen4.hyper_connection import bind_hyper_connections
            from relax.models.qwen4.moe import bind_moe
            from relax.models.qwen4.ple import bind_ple
            from relax.models.qwen4.policy_scores import policy_scores
            from relax.models.qwen4.qsa import Qwen4SharedCoreAttention, Qwen4SharedIndexer
            from relax.models.qwen4.rotary import rotary_program

            self._rotary_program = rotary_program
            bind_ple(spec)
            bind_hyper_connections(spec)
            bind_gdn(spec)
            bind_moe(spec, dispatch_capacity=getattr(self, "_dispatch_capacity", 65536))
            configure_policy_score_backend(
                partial(policy_scores, save_input_view=getattr(self, "_response_only_policy_scores", False))
            )
            core_type = Qwen4SharedCoreAttention
            indexer_type = Qwen4SharedIndexer
        else:
            configure_policy_score_backend(None)

        for layer in spec.layer_specs:
            attention = layer.submodules.self_attention
            if attention.module is not QwenSparseSelfAttention:
                continue
            core = attention.submodules.core_attention
            if not isinstance(core, partial) or core.func not in (QSACoreAttention, Qwen4FP4CoreAttention, core_type):
                raise TypeError("Unexpected Qwen4 QSA core specification")
            attention = copy(attention)
            attention.submodules = copy(attention.submodules)
            attention.submodules.core_attention = partial(core_type, *core.args, **core.keywords)
            if indexer_type is not None:
                indexer = copy(attention.submodules.indexer)
                indexer.module = indexer_type
                attention.submodules.indexer = indexer
            layer.submodules.self_attention = attention
        return spec
