# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# Adapt from https://github.com/NVIDIA/Megatron-LM/blob/b1efb3c7126ef7615e8c333432d76e08038e17ff/pretrain_gpt.py
import argparse
import inspect
import json
import logging
import os
import pickle
import re
from collections.abc import Sequence
from contextlib import nullcontext
from math import lcm
from typing import Any, Literal

import torch
import torch.distributed as dist
from megatron.core import mpu
from megatron.core.models.gpt import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_decoder_block_spec,
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.transformer.multi_token_prediction import MultiTokenPredictionBlock
from megatron.core.transformer.spec_utils import import_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.arguments import core_transformer_config_from_args
from megatron.training.global_vars import set_args
from transformers import PretrainedConfig

from relax.models.common.lora import resolve_lora_targets
from relax.utils.data.packing import fp8_cp_document_rows, needs_unsplit_forward
from relax.utils.device import is_npu_available, make_current_torch_device
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger
from relax.utils.megatron_peft_utils import (
    _lora_module_key,
    build_lora_peft,
    count_adapter_parameters,
    exclude_frozen_lora_target_modules,
    fix_shared_expert_lora_overlap,
    inherit_lora_tp_grad_sync,
    install_gdn_gate_mask_hooks,
    is_lora_adapter_mode,
    is_lora_adapter_param,
    is_lora_enabled,
    is_lora_merge_mode,
    scope_target_modules_to_region,
    summarize_lora_modules,
)
from relax.utils.misc import load_function, resolve_is_vl_model
from relax.utils.training.ppo_utils import (
    ensure_sequence_classification_head_trainable,
    install_critic_value_head_in_provider,
    install_reward_model_head_in_provider,
    install_sequence_classification_head_in_provider,
)

from .arguments import _validate_linear_cp_mode
from .conditional_branch_sync import install_conditional_branch_sync


logger = get_logger(__name__)


def configure_gdn_a_log_fp32(model: torch.nn.Module) -> None:
    """Preserve GDN A_log precision before Float16Module, DDP and HF
    loading."""
    for module in model.modules():
        # MCore and MindSpeed-Bridge both expose A_log on their GDN layers.
        if not any(cls.__name__ == "GatedDeltaNet" for cls in type(module).__mro__):
            continue
        from megatron.core.transformer.module import mark_keep_in_fp32

        # Preserve Parameter identity and TP metadata before mixed precision wrapping.
        module.A_log.data = module.A_log.data.float()
        mark_keep_in_fp32(module.A_log)


def configure_model_fp32(model: torch.nn.Module) -> None:
    """Make Bridge precision declarations visible to MCore's Float16Module."""
    try:
        from megatron.core.transformer.module import mark_keep_in_fp32
    except ImportError:
        # Older MCore builds still use the HF loader's expert-bias restoration.
        # Remove this fallback once all supported Float16Module wrappers honor FP32 marks.
        return

    for module in model.modules():
        parameter_names = vars(module).get("_keep_in_float32_parameter_names", ())
        if not isinstance(parameter_names, (list, tuple)):
            raise TypeError("_keep_in_float32_parameter_names must be a list or tuple")
        for name in parameter_names:
            parameter = getattr(module, name, None)
            if not isinstance(parameter, torch.nn.Parameter):
                raise TypeError(f"{type(module).__name__}.{name} must be a Parameter to remain in FP32")
            parameter.data = parameter.data.float()
            mark_keep_in_fp32(parameter)

        keep_router_buffers = getattr(module, "_maintain_float32_expert_bias", None)
        if callable(keep_router_buffers):
            keep_router_buffers()
            # Core creates these buffers on the current device, so the mark
            # survives get_model's device placement before Float16Module.
            for name in ("expert_bias", "qb_bin_bounds"):
                buffer = getattr(module, name, None)
                if buffer is None:
                    continue
                mark_keep_in_fp32(buffer)


def configure_mtp_detach_paths(args: argparse.Namespace, model: torch.nn.Module) -> None:
    """Propagate MTP detach-path settings to every Megatron model config."""
    detach_paths = frozenset(args.mtp_detach_paths)
    detach_all_paths = {"embedding", "backbone", "lm-head"}.issubset(detach_paths)
    seen_configs: set[int] = set()
    for module in model.modules():
        config = getattr(module, "config", None)
        if config is not None and id(config) not in seen_configs:
            config.mtp_detach_embedding = "embedding" in detach_paths
            config.mtp_detach_backbone = "backbone" in detach_paths
            config.mtp_detach_lm_head = "lm-head" in detach_paths
            config.mtp_detach_heads = detach_all_paths
            seen_configs.add(id(config))

        if isinstance(module, MultiTokenPredictionBlock):
            for param in module.parameters():
                if detach_all_paths:
                    param.grad_norm_group = "mtp"
                elif getattr(param, "grad_norm_group", None) == "mtp":
                    del param.grad_norm_group


def _initialize_model_provider(args: argparse.Namespace) -> Any:
    """Resolve model capabilities before constructing either distributed
    wrapper."""
    from relax.models.qwen3_5.recipe import enabled as optimized_recipe

    args._relax_qwen35_optimized = optimized_recipe(args)
    if args._relax_qwen35_optimized:
        assert not args.sft_async_prepack, "Qwen optimization recipe requires foreground packing"
        from relax.models.qwen3_5.deepep_backend import ensure_backend

        ensure_backend(args)

    provider = None
    if not args.custom_model_provider_path and args.megatron_to_hf_mode == "bridge":
        from megatron.bridge import AutoBridge

        from relax.models import _MINIMAX_IMPORT_ERROR

        bridge = AutoBridge.from_hf_pretrained(args.hf_checkpoint, trust_remote_code=True)
        if _MINIMAX_IMPORT_ERROR is not None and bridge.hf_pretrained.config.model_type == "minimax_m3_vl":
            raise ImportError("Failed to register the Relax MiniMax Bridge.") from _MINIMAX_IMPORT_ERROR
        provider = bridge.to_megatron_provider(load_weights=False)
    elif Envs.RELAX_QWEN38_CP_QUAD_ZIGZAG and args.context_parallel_size > 1:
        raise ValueError("Quad zigzag requires the Qwen Bridge provider without --custom-model-provider-path")
    # Resolve once, after provider selection and before model/data setup. A VL
    # checkpoint can produce a text-only provider despite its processor files.
    args.is_vl_model = resolve_is_vl_model(provider, args.hf_checkpoint)
    args.multimodal_input_packer_path = getattr(provider, "relax_multimodal_input_packer_path", None)
    args.first_stage_only_mm_fields = getattr(provider, "relax_first_stage_only_mm_fields", ())
    return provider


def _is_qwen38_provider(provider: Any) -> bool:
    return bool(
        getattr(provider, "qsa_indexer_n_heads", None) and getattr(provider, "mhc_variant", None) == "gated_residual"
    )


def _configure_dsv4_pipeline_layout(provider: Any, *, split_decoder: bool) -> None:
    from megatron.bridge.models.deepseek.deepseek_v4_bridge import set_deepseek_v4_pipeline_model_parallel_layout

    logical_layout = provider.pipeline_model_parallel_layout
    if not split_decoder or logical_layout is None:
        set_deepseek_v4_pipeline_model_parallel_layout(provider)
        return

    from megatron.core.transformer.enums import LayerType
    from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout

    pp_size = provider.pipeline_model_parallel_size
    if isinstance(logical_layout, str):
        logical_layout = PipelineParallelLayerLayout.from_str(logical_layout, pp_size)
    elif isinstance(logical_layout, list):
        logical_layout = PipelineParallelLayerLayout(logical_layout, pp_size)
    vp_size = logical_layout.virtual_pipeline_model_parallel_size
    if provider.virtual_pipeline_model_parallel_size not in (None, vp_size):
        raise ValueError("DeepSeek-V4 pipeline layout conflicts with the virtual pipeline parallel size")
    if vp_size > 1:
        provider.virtual_pipeline_model_parallel_size = vp_size

    stages = [logical_layout.layout[pp][vp] for vp in range(vp_size) for pp in range(pp_size)]
    set_deepseek_v4_pipeline_model_parallel_layout(
        provider, logical_layers_per_stage=[stage.count(LayerType.decoder) for stage in stages]
    )
    # Keep the caller's placement of embedding, MTP, and loss. Only the
    # decoder entries expand into one physical attention and one MoE layer.
    provider.pipeline_model_parallel_layout = [
        [layer for entry in stage for layer in (entry,) * (2 if entry == LayerType.decoder else 1)] for stage in stages
    ]


def _configure_bridge_provider(args: argparse.Namespace, provider: Any = None) -> Any:
    """Configure a Bridge provider shared by ordinary DDP and Megatron-FSDP."""
    if provider is None:
        provider = _initialize_model_provider(args)
    is_kimi_k3 = hasattr(provider, "kimi_kda_layers")
    is_dsv4 = getattr(provider, "experimental_attention_variant", None) == "dsv4_hybrid"
    is_split_dsv4 = is_dsv4 and bool(getattr(provider, "hybrid_layer_pattern", None))
    is_glm53_flash = type(provider).__name__ == "GLM53FlashModelProvider"
    if is_split_dsv4 and args.num_layers is not None:
        from megatron.core.models.hybrid.hybrid_layer_allocation import get_hybrid_total_layer_count

        # Rollout replay expects one column per attention/MoE pair in the decoder.
        logical_layers = get_hybrid_total_layer_count(provider.hybrid_layer_pattern) // 2
        if args.num_layers != logical_layers:
            raise ValueError(
                f"DeepSeek-V4 --num-layers={args.num_layers} conflicts with {logical_layers} logical decoder layers "
                "in the checkpoint. Use the checkpoint's logical layer count for routing replay."
            )
    architecture_keys = getattr(provider, "relax_architecture_keys", ())
    if is_kimi_k3:
        from relax.models.kimi_k3.configuration import ARCHITECTURE_KEYS, configure_runtime

        architecture_keys = ARCHITECTURE_KEYS

    # Override provider attributes with matching args values
    bridge_keys = [
        "attention_backend",
        "tensor_model_parallel_size",
        "sequence_parallel",
        "tp_comm_overlap",
        "tp_comm_overlap_ag",
        "tp_comm_overlap_rs",
        "tp_comm_overlap_cfg",
        "pipeline_model_parallel_size",
        "virtual_pipeline_model_parallel_size",
        # Let a launch script pass an explicit --pipeline-model-parallel-layout
        # (mcore-native, str form "Ett|tt|..|ttL").
        # Must NOT be combined with --decoder-first/last-pipeline-num-layers
        # (mcore raises "pipeline_model_parallel_layout cannot be set with other pipeline
        # layout arguments"); drop those flags in the script when using a layout.
        "pipeline_model_parallel_layout",
        "context_parallel_size",
        "cp_comm_type",
        "cp_partition_mode",
        "sequence_packing_scheduler",
        "max_seqlen_per_dp_cp_rank",
        "pad_packed_seq_alignment",
        "expert_model_parallel_size",
        "expert_tensor_parallel_size",
        "variable_seq_lengths",
        "dsa_indexer_loss_coeff",
        "qsa_indexer_loss_coeff",
        "qsa_force_sparse",
        "dsa_indexer_use_sparse_loss",
        "attention_softmax_in_fp32",
        # Bridge mode bypasses core_transformer_config_from_args(), so FP8
        # compute flags must be copied onto the provider explicitly.
        "fp8",
        "fp8_recipe",
        "fp8_quantizer_factory",
        "disable_parameter_transpose_cache",
        "masked_softmax_fusion",
        "bias_dropout_fusion",
        "apply_rope_fusion",
        "recompute_granularity",
        "recompute_method",
        "recompute_num_layers",
        "recompute_modules",
        "distribute_saved_activations",
        "fine_grained_activation_offloading",
        "offload_modules",
        "min_offloaded_tensor_size",
        "activation_offload_fraction",
        "delta_offload_bytes_across_pp_ranks",
        "delay_offload_until_cuda_graph",
        "fine_grained_offloading_max_inflight_offloads",
        "moe_router_load_balancing_type",
        "moe_router_dtype",
        "moe_router_fusion",
        "overlap_dispatch_backward_with_experts_wgrad",
        "_relax_qwen35_optimized",
        "moe_aux_loss_coeff",
        "moe_token_dispatcher_type",
        "moe_enable_ultraep",
        "moe_num_redundant_experts_per_rank",
        "moe_megakernel_backend",
        "moe_megakernel_backend_config",
        "moe_shared_expert_overlap",
        "moe_enable_deepep",
        "moe_flex_dispatcher_backend",
        "moe_flex_dispatcher_num_sms",
        "moe_hybridep_pad_variable_tokens",
        "use_audio_in_video",
        "freeze_language_model",
        "freeze_vision_model",
        "freeze_vision_projection",
        "freeze_audio_model",
        "freeze_audio_projection",
        # https://github.com/redai-studio/Megatron-Bridge/commit/960bb5f18800d3e1fb9815e95daa185ab06c09ea
        "vision_dp_when_tp",
        "vision_dp_when_cp",
        "calculate_per_token_loss",
        "deterministic_mode",
        "cross_entropy_loss_fusion",
        "cross_entropy_fusion_impl",
        "mtp_num_layers",
        "mtp_loss_scaling_factor",
        # Reuse one physical MTP layer across all mtp_num_layers depths. Must
        # be copied onto the bridge provider or it stays at the default (False)
        # even when --mtp-use-repeated-layer is passed, so the model builds N
        # physical layers (layers.1/2 unloaded/random).
        "mtp_use_repeated_layer",
        # "position_embedding_type", # Use default values of megatron-bridge, no need to pass
        # Allow CLI to override layer count / MoE frequency for layer-reduced training
        "num_layers",
        "moe_layer_freq",
        # Kimi K2 / MLA / MoE override surface — required because published K2 configs
        # declare DeepseekV3ForCausalLM and route through DeepSeekV3Bridge, which has
        # different defaults than what slime's K2 launch scripts assume.
        "q_lora_rank",
        "kv_lora_rank",
        "qk_head_dim",
        "qk_pos_emb_head_dim",
        "v_head_dim",
        "rotary_scaling_factor",
        "rotary_base",
        "moe_router_pre_softmax",
        "moe_router_enable_expert_bias",
        "moe_router_bias_update_rate",
        "moe_permute_fusion",
        "moe_grouped_gemm",
        "moe_shared_expert_intermediate_size",
        "moe_router_topk",
        "moe_router_num_groups",
        "moe_router_group_topk",
        "moe_router_topk_scaling_factor",
        "moe_router_score_function",
        "moe_ffn_hidden_size",
        "activation_func_clamp_shared_expert",
        # "position_embedding_type", # Use default values of megatron-bridge, no need to pass
        # Dynamic CP related args
        "dynamic_context_parallel",
        "linear_cp_mode",
        "gdn_pre_gated_delta_rule_fusion",
        "gdn_conv_pad_alignment",
    ]

    args_dict = vars(args)
    for attr in vars(provider):
        if attr in args_dict and attr in bridge_keys:
            if attr in architecture_keys:
                continue
            # Both providers split each logical HF block into physical layers.
            # The CLI and rollout still use the logical count and MoE frequency.
            if (is_glm53_flash or is_split_dsv4) and attr in {"num_layers", "moe_layer_freq"}:
                continue
            old_val = getattr(provider, attr)
            new_val = args_dict[attr]
            if attr == "linear_cp_mode" and new_val is None:
                continue
            if attr == "cp_comm_type" and isinstance(new_val, list) and len(new_val) == 1:
                new_val = new_val[0]
            if getattr(args, "dynamic_context_parallel", False):
                if attr == "dynamic_context_parallel":
                    new_val = False
            if old_val != new_val:
                logger.info(f"Override provider.{attr}: {old_val!r} -> {new_val!r}")
            setattr(provider, attr, new_val)

    # Overlapped interleaved P2P and batched P2P cannot be enabled together.
    if getattr(args, "overlap_p2p_comm", None) is not None:
        provider.overlap_p2p_comm = args.overlap_p2p_comm
        provider.batch_p2p_comm = not args.overlap_p2p_comm

    if callable(getattr(provider, "configure_runtime", None)):
        provider.configure_runtime(args)

    if is_kimi_k3:
        configure_runtime(provider, args)
        # Fake-QAT aligns the training forward with the MXFP4 grid the
        # rollout engine serves; gated by OPEN_TRAINING_MXFP4_FAKE_QAT_FLAG.
        from relax.backends.megatron.fake_qat_mxfp4 import maybe_install_mxfp4_fake_qat

        maybe_install_mxfp4_fake_qat()

    # Megatron-Bridge Qwen3.5-VL consumes ``vision_dp_when_cp`` to shard
    # the vision encoder input before its CP all-gather.  Relax's public
    # CLI predates that Bridge rename and exposes ``vision_dp_when_tp``.
    # Without this compatibility mapping the parsed flag is silently
    # ignored, so every CP rank repeats the full vision forward.
    if args.vision_dp_when_tp and hasattr(provider, "vision_dp_when_cp"):
        if not provider.vision_dp_when_cp:
            logger.info("Mapping --vision-dp-when-tp to provider.vision_dp_when_cp for Qwen3.5-VL vision sharding.")
        provider.vision_dp_when_cp = True

    if getattr(provider, "vision_dp_when_cp", False):
        _install_bridge_vision_cp_all_gather_compat()

    # MoK constructs its MXFP8 weights before DDP from the provider config.
    if (
        getattr(args, "moe_megakernel_backend", None) == "mok"
        and getattr(args, "fp8_recipe", None) == "mxfp8"
        and (
            (
                getattr(args, "optimizer", None) == "muon"
                and getattr(args, "use_layer_wise_distributed_optimizer", False)
            )
            or getattr(args, "use_distributed_optimizer", False)
        )
    ):
        provider.fp8_param = bool(args.fp8_param_gather)

    # Handle name-mismatched attributes that require explicit mapping
    # Bridge selects the activation from the checkpoint. MCore's fused
    # SwiGLU requires gated SiLU with zero linear offset and no TE activation.
    if (
        provider.activation_func is torch.nn.functional.silu
        and provider.gated_linear_unit
        and provider.glu_linear_offset == 0.0
        and not provider.use_te_activation_func
    ):
        provider.bias_activation_fusion = args.bias_swiglu_fusion
    if getattr(args, "decoder_first_pipeline_num_layers", None) is not None:
        provider.num_layers_in_first_pipeline_stage = args.decoder_first_pipeline_num_layers
    if getattr(args, "decoder_last_pipeline_num_layers", None) is not None:
        provider.num_layers_in_last_pipeline_stage = args.decoder_last_pipeline_num_layers
    if hasattr(args, "gradient_accumulation_fusion"):
        provider.gradient_accumulation_fusion = args.gradient_accumulation_fusion
    if is_npu_available:
        for key, value in vars(args).items():
            if not hasattr(provider, key):
                setattr(provider, key, value)

    if args.fp16:
        provider.fp16 = True
        provider.bf16 = False
        provider.params_dtype = torch.float16
    elif args.bf16:
        provider.fp16 = False
        provider.bf16 = True
        provider.params_dtype = torch.bfloat16

    # DSv4's hash-routed MoE layers must share a stage with the embedding, so mcore
    # requires an explicit pipeline_model_parallel_layout when PP > 1. The bridge
    # auto-installs one in apply_overrides_and_finalize(), which we bypass.
    if is_split_dsv4 or (
        is_dsv4
        and (getattr(provider, "pipeline_model_parallel_size", 1) or 1) > 1
        and getattr(provider, "pipeline_model_parallel_layout", None) is None
    ):
        _configure_dsv4_pipeline_layout(provider, split_decoder=is_split_dsv4)
        logger.info(f"Set provider.pipeline_model_parallel_layout: {provider.pipeline_model_parallel_layout}")

        # mcore rejects a layout that coexists with num_layers_in_first/last_pipeline_stage
        # ("pipeline_model_parallel_layout cannot be set with other pipeline layout
        # arguments"), but Megatron's own validate_args only skips its
        # "num_layers % pipeline_model_parallel_size == 0" check when
        # --decoder-first/last-pipeline-num-layers is set -- and DSv4-Flash has 43
        # layers, a prime, so no PP > 1 divides it. Those flags therefore exist purely
        # to get past arg validation; the layout already encodes the real split, so
        # drop their provider-side effect here (lines 311-314 above set them).
        if (
            provider.num_layers_in_first_pipeline_stage is not None
            or provider.num_layers_in_last_pipeline_stage is not None
        ):
            logger.info(
                "Clearing provider.num_layers_in_first/last_pipeline_stage "
                f"({provider.num_layers_in_first_pipeline_stage}/"
                f"{provider.num_layers_in_last_pipeline_stage}); superseded by the DSv4 layout."
            )
            provider.num_layers_in_first_pipeline_stage = None
            provider.num_layers_in_last_pipeline_stage = None

    if getattr(args, "dsa_kernel_backend", None) is not None:
        provider.dsa_kernel_backend = args.dsa_kernel_backend

    # Bridge bypasses MCore's CLI backend resolution. Preserve DSv4's fused default
    # (FlashMLA forward + cuDNN backward), including newer MCore where the deprecated
    # fusion flag defaults to None. Let finalize() validate explicit backend/flag conflicts.
    if getattr(provider, "experimental_attention_variant", None) == "dsv4_hybrid":
        want_fusion = getattr(args, "apply_dsa_kernel_fusion", None)
        if hasattr(provider, "dsa_kernel_backend"):
            provider.dsa_kernel_backend = getattr(args, "dsa_kernel_backend", None) or (
                "cudnn" if want_fusion is None else "none"
            )
        else:
            want_fusion = want_fusion is not False
        if getattr(provider, "apply_dsa_kernel_fusion", False) != want_fusion:
            logger.info(
                f"Override provider.apply_dsa_kernel_fusion: {provider.apply_dsa_kernel_fusion!r} -> {want_fusion!r}"
            )
            provider.apply_dsa_kernel_fusion = want_fusion

    if is_glm53_flash:
        from relax.models.glm53_flash import configure_runtime as configure_flash_runtime

        configure_flash_runtime(provider, args)
        if Envs.RELAX_GLM53_DSA_SELECTION_REUSE and args.loss_type != "sft":
            raise ValueError("GLM Flash DSA selection reuse requires SFT")

    if getattr(args, "disable_qwen_ple", False) and _is_qwen38_provider(provider):
        provider.ple_layer_ids = []

    provider.finalize()
    _validate_linear_cp_mode(args, provider)
    if is_glm53_flash:
        # MCore records the source architecture in checkpoint args. Bridge
        # owns the physical layout, so the CLI never sees this pattern.
        args.hybrid_layer_pattern = provider.hybrid_layer_pattern

    # MindSpeed-Bridge activates itself lazily from the AutoBridge factory above and
    # publishes its own feature-argument Namespace through
    # ``megatron.training.global_vars.set_args``, which hides the training Namespace
    # from every Megatron ``get_args()`` caller (e.g. ``get_model`` reading
    # ``create_all_gather_group``). Re-publish our Namespace now that Bridge is done
    # with the provider; Bridge features keep their own view through
    # ``megatron_adaptor.utils.args_utils.get_full_args``.
    set_args(args)

    # Pickle provider for offline inspection / reproducibility (only on rank 0)
    if not dist.is_initialized() or dist.get_rank(group=dist.group.WORLD) == 0:
        save_path = args.save or "/tmp/relax"
        _dump_provider_config(provider, save_path)

    if Envs.RELAX_QWEN38_CP_QUAD_ZIGZAG and provider.context_parallel_size > 1:
        if Envs.RELAX_QWEN38_PLE_SHARDED and getattr(provider, "ple_layer_ids", None):
            raise ValueError("RELAX_QWEN38_CP_QUAD_ZIGZAG is incompatible with RELAX_QWEN38_PLE_SHARDED for CP > 1")
        if (
            not _is_qwen38_provider(provider)
            or getattr(args, "qkv_format", "thd") != "thd"
            or args.allgather_cp
            or getattr(args, "dynamic_context_parallel", False)
        ):
            raise ValueError("Quad zigzag requires a Qwen packed THD provider with static per-document CP")
    if _is_qwen38_provider(provider) and provider.context_parallel_size > 1:
        from relax.models.qwen3_8.gdn_cp import install as install_gdn_cp

        install_gdn_cp()
        if Envs.RELAX_QWEN38_CP_QUAD_ZIGZAG:
            from relax.models.qwen3_8.quad_zigzag import install as install_quad_zigzag

            install_quad_zigzag(ple_enabled=bool(provider.ple_layer_ids))
    return provider


def _configure_bridge_model(
    provider: Any,
    model: torch.nn.Module,
    args: argparse.Namespace,
    role: str,
    post_process: bool,
    projection_chunks: list | None = None,
) -> None:
    """Set detach paths and task heads before PEFT, freezing or distributed
    wrapping."""
    qwen38 = _is_qwen38_provider(provider)
    targets = getattr(args, "fp8_target_modules", None)
    if "attention" in (targets or ()):
        from relax.backends.megatron.fp8.precision import configure_projections
        from relax.models.qwen4 import precision as qwen4_precision

        install_packing = None
        if qwen4_precision.is_qwen4_moe(model):
            if not args.use_megatron_fsdp and args.context_parallel_size == 1:
                install_packing = qwen4_precision.install_fp8_packing
        elif qwen38:
            from relax.models.qwen3_8.precision import install_fp8_packing as install_packing

        configure_projections(
            model,
            args,
            install_packing=install_packing,
            post_process=post_process,
            projection_chunks=projection_chunks,
        )
    elif qwen38:
        from relax.models.qwen3_8.precision import configure_fp8

        configure_fp8(model, args)
    if qwen38 and Envs.RELAX_QWEN38_PLE_COMPACT_GRAD and provider.ple_layer_ids:
        from relax.models.qwen3_8.ops.ple_row_grad import configure as configure_ple_row_grad

        configure_ple_row_grad(model, args)
    configure_model_fp32(model)
    configure_gdn_a_log_fp32(model)
    configure_mtp_detach_paths(args, model)
    install_critic_value_head_in_provider(model, role, post_process, stash_lm_head=True)
    install_reward_model_head_in_provider(model, args, role, post_process, stash_lm_head=True)
    install_sequence_classification_head_in_provider(model, args, role, post_process, stash_lm_head=True)


def _make_json_safe(value: Any, seen: set[int] | None = None) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    if seen is None:
        seen = set()

    if isinstance(value, dict):
        return {str(k): _make_json_safe(v, seen) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_make_json_safe(v, seen) for v in value]

    obj_id = id(value)
    if obj_id in seen:
        return str(value)

    if hasattr(value, "__dict__"):
        seen.add(obj_id)
        try:
            return {str(k): _make_json_safe(v, seen) for k, v in vars(value).items()}
        finally:
            seen.remove(obj_id)

    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


def _dump_provider_config(provider: Any, save_path: str) -> None:
    os.makedirs(save_path, exist_ok=True)

    # Best effort: this dump is a debugging artifact, never a training input. The NPU
    # Bridge runtime replaces provider classes it re-exports into ``megatron.bridge``,
    # so pickling can fail on class identity ("it's not the same object as ..."); the
    # JSON snapshot below still carries the full config.
    pkl_path = os.path.join(save_path, "transformer_config.pkl")
    try:
        with open(pkl_path, "wb") as f:
            pickle.dump(provider, f)
        logger.info(f"Provider config saved to {pkl_path}")
    except Exception as e:
        logger.warning(f"Skipped provider pickle dump to {pkl_path}: {type(e).__name__}: {e}")

    json_path = os.path.join(save_path, "transformer_config.json")
    with open(json_path, "w") as f:
        json.dump(_make_json_safe(provider), f, indent=2, ensure_ascii=False)
    logger.info(f"Provider config saved to {json_path}")


# CP-PROBE: one-shot forward-pre-hook on the first attention module to verify that
# context parallelism actually splits the sequence dimension at the attention input.
# Compare seq_len across CP=1 vs CP=2 runs — it must halve.  Remove after verifying.
_CP_PROBE_INSTALLED = False


def _patch_bridge_vision_cp_all_gather(bridge_model_module: Any, all_gather_vision_embeddings: Any) -> bool:
    """Make Bridge's Qwen3-VL CP vision all-gather accept keyword arguments.

    The Bridge Qwen3-VL forward currently calls ``autograd.Function.apply``
    with ``cp_group=...``.  PyTorch only accepts positional arguments for
    ``apply``, so the vision CP path fails before the first forward.  Keep the
    autograd function unchanged and adapt only its call surface in the Bridge
    model module.
    """
    if getattr(bridge_model_module, "AllGatherVisionEmbeddings", None) is not all_gather_vision_embeddings:
        return False

    class _AllGatherVisionEmbeddingsCompat:
        @staticmethod
        def apply(input, seqlens_on_cp_ranks, cp_group=None):
            return all_gather_vision_embeddings.apply(input, seqlens_on_cp_ranks, cp_group)

    bridge_model_module.AllGatherVisionEmbeddings = _AllGatherVisionEmbeddingsCompat
    return True


def _install_bridge_vision_cp_all_gather_compat() -> None:
    """Install the Qwen3-VL Bridge compatibility patch when that model is
    present."""
    try:
        from megatron.bridge.models.qwen_vl.modelling_qwen3_vl import model as bridge_qwen3_vl_model
        from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import AllGatherVisionEmbeddings
    except ImportError:
        return

    if _patch_bridge_vision_cp_all_gather(bridge_qwen3_vl_model, AllGatherVisionEmbeddings):
        if not dist.is_initialized() or dist.get_rank(group=dist.group.WORLD) == 0:
            logger.info("Patched Bridge Qwen3-VL vision CP all-gather for PyTorch autograd.apply compatibility.")


def _maybe_mark_unsplit_forward(args: argparse.Namespace, model: torch.nn.Module) -> None:
    """Mark `args.uses_unsplit_forward` when the bridge produces a model whose
    forward expects UNSPLIT input + global cu_seqlens + attention_mask and does
    CP+SP splitting internally (Qwen3VLModel family — used for Qwen3-VL and
    text-only Qwen3.5 / Qwen3.6 sharing the same architecture).

    Read by data.py / loss.py to build unsplit tokens + document-aligned
    cu_seqlens instead of the pre-split + cp-multiplied form, and by model.py
    to route those through the forward.
    """
    chunks = model if isinstance(model, (list, tuple)) else [model]
    unsplit_chunks = [chunk for chunk in chunks if getattr(chunk, "uses_unsplit_forward", False)]
    if unsplit_chunks:
        alignments = [getattr(chunk, "unsplit_token_alignment", 1) for chunk in unsplit_chunks]
        if any(type(alignment) is not int or alignment < 1 for alignment in alignments):
            raise ValueError("unsplit_token_alignment must be a positive integer")
        args.uses_unsplit_forward = True
        args.unsplit_token_alignment = lcm(getattr(args, "unsplit_token_alignment", 1), *alignments)
    else:
        try:
            from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
        except ImportError:
            pass
        else:
            if any(isinstance(chunk, Qwen3VLModel) for chunk in chunks):
                args.uses_unsplit_forward = True

    # Only Bridge-packed THD inputs carry per-document FP8 alignment metadata.
    requires_alignment = args.qwen38_sft_mok_packing or (
        getattr(args, "qkv_format", "thd") == "thd"
        and not getattr(args, "global_packed_thd_cp", False)
        and needs_unsplit_forward(args)
        and fp8_cp_document_rows(args, getattr(args, "context_parallel_size", 1)) is not None
    )
    if requires_alignment and not all(getattr(chunk, "supports_qwen38_sft_mok_packing", False) for chunk in chunks):
        raise ValueError("FP8 document packing needs a Bridge model that consumes qwen38_sft_document_alignment")


def synchronize_model_setup(args: argparse.Namespace, local_error: str | None = None) -> None:
    """Share stage-local setup errors and packing requirements before pipeline execution."""
    local = (local_error, getattr(args, "uses_unsplit_forward", False), getattr(args, "unsplit_token_alignment", 1))
    contracts = [local]
    if dist.is_initialized() and dist.get_world_size() > 1:
        from relax.utils.distributed_utils import get_gloo_group

        group = get_gloo_group()
        contracts = [None] * dist.get_world_size(group)
        dist.all_gather_object(contracts, local, group=group)
    for error, _, _ in contracts:
        if error:
            raise ValueError(error)
    if any(uses_unsplit for _, uses_unsplit, _ in contracts):
        args.uses_unsplit_forward = True
        args.unsplit_token_alignment = lcm(*(alignment for _, _, alignment in contracts))


def _install_cp_probe(model: torch.nn.Module) -> None:
    global _CP_PROBE_INSTALLED
    if _CP_PROBE_INSTALLED:
        return

    from megatron.core import mpu

    cp_size = mpu.get_context_parallel_world_size()
    cp_rank = mpu.get_context_parallel_rank()
    tp_rank = mpu.get_tensor_model_parallel_rank()
    state = {"n": 0}

    target_classes = (
        "DotProductAttention",
        "TEDotProductAttention",
        "FusedAttention",
        "FlashAttention",
    )

    def hook(module, args, kwargs):
        if state["n"] >= 2 or tp_rank != 0:
            return
        shapes: dict[str, object] = {}
        for name in (
            "query",
            "key",
            "value",
            "q",
            "k",
            "v",
            "hidden_states",
            "query_layer",
            "key_layer",
            "value_layer",
        ):
            t = kwargs.get(name)
            if torch.is_tensor(t):
                shapes[name] = tuple(t.shape)
        for i, t in enumerate(args):
            if torch.is_tensor(t):
                shapes[f"arg{i}"] = tuple(t.shape)
        for name in ("cu_seqlens_q", "cu_seqlens_kv"):
            t = kwargs.get(name)
            if torch.is_tensor(t):
                shapes[name] = t.tolist()  # one-shot sync, OK for probe
        logger.debug(f"[CP-PROBE] cp_rank={cp_rank}/{cp_size} module={type(module).__name__} shapes={shapes}")
        state["n"] += 1

    skip_prefixes = ("vision_model", "vision_tower", "visual", "vit", "image_encoder", "projector", "audio")

    def is_llm_backbone(n: str) -> bool:
        return not any(p in n for p in skip_prefixes)

    # The bridge / Megatron-FSDP pre-wrap hook may hand us a list of model
    # chunks (VPP / distributed model) instead of a single module.
    chunks = model if isinstance(model, (list, tuple)) else [model]
    named_modules = [(n, m) for chunk in chunks for n, m in chunk.named_modules()]

    matches = [(n, m) for n, m in named_modules if type(m).__name__ in target_classes]
    llm_matches = [(n, m) for n, m in matches if is_llm_backbone(n)]
    chosen = llm_matches or matches  # fallback to vision if no LLM backbone in this stage

    if chosen:
        name, m = chosen[0]
        m.register_forward_pre_hook(hook, with_kwargs=True)
        logger.debug(
            f"[CP-PROBE] hook installed on '{name}' ({type(m).__name__}) "
            f"cp_size={cp_size} cp_rank={cp_rank} "
            f"(total_attn_modules={len(matches)}, llm_backbone={len(llm_matches)})"
        )
        _CP_PROBE_INSTALLED = True
        return

    candidates = [(n, type(m).__name__) for n, m in named_modules if "attention" in n.lower()][:8]
    logger.warning(
        f"[CP-PROBE] no attention module matched on this stage (cp_rank={cp_rank}); "
        f"attention-like candidates: {candidates}"
    )


def _call_model_provider(provider: Any, *args: Any, **kwargs: Any) -> GPTModel:
    """Forward current MCore arguments while supporting older/custom
    providers."""
    parameters = inspect.signature(provider).parameters
    if not any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
        kwargs = {
            key: value
            for key, value in kwargs.items()
            if key in parameters
            and parameters[key].kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
    return provider(*args, **kwargs)


def get_model_provider_func(
    args: argparse.Namespace,
    role: Literal["actor", "critic"] = "actor",
):
    provider = _initialize_model_provider(args)

    # Support custom model provider path (similar to --custom-rm-path for reward models)
    if args.custom_model_provider_path:

        def wrapped_model_provider(
            pre_process: bool = True, post_process: bool = True, vp_stage: int | None = None, **kwargs: Any
        ) -> GPTModel:
            custom_model_provider = load_function(args.custom_model_provider_path)
            model = _call_model_provider(
                custom_model_provider,
                pre_process=pre_process,
                post_process=post_process,
                vp_stage=vp_stage,
                **kwargs,
            )
            for module in model.modules():
                if getattr(module, "config", None) is not None:
                    _validate_linear_cp_mode(args, module.config)
            configure_gdn_a_log_fp32(model)
            configure_mtp_detach_paths(args, model)
            # Apply critic output layer if needed
            install_critic_value_head_in_provider(model, role, post_process)
            install_reward_model_head_in_provider(model, args, role, post_process)

            install_sequence_classification_head_in_provider(model, args, role, post_process)
            _maybe_mark_unsplit_forward(args, model)
            install_conditional_branch_sync(args, model)
            _install_cp_probe(model)
            return model

        if is_lora_enabled(args) and args.task_type == "seq_cls":
            wrapped_model_provider = wrap_model_provider_with_lora(wrapped_model_provider, args)
        return wrapped_model_provider

    if args.megatron_to_hf_mode == "bridge":
        provider = _configure_bridge_provider(args, provider)
        is_glm53_flash = type(provider).__name__ == "GLM53FlashModelProvider"
        original_provide = provider.provide
        projection_chunks = []

        def provide_with_cp_probe(*p_args, **p_kwargs):
            # Bridge providers are their own TransformerConfig. MCore's config
            # argument belongs to the raw/custom path; its process groups must
            # still reach Bridge's GPTModel constructor.
            p_kwargs.pop("config", None)
            pg_collection = p_kwargs.pop("pg_collection", None)
            if pg_collection is not None:
                provider._pg_collection = pg_collection
            model = _call_model_provider(original_provide, *p_args, **p_kwargs)
            post_process = p_kwargs.get("post_process", p_args[1] if len(p_args) > 1 else True)
            _configure_bridge_model(provider, model, args, role, post_process, projection_chunks)
            _maybe_mark_unsplit_forward(args, model)
            install_conditional_branch_sync(args, model)
            _install_cp_probe(model)
            return model

        if is_lora_enabled(args):
            provide_with_cp_probe = wrap_model_provider_with_lora(provide_with_cp_probe, args)

        if is_glm53_flash:
            from relax.models.glm53_flash import (
                configure_dsa_selection_reuse,
                enable_vision_gradient_checkpointing,
                limit_indexer_workspace,
            )

            provide_with_lora = provide_with_cp_probe

            def provide_glm53_flash(*p_args, **p_kwargs):
                limit_indexer_workspace()
                model = provide_with_lora(*p_args, **p_kwargs)
                enable_vision_gradient_checkpointing(model)
                if Envs.RELAX_GLM53_DSA_SELECTION_REUSE:
                    configure_dsa_selection_reuse(model)
                return model

            return provide_glm53_flash

        return provide_with_cp_probe

    def model_provider(
        pre_process: bool = True,
        post_process: bool = True,
        vp_stage: int | None = None,
        config: TransformerConfig | None = None,
        pg_collection: Any = None,
    ) -> GPTModel:
        """Builds the model.

        If you set the use_legacy_models to True, it will return the legacy GPT model and if not the mcore GPT model.

        Args:
            pre_process (bool, optional): Set to true if you need to compute embedings. Defaults to True.
            post_process (bool, optional): Set to true if you need to want to compute output logits/loss. Defaults to True.
            vp_stage (int, optional): Virtual pipeline stage index of the model chunk to build.
            config (TransformerConfig, optional): Transformer settings. Defaults to values derived from training args.
            pg_collection: Optional collection of parallel process groups passed to the model.

        Returns:
            Union[GPTModel, megatron.legacy.model.GPTModel]: The returned model
        """
        use_te = args.transformer_impl == "transformer_engine"

        # Experimental loading arguments from yaml
        if config is None:
            config = core_transformer_config_from_args(args)
        _validate_linear_cp_mode(args, config)

        if args.spec is not None:
            transformer_layer_spec = import_module(args.spec)
            # Allow the spec to be a function so that user can use customized Megatron easier.
            if callable(transformer_layer_spec):
                transformer_layer_spec = transformer_layer_spec(args, config, vp_stage)
        else:
            if args.num_experts:
                # Define the decoder block spec
                kwargs = {
                    "use_transformer_engine": use_te,
                }
                if vp_stage is not None:
                    kwargs["vp_stage"] = vp_stage
                transformer_layer_spec = get_gpt_decoder_block_spec(config, **kwargs)
            else:
                # Define the decoder layer spec
                if use_te:
                    transformer_layer_spec = get_gpt_layer_with_transformer_engine_spec(
                        num_experts=args.num_experts,
                        moe_grouped_gemm=args.moe_grouped_gemm,
                        qk_layernorm=args.qk_layernorm,
                        multi_latent_attention=args.multi_latent_attention,
                        moe_use_legacy_grouped_gemm=args.moe_use_legacy_grouped_gemm,
                    )
                else:
                    transformer_layer_spec = get_gpt_layer_local_spec(
                        num_experts=args.num_experts,
                        moe_grouped_gemm=args.moe_grouped_gemm,
                        qk_layernorm=args.qk_layernorm,
                        multi_latent_attention=args.multi_latent_attention,
                        moe_use_legacy_grouped_gemm=args.moe_use_legacy_grouped_gemm,
                    )

        build_model_context = nullcontext
        build_model_context_args = {}
        if args.fp8_param_gather:
            try:
                from transformer_engine.pytorch import fp8_model_init

                build_model_context = fp8_model_init
                build_model_context_args["enabled"] = True

                # Check if fp8_model_init supports preserve_high_precision_init_val
                if "preserve_high_precision_init_val" in inspect.signature(fp8_model_init).parameters:
                    build_model_context_args["preserve_high_precision_init_val"] = True
            except Exception as e:
                raise RuntimeError(
                    "--fp8-param-gather requires `fp8_model_init` from TransformerEngine, but not found."
                ) from e

        kwargs = {
            "config": config,
            "transformer_layer_spec": transformer_layer_spec,
            "vocab_size": args.padded_vocab_size,
            "max_sequence_length": args.max_position_embeddings,
            "pre_process": pre_process,
            "post_process": post_process,
            "fp16_lm_cross_entropy": args.fp16_lm_cross_entropy,
            "parallel_output": True,
            "share_embeddings_and_output_weights": not args.untie_embeddings_and_output_weights,
            "position_embedding_type": args.position_embedding_type,
            "rotary_percent": args.rotary_percent,
            "rotary_base": args.rotary_base,
            "rope_scaling": args.use_rope_scaling,
        }

        if vp_stage is not None:
            kwargs["vp_stage"] = vp_stage
        if pg_collection is not None:
            kwargs["pg_collection"] = pg_collection

        if args.mtp_num_layers:
            from megatron.core.models.gpt.gpt_layer_specs import get_gpt_mtp_block_spec

            mtp_kwargs = {
                "use_transformer_engine": use_te,
            }
            if vp_stage is not None:
                mtp_kwargs["vp_stage"] = vp_stage

            mtp_block_spec = get_gpt_mtp_block_spec(config, transformer_layer_spec, **mtp_kwargs)
            kwargs["mtp_block_spec"] = mtp_block_spec

        with build_model_context(**build_model_context_args):
            model = GPTModel(**kwargs)

        configure_gdn_a_log_fp32(model)
        configure_mtp_detach_paths(args, model)
        install_critic_value_head_in_provider(model, role, post_process)
        install_reward_model_head_in_provider(model, args, role, post_process)

        install_sequence_classification_head_in_provider(model, args, role, post_process)

        _maybe_mark_unsplit_forward(args, model)
        install_conditional_branch_sync(args, model)
        _install_cp_probe(model)
        return model

    if is_lora_enabled(args):
        model_provider = wrap_model_provider_with_lora(model_provider, args)

    return model_provider


def _global_vision_lora_count(local_count: int, args) -> int:
    """Max vision-region LoRA module count across all ranks (adapter mode
    only).

    The vision tower lives on a single PP stage, so only some ranks can observe it.
    A rank-local check would raise on those ranks while the rest marched on into the
    next collective and hung, so the count is all-reduced first and every rank then
    reaches the same verdict.

    Gated on adapter mode, which is uniform across ranks — no rank can skip the
    collective while another enters it. Returns ``local_count`` unchanged when
    ``torch.distributed`` is not initialized (single-process tests).
    """
    if not is_lora_adapter_mode(args):
        return 0
    if not dist.is_initialized():
        return local_count
    group = dist.group.WORLD
    # NCCL/HCCL cannot reduce a CPU tensor; gloo cannot reduce an accelerator one.
    on_cpu = dist.get_backend(group) == "gloo"
    count = torch.tensor([local_count], dtype=torch.int32, device="cpu" if on_cpu else make_current_torch_device())
    dist.all_reduce(count, op=dist.ReduceOp.MAX, group=group)
    return int(count.item())


def wrap_model_provider_with_lora(original_provider, args):
    """Wrap model provider to add LoRA support.

    Only wraps if args.lora_rank > 0. Uses Megatron-Bridge's PEFT integration
    to freeze base model and enable only LoRA parameters.
    """
    if not is_lora_enabled(args):
        return original_provider

    def wrapped_provider(pre_process=True, post_process=True, vp_stage=None, **kwargs):
        model = _call_model_provider(
            original_provider,
            pre_process=pre_process,
            post_process=post_process,
            vp_stage=vp_stage,
            **kwargs,
        )

        try:
            peft = build_lora_peft(args)
            peft.target_modules = resolve_lora_targets(model, list(peft.target_modules), args)
            # Restrict adapter injection to the requested model region (e.g. language-only
            # for VL models). Overriding target_modules post-construction is supported:
            # PEFT.__call__ rebuilds its matcher state from the current target_modules.
            scope = args.lora_scope
            if scope != "all":
                peft.target_modules = scope_target_modules_to_region(model, list(peft.target_modules), scope)
            if Envs.RELAX_LORA_EXCLUDE_FROZEN_MODULES and args.freeze_params_name_list:
                peft.target_modules = exclude_frozen_lora_target_modules(
                    model, list(peft.target_modules), args.freeze_params_name_list
                )
            model = peft(model, training=True)
            fix_shared_expert_lora_overlap(model)
            inherit_lora_tp_grad_sync(model)
            ensure_sequence_classification_head_trainable(model, args, "actor", post_process)
            mask_gdn_gates = (
                is_lora_adapter_mode(args)
                and PretrainedConfig.get_config_dict(args.hf_checkpoint)[0]["model_type"] != "qwen4_moe"
            )
            gdn_gate_masked = install_gdn_gate_mask_hooks(model) if mask_gdn_gates else 0
            adapter_names = [n for n, _ in model.named_parameters() if is_lora_adapter_param(n)]
            by_role = summarize_lora_modules(adapter_names)
            vision_wrapped = _global_vision_lora_count(by_role.get("vision", 0), args)
            if dist.is_initialized() and dist.get_rank() == 0:
                adapter_params, total_params, percentage = count_adapter_parameters(model)
                mode = "adapter" if is_lora_adapter_mode(args) else ("merge" if is_lora_merge_mode(args) else "plain")
                logger.info(
                    "LoRA enabled: mode=%s scope=%s rank=%d alpha=%d dropout=%s targets=%s | "
                    "wrapped modules by role (rank0-local): %s | adapter_params=%s (%.2f%% of %s total)",
                    mode,
                    scope,
                    args.lora_rank,
                    args.lora_alpha,
                    args.lora_dropout,
                    list(args.lora_target_modules),
                    by_role,
                    f"{adapter_params:,}",
                    percentage,
                    f"{total_params:,}",
                )
                if gdn_gate_masked:
                    logger.info(
                        "LoRA: pinned the GDN in_proj adapter's b/a (gate) rows to zero on %d "
                        "module(s); SGLang hosts the delta on the fused in_proj_qkvz slices only.",
                        gdn_gate_masked,
                    )
                if logger.isEnabledFor(logging.DEBUG):
                    for module_name in sorted({_lora_module_key(n) for n in adapter_names}):
                        logger.debug("LoRA wrapped module: %s", module_name)
            if vision_wrapped:
                raise ValueError(
                    f"LoRA adapter mode wrapped {vision_wrapped} vision-region module(s) (scope={scope}). "
                    "SGLang hosts LoRA on language-model layers only, so this adapter would be trained "
                    "but silently dropped before rollout, breaking the on-policy assumption. Pass "
                    "--lora-scope language, or use --lora-merge-mode (which folds the vision adapter "
                    "into the synced base weights)."
                )
        except RuntimeError:
            # build_lora_peft already raises a clear upgrade-hint message when the
            # Megatron-Bridge image lacks PEFT support; don't shadow it.
            raise

        return model

    return wrapped_provider


def get_bridge_distributed_model(
    args: argparse.Namespace,
    role: Literal["actor", "critic"] = "actor",
    wrap_with_ddp: bool = True,
) -> list[torch.nn.Module]:
    if args.megatron_to_hf_mode != "bridge":
        raise ValueError("Megatron-FSDP is only supported with --megatron-to-hf-mode bridge")
    if args.custom_model_provider_path:
        raise ValueError("Megatron-FSDP does not support --custom-model-provider-path; use the Bridge provider")
    if is_lora_enabled(args):
        raise ValueError("Megatron-FSDP does not support Relax LoRA yet; use ordinary Megatron DDP for LoRA training")
    if getattr(args, "megatron_fsdp_version", 1) != 1:
        raise ValueError("Relax supports Megatron-FSDP v1. Use --megatron-fsdp-version 1.")

    provider = _configure_bridge_provider(args)
    if not hasattr(provider, "provide_distributed_model"):
        raise RuntimeError(
            "Megatron-FSDP requires a Megatron-Bridge provider with provide_distributed_model(); "
            "please update Megatron-Bridge."
        )
    if not hasattr(provider, "register_pre_wrap_hook"):
        raise RuntimeError(
            "Megatron-FSDP requires a Megatron-Bridge provider with register_pre_wrap_hook(); "
            "please update Megatron-Bridge."
        )

    sends_pipeline_output = []
    projection_chunks = []

    def relax_pre_wrap_hook(model_chunks: list[torch.nn.Module]) -> list[torch.nn.Module]:
        for model_chunk in model_chunks:
            post_process = bool(getattr(model_chunk, "post_process", False))
            sends_pipeline_output.append(not post_process)
            _configure_bridge_model(provider, model_chunk, args, role, post_process, projection_chunks)
            _freeze_and_bind_experts(model_chunk, args, post_process)
            ensure_sequence_classification_head_trainable(model_chunk, args, role, post_process)
            install_conditional_branch_sync(args, model_chunk)
        if projection_chunks:
            raise ValueError("Incomplete set of FP8 virtual pipeline chunks before FSDP wrapping")
        _maybe_mark_unsplit_forward(args, model_chunks)
        _install_cp_probe(model_chunks)
        return model_chunks

    provider.register_pre_wrap_hook(relax_pre_wrap_hook)

    from megatron.training.training import get_megatron_ddp_config

    ddp_config = get_megatron_ddp_config(args) if wrap_with_ddp else None
    if (
        ddp_config is not None
        and args.loss_type == "sft"
        and args.sft_chunked_logits
        and args.recompute_loss_function
        and (
            ddp_config.overlap_grad_reduce
            # MegatronFSDP forces overlap on when gradients are sharded.
            or ddp_config.data_parallel_sharding_strategy in {"optim_grads", "optim_grads_params"}
        )
    ):
        raise ValueError(
            "Megatron-FSDP does not support --sft-chunked-logits with --recompute-loss-function "
            "when gradient reduction overlaps backward: reentrant head backward needs a completion policy "
            "currently implemented only for Megatron DDP. Disable --recompute-loss-function or use ordinary "
            "Megatron DDP; gradient sharding enables overlap even without --overlap-grad-reduce."
        )
    pg_kwargs = {}
    independent_ag = wrap_with_ddp and getattr(args, "create_all_gather_group", False)
    if independent_ag and args.num_distributed_optimizer_instances > 1:
        # MCore's separate AG groups span all replicas. HSDP weights are
        # partitioned only inside each replica, just like their gradients.
        logger.info("Using intra-replica FSDP groups for HSDP parameter all-gather")
    elif independent_ag:
        from datetime import timedelta

        from megatron.core.parallel_state import create_all_gather_groups
        from megatron.core.process_groups_config import ProcessGroupCollection

        groups = ProcessGroupCollection.use_mpu_process_groups()
        timeout = timedelta(minutes=args.distributed_timeout_minutes) if args.distributed_timeout_minutes else None
        groups.dp_cp_ag, groups.expt_dp_ag = create_all_gather_groups(
            for_expert_parallelism=args.expert_model_parallel_size > 1, timeout=timeout
        )
        pg_kwargs["pg_collection"] = groups
        logger.info(
            "Created independent MFSDP all-gather groups (expert group active=%s)", groups.expt_dp_ag is not None
        )
    model = provider.provide_distributed_model(
        **pg_kwargs,
        wrap_with_ddp=wrap_with_ddp,
        ddp_config=ddp_config,
        fp16=provider.fp16,
        bf16=provider.bf16,
        use_megatron_fsdp=True,
        overlap_param_gather_with_optimizer_step=getattr(args, "overlap_param_gather_with_optimizer_step", False),
        data_parallel_random_init=getattr(args, "data_parallel_random_init", False),
        use_cpu_initialization=getattr(args, "use_cpu_initialization", False),
        init_model_with_meta_device=getattr(args, "init_model_with_meta_device", False),
    )
    if not isinstance(model, list):
        model = [model]
    if getattr(args, "pipeline_model_parallel_size", 1) > 1 and provider.deallocate_pipeline_outputs:
        # MFSDP registers a backward hook on a distinct output view. Give the
        # pipeline scheduler a viewless alias while retaining that gradient edge.
        def viewless_boundary(_module, _inputs, output):
            from megatron.core.utils import make_viewless_tensor
            from torch.utils._pytree import tree_map_only

            return tree_map_only(
                torch.Tensor,
                lambda t: make_viewless_tensor(t, requires_grad=t.requires_grad, keep_graph=True),
                output,
            )

        for chunk, sends_output in zip(model, sends_pipeline_output, strict=True):
            if sends_output:
                chunk.register_forward_hook(viewless_boundary)
                logger.info("Enabled MFSDP pipeline output deallocation on a sending stage")
    logger.info("Megatron-FSDP distributed model initialized for %s", role)
    return model


def _freeze_and_bind_experts(model: GPTModel, args: argparse.Namespace, post_process: bool) -> None:
    # Check the final trainability of routed weights before DDP or MFSDP takes ownership.
    freeze_model_params(model, args)
    if "routed-experts" in (getattr(args, "fp8_target_modules", None) or ()):
        from relax.backends.megatron.fp8.mok_binding import configure_mok
        from relax.models.qwen4.precision import is_qwen4_moe

        configure_mok(model, args, post_process=post_process, allow_ddp=is_qwen4_moe(model))


def wrap_model_provider_with_freeze(original_provider, args):
    def wrapped_provider(pre_process=True, post_process=True, vp_stage=None, **kwargs):
        if vp_stage is None and mpu.get_virtual_pipeline_model_parallel_world_size() is not None:
            vp_stage = mpu.get_virtual_pipeline_model_parallel_rank()

        model = _call_model_provider(
            original_provider,
            pre_process=pre_process,
            post_process=post_process,
            vp_stage=vp_stage,
            **kwargs,
        )

        _freeze_and_bind_experts(model, args, post_process)
        ensure_sequence_classification_head_trainable(model, args, "actor", post_process)

        return model

    return wrapped_provider


def freeze_model_params(model: GPTModel, args: argparse.Namespace):
    if args.only_train_params_name_list:
        for name, param in model.named_parameters():
            param.requires_grad = False
            for pattern in args.only_train_params_name_list:
                if re.search(pattern, name):
                    param.requires_grad = True
                    break

    if args.freeze_params_name_list:
        for name, param in model.named_parameters():
            for pattern in args.freeze_params_name_list:
                if re.search(pattern, name):
                    param.requires_grad = False
                    break

    if args.task_type == "embedding":
        from relax.utils.training.embedding import freeze_embedding_unused_heads

        freeze_embedding_unused_heads(model)


def validate_mtp_only_trainable_params(args: argparse.Namespace, model: Sequence[torch.nn.Module]) -> None:
    """Fail fast when MTP-only mode exposes any non-MTP trainable parameter."""
    if not args.mtp_only_training:
        return

    trainable = [
        (name, param) for model_chunk in model for name, param in model_chunk.named_parameters() if param.requires_grad
    ]
    unexpected = [name for name, _ in trainable if re.search(r"(^|\.)mtp(\.|$)", name) is None]
    local_param_count = len(trainable)
    global_param_count = local_param_count
    global_unexpected_count = len(unexpected)
    if dist.is_available() and dist.is_initialized():
        first_param = next(param for model_chunk in model for param in model_chunk.parameters())
        counts = torch.tensor(
            [local_param_count, len(unexpected)],
            dtype=torch.long,
            device=first_param.device,
        )
        dist.all_reduce(counts, group=dist.group.WORLD)
        global_param_count, global_unexpected_count = (int(value) for value in counts.tolist())

    if global_unexpected_count:
        details = ", ".join(unexpected[:10]) if unexpected else "reported by another distributed rank"
        raise RuntimeError(f"--mtp-only-training left non-MTP parameters trainable: {details}")

    if global_param_count == 0:
        raise RuntimeError("--mtp-only-training found no trainable MTP parameters in the distributed model.")

    local_numel = sum(param.numel() for _, param in trainable)
    logger.info(
        "MTP-only trainable parameters on this rank: tensors=%d, elements=%d; distributed tensors=%d",
        local_param_count,
        local_numel,
        global_param_count,
    )
