# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Validation for frozen visual-embedding replay."""

from typing import Any


def validate_mm_embedding_replay_args(args: Any, *, is_offline: bool) -> None:
    """Validate frozen CP1 visual consumers before launching workers."""
    from relax.utils.misc import get_hf_config

    config = get_hf_config(args.hf_checkpoint)
    vision = getattr(config, "vision_config", None)
    text = getattr(config, "text_config", config)
    unsupported = []
    model_type = getattr(config, "model_type", None)
    hidden_size = {"qwen4_exp": 2560, "qwen3_5_moe": 2048, "qwen4_moe": 2048}.get(model_type)
    # Only the native decoder-input path keeps the Bridge's MTP lookup and PP layout intact.
    native_hybrid = args.hybrid and model_type == "qwen4_moe"
    if hidden_size is None or vision is None:
        unsupported.append("requires a supported multimodal Qwen3.5, Qwen3.8 or Qwen4 checkpoint")
    if vision is not None and (
        getattr(vision, "out_hidden_size", None) != hidden_size
        or getattr(vision, "spatial_merge_size", None) != 2
        or getattr(vision, "deepstack_visual_indexes", None)
        or getattr(text, "hidden_size", None) != hidden_size
    ):
        unsupported.append("requires the model visual width and R4 embeddings without DeepStack")
    asynchronous = args.fully_async or args.hybrid
    if is_offline or args.train_backend != "megatron" or not (args.colocate or asynchronous):
        unsupported.append("requires online Megatron training")
    if asynchronous and (
        (not native_hybrid and getattr(args, "pipeline_model_parallel_size", 1) != 1)
        or getattr(args, "virtual_pipeline_model_parallel_size", None) not in (None, 1)
    ):
        unsupported.append("asynchronous MM replay requires non-interleaved PP and PP1 for legacy models")
    if args.fully_async and not args.hybrid:
        if not args.use_dynamic_batch_size:
            unsupported.append("fully-async MM replay requires dynamic token batching")
        inline_forward = args.true_on_policy_mode or (
            args.rollout_batch_size * args.n_samples_per_prompt == args.global_batch_size
        )
        if not inline_forward:
            unsupported.append("fully-async MM replay requires inline actor log-probabilities")
        if args.kl_coef != 0 or args.use_kl_loss:
            unsupported.append("fully-async MM replay does not support a separate reference policy")
    if getattr(args, "context_parallel_size", 1) != 1 or getattr(args, "dynamic_context_parallel", False):
        unsupported.append("requires CP1 without dynamic CP")
    if not args.freeze_vision_model or not args.freeze_vision_projection:
        unsupported.append("requires frozen vision model and projection/merger")
    if not getattr(args, "bf16", True):
        unsupported.append("requires BF16 visual embeddings")
    if args.multimodal_keys is None:
        unsupported.append("requires multimodal input mapping")
    from relax.algorithms import algorithm_needs_critic

    if algorithm_needs_critic(args):
        unsupported.append("critic-based algorithms do not yet consume MM replay")
    for field in (
        "partial_rollout",
        "sglang_speculative_algorithm",
        "sglang_enable_hierarchical_cache",
        "use_opd",
    ):
        if getattr(args, field, False):
            unsupported.append(field)
    if getattr(args, "enable_mtp_training", False) and not native_hybrid:
        unsupported.append("enable_mtp_training")
    if (
        args.rollout_function_path
        not in ("relax.engine.rollout.sglang_rollout.generate_rollout", "relax.agentic.rollout.generate_rollout")
        or args.custom_generate_function_path is not None
    ):
        unsupported.append("custom rollout/generation function")
    if args.qkv_format != "thd":
        unsupported.append("requires packed THD")
    if unsupported:
        raise ValueError("--use-rollout-mm-embedding-replay: " + ", ".join(unsupported))
