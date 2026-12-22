# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Validation for frozen visual-embedding replay."""

from typing import Any


def validate_mm_embedding_replay_args(args: Any, *, is_offline: bool) -> None:
    """Validate frozen CP1 visual consumers before launching workers."""
    from relax.utils.misc import get_hf_config

    from .mm_cache_policy import (
        MMReplayStage,
        resolve_mm_replay_stage,
        validate_mm_model_config,
    )

    config = get_hf_config(args.hf_checkpoint)
    unsupported = []
    try:
        stage = resolve_mm_replay_stage(args)
    except ValueError:
        stage = MMReplayStage.POST_PROJECTOR
        unsupported.append("requires frozen vision model and projection/merger")

    allow_extended = bool(getattr(args, "mm_replay_allow_extended_models", False))
    try:
        validate_mm_model_config(config, stage=stage, allow_extended_models=allow_extended)
    except ValueError as err:
        unsupported.append(str(err))
    if stage == MMReplayStage.PRE_PROJECTOR:
        preprocess_version = getattr(args, "mm_replay_preprocess_version", "v1")
        if not isinstance(preprocess_version, str) or not preprocess_version.strip():
            unsupported.append("--mm-replay-preprocess-version must be a non-empty string")
        max_cache_bytes = getattr(args, "mm_replay_max_cache_bytes", 2 * 1024 * 1024 * 1024)
        if type(max_cache_bytes) is not int or max_cache_bytes <= 0:
            unsupported.append("--mm-replay-max-cache-bytes must be a positive integer")
    asynchronous = args.fully_async or args.hybrid
    if is_offline or args.train_backend != "megatron" or not (args.colocate or asynchronous):
        unsupported.append("requires online Megatron training")
    if asynchronous and (
        getattr(args, "pipeline_model_parallel_size", 1) != 1
        or getattr(args, "virtual_pipeline_model_parallel_size", None) not in (None, 1)
    ):
        unsupported.append("asynchronous MM replay requires PP1 without interleaving")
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
    if not getattr(args, "bf16", True):
        unsupported.append("requires BF16 visual embeddings")
    if args.multimodal_keys is None:
        unsupported.append("requires multimodal input mapping")
    from relax.algorithms import algorithm_needs_critic

    if algorithm_needs_critic(args):
        unsupported.append("critic-based algorithms do not yet consume MM replay")
    for field in (
        "partial_rollout",
        "enable_mtp_training",
        "sglang_speculative_algorithm",
        "sglang_enable_hierarchical_cache",
        "use_opd",
    ):
        if getattr(args, field, False):
            unsupported.append(field)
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
