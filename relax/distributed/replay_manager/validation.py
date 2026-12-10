# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Argument validation for replay consumers."""

from typing import Any


def validate_mm_embedding_replay_args(args: Any, *, is_offline: bool) -> None:
    """Validate frozen CP1 visual consumers before launching workers."""
    from relax.utils.misc import get_hf_config

    config = get_hf_config(args.hf_checkpoint)
    vision = getattr(config, "vision_config", None)
    text = getattr(config, "text_config", config)
    unsupported = []
    hidden_size = {"qwen4_exp": 2560, "qwen3_5_moe": 2048}.get(getattr(config, "model_type", None))
    if hidden_size is None or vision is None:
        unsupported.append("requires a supported multimodal Qwen3.5 or Qwen3.8 checkpoint")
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
        getattr(args, "pipeline_model_parallel_size", 1) != 1
        or getattr(args, "virtual_pipeline_model_parallel_size", None) not in (None, 1)
    ):
        unsupported.append("asynchronous MM replay requires PP1 without interleaving")
    if args.fully_async and not args.hybrid:
        if not args.use_dynamic_batch_size:
            unsupported.append("fully-async MM replay requires dynamic token batching")
        inline_forward = args.true_on_policy_mode or (
            args.rollout_batch_size * args.n_samples_per_prompt == getattr(args, "global_batch_size", -1)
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
    if getattr(args, "multimodal_keys", None) is None:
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


def validate_indexer_replay_args(args: Any, *, is_offline: bool) -> None:
    """Validate shared constraints and the model's indexer replay layout.

    A custom Megatron initializer may expose ``validate_indexer_replay_args``:
    a callable receiving args and returning model-specific unsupported
    settings. Without that hook, preserve the built-in contiguous allgather CP
    contract. Shared training and rollout restrictions always apply.
    """
    custom_init_path = getattr(args, "custom_megatron_init_path", None)
    validator = None
    if custom_init_path:
        from relax.utils.misc import load_function

        validator = getattr(load_function(custom_init_path), "validate_indexer_replay_args", None)
    custom_parallel_layout = validator is not None and getattr(validator, "handles_context_parallel_layout", False)
    unsupported = []
    if is_offline:
        unsupported.append(f"offline training ({args.loss_type})")
    if args.train_backend != "megatron":
        unsupported.append(f"train_backend={args.train_backend}")
    if not args.colocate:
        unsupported.append("non-colocated deployment")
    if args.partial_rollout:
        unsupported.append("partial rollout")
    if args.fully_async or args.hybrid:
        unsupported.append("fully-async/hybrid")
    if args.use_agentic_rollout:
        unsupported.append("agentic rollout")
    if args.rollout_function_path != "relax.engine.rollout.sglang_rollout.generate_rollout":
        unsupported.append(f"custom rollout_function_path={args.rollout_function_path}")
    if args.custom_generate_function_path is not None:
        unsupported.append(f"custom generate_function_path={args.custom_generate_function_path}")
    if args.qkv_format != "thd":
        unsupported.append(f"qkv_format={args.qkv_format}")
    if not custom_parallel_layout and args.context_parallel_size <= 1:
        unsupported.append(f"context_parallel_size={args.context_parallel_size}")
    if args.tensor_model_parallel_size != 1 or args.sequence_parallel:
        unsupported.append("TP>1/sequence parallel")
    if args.dynamic_context_parallel:
        unsupported.append("dynamic CP")
    if args.enable_mtp_training or args.sglang_speculative_algorithm:
        unsupported.append("MTP/speculative decoding")
    if getattr(args, "sglang_enable_hierarchical_cache", False):
        unsupported.append("SGLang hierarchical cache")
    if args.dsa_indexer_loss_coeff not in (None, 0, 0.0):
        unsupported.append(f"dsa_indexer_loss_coeff={args.dsa_indexer_loss_coeff}")
    if args.recompute_granularity == "full" and args.recompute_method != "uniform":
        unsupported.append(f"full recompute_method={args.recompute_method}")
    if getattr(args, "overlap_moe_expert_parallel_comm", False):
        unsupported.append("combined-1f1b")
    if unsupported:
        raise ValueError("--use-rollout-indexer-replay: " + ", ".join(unsupported))
    if validator is not None:
        if not callable(validator):
            raise TypeError("Custom initializer validate_indexer_replay_args must be callable")
        unsupported.extend(validator(args))
    else:
        if getattr(args, "multimodal_keys", None) is not None:
            unsupported.append("multimodal model")
        if not args.allgather_cp or args.cp_partition_mode != "contiguous":
            unsupported.append("non-contiguous/non-allgather CP")
        if not args.sglang_enable_dp_attention:
            unsupported.append("SGLang attention TP>1")
    if unsupported:
        raise ValueError(
            "--use-rollout-indexer-replay requires colocated Megatron THD, static CP>1, TP1 training, "
            "no MTP, zero indexer teacher-loss coefficient, and a supported model layout; "
            f"unsupported settings: {', '.join(unsupported)}."
        )
