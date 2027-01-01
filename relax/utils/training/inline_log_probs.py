# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Automatic eligibility for reusing a synchronous GRPO training forward."""

from argparse import Namespace
from collections.abc import Callable, Iterable, Sequence

from relax.algorithms.spec import ALGORITHM_SPECS


def _is_explicit_zero(value: object) -> bool:
    """Return True only for an explicit numeric zero (rejecting None and bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0


def colocate_log_probs_reuse_blockers(
    args: Namespace,
    num_microbatches: Sequence[int],
    *,
    backup_tags: Iterable[str],
    rollout_data_postprocess: Callable | None,
) -> list[str]:
    """Return reasons colocate training cannot reuse its forward as old_log_probs.

    An empty list means the single-update on-policy training forward is safe to
    reuse as ``old_log_probs`` (gated by ``--true-on-policy-mode``). Any
    unsupported configuration retains the framework's normal ``compute_log_prob``
    forward pass.
    """
    required = {
        "colocate": True,
        "true_on_policy_mode": True,
        "fully_async": False,
        "hybrid": False,
        "loss_type": "policy_loss",
        "compute_advantages_and_returns": True,
        "num_iters_per_train_update": 1,
        "max_staleness": 0,
        "update_weights_interval": 1,
        "partial_rollout": False,
        "use_dynamic_global_batch_size": False,
        # Static/dynamic CP would need CP-sliced zero-KL shapes in loss.py.
        "context_parallel_size": 1,
        "dynamic_context_parallel": False,
        "hidden_dropout": 0.0,
        "attention_dropout": 0.0,
        "fp16": False,
        "fp8": None,
        "fp4": None,
        "fp8_param_gather": False,
        "moe_input_jitter_eps": None,
        "moe_router_force_load_balancing": False,
        "moe_router_force_biased": None,
        "moe_expert_capacity_factor": None,
        "moe_aux_loss_coeff": 0.0,
        "kl_coef": 0.0,
        "use_kl_loss": False,
        "use_opd": False,
        "use_critic": False,
        "keep_old_actor": False,
        "use_rollout_logprobs": False,
        "use_rollout_indexer_replay": False,
        "enable_mtp_training": False,
        "use_opsm": False,
        "recompute_loss_function": False,
        "custom_tis_function_path": None,
        "custom_pg_loss_reducer_function_path": None,
        "custom_loss_function_path": None,
        "custom_model_provider_path": None,
        "custom_megatron_before_log_prob_hook_path": None,
        "custom_megatron_before_train_step_hook_path": None,
    }
    invalid = [name for name, expected in required.items() if getattr(args, name, None) != expected]

    spec = ALGORITHM_SPECS.get(getattr(args, "advantage_estimator", None))
    if spec is None or spec.needs_critic:
        invalid.append("advantage_estimator")

    pp_size = getattr(args, "pipeline_model_parallel_size", 1)
    if not isinstance(pp_size, int) or isinstance(pp_size, bool) or pp_size < 1:
        invalid.append("pipeline_model_parallel_size")

    if getattr(args, "moe_router_enable_expert_bias", False):
        if not _is_explicit_zero(getattr(args, "moe_router_bias_update_rate", None)):
            invalid.append("moe_router_bias_update_rate")

    # R2 (use_routing_replay=True, use_rollout_routing_replay=False) relies on
    # compute_log_prob to record train-side routing. Both disabled (False, False)
    # and R3 rollout replay (True, True) do not record during compute_log_prob.
    use_routing_replay = bool(getattr(args, "use_routing_replay", False))
    use_rollout_routing_replay = bool(getattr(args, "use_rollout_routing_replay", False))
    if use_routing_replay != use_rollout_routing_replay:
        invalid.append("use_routing_replay_requires_rollout_replay_or_disabled")

    rbs = getattr(args, "rollout_batch_size", None)
    nsp = getattr(args, "n_samples_per_prompt", None)
    gbs = getattr(args, "global_batch_size", None)
    if rbs is None or nsp is None or gbs is None or rbs * nsp != gbs:
        invalid.append("rollout size must equal global_batch_size")
    if len(num_microbatches) != 1:
        invalid.append("exactly one optimizer step per rollout is required")
    if getattr(args, "num_steps_per_rollout", None) not in (None, 1):
        invalid.append("num_steps_per_rollout")
    if getattr(args, "moe_router_load_balancing_type", None) not in ("none", ["none"], ("none",)):
        invalid.append("moe_router_load_balancing_type")
    if set(backup_tags) - {"actor"}:
        invalid.append("reference, teacher, or old-actor weights")
    if getattr(args, "use_rollout_entropy", False):
        invalid.append("use_rollout_entropy")
    if (getattr(args, "lora_rank", 0) or 0) > 0 and (getattr(args, "lora_dropout", 0.0) or 0.0) != 0.0:
        invalid.append("lora_dropout")
    if rollout_data_postprocess is not None:
        invalid.append("rollout_data_postprocess")
    return invalid


def can_reuse_colocate_log_probs(
    args: Namespace,
    num_microbatches: Sequence[int],
    *,
    backup_tags: Iterable[str],
    rollout_data_postprocess: Callable | None,
) -> bool:
    """Check actual per-rollout state without changing the algorithm or
    arguments."""
    return not colocate_log_probs_reuse_blockers(
        args,
        num_microbatches,
        backup_tags=backup_tags,
        rollout_data_postprocess=rollout_data_postprocess,
    )


def colocate_custom_loss_inline_log_probs_blockers(
    args: Namespace,
    num_microbatches: Sequence[int],
    *,
    backup_tags: Iterable[str],
    rollout_data_postprocess: Callable | None,
) -> list[str]:
    """Return blockers preventing opt-in inline old log-probs for custom-loss
    GRPO.

    Unlike :func:`can_reuse_colocate_log_probs`, this opt-in gate (enabled via
    ``RELAX_INLINE_OLD_LOG_PROBS=1``) allows single-update colocate GRPO with
    ``loss_type="custom_loss"``, PP/CP > 1, a separate ``ref`` backup, and
    frozen MoE router biases. The custom loss must fall back to detached
    current-policy log-probs when ``batch.get("log_probs") is None``.
    """
    checks = {
        "colocate": bool(getattr(args, "colocate", False)),
        "not_fully_async": not getattr(args, "fully_async", False),
        "not_hybrid": not getattr(args, "hybrid", False),
        "not_routing_replay": not getattr(args, "use_routing_replay", False),
        "not_indexer_replay": not getattr(args, "use_rollout_indexer_replay", False),
        "not_keep_old_actor": not getattr(args, "keep_old_actor", False),
        "not_use_critic": not getattr(args, "use_critic", False),
        "not_use_opd": not getattr(args, "use_opd", False),
        "not_use_rollout_logprobs": not getattr(args, "use_rollout_logprobs", False),
        "not_use_rollout_entropy": not getattr(args, "use_rollout_entropy", False),
        "not_partial_rollout": not getattr(args, "partial_rollout", False),
        "not_dynamic_cp": not getattr(args, "dynamic_context_parallel", False),
        "not_dynamic_gbs": not getattr(args, "use_dynamic_global_batch_size", False),
        "not_mismatch_metrics": not getattr(args, "get_mismatch_metrics", False),
        "no_before_log_prob_hook": getattr(args, "custom_megatron_before_log_prob_hook_path", None) is None,
        "no_before_train_step_hook": getattr(args, "custom_megatron_before_train_step_hook_path", None) is None,
        "grpo": getattr(args, "advantage_estimator", None) == "grpo",
        "custom_loss": getattr(args, "loss_type", None) == "custom_loss",
        "compute_advantages": bool(getattr(args, "compute_advantages_and_returns", True)),
        "kl_coef_0": getattr(args, "kl_coef", None) == 0.0,
        "staleness_0": getattr(args, "max_staleness", None) == 0,
        "update_interval_1": getattr(args, "update_weights_interval", None) == 1,
        "iters_per_update_1": getattr(args, "num_iters_per_train_update", None) == 1,
        "steps_per_rollout_1": getattr(args, "num_steps_per_rollout", None) in (None, 1),
        "hidden_dropout_0": getattr(args, "hidden_dropout", None) == 0.0,
        "attn_dropout_0": getattr(args, "attention_dropout", None) == 0.0,
        "no_lora_dropout": (getattr(args, "lora_rank", 0) or 0) <= 0
        or (getattr(args, "lora_dropout", 0.0) or 0.0) == 0.0,
        "no_moe_input_jitter": getattr(args, "moe_input_jitter_eps", None) is None,
        "no_forced_load_balancing": not getattr(args, "moe_router_force_load_balancing", False),
        "no_forced_biased_routing": getattr(args, "moe_router_force_biased", None) is None,
        "no_expert_capacity": getattr(args, "moe_expert_capacity_factor", None) is None,
        "no_fp8": getattr(args, "fp8", None) is None,
        "no_fp4": getattr(args, "fp4", None) is None,
        "no_fp8_param_gather": not getattr(args, "fp8_param_gather", False),
        "bias_rate_0": getattr(args, "moe_router_bias_update_rate", 0) == 0,
        "lb_none": getattr(args, "moe_router_load_balancing_type", "none") in ("none", ["none"], None),
        "one_step": len(num_microbatches) == 1,
        "full_rollout_gbs": args.rollout_batch_size * args.n_samples_per_prompt == args.global_batch_size,
        "no_postprocess": rollout_data_postprocess is None,
        "only_actor_or_ref_backups": not (set(backup_tags) - {"actor", "ref"}),
    }
    return [name for name, ok in checks.items() if not ok]
