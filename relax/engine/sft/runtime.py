# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Mode predicates and naming helpers shared across offline training.

These are the bits previously duplicated as ``_sft_*`` private functions in
``backends/megatron/actor.py`` and ``components/actor.py``. Centralising them
here keeps the dispatchers in those files to one-line calls.
"""

import math
from argparse import Namespace
from collections.abc import Mapping
from typing import Any

import numpy as np

from relax.utils.env import Envs, resolve_in
from relax.utils.training.intervals import interval_is_due


def resolve_sft_eval_split(total_size: int, eval_size: float | int | None) -> tuple[int, int]:
    """Return ``(train_size, eval_size)`` for an SFT split."""
    if eval_size is None:
        return total_size, 0
    if eval_size < 1:
        n_eval = max(1, int(total_size * eval_size))
    else:
        n_eval = int(eval_size)
    n_eval = min(n_eval, max(total_size - 1, 0))
    return total_size - n_eval, n_eval


def resolve_sft_split_indices(
    total_size: int, eval_size: float | int | None, seed: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return deterministic, disjoint train/eval row IDs in ms-swift order.

    ms-swift draws a seed from ``RandomState(data_seed)`` for the Hugging Face
    ``train_test_split`` call. The test rows are the leading part of that
    permutation and the train rows are the remainder. It then draws separate
    seeds to shuffle the train and eval datasets. Training applies its shuffle
    later in :class:`IndexManager`; eval has no sampler, so its dataset shuffle
    is applied here.
    """
    train_size, n_eval = resolve_sft_eval_split(total_size, eval_size)
    random_state = np.random.RandomState(seed)
    seed_max = np.iinfo(np.int32).max
    split_seed = int(random_state.randint(0, seed_max))
    split_indices = np.random.default_rng(split_seed).permutation(total_size)
    eval_indices_array = split_indices[:n_eval]
    train_indices_array = split_indices[n_eval : n_eval + train_size]

    # Consume the train dataset-shuffle seed here to preserve ms-swift's RNG
    # sequence. SFTStreamingDataset applies this draw via
    # ``dataset_seed_offset=1`` before the Megatron sampler permutation.
    random_state.randint(0, seed_max)
    eval_shuffle_seed = int(random_state.randint(0, seed_max))
    eval_order = np.random.default_rng(eval_shuffle_seed).permutation(n_eval)

    train_indices = tuple(int(index) for index in train_indices_array)
    eval_indices = tuple(int(index) for index in eval_indices_array[eval_order])
    return train_indices, eval_indices


def is_sft_mode(args: Namespace) -> bool:
    """Return whether the normalized training objective is SFT."""
    return getattr(args, "loss_type", None) == "sft"


def is_embedding_task(args: Namespace) -> bool:
    """Return whether the model produces a pooled sequence representation."""
    return args.task_type == "embedding"


def is_embedding_sft_mode(args: Namespace) -> bool:
    """Return whether the offline trainer should consume embedding pairs."""
    return is_sft_mode(args) and is_embedding_task(args)


def is_i2i_sft(args: Namespace) -> bool:
    """Image-edit supervision uses its own data contract within SFT."""
    return is_sft_mode(args) and args.generation_task == "i2i"


def is_dpo_mode(args: Namespace) -> bool:
    """Return whether the normalized training objective is DPO."""
    return getattr(args, "loss_type", None) == "dpo"


def is_rm_mode(args: Namespace) -> bool:
    """Return whether the normalized training objective is reward modeling."""
    return getattr(args, "loss_type", None) == "rm"


def is_lightning_opd_mode(args: Namespace) -> bool:
    return getattr(args, "loss_type", None) == "lightning_opd"


def is_offline_mode(args: Namespace) -> bool:
    """Return whether training consumes offline datasets instead of rollouts.

    Shared by argparse, controller wiring, components, and the Megatron
    backend.
    """
    return getattr(args, "loss_type", None) in {"sft", "dpo", "rm", "lightning_opd"}


def is_preference_mode(args: Namespace) -> bool:
    return getattr(args, "loss_type", None) in {"dpo", "rm"}


def validate_lightning_opd_args(args: Namespace) -> None:
    """The offline batch supplies fixed trajectories; the live actor supplies
    the old policy."""
    if not is_lightning_opd_mode(args):
        return
    if args.train_backend != "megatron" or args.task_type != "causal_lm":
        raise ValueError("lightning_opd requires the Megatron causal LM backend")
    if args.advantage_estimator != "grpo" or args.rollout_temperature != 1 or args.n_samples_per_prompt != 1:
        raise ValueError("lightning_opd uses the clipped policy loss with temperature 1 and one response per row")
    steps_per_rollout = args.num_steps_per_rollout
    global_batch_size = args.global_batch_size
    if global_batch_size is None and steps_per_rollout and args.rollout_batch_size is not None:
        # This check runs before relax_validate_args derives --global-batch-size from these options.
        global_batch_size = args.rollout_batch_size * args.n_samples_per_prompt // steps_per_rollout
    if global_batch_size is None and args.rollout_batch_size is not None:
        # Megatron would fill the gap with micro_batch_size * data_parallel_size, so each update would
        # train on part of the offline batch while step counts and metrics still follow the rollout size.
        raise ValueError(
            "lightning_opd requires --global-batch-size to equal --rollout-batch-size; "
            f"pass --global-batch-size {args.rollout_batch_size}"
        )
    if (
        args.rollout_batch_size is not None
        and global_batch_size is not None
        and args.rollout_batch_size != global_batch_size
    ):
        raise ValueError("lightning_opd requires one global batch per offline update")
    if steps_per_rollout not in (None, 1):
        raise ValueError("lightning_opd requires one optimizer step per offline batch")
    if args.context_parallel_size != 1 or args.dynamic_context_parallel:
        raise ValueError("lightning_opd uses per-sample reduction and requires context parallel size 1")
    if args.sft_oversize_strategy != "keep":
        raise ValueError(
            "lightning_opd rejects over-length trajectories while loading and does not support --sft-oversize-strategy"
        )
    if not args.use_gloo_process_groups:
        raise ValueError("lightning_opd gathers data-parallel metrics over Gloo and requires Gloo process groups")
    if args.sft_training_mode != "sft":
        raise ValueError("lightning_opd trains on cached responses and does not support --sft-training-mode cpt")
    conflicts = (
        "debug_rollout_only",
        "debug_train_only",
        "load_debug_rollout_data",
        "use_opd",
        "opd_type",
        "opd_teacher_url",
        "teacher_hf_checkpoint",
        "opd_teacher_load",
        "opd_teacher_routes",
        "opd_loss_coef",
        "use_rollout_logprobs",
        "true_on_policy_mode",
        "keep_old_actor",
        "normalize_advantages",
        "use_tis",
        "use_opsm",
        "get_mismatch_metrics",
        "use_kl_loss",
        "use_routing_replay",
        "use_rollout_routing_replay",
        "kl_coef",
        "kl_loss_coef",
        "entropy_coef",
        "calculate_per_token_loss",
        "custom_pg_loss_reducer_function_path",
        "fully_async",
        "hybrid",
        # Without a rollout engine, colocation and offload only snapshot weights to CPU after every step.
        "colocate",
        "offload_train",
        # The SFT wholepack sampler and multi-turn rollout metrics do not apply to fixed trajectories.
        "sft_wholepack",
        "log_multi_turn",
        # Rows carry the rendered prompt, sampled IDs and mask, so SFT rendering, masking and chunked-logit
        # options would otherwise be ignored without notice.
        "sft_chunked_logits",
        "apply_chat_template",
        "apply_chat_template_kwargs",
        "system_prompt",
        "label_key",
        "conversation_key_map",
        "sft_mask_reasoning",
        "sft_loss_last_turn_only",
        "sft_ignore_empty_think",
        "multimodal_keys",
        "mtp_only_training",
        "enable_mtp_training",
        "custom_dataset_class_path",
        "eval_prompt_data",
        "eval_size",
        "sft_predict_interval",
    )
    active = [key for key in conflicts if getattr(args, key)]
    # relax_validate_args folds --offload into offload_train and deletes it before the --custom-config-path
    # re-check, so the field exists there only when the YAML sets it again.
    if getattr(args, "offload", False):
        active.append("offload")
    if active:
        raise ValueError(f"lightning_opd does not support {', '.join(active)}")


def validate_lightning_opd_dropout(config: Any) -> None:
    """The pre-update student forward runs in eval mode, so training dropout
    would make the clip ratio compare two different policies."""
    if config.hidden_dropout != 0.0 or config.attention_dropout != 0.0:
        raise ValueError(
            "lightning_opd requires hidden_dropout and attention_dropout of 0.0 in the student model, got "
            f"{config.hidden_dropout} and {config.attention_dropout}. Pass --hidden-dropout 0 --attention-dropout 0; "
            "with --megatron-to-hf-mode bridge both values come from the checkpoint config."
        )


def validate_preference_args(args: Namespace) -> None:
    """Reject unsupported preference configurations before Serve starts."""
    if not is_preference_mode(args):
        return
    if is_rm_mode(args) and args.save_hf is not None:
        raise ValueError("RM training does not support --save-hf; use native Megatron checkpoints for RM persistence")

    if getattr(args, "sft_async_prepack", False):
        raise ValueError("preference objectives v1 do not support --sft-async-prepack")
    if args.task_type != "causal_lm":
        raise ValueError("preference objectives require --task-type causal_lm")
    if args.mtp_only_training:
        raise ValueError("preference objectives v1 do not support MTP-only training")
    if getattr(args, "custom_dataset_class_path", None):
        raise ValueError("preference objectives do not support --custom-dataset-class")
    if getattr(args, "multimodal_keys", None) is not None:
        raise ValueError("preference objectives v1 support pure text only")
    if int(args.n_samples_per_prompt) != 1:
        raise ValueError("preference objectives require --n-samples-per-prompt 1")
    topology = {
        "tensor_model_parallel_size": int(getattr(args, "tensor_model_parallel_size", 1) or 1),
        "pipeline_model_parallel_size": int(getattr(args, "pipeline_model_parallel_size", 1) or 1),
        "context_parallel_size": int(getattr(args, "context_parallel_size", 1) or 1),
    }
    invalid = {name: size for name, size in topology.items() if size != 1}
    if invalid:
        raise ValueError(f"preference objectives v1 require TP=CP=PP=1, got {invalid}")
    if getattr(args, "dynamic_context_parallel", False):
        raise ValueError("preference objectives v1 do not support dynamic context parallelism")
    if args.qkv_format != "thd":
        raise ValueError("preference objectives v1 require --qkv-format thd")
    if args.fully_async or args.hybrid:
        raise ValueError("preference objectives v1 support synchronous offline training only")
    if not getattr(args, "use_gloo_process_groups", False):
        raise ValueError("preference objectives require --use-gloo-process-groups for DP iterator control data")
    if args.sft_chunked_logits or args.enable_mtp_training:
        raise ValueError("preference objectives v1 do not support SFT chunked logits or MTP")
    if getattr(args, "calculate_per_token_loss", False):
        raise ValueError("preference objectives use pair reduction and reject --calculate-per-token-loss")
    if int(args.lora_rank or 0) > 0:
        raise ValueError("preference objectives v1 do not support LoRA")
    if (
        float(getattr(args, "hidden_dropout", 0.0) or 0.0) != 0.0
        or float(getattr(args, "attention_dropout", 0.0) or 0.0) != 0.0
    ):
        raise ValueError("preference objectives require hidden and attention dropout to be 0.0")
    if args.sft_predict_interval is not None:
        raise ValueError("preference objectives do not use SFT generation prediction")
    max_length = int(args.preference_max_length or 0)
    max_completion_length = int(args.preference_max_completion_length or 0)
    if max_length <= 0 or max_completion_length <= 0:
        raise ValueError("preference length limits must be positive")
    if max_completion_length > max_length:
        raise ValueError("--preference-max-completion-length must not exceed --preference-max-length")
    seq_length = int(getattr(args, "seq_length", max_length) or max_length)
    if max_length > seq_length:
        raise ValueError("--preference-max-length must not exceed --seq-length")
    if not is_dpo_mode(args) and args.dpo_reference_free:
        raise ValueError("--dpo-reference-free is valid only with --loss-type dpo")
    if is_dpo_mode(args):
        beta = float(args.dpo_beta)
        if not math.isfinite(beta) or beta <= 0:
            raise ValueError(f"--dpo-beta must be finite and positive, got {beta}")
        likelihood_temperature = float(getattr(args, "rollout_temperature", 1.0))
        if not math.isfinite(likelihood_temperature) or likelihood_temperature != 1.0:
            raise ValueError(
                "DPO requires --rollout-temperature 1.0 so sampling temperature does not scale "
                "policy/reference likelihood logits"
            )
        if not args.dpo_reference_free and args.ref_update_interval is not None:
            raise ValueError("standard DPO requires a frozen reference and rejects --ref-update-interval")
        if not args.dpo_reference_free and not getattr(args, "enable_weights_backuper", False):
            raise ValueError("standard DPO requires --enable-weights-backuper for actor/ref snapshots")


def should_skip_sft_weight_management(
    args: Namespace,
    *,
    with_ref: bool = False,
    with_opd_teacher: bool = False,
) -> bool:
    """Skip snapshots and rollout sync for offline objectives that train only
    the live actor.

    Checkpoint saves and local loss evaluation read the live model. Generation
    prediction, reference/teacher forwards, and offload still retain their
    existing weight-management paths.
    """
    return bool(
        (is_sft_mode(args) or is_lightning_opd_mode(args))
        and args.sft_predict_interval is None
        and not args.offload_train
        and not with_ref
        and not with_opd_teacher
        and not args.keep_old_actor
    )


def should_bypass_main_output_layer(args: Namespace) -> bool:
    """Return whether training needs hidden states instead of main language-
    model logits."""
    return args.mtp_only_training or should_use_sft_chunked(args) or is_embedding_sft_mode(args)


def should_use_sft_chunked(args: Namespace) -> bool:
    """Return whether regular SFT explicitly enabled chunked language-model
    logits."""
    return is_sft_mode(args) and args.sft_chunked_logits


def sft_partition_prefix(args: Namespace) -> str:
    """Keep image SFT queue state isolated across Controller attempts."""
    if is_i2i_sft(args):
        attempt_id = getattr(args, "_i2i_sft_attempt_id", None)
        if not attempt_id:
            raise ValueError("Image SFT queue attempt must be initialized before starting workers")
        return f"sft_{attempt_id}_"
    return "sft_" if is_offline_mode(args) else "train_"


def sft_partition_id(args: Namespace, step: int) -> str:
    return f"{sft_partition_prefix(args)}{step}"


def sft_tq_num_shards(args: Namespace, *, runtime_env: Mapping[str, str] | None = None) -> int:
    """Number of TQ shard partitions per SFT step.

    Kept as an env knob while this path is experimental so launch scripts can
    do A/B tests without adding a public CLI surface.
    """
    if not is_sft_mode(args) or not getattr(args, "sft_async_prepack", False):
        return 1
    if runtime_env is not None and "RELAX_SFT_TQ_SHARDS" in runtime_env:
        return max(1, resolve_in("RELAX_SFT_TQ_SHARDS", runtime_env))
    return max(1, Envs.RELAX_SFT_TQ_SHARDS)


def sft_partition_ids(args: Namespace, step: int) -> list[str]:
    base_partition_id = sft_partition_id(args, step)
    num_shards = sft_tq_num_shards(args)
    if num_shards == 1:
        return [base_partition_id]
    return [f"{base_partition_id}_shard_{shard_id}_of_{num_shards}" for shard_id in range(num_shards)]


def sft_logical_partition_id(partition_id: str) -> str:
    marker = "_shard_"
    if partition_id.startswith("sft_") and marker in partition_id:
        return partition_id.split(marker, 1)[0]
    return partition_id


def sft_task_name(args: Namespace, *, component: str = "actor") -> str:
    """Return the TransferQueue task name.

    ``component`` distinguishes ``components/actor.py`` (uses ``train_actor``
    for RL reset/clear) from ``backends/megatron/actor.py`` (uses ``train``
    when consuming). Both use ``sft_train`` for offline training.
    """
    if is_offline_mode(args):
        return "sft_train"
    if component == "actor":
        return "train_actor"
    return "train"


def overlaps_sft_step_tail(args: Namespace) -> bool:
    """Use a bounded overlapped tail for synchronous SFT without inference
    readers."""
    return (
        is_sft_mode(args)
        and args.train_backend == "megatron"
        and getattr(args, "sft_async_prepack", False)
        and not args.fully_async
        and not args.hybrid
        and not getattr(args, "inference_recovery", False)
        and not args.debug_train_only
        and not args.eval_prompt_data
        and args.eval_size is None
        and not args.sft_predict_interval
    )


def should_run_sft_eval(args: Namespace, completed_steps: int) -> bool:
    """Return whether eval is due after ``completed_steps`` optimizer steps.

    Offline eval triggers at ``--eval-interval`` steps or epoch boundaries
    when an eval source is configured (either ``--eval-prompt-data`` or
    ``--eval-size``, mutually exclusive — see ``utils/arguments.py``).

    Pure Megatron path; no Rollout/SGLang involvement.
    """
    if not is_offline_mode(args):
        return False
    has_eval_source = bool(args.eval_prompt_data) or (args.eval_size is not None)
    if not has_eval_source:
        return False
    interval = getattr(args, "eval_interval", None)
    if interval is None:
        return False
    return interval_is_due(args, interval, completed_steps)


def should_run_sft_predict(args: Namespace, completed_steps: int) -> bool:
    """SFT periodic predict triggers after each completed interval.

    Argparse already validated ``--loss-type sft``, ``--save``, and the eval
    data source. Keep prediction exclusive to SFT.
    """
    if not is_sft_mode(args):
        return False
    interval = args.sft_predict_interval
    if interval is None or interval <= 0:
        return False
    return completed_steps > 0 and completed_steps % interval == 0


def evaluation_step_for_rollout(args: Namespace, rollout_id: int) -> int:
    """Map a zero-based training rollout to the evaluation step namespace."""
    return rollout_id + 1 if is_offline_mode(args) else rollout_id


def resident_sft_param_overlap_enabled(args: Namespace) -> bool:
    """Validate the opt-in resident SFT experiment before retaining gathers.

    This first implementation excludes periodic weight readers. Actor-side
    validation additionally checks there is no rollout manager/model swapping.
    Explicit save/sleep boundaries still synchronize any pending parameters.
    """
    if not Envs.RELAX_SFT_RESIDENT_PARAM_OVERLAP:
        return False
    required = ("use_distributed_optimizer", "overlap_grad_reduce", "overlap_param_gather")
    incompatible = (
        "fully_async",
        "hybrid",
        "use_critic",
        "keep_old_actor",
        "enable_mtp_training",
        "mtp_only_training",
        "eval_prompt_data",
        "eval_size",
        "sft_predict_interval",
        "save",
        "save_hf",
        "rotate_ckpt",
        "debug_train_only",
        "debug_rollout_only",
        "custom_megatron_before_train_step_hook_path",
    )
    if not is_sft_mode(args) or any(not getattr(args, name, False) for name in required):
        raise ValueError("Resident parameter overlap requires SFT and distributed optimizer with both overlap flags")
    conflicts = [name for name in incompatible if getattr(args, name, None)]
    if conflicts:
        raise ValueError(f"Resident SFT parameter overlap does not support: {', '.join(conflicts)}")
    if getattr(args, "moe_shared_expert_overlap", False) and not getattr(
        args, "_relax_shared_expert_gate_ready_verified", False
    ):
        raise ValueError("Shared resident overlap requires verified gate parameter readiness")
    return True
