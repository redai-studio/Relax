# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace

from relax.distributed.replay_manager import replay_fields, rollout_kinds
from relax.engine.sft.runtime import is_embedding_sft_mode, is_preference_mode, is_sft_mode
from relax.utils.agentic_obs import agentic_obs_enabled
from relax.utils.agentic_obs.records import OBSERVATION_DATA_FIELDS
from relax.utils.data.image_refs import sft_multimodal_data_fields
from relax.utils.env import Envs
from relax.utils.sampling_mask import SAMPLING_MASK_FIELDS
from relax.utils.score_centering import SCORE_CENTERING_TRAIN_FIELDS
from relax.utils.training.metadata_metrics import METADATA_GROUP_FIELD, metadata_metrics_enabled


PREFERENCE_DATA_FIELDS = (
    "pair_ids",
    "chosen_tokens",
    "rejected_tokens",
    "chosen_loss_masks",
    "rejected_loss_masks",
    "chosen_total_lengths",
    "rejected_total_lengths",
)


def base_rollout_fields(args: Namespace) -> list[str]:
    fields = [
        "tokens",
        "total_lengths",
        "response_lengths",
        "loss_masks",
        "rollout_log_probs",
        "rewards",
        "sample_indices",
        "sample_index_mask_sums",
        "group_index",
    ]
    if args.multimodal_keys is not None:
        fields.append("multimodal_train_inputs")
    if agentic_obs_enabled(args):
        # Produced by convert_samples_to_train_data under the same gate.
        fields.extend(OBSERVATION_DATA_FIELDS)
    return fields


def build_data_fields(args: Namespace, *, consumer: str = "actor") -> list[str]:
    """Decide which fields to pull from TransferQueue for training.

    PPO uses ``consumer`` to select critic, advantages, or actor inputs.
    Sampling support is requested only by the actor, for every algorithm.
    """
    if is_preference_mode(args):
        return list(PREFERENCE_DATA_FIELDS)
    if is_sft_mode(args):
        fields = ["tokens", "total_lengths", "response_lengths", "loss_masks"]
        if getattr(args, "_sft_dataset_names", ()) and args.task_type == "causal_lm":
            fields.append("dataset_ids")
        if metadata_metrics_enabled(args) and args.task_type == "causal_lm":
            fields.append(METADATA_GROUP_FIELD)
        if Envs.RELAX_SFT_PRE_SHIFTED_LABELS:
            fields.append("pre_shifted_labels")
        if args.task_type == "seq_cls":
            fields.append("classification_labels")
        fields.extend(sft_multimodal_data_fields(args))
        if is_embedding_sft_mode(args) and "multimodal_train_inputs" not in fields:
            # One TQ row retains both tokenized branches even for text-only PT.
            fields.append("multimodal_train_inputs")
        return replay_fields(fields)

    from relax.algorithms import algorithm_needs_critic

    has_critic = algorithm_needs_critic(args)

    if has_critic and consumer == "critic":
        return replay_fields(base_rollout_fields(args), kinds=rollout_kinds(args))

    if has_critic and consumer == "advantages":
        # PPO colocate never runs actor_fwd, so ref/log_probs are only
        # requested when kl_coef != 0 (i.e. an actor_fwd role is present).
        fields = base_rollout_fields(args)
        fields.append("values")
        if args.kl_coef != 0:
            if not args.use_rollout_logprobs and not args.true_on_policy_mode:
                fields.append("log_probs")
            fields.append("ref_log_probs")
        if args.use_opd:
            from relax.utils.opd.opd_utils import consume_opd_train_data

            consume_opd_train_data(fields, args)
        return replay_fields(fields, kinds=rollout_kinds(args))

    fields = base_rollout_fields(args)
    if consumer == "actor" and getattr(args, "use_rollout_sampling_replay", False):
        fields.extend(SAMPLING_MASK_FIELDS)
    if args.advantage_estimator == "score_centering":
        fields.extend(SCORE_CENTERING_TRAIN_FIELDS)
    if args.use_rollout_indexer_replay:
        fields.append("rollout_indexer_topk")
    if has_critic:
        # PPO colocate: actor consumes critic's ``values`` and computes GAE
        # inline. Fully_async: standalone Advantages service produces
        # ``advantages``/``returns``, actor just pulls the finished tensors.
        if args.fully_async and not args.hybrid:
            fields.extend(["advantages", "returns"])
        else:
            fields.append("values")
            if args.kl_coef != 0:
                fields.append("ref_log_probs")
        # log_probs is produced inline by actor's forward pass in train_actor
        # (see relax/backends/megatron/actor.py). PPO does not deploy an
        # actor_fwd role in any mode, so nothing writes log_probs to the
        # TransferQueue; requesting it here would hang async_get_meta.
        if args.kl_coef != 0 or args.use_kl_loss:
            if "ref_log_probs" not in fields:
                fields.append("ref_log_probs")
    if args.use_opd:
        from relax.utils.opd.opd_utils import consume_opd_train_data

        consume_opd_train_data(fields, args)
    return replay_fields(fields, kinds=rollout_kinds(args))


def build_async_train_data_fields(args: Namespace) -> list[str]:
    """Fields consumed by the pure fully-async Megatron training RPC."""
    data_fields = base_rollout_fields(args) + ["advantages", "returns"]
    if getattr(args, "use_rollout_sampling_replay", False):
        data_fields.extend(SAMPLING_MASK_FIELDS)
    # In true on-policy mode, actor_fwd is absent and old_log_probs is
    # recomputed inline from the train forward (see policy_loss_function).
    if args.advantage_estimator == "score_centering":
        data_fields.extend(SCORE_CENTERING_TRAIN_FIELDS)
    if not args.true_on_policy_mode:
        data_fields.append("log_probs")
    if args.kl_coef != 0 or args.use_kl_loss:
        data_fields.append("ref_log_probs")
    if args.use_opd:
        from relax.utils.opd.opd_utils import consume_opd_train_data

        consume_opd_train_data(data_fields, args)
    return replay_fields(data_fields, kinds=rollout_kinds(args))
