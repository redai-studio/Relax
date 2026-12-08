# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""SFT-mode train() must request a smaller data_fields list and use sft_*
partition naming."""

from argparse import Namespace

import pytest
import torch


def _mk_actor_args(loss_type: str):
    return Namespace(
        loss_type=loss_type,
        task_type="causal_lm",
        advantage_estimator=None,
        hybrid=False,
        compute_advantages_and_returns=(loss_type not in {"sft", "dpo", "rm"}),
        debug_train_only=False,
        offload_train=False,
        offload_rollout=False,
        rollout_batch_size=2,
        n_samples_per_prompt=1,
        global_batch_size=2,
        use_rollout_routing_replay=False,
        use_rollout_indexer_replay=False,
        true_on_policy_mode=False,
        use_rollout_logprobs=False,
        kl_coef=0.0,
        multimodal_keys=None,
        use_opd=False,
        opd_type=None,
        opd_log_prob_top_k=0,
        generation_task=None,
    )


def test_sft_data_fields_excludes_rl_only_keys(monkeypatch):
    """In SFT mode, data_fields must NOT include rollout_log_probs / rewards /
    raw_reward."""
    from relax.utils.training.data_fields import build_data_fields

    args = _mk_actor_args(loss_type="sft")
    fields = build_data_fields(args)

    assert "tokens" in fields
    assert "loss_masks" in fields
    assert "total_lengths" in fields
    assert "response_lengths" in fields

    for forbidden in ("rollout_log_probs", "rewards", "raw_reward", "teacher_log_probs"):
        assert forbidden not in fields, f"SFT data_fields leaked RL key: {forbidden}"
    assert "dataset_ids" not in fields
    args._sft_dataset_names = ("general", "code")
    assert "dataset_ids" in build_data_fields(args)
    args.sft_metric_groups = {"fields": ["domain", "channel"]}
    assert "sft_metric_groups" in build_data_fields(args)
    args.sft_metric_groups = {"extractor": "business.groups.extract"}
    assert "sft_metric_groups" in build_data_fields(args)
    args.task_type = "seq_cls"
    assert "sft_metric_groups" not in build_data_fields(args)


@pytest.mark.parametrize("loss_type", ["dpo", "rm"])
def test_preference_data_fields_keep_pairs_atomic(loss_type):
    from relax.utils.training.data_fields import build_data_fields

    args = _mk_actor_args(loss_type=loss_type)
    args._sft_dataset_names = ("general", "code")

    fields = build_data_fields(args)

    assert fields == [
        "pair_ids",
        "chosen_tokens",
        "rejected_tokens",
        "chosen_loss_masks",
        "rejected_loss_masks",
        "chosen_total_lengths",
        "rejected_total_lengths",
    ]


def test_preference_rows_expand_before_generic_rollout_post_processing(monkeypatch):
    pytest.importorskip("megatron.core")
    from relax.utils.data import stream_dataloader

    rollout_data = {
        "pair_ids": [17],
        "chosen_tokens": [[1, 2, 3]],
        "rejected_tokens": [[1, 4]],
        "chosen_loss_masks": [[0, 1, 1]],
        "rejected_loss_masks": [[0, 1]],
        "chosen_total_lengths": [3],
        "rejected_total_lengths": [2],
    }
    args = Namespace(
        qkv_format="thd",
        is_vl_model=False,
        uses_unsplit_forward=False,
        use_opd=False,
        train_backend="megatron",
        kl_coef=0.0,
        true_on_policy_mode=False,
        use_rollout_logprobs=False,
        use_rollout_indexer_replay=False,
        generation_task=None,
        opd_fkl_entropy_gate=False,
    )
    monkeypatch.setattr(stream_dataloader.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))

    stream_dataloader.post_process_rollout_data(args, rollout_data)

    assert [tensor.tolist() for tensor in rollout_data["tokens"]] == [[1, 2, 3], [1, 4]]
    assert [tensor.tolist() for tensor in rollout_data["loss_masks"]] == [[0, 1, 1], [0, 1]]
    assert "pair_ids" not in rollout_data
    assert rollout_data["preference_pair_ids"] == [17]
    assert rollout_data["preference_branch_pair_ids"] == [17, 17]
    assert rollout_data["preference_pair_costs"] == [5]


def test_sequence_classification_sft_requests_classification_labels():
    from relax.utils.training.data_fields import build_data_fields

    args = _mk_actor_args(loss_type="sft")
    args.task_type = "seq_cls"
    args._sft_dataset_names = ("general", "code")

    fields = build_data_fields(args)

    assert "classification_labels" in fields
    assert "sample_weights" not in fields
    assert "dataset_ids" not in fields


def test_rl_data_fields_include_replay_metadata():
    """RL training exposes sample and group identity for replay."""
    from relax.utils.training.data_fields import build_data_fields

    args = _mk_actor_args(loss_type="policy_loss")
    fields = build_data_fields(args)

    for required in (
        "tokens",
        "loss_masks",
        "rollout_log_probs",
        "rewards",
        "sample_indices",
        "sample_index_mask_sums",
        "group_index",
    ):
        assert required in fields


@pytest.mark.parametrize("algorithm", ["grpo", "score_centering"])
def test_score_centering_requests_rollout_head_fields(algorithm):
    from relax.utils.training.data_fields import build_async_train_data_fields, build_data_fields

    args = _mk_actor_args(loss_type="policy_loss")
    args.advantage_estimator = algorithm
    args.kl_coef = 0.0
    args.use_kl_loss = False

    for build_fields in (build_data_fields, build_async_train_data_fields):
        fields = build_fields(args)
        for field in ("rollout_topk_token_ids", "rollout_topk_log_probs", "rollout_topk_support_complete"):
            assert (field in fields) == (algorithm == "score_centering")


def test_sft_partition_naming_uses_sft_prefix():
    """SFT mode → 'sft_{step}' / 'sft_train'; RL mode → 'train_{step}' /
    'train'."""
    from relax.engine.sft.runtime import sft_partition_id, sft_task_name

    args = _mk_actor_args(loss_type="sft")
    assert sft_partition_id(args, 7) == "sft_7"
    assert sft_task_name(args, component="backend") == "sft_train"

    rl_args = _mk_actor_args(loss_type="policy_loss")
    assert sft_partition_id(rl_args, 7) == "train_7"
    assert sft_task_name(rl_args, component="backend") == "train"


def test_image_preprocess_on_rank_requests_descriptor_field():
    """--sft-image-preprocess-on-rank swaps the pixel payload for image refs."""
    from relax.utils.data.image_refs import SFT_IMAGE_REFS_FIELD
    from relax.utils.training.data_fields import build_data_fields

    args = _mk_actor_args(loss_type="sft")
    args.multimodal_keys = {"image": "images"}

    assert SFT_IMAGE_REFS_FIELD not in build_data_fields(args)

    args.sft_image_preprocess_on_rank = True
    fields = build_data_fields(args)

    assert SFT_IMAGE_REFS_FIELD in fields
    assert "multimodal_train_inputs" in fields  # the producer grid stays
