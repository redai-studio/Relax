# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Multimodal rollout payloads must flow through the fsdp_turbo GRPO
converter."""

from argparse import Namespace

import torch

from relax.utils.types import Sample
from relax.utils.utils import convert_samples_to_train_data


def _args(**overrides):
    values = dict(
        fully_async=True,
        use_dynamic_batch_size=True,
        global_batch_size=512,
        num_iters_per_train_update=1,
        n_samples_per_prompt=8,
        advantage_estimator="grpo",
        rollout_top_logprobs_num=2,
        custom_convert_samples_to_train_data_path=None,
        custom_reward_post_process_path=None,
        agentic_custom_advantage_path=None,
        reward_key=None,
        rewards_normalization=False,
        debug_train_only=True,
        save_debug_rollout_data=None,
        use_rollout_indexer_replay=False,
        multimodal_keys={"image": "image"},
        use_opd=False,
        use_rollout_logprobs=True,
        true_on_policy_mode=True,
        kl_coef=0,
        use_kl_loss=False,
        train_backend="fsdp_turbo",
        loss_type="policy_loss",
    )
    values.update(overrides)
    return Namespace(**values)


def _samples(count=2):
    rows = []
    for index in range(count):
        rows.append(
            Sample(
                index=index,
                group_index=0,
                tokens=[0] + [1] * (3 + index),
                response_length=2,
                loss_mask=[1, 1],
                reward=1.0,
                multimodal_inputs={"image": torch.zeros(1, 3, 8, 8)},
                multimodal_train_inputs={"image_grid_thw": [1, 2, 2], "pixel_values": torch.zeros(4, 3)},
                status=Sample.Status.COMPLETED,
            )
        )
    return rows


def test_turbo_grpo_converts_multimodal_samples_to_train_data():
    samples = _samples()

    train_data = convert_samples_to_train_data(_args(), samples)

    assert train_data["multimodal_train_inputs"] == [sample.multimodal_train_inputs for sample in samples]
    assert train_data["total_lengths"] == [len(sample.tokens) for sample in samples]
    assert train_data["rewards"] == [1.0, 1.0]


def test_turbo_grpo_multimodal_batch_reaches_the_tensordict():
    samples = _samples()

    rollout_batch = convert_samples_to_train_data(_args(debug_train_only=False), samples)

    # dict_to_tensordict keeps MULTIMODAL_PAYLOAD_FIELDS as Python objects, so
    # the actor reads them through the non-tensor view.
    payload = rollout_batch.get_non_tensor("multimodal_train_inputs", None)
    if payload is None:
        payload = rollout_batch["multimodal_train_inputs"]
    assert payload == [sample.multimodal_train_inputs for sample in samples]
    assert rollout_batch["total_lengths"].tolist() == [len(sample.tokens) for sample in samples]
