# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Multimodal rollout payloads must flow through the fsdp_turbo GRPO
converter."""

from argparse import Namespace

import numpy as np
import torch

from relax.distributed.replay_manager import replay_data_manager
from relax.utils.training.data_fields import build_data_fields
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


def test_multimodal_rollout_preserves_image_spans_and_replay_rows() -> None:
    args = _args(
        use_rollout_routing_replay=True,
        debug_train_only=False,
        num_layers=2,
        moe_router_topk=2,
        num_experts=4,
        use_rollout_logprobs=False,
        fully_async=False,
        hybrid=False,
        colocate=True,
        task_type="causal_lm",
        true_on_policy_mode=False,
    )
    image = {
        "pixel_values": torch.arange(48, dtype=torch.float32).reshape(4, 12),
        "image_grid_hws": torch.tensor([[2, 2]]),
        "image_spans": torch.tensor([[1, 1]]),
    }
    routes = np.array([[[0, 1], [3, 2]], [[1, 0], [2, 3]], [[2, 1], [3, 0]]], dtype=np.int32)
    sample = Sample(
        index=0,
        group_index=0,
        tokens=[7, 1, 3, 4],
        multimodal_train_inputs=image,
        response_length=1,
        rollout_log_probs=[-0.2],
        rollout_routed_experts=routes,
        reward=1,
    )
    batch = convert_samples_to_train_data(args, [sample])
    fields = build_data_fields(args, consumer="actor")
    assert {"multimodal_train_inputs", "rollout_routed_experts"} <= set(fields) <= set(batch.keys())
    for name, expected in image.items():
        torch.testing.assert_close(batch["multimodal_train_inputs"][0][name], expected)
    received = replay_data_manager.receive("rollout_routed_experts", batch["rollout_routed_experts"], device="cpu")
    np.testing.assert_array_equal(received[0].reshape(routes.shape).numpy(), routes)
