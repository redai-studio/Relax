# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
from argparse import Namespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch

from relax.utils.training.flops_counter import SequenceFlopsEstimator


try:
    from relax.backends.megatron import actor as actor_module
except (ImportError, AssertionError) as exc:
    pytest.skip(f"relax.backends.megatron.actor unavailable: {exc}", allow_module_level=True)


def test_sft_prepack_flops_planner_uses_tp_alignment_and_rejects_media(monkeypatch):
    monkeypatch.setattr(actor_module.mpu, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(actor_module.mpu, "get_context_parallel_world_size", lambda: 1)
    actor = object.__new__(actor_module.MegatronTrainRayActor)
    actor.args = Namespace(
        max_tokens_per_gpu=9,
        data_pad_size_multiplier=1,
        flops_microbatch_packing=True,
        _flops_workload_estimator=SequenceFlopsEstimator(1, 1),
    )
    plan = actor._plan_sft_flops_microbatches({"total_lengths": [5, 4]})
    assert sorted(plan.partitions) == [[0], [1]]
    assert not plan.dummy_offsets
    with pytest.raises(ValueError, match="multimodal"):
        actor._plan_sft_flops_microbatches({"total_lengths": [5, 4], "multimodal_train_inputs": {"image": object()}})


def test_sft_prepacked_iterator_close_releases_device_batch_and_event():
    iterator = actor_module._SFTPrepackedDeviceIterator(
        packed_cpu=[],
        first_device_micro_batch=(actor_module.PrepackedBatch(), None),
        first_ready_event=object(),
        copy_stream=object(),
        device=torch.device("cpu"),
    )

    iterator.close()

    assert iterator._packed_cpu == []
    assert iterator._next_device_micro_batch is None
    assert iterator._next_ready_event is None


def test_sft_peer_error_agreement_propagates_peer_failure(monkeypatch):
    groups = []

    def mark_peer_error(error_flag, *, op, group):
        groups.append(group)
        error_flag.fill_(1)

    monkeypatch.setattr(actor_module.dist, "all_reduce", mark_peer_error)

    with pytest.raises(RuntimeError, match="failed on a peer rank"):
        actor_module._raise_if_sft_peer_error(
            None,
            phase="validation",
            device=torch.device("cpu"),
            tp_group="tp",
            dp_group="dp",
        )

    assert groups == ["tp", "dp"]


def test_sft_lookahead_pauses_on_checkpoint_boundary(monkeypatch):
    monkeypatch.setattr(actor_module, "should_run_sft_eval", lambda *_args: False)
    monkeypatch.setattr(actor_module, "should_run_sft_predict", lambda *_args: False)
    args = Namespace(num_rollout=100, save="/checkpoint", rotate_ckpt=False, save_interval=20, generation_task=None)

    assert actor_module._should_pause_sft_lookahead(args, rollout_id=19) is True
    assert actor_module._should_pause_sft_lookahead(args, rollout_id=18) is False


def _patch_raw_prefetch_groups(monkeypatch, all_reduce):
    monkeypatch.setattr(actor_module.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(actor_module.mpu, "get_tensor_and_context_parallel_group", lambda: "tp_cp")
    monkeypatch.setattr(actor_module.mpu, "get_pipeline_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(actor_module.mpu, "get_pipeline_model_parallel_group", lambda: "pp")
    monkeypatch.setattr(
        actor_module.mpu, "get_data_parallel_group", lambda **_kwargs: pytest.fail("unexpected DP group")
    )
    monkeypatch.setattr(actor_module.dist, "all_reduce", all_reduce)


def test_sft_train_prefetch_peer_error_forces_replica_fallback(monkeypatch):
    groups = []

    def mark_peer_error(state, *, op, group):
        groups.append(group)
        if group == "tp_cp":
            state[1] = 1

    _patch_raw_prefetch_groups(monkeypatch, mark_peer_error)
    payload = (["payload"], 0.1)

    assert actor_module._agree_sft_train_prefetch_result(payload, None) is None
    assert groups == ["tp_cp", "pp"]


def test_sft_train_prefetch_all_success_keeps_payload(monkeypatch):
    _patch_raw_prefetch_groups(monkeypatch, lambda *_args, **_kwargs: None)
    payload = (["payload"], 0.1)

    assert actor_module._agree_sft_train_prefetch_result(payload, None) is payload


def test_sft_train_prefetch_peer_fatal_raises_together(monkeypatch):
    def mark_peer_fatal(state, *, op, group):
        if group == "tp_cp":
            state[0] = 1

    _patch_raw_prefetch_groups(monkeypatch, mark_peer_fatal)

    with pytest.raises(RuntimeError, match="stale on a peer rank"):
        actor_module._agree_sft_train_prefetch_result(None, None)


def test_sft_train_prefetch_pauses_at_step_boundary(monkeypatch):
    actor = object.__new__(actor_module.MegatronTrainRayActor)
    actor.args = Namespace(num_rollout=10, generation_task=None)
    actor._sft_train_prefetch_executor = MagicMock()
    actor._sft_train_prefetch = None
    actor._sft_train_prefetch_cancel = None
    actor._sft_train_prefetch_rollout_id = None
    monkeypatch.setattr(actor_module, "_should_pause_sft_lookahead", lambda *_args: True)

    actor._start_sft_train_prefetch(3, "sft_train", ["tokens"], 2)

    actor._sft_train_prefetch_executor.submit.assert_not_called()


def test_sft_train_prefetch_matching_failure_falls_back_and_clears_slot(monkeypatch):
    _patch_raw_prefetch_groups(monkeypatch, lambda *_args, **_kwargs: None)
    actor = object.__new__(actor_module.MegatronTrainRayActor)
    actor._sft_train_prefetch_executor = MagicMock()
    actor._sft_train_prefetch = MagicMock()
    actor._sft_train_prefetch.result.side_effect = RuntimeError("fetch failed")
    actor._sft_train_prefetch_cancel = None
    actor._sft_train_prefetch_rollout_id = 4

    assert actor._take_sft_train_prefetch(4) is None
    assert actor._sft_train_prefetch is None
    assert actor._sft_train_prefetch_rollout_id is None


def test_sft_train_prefetch_running_stale_future_fails_fast(monkeypatch):
    _patch_raw_prefetch_groups(monkeypatch, lambda *_args, **_kwargs: None)
    actor = object.__new__(actor_module.MegatronTrainRayActor)
    actor._sft_train_prefetch_executor = MagicMock()
    actor._sft_train_prefetch = MagicMock()
    actor._sft_train_prefetch.done.return_value = False
    actor._sft_train_prefetch.cancel.return_value = False
    actor._sft_train_prefetch_cancel = None
    actor._sft_train_prefetch_rollout_id = 3

    with pytest.raises(RuntimeError, match="Cannot cancel stale"):
        actor._take_sft_train_prefetch(4)


def test_sft_train_prefetch_shutdown_is_idempotent():
    actor = object.__new__(actor_module.MegatronTrainRayActor)
    future = MagicMock()
    executor = MagicMock()
    actor._sft_train_prefetch = future
    actor._sft_train_prefetch_cancel = None
    actor._sft_train_prefetch_rollout_id = 3
    actor._sft_train_prefetch_executor = executor

    actor._shutdown_sft_train_prefetch()
    actor._shutdown_sft_train_prefetch()

    future.cancel.assert_called_once_with()
    executor.shutdown.assert_called_once_with(wait=True, cancel_futures=True)


@pytest.mark.parametrize("mixed_dtypes", [False, True])
def test_sft_prepack_fetch_concatenates_ready_tq_shards(monkeypatch, mixed_dtypes):
    from tensordict import TensorDict
    from transfer_queue.metadata import BatchMeta

    partition_ids = ["sft_3_shard_0_of_2", "sft_3_shard_1_of_2"]
    monkeypatch.setenv("RELAX_SFT_TQ_SHARDS", "2")
    monkeypatch.setattr(actor_module.mpu, "get_data_parallel_rank", lambda **_kwargs: 1)
    monkeypatch.setattr(actor_module.mpu, "get_data_parallel_world_size", lambda **_kwargs: 2)
    monkeypatch.setattr(actor_module, "run", asyncio.run)
    actor = object.__new__(actor_module.MegatronTrainRayActor)
    actor.args = Namespace(
        global_batch_size=8,
        loss_type="sft",
        sft_async_prepack=True,
        use_rollout_indexer_replay=False,
        generation_task=None,
    )
    actor.data_system_client = MagicMock()
    client = actor.data_system_client
    client.async_get_partition_list = AsyncMock(return_value=partition_ids)
    client.async_get_meta = AsyncMock(
        side_effect=[
            BatchMeta([5, 6], [partition_ids[0]] * 2, field_schema={"loss_masks": {"dtype": torch.int32}}),
            BatchMeta(
                [10, 11],
                [partition_ids[1]] * 2,
                field_schema={"loss_masks": {"dtype": torch.int64 if mixed_dtypes else torch.int32}},
            ),
        ]
    )
    rows = {
        5: ([101], [1]),
        6: ([102, 103], [0, 1]),
        10: ([104, 105, 106], [1, 0, 1]),
        11: ([107, 108, 109, 110], [1, 0, 0, 0]),
    }

    def read_tokens_and_masks(meta):
        tokens, masks = zip(*(rows[index] for index in meta.global_indexes), strict=True)
        dtype = meta.field_schema["loss_masks"]["dtype"]
        return TensorDict(
            {
                "tokens": torch.nested.nested_tensor([torch.tensor(row) for row in tokens]),
                "loss_masks": torch.nested.nested_tensor([torch.tensor(row, dtype=dtype) for row in masks]),
                "total_lengths": torch.tensor([len(row) for row in tokens]),
            },
            batch_size=meta.size,
        )

    client.async_get_data = AsyncMock(side_effect=read_tokens_and_masks)

    batch = actor._fetch_sft_prepack_rollout_once(
        "sft_train", rollout_id=3, data_fields=["tokens", "loss_masks", "total_lengths"]
    )

    assert [row.tolist() for row in batch["tokens"]] == [[101], [102, 103], [104, 105, 106], [107, 108, 109, 110]]
    assert [row.tolist() for row in batch["loss_masks"]] == [[1], [0, 1], [1, 0, 1], [1, 0, 0, 0]]
    assert batch["total_lengths"] == [1, 2, 3, 4]
    assert batch["learn_lengths"] == [1, 1, 2, 1]
    assert batch["non_learn_lengths"] == [0, 1, 1, 3]
    calls = [args.kwargs for args in client.async_get_meta.await_args_list]
    assert [call["partition_id"] for call in calls] == partition_ids
    assert [call["batch_size"] for call in calls] == [2, 2]
    assert all(call["sampling_config"]["dp_rank"] == 1 for call in calls)
    read_metas = [call.args[0] for call in client.async_get_data.await_args_list]
    assert [meta.global_indexes for meta in read_metas] == ([[5, 6], [10, 11]] if mixed_dtypes else [[5, 6, 10, 11]])


def test_sft_prepack_fetch_waits_until_all_tq_shards_are_ready(monkeypatch):
    monkeypatch.setenv("RELAX_SFT_TQ_SHARDS", "2")
    monkeypatch.setattr(actor_module.mpu, "get_data_parallel_rank", lambda **_kwargs: 0)
    monkeypatch.setattr(actor_module.mpu, "get_data_parallel_world_size", lambda **_kwargs: 2)
    monkeypatch.setattr(actor_module, "run", lambda value: value)
    fetch = MagicMock()
    monkeypatch.setattr(actor_module, "get_data_from_transfer_queue", fetch)

    actor = object.__new__(actor_module.MegatronTrainRayActor)
    actor.args = Namespace(
        global_batch_size=8,
        loss_type="sft",
        sft_async_prepack=True,
        use_rollout_indexer_replay=False,
        generation_task=None,
    )
    actor.data_system_client = MagicMock()
    actor.data_system_client.async_get_partition_list.return_value = ["sft_3_shard_0_of_2"]

    assert actor._fetch_sft_prepack_rollout_once("sft_train", rollout_id=3, data_fields=["tokens"]) is None
    fetch.assert_not_called()


@pytest.mark.parametrize("rollout_data,resolved", [(None, False), ({"tokens": [[1]]}, True)])
def test_sft_actor_routes_empty_and_ready_fetches_through_rank_image_resolution(monkeypatch, rollout_data, resolved):
    monkeypatch.setattr(actor_module.mpu, "get_data_parallel_rank", lambda **_kwargs: 0)
    monkeypatch.setattr(actor_module.mpu, "get_pipeline_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        actor_module,
        "get_data_from_transfer_queue",
        lambda *_args, **_kwargs: (rollout_data, {"meta": 1}),
    )

    actor = object.__new__(actor_module.MegatronTrainRayActor)
    actor.args = Namespace(per_rank_fetch=True, use_rollout_indexer_replay=False, generation_task=None)
    actor.data_system_client = MagicMock()
    actor.model = MagicMock()
    actor._sft_image_preprocess_on_rank = True
    actor._sft_image_prefetch = MagicMock()
    actor._sft_image_prefetch.resolve_across_ranks.return_value = resolved

    result, meta = actor._get_data_from_transfer_queue(
        "sft_train", 3, ["tokens", "multimodal_image_refs"], 1, 0, partition_id="sft_3"
    )

    assert result is rollout_data
    assert meta == {"meta": 1}
    actor._sft_image_prefetch.resolve_across_ranks.assert_called_once_with(
        rollout_data, 3, model=actor.model, log=True
    )


def test_sft_actor_surfaces_rank_image_resolution_failure(monkeypatch):
    monkeypatch.setattr(actor_module.mpu, "get_data_parallel_rank", lambda **_kwargs: 0)
    monkeypatch.setattr(actor_module.mpu, "get_pipeline_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        actor_module,
        "get_data_from_transfer_queue",
        lambda *_args, **_kwargs: ({"tokens": [[1]]}, None),
    )

    actor = object.__new__(actor_module.MegatronTrainRayActor)
    actor.args = Namespace(per_rank_fetch=True, use_rollout_indexer_replay=False, generation_task=None)
    actor.data_system_client = MagicMock()
    actor.model = MagicMock()
    actor._sft_image_preprocess_on_rank = True
    actor._sft_image_prefetch = MagicMock()
    actor._sft_image_prefetch.resolve_across_ranks.side_effect = RuntimeError("peer image resolution failed")

    with pytest.raises(RuntimeError, match="peer image resolution failed"):
        actor._get_data_from_transfer_queue(
            "sft_train", 3, ["tokens", "multimodal_image_refs"], 1, 0, partition_id="sft_3"
        )
