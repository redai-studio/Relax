import importlib.util
import json
import sys
import types
from argparse import Namespace
from datetime import timedelta

import pytest
import torch


def _load_stream_module(monkeypatch):
    megatron = types.ModuleType("megatron")
    core = types.ModuleType("megatron.core")
    mpu = types.ModuleType("megatron.core.mpu")
    transfer_queue = types.ModuleType("transfer_queue")
    tq_dataloader = types.ModuleType("transfer_queue.dataloader")
    streaming_dataloader = types.ModuleType("transfer_queue.dataloader.streaming_dataloader")
    streaming_dataset = types.ModuleType("transfer_queue.dataloader.streaming_dataset")
    tensordict = types.ModuleType("tensordict")

    mpu.get_tensor_model_parallel_rank = lambda: 1
    mpu.get_context_parallel_rank = lambda: 0
    mpu.get_tensor_model_parallel_world_size = lambda: 1
    mpu.get_context_parallel_world_size = lambda: 1
    mpu.get_data_parallel_group = lambda with_context_parallel=True: object()
    core.mpu = mpu

    class _StreamingDataLoader:
        pass

    class _StreamingDataset:
        pass

    streaming_dataloader.StreamingDataLoader = _StreamingDataLoader
    streaming_dataset.StreamingDataset = _StreamingDataset
    tensordict.TensorDict = dict

    modules = {
        "megatron": megatron,
        "megatron.core": core,
        "megatron.core.mpu": mpu,
        "transfer_queue": transfer_queue,
        "transfer_queue.dataloader": tq_dataloader,
        "transfer_queue.dataloader.streaming_dataloader": streaming_dataloader,
        "transfer_queue.dataloader.streaming_dataset": streaming_dataset,
        "tensordict": tensordict,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    # Run against the stubs without replacing the stream module imported by
    # later Megatron integration tests in the same pytest process.
    spec = importlib.util.find_spec("relax.utils.data.stream_dataloader")
    stream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stream)
    return stream


def _make_iterator(stream_module, *, get_data_fn, all_consumed_fn, **kwargs):
    monkeypatch_kwargs = dict(
        args=Namespace(),
        tq_client=object(),
        data_fields=["tokens"],
        rollout_id=52,
        token_budget=1024,
        loss_scale=0.5,
        all_consumed_fn=all_consumed_fn,
        dp_rank=1,
        dp_size=2,
        window_quota=64,
        rollout_mini_index=0,
    )
    monkeypatch_kwargs.update(kwargs)
    return stream_module.StreamingTQIterator(**monkeypatch_kwargs)


def test_micro_batch_list_iterator_observability_excludes_vpp_padding(monkeypatch, tmp_path):
    from relax.utils.agentic_obs import resolve_agentic_obs_config
    from relax.utils.agentic_obs.train_hooks import (
        capture_training_input,
        close_train_appenders,
        observe_train_step,
        record_optimizer_result,
    )

    stream_module = _load_stream_module(monkeypatch)
    mpu = stream_module.mpu
    mpu.get_tensor_model_parallel_rank = lambda: 0
    mpu.is_pipeline_last_stage = lambda **kwargs: True
    mpu.get_context_parallel_world_size = lambda: 1
    mpu.get_data_parallel_rank = lambda **kwargs: 0
    mpu.get_data_parallel_world_size = lambda **kwargs: 1
    batch = {
        "sample_export_ids": [7, 8],
        "agentic_group_ids": ["group-7", "group-8"],
        "response_lengths": [2, 2],
        "total_lengths": [4, 4],
        "loss_masks": [torch.ones(2), torch.ones(2)],
        "advantages": [torch.ones(2), torch.ones(2)],
    }
    iterator = stream_module.MicroBatchListIterator([(batch, None), (batch, None)], dummy_after=1)
    args = Namespace(dump_agentic_obs=str(tmp_path), agentic_obs_run_id="run_test")
    with observe_train_step(args, 1, 0):
        actual, _ = next(iterator)
        capture_training_input(actual)
        # Actual capture precedes dynamic CP's destructive subgroup selection.
        actual["sample_export_ids"] = [8]
        dummy, _ = next(iterator)
        assert dummy["__is_dummy__"]
        capture_training_input(dummy)
        record_optimizer_result(True)
    assert len(iterator.get_buffer()) == 2
    close_train_appenders()
    path = resolve_agentic_obs_config(args).train_scalar_path(1, 0)
    (record,) = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(row["sample_export_id"], row["effective_tokens"]) for row in record["samples"]] == [("7", 2), ("8", 2)]


def test_streaming_tq_iterator_sampling_config_carries_window_quota(monkeypatch):
    """The consumer forwards window_quota + rollout_mini_index (and NOT any
    per-DP count keys) so the sampler can enforce the per-window global cap."""
    stream_module = _load_stream_module(monkeypatch)
    monkeypatch.setattr(stream_module.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(stream_module.dist, "all_reduce", lambda tensor, op=None, group=None: None)

    iterator = _make_iterator(
        stream_module,
        get_data_fn=lambda **k: (None, None),
        all_consumed_fn=lambda: True,
        window_quota=64,
        rollout_mini_index=3,
    )
    config = iterator._sampling_config(7)
    assert config["window_quota"] == 64
    assert config["rollout_mini_index"] == 3
    assert config["batch_index"] == 7
    # Removed per-DP count keys must be gone.
    assert "max_samples" not in config
    assert "remaining_samples" not in config
    assert "consumed_samples" not in config


def test_get_data_from_transfer_queue_can_skip_per_rank_agreement(monkeypatch):
    stream_module = _load_stream_module(monkeypatch)

    class _Meta:
        size = 0

    class _Client:
        def get_meta(self, **kwargs):
            return _Meta()

    def fail_agreement(*args, **kwargs):
        raise AssertionError("_agree_on_fetch should not run")

    monkeypatch.setattr(stream_module, "_agree_on_fetch", fail_agreement)

    data, meta = stream_module.get_data_from_transfer_queue(
        args=Namespace(),
        tq_client=_Client(),
        data_fields=["tokens"],
        batch_size=1,
        partition_id="partition",
        task_name="task",
        sampling_config={},
        batch_index=0,
        broadcast_pp=False,
        per_rank_fetch=True,
        synchronize_per_rank_fetch=False,
    )

    assert data is None
    assert meta.size == 0


def test_get_data_from_transfer_queue_rejects_disabled_agreement_without_per_rank_fetch(monkeypatch):
    stream_module = _load_stream_module(monkeypatch)

    with pytest.raises(ValueError, match="requires per_rank_fetch=True"):
        stream_module.get_data_from_transfer_queue(
            args=Namespace(),
            tq_client=object(),
            data_fields=["tokens"],
            batch_size=1,
            partition_id="partition",
            task_name="task",
            sampling_config={},
            batch_index=0,
            per_rank_fetch=False,
            synchronize_per_rank_fetch=False,
        )


def test_fetch_data_from_transfer_queue_returns_raw_cpu_payload(monkeypatch):
    stream_module = _load_stream_module(monkeypatch)

    class _Meta:
        size = 1

    class _Client:
        def __init__(self):
            self.meta_kwargs = None

        def get_meta(self, **kwargs):
            self.meta_kwargs = kwargs
            return _Meta()

        def get_data(self, meta):
            assert isinstance(meta, _Meta)
            return {"tokens": [torch.tensor([1])]}

    client = _Client()
    raw_data, elapsed = stream_module.fetch_data_from_transfer_queue(
        tq_client=client,
        data_fields=["tokens"],
        batch_size=2,
        partition_id="sft_3",
        task_name="sft_train",
        sampling_config={"dp_rank": 1},
        batch_index=0,
    )

    assert raw_data[0]["tokens"][0].tolist() == [1]
    assert raw_data[1].size == 1
    assert elapsed >= 0
    assert client.meta_kwargs["sampling_config"] == {"dp_rank": 1, "batch_index": 0, "partition_id": "sft_3"}


def test_prefetched_raw_payload_skips_second_tq_rpc(monkeypatch):
    stream_module = _load_stream_module(monkeypatch)
    monkeypatch.setattr(stream_module.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(stream_module.dist, "all_reduce", lambda tensor, op=None, group=None: None)
    monkeypatch.setattr(stream_module.mpu, "get_tensor_and_context_parallel_group", lambda: object(), raising=False)

    class _Meta:
        size = 0

    class _Client:
        def get_meta(self, **kwargs):
            raise AssertionError("prefetched payload must not fetch metadata again")

        def get_data(self, meta):
            raise AssertionError("prefetched payload must not fetch data again")

    meta = _Meta()
    rollout_data, batch_meta = stream_module.get_data_from_transfer_queue(
        args=Namespace(),
        tq_client=_Client(),
        data_fields=["tokens"],
        batch_size=2,
        partition_id="sft_3",
        task_name="sft_train",
        sampling_config={"dp_rank": 1},
        batch_index=0,
        broadcast_pp=False,
        per_rank_fetch=True,
        prefetched_rollout_data=[None, meta],
        prefetched_fetch_time_s=0.1,
    )

    assert rollout_data is None
    assert batch_meta is meta


def test_streaming_tq_iterator_finishes_on_window_drained_with_underfill(monkeypatch):
    """Regression for the fully-async DP-imbalance deadlock.

    Per-DP sample counts are uneven (token-budget driven). The iterator
    finishes when the per-window drained signal fires — NOT on a per-DP count
    target — so a DP may finish underfilled and the dummy-pad aligns cross-DP
    mb counts.
    """
    stream_module = _load_stream_module(monkeypatch)
    monkeypatch.setattr(stream_module.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(stream_module.dist, "all_reduce", lambda tensor, op=None, group=None: tensor.fill_(3))

    batches = [{"tokens": [torch.tensor([0]), torch.tensor([1])]}]
    drained = {"flag": False}

    def fake_get_data_from_transfer_queue(**kwargs):
        if batches:
            return batches.pop(0), object()
        drained["flag"] = True  # window quota met → controller reports drained
        return None, None

    monkeypatch.setattr(stream_module, "get_data_from_transfer_queue", fake_get_data_from_transfer_queue)

    iterator = _make_iterator(
        stream_module,
        get_data_fn=fake_get_data_from_transfer_queue,
        all_consumed_fn=lambda: drained["flag"],
    )

    actual, _ = next(iterator)
    assert len(actual["tokens"]) == 2
    assert actual["micro_batch_index"] == 0
    # The peer emitted three microbatches, so this DP's last two slots are padding.
    padding = [(mb["micro_batch_index"], mb["__is_dummy__"]) for mb, _ in iterator]
    assert padding == [(1, True), (2, True)]
    assert len(iterator.get_buffer()) == 1


def test_streaming_tq_iterator_polls_until_window_drained(monkeypatch):
    """Empty fetch while the window is NOT yet drained -> keep polling; once
    the per-window drained signal flips, finish (no per-DP count involved)."""
    stream_module = _load_stream_module(monkeypatch)
    monkeypatch.setattr(stream_module.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(stream_module.dist, "all_reduce", lambda tensor, op=None, group=None: None)
    monkeypatch.setattr(stream_module.time, "sleep", lambda _s: None)

    # One real mb, then several empty polls, then drained.
    events = [("data", {"tokens": [torch.tensor([0])]})] + [("empty", None)] * 3
    drained = {"flag": False}

    def fake_get_data_from_transfer_queue(**kwargs):
        if events:
            kind, payload = events.pop(0)
            if kind == "data":
                return payload, object()
        if not events:
            drained["flag"] = True
        return None, None

    monkeypatch.setattr(stream_module, "get_data_from_transfer_queue", fake_get_data_from_transfer_queue)

    iterator = _make_iterator(
        stream_module,
        get_data_fn=fake_get_data_from_transfer_queue,
        all_consumed_fn=lambda: drained["flag"],
    )
    assert len(next(iterator)[0]["tokens"]) == 1
    with pytest.raises(StopIteration):
        next(iterator)


def test_streaming_tq_iterator_raises_on_stall_timeout(monkeypatch):
    """Deadlock guard: no data + window not drained past the stall timeout must
    raise (fast, diagnosable failure) instead of polling forever."""
    stream_module = _load_stream_module(monkeypatch)
    monkeypatch.setattr(stream_module.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(stream_module.dist, "all_reduce", lambda tensor, op=None, group=None: None)
    monkeypatch.setattr(stream_module.time, "sleep", lambda _s: None)

    monkeypatch.setattr(stream_module, "get_data_from_transfer_queue", lambda **k: (None, None))

    iterator = _make_iterator(
        stream_module,
        get_data_fn=lambda **k: (None, None),
        all_consumed_fn=lambda: False,  # never drains → would hang forever
        max_stream_stall_s=0.0001,  # trip almost immediately
    )
    with pytest.raises(RuntimeError, match="stalled"):
        next(iterator)


def test_streaming_tq_iterator_rejects_nonpositive_window_quota(monkeypatch):
    stream_module = _load_stream_module(monkeypatch)
    monkeypatch.setattr(stream_module.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    with pytest.raises(ValueError, match="window_quota"):
        _make_iterator(
            stream_module,
            get_data_fn=lambda **k: (None, None),
            all_consumed_fn=lambda: True,
            window_quota=0,
        )


def test_streaming_tq_iterator_per_round_dummy_then_end(monkeypatch):
    """Train path (per_round_dummy): on an empty fetch the consumer reads the
    DUMMY-round flag from the fetched meta's extra_info and emits a zero-grad
    dummy, then StopIteration when the fetched meta carries STREAM_END.

    The end verdict rides the SAME empty fetch (stamped atomically by the
    controller), NOT a separate all_consumed_fn() RPC — so all_consumed_fn is
    pinned False here to prove the stop is driven by the fetch, not the RPC.
    Guarantees equal micro-batch counts across DP/PP without a cross-DP
    all_reduce (MoE lockstep) and without the two-RPC TOCTOU that let PP stages
    diverge across the drain boundary.
    """
    stream_module = _load_stream_module(monkeypatch)
    monkeypatch.setattr(stream_module.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(stream_module.dist, "all_reduce", lambda tensor, op=None, group=None: None)
    monkeypatch.setattr(stream_module.time, "sleep", lambda _s: None)

    class _Meta:
        def __init__(self, extra_info):
            self.extra_info = extra_info

    # 2 real fetches, then 2 DUMMY-round empties (meta carries the flag), then an
    # end empty whose meta carries STREAM_END (window drained).
    events = [
        ({"tokens": [torch.tensor([0])]}, _Meta({})),
        (None, _Meta({})),  # empty poll must not consume a microbatch ordinal
        ({"tokens": [torch.tensor([1, 2, 3])], "log_probs": [torch.tensor([-1.0, -2.0])]}, _Meta({})),
        (None, _Meta({"dummy_round": True})),
        (None, _Meta({"dummy_round": True})),
        (None, _Meta({"stream_end": True})),
    ]

    def fake_get(**kwargs):
        return events.pop(0) if events else (None, _Meta({"stream_end": True}))

    monkeypatch.setattr(stream_module, "get_data_from_transfer_queue", fake_get)

    iterator = _make_iterator(
        stream_module,
        get_data_fn=fake_get,
        all_consumed_fn=lambda: False,  # never consulted on the train path anymore
        per_round_dummy=True,
        dp_rank=0,
        dp_size=1,
    )

    first, _ = next(iterator)
    real, _ = next(iterator)
    # get_batch replaces full response fields with CP-local slices during training.
    real["log_probs"] = [real["log_probs"][0][:1]]
    padding = [mb for mb, _ in iterator]
    slots = [(mb["micro_batch_index"], mb.get("__is_dummy__", False)) for mb in (first, real, *padding)]
    assert slots == [(0, False), (1, False), (2, True), (3, True)]
    assert padding[0]["log_probs"][0].tolist() == [-1.0, -2.0]
    assert len(iterator.get_buffer()) == 2
    assert iterator.get_buffer()[-1][0]["log_probs"][0].tolist() == [-1.0, -2.0]


@pytest.mark.parametrize("dense_ids", [False, True])
def test_get_data_from_transfer_queue_converts_nested_length_and_reward_fields(monkeypatch, dense_ids):
    stream_module = _load_stream_module(monkeypatch)
    monkeypatch.setattr(stream_module.mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(stream_module.mpu, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(stream_module.mpu, "get_context_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(stream_module.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(stream_module, "_maybe_log_tgd_pickle_diag", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(stream_module, "post_process_rollout_data", lambda *_args, **_kwargs: None)

    class _Meta:
        size = 2

    class _TQClient:
        def get_meta(self, **kwargs):
            return _Meta()

        def get_data(self, batch_meta):
            return {
                "dataset_ids": torch.tensor([0, 1])
                if dense_ids
                else torch.nested.nested_tensor([torch.tensor([0]), torch.tensor([1])], layout=torch.jagged),
                "response_lengths": torch.nested.nested_tensor(
                    [
                        torch.tensor([512]),
                        torch.tensor([135]),
                    ],
                    layout=torch.jagged,
                ),
                "total_lengths": torch.nested.nested_tensor(
                    [
                        torch.tensor([1309]),
                        torch.tensor([842]),
                    ],
                    layout=torch.jagged,
                ),
                "rewards": torch.nested.nested_tensor(
                    [
                        torch.tensor([1.5]),
                        torch.tensor([2.5]),
                    ],
                    layout=torch.jagged,
                ),
            }

    rollout_data, batch_meta = stream_module.get_data_from_transfer_queue(
        args=Namespace(),
        tq_client=_TQClient(),
        data_fields=["response_lengths", "total_lengths", "rewards", "dataset_ids"],
        batch_size=2,
        partition_id="train_0",
        task_name="ref_log_probs",
        sampling_config={},
        batch_index=0,
        broadcast_pp=False,
    )

    assert batch_meta.size == 2
    assert rollout_data["response_lengths"] == [512, 135]
    assert rollout_data["total_lengths"] == [1309, 842]
    assert rollout_data["rewards"] == [1.5, 2.5]
    assert rollout_data["dataset_ids"] == [0, 1]
    assert all(type(value) is int for value in rollout_data["dataset_ids"])


def test_tensor_to_python_values_dense_tensor(monkeypatch):
    stream_module = _load_stream_module(monkeypatch)

    value = torch.tensor([512, 135])

    assert stream_module._tensor_to_python_values(value) == [512, 135]


def test_tensor_to_python_values_jagged_tensor(monkeypatch):
    stream_module = _load_stream_module(monkeypatch)

    value = torch.nested.nested_tensor(
        [
            torch.tensor([1, 2]),
            torch.tensor([3, 4, 5]),
        ],
        layout=torch.jagged,
    )

    assert stream_module._tensor_to_python_values(value) == [
        [1, 2],
        [3, 4, 5],
    ]


def test_tensor_to_python_values_singleton_nested_rows(monkeypatch):
    stream_module = _load_stream_module(monkeypatch)

    value = torch.nested.nested_tensor(
        [
            torch.tensor([512]),
            torch.tensor([135]),
        ],
        layout=torch.jagged,
    )

    assert stream_module._tensor_to_python_values(value) == [512, 135]


def test_tensor_to_python_values_uniform_nested_rows(monkeypatch):
    stream_module = _load_stream_module(monkeypatch)

    value = torch.nested.nested_tensor(
        [
            torch.tensor([1, 2]),
            torch.tensor([3, 4]),
        ],
        layout=torch.jagged,
    )

    assert stream_module._tensor_to_python_values(value) == [
        [1, 2],
        [3, 4],
    ]


def test_tensor_to_python_values_mixed_ragged_rows(monkeypatch):
    stream_module = _load_stream_module(monkeypatch)

    value = torch.nested.nested_tensor(
        [
            torch.tensor([1]),
            torch.tensor([2, 3]),
        ],
        layout=torch.jagged,
    )

    assert stream_module._tensor_to_python_values(value) == [
        [1],
        [2, 3],
    ]


@pytest.mark.parametrize("as_tensor", [False, True])
def test_sft_token_lengths_count_raw_masks_on_cpu(monkeypatch, as_tensor):
    stream_module = _load_stream_module(monkeypatch)
    masks = [[0, 1, 1, 0, 1, 0], [0, 0, 0], [1, 1]]
    batch = {
        "total_lengths": [6, 3, 2],
        "response_lengths": [6, 3, 2],
        "loss_masks": [torch.tensor(mask) for mask in masks] if as_tensor else masks,
    }
    stream_module._add_sft_token_lengths(Namespace(loss_type="sft"), batch)
    assert batch["learn_lengths"] == [3, 0, 2]
    assert batch["non_learn_lengths"] == [3, 3, 0]
    assert batch["response_lengths"] == batch["total_lengths"]  # Keep internal alignment semantics.
    assert all(
        total == learn + non_learn
        for total, learn, non_learn in zip(
            batch["total_lengths"], batch["learn_lengths"], batch["non_learn_lengths"], strict=True
        )
    )
    # Subsequent postprocessing must reuse CPU counts after masks move to a device.
    batch["loss_masks"] = [torch.empty(6, device="meta")]
    stream_module._add_sft_token_lengths(Namespace(loss_type="sft"), batch)
    assert batch["learn_lengths"] == [3, 0, 2]


def test_sft_token_lengths_leave_rl_batch_unchanged(monkeypatch):
    stream_module = _load_stream_module(monkeypatch)
    batch = {"total_lengths": [6], "loss_masks": [[1, 1]]}
    stream_module._add_sft_token_lengths(Namespace(loss_type="policy_loss"), batch)
    assert "learn_lengths" not in batch
    assert "non_learn_lengths" not in batch


@pytest.mark.parametrize(
    "dynamic_cp, allgather_cp, cp_rank, expected_rows",
    [
        (False, False, 0, [6, 7]),
        (False, False, 1, [0, 1, 2, 3, 4, 5]),
        (False, True, 1, [0, 1, 2, 3, 4, 5]),
        (True, False, 0, list(range(8))),
    ],
)
def test_score_centering_head_ingestion_preserves_dtype_and_cp_alignment(
    monkeypatch, dynamic_cp, allgather_cp, cp_rank, expected_rows
):
    from relax.backends.megatron import cp_utils

    stream_module = _load_stream_module(monkeypatch)
    monkeypatch.setattr(cp_utils, "mpu", stream_module.mpu)
    monkeypatch.setattr(stream_module.mpu, "get_context_parallel_world_size", lambda: 2, raising=False)
    monkeypatch.setattr(stream_module.mpu, "get_context_parallel_rank", lambda: cp_rank)
    monkeypatch.setattr(stream_module.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    token_ids = torch.arange(16).reshape(8, 2) + 2**24
    log_probs = -torch.arange(16, dtype=torch.float32).reshape(8, 2)
    rollout_data = {
        "tokens": [list(range(12))],
        "total_lengths": [12],
        "response_lengths": [8],
        "loss_masks": [[1] * 8],
        "rollout_log_probs": [list(range(8))],
        "rollout_topk_token_ids": [token_ids.flatten().tolist()],
        "rollout_topk_log_probs": [log_probs.flatten().tolist()],
    }
    args = Namespace(
        loss_type="policy_loss",
        qkv_format="thd",
        use_opd=False,
        dynamic_context_parallel=dynamic_cp,
        allgather_cp=allgather_cp,
        rollout_top_logprobs_num=2,
    )

    stream_module.post_process_rollout_data(args, rollout_data)

    assert rollout_data["rollout_topk_token_ids"][0].dtype == torch.long
    assert rollout_data["rollout_topk_log_probs"][0].dtype == torch.float32
    torch.testing.assert_close(rollout_data["rollout_topk_token_ids"][0], token_ids[expected_rows])
    torch.testing.assert_close(rollout_data["rollout_topk_log_probs"][0], log_probs[expected_rows])
    assert rollout_data["rollout_log_probs"][0].tolist() == expected_rows


def _known_tensor_broadcast_worker(rank, rendezvous):
    import torch.distributed as dist

    torch.set_num_threads(1)
    timeout = timedelta(seconds=90)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=8, timeout=timeout)
    try:
        coordinates = (rank // 4, rank // 2 % 2, rank % 2)  # PP2, TP2, CP2
        axes = ("pipeline_model", "tensor_model", "context")
        groups = {}
        for index, axis in enumerate(axes):
            for first in range(8):
                if (first // (4, 2, 1)[index]) % 2:
                    continue
                members = [first, first + (4, 2, 1)[index]]
                group = dist.new_group(members, backend="gloo", timeout=timeout)
                if rank in members:
                    groups[axis] = group

        with pytest.MonkeyPatch.context() as monkeypatch:
            stream_module = _load_stream_module(monkeypatch)
            for index, axis in enumerate(axes):
                monkeypatch.setattr(
                    stream_module.mpu,
                    f"get_{axis}_parallel_rank",
                    lambda index=index: coordinates[index],
                    raising=False,
                )
                monkeypatch.setattr(stream_module.mpu, f"get_{axis}_parallel_world_size", lambda: 2, raising=False)
                monkeypatch.setattr(
                    stream_module.mpu, f"get_{axis}_parallel_group", lambda axis=axis: groups[axis], raising=False
                )
            calls = []
            original_broadcast = dist.broadcast

            def broadcast(tensor, src, group):
                calls.append(group)
                return original_broadcast(tensor, src=src, group=group)

            monkeypatch.setattr(stream_module.dist, "broadcast", broadcast)
            pp, tp, cp = coordinates
            for broadcast_pp in (True, False):
                calls.clear()
                source = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3) + (0 if broadcast_pp else 100 * pp)
                expected = source.clone()
                is_src = tp == cp == 0 and (pp == 0 or not broadcast_pp)
                result = stream_module._bcast_known_tensor(
                    source if is_src else None, is_src, source.dtype, source.shape, torch.device("cpu"), broadcast_pp
                )
                assert torch.equal(result, expected)
                assert torch.equal(source, expected), "Source CPU tensor must remain unchanged"
                assert calls.count(groups["context"]) == int(tp == 0)
                assert calls.count(groups["tensor_model"]) == 1
                assert calls.count(groups["pipeline_model"]) == int(broadcast_pp)
    finally:
        dist.destroy_process_group(dist.group.WORLD)


def test_known_tensor_broadcast_cpu_processes(tmp_path):
    torch.multiprocessing.spawn(
        _known_tensor_broadcast_worker, args=(str(tmp_path / "rendezvous"),), nprocs=8, join=True
    )


def test_first_dummy_fetches_read_only_template_with_the_forward_roles_layout(monkeypatch):
    from types import SimpleNamespace

    stream = _load_stream_module(monkeypatch)
    configs = []

    def fetch(**kwargs):
        config = kwargs["sampling_config"]
        configs.append(config)
        if config.get("dummy_template"):
            return {"tokens": [torch.tensor([42])]}, SimpleNamespace(extra_info={})
        return None, SimpleNamespace(extra_info={"stream_end" if config["batch_index"] else "dummy_round": True})

    monkeypatch.setattr(stream, "get_data_from_transfer_queue", fetch)
    iterator = _make_iterator(
        stream,
        get_data_fn=fetch,
        all_consumed_fn=lambda: pytest.fail("entered late DP reduction"),
        task_name="ref_log_probs",
        per_round_dummy=True,
        dp_rank=0,
        dp_size=1,
        window_quota=None,
        args=Namespace(
            qkv_format="thd",
            fp8="e4m3",
            fp8_recipe="mxfp8",
            moe_megakernel_backend="mok",
            context_parallel_size=4,
            tensor_model_parallel_size=1,
            moe_megakernel_backend_config={"fixed_num_local_tokens": 512},
        ),
    )
    [(dummy, _)] = list(iterator)
    assert dummy["__is_dummy__"] and dummy["tokens"][0].tolist() == [42]
    assert iterator.get_buffer() == []
    assert [config["batch_index"] for config in configs] == [0, 0, 1]
    assert all(config["document_alignment"] == 128 and config["workspace_tokens"] == 2048 for config in configs)


def _check_reader_and_peer_errors(stream, rank, group, monkeypatch):
    # Exercise both metadata capacity rejection and a storage socket failure at
    # the public entry point. Only the reader can preserve the original cause.
    mpu = stream.mpu
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: rank)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: 2, raising=False)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: group, raising=False)
    monkeypatch.setattr(mpu, "get_tensor_and_context_parallel_group", lambda: group, raising=False)
    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: 1, raising=False)
    for per_rank in (False, True):
        reader = rank == int(per_rank)
        for operation in ("get_meta", "get_data"):
            cause = TimeoutError("socket receive timed out")
            failure = (
                ValueError("capacity exceeded") if operation == "get_meta" else RuntimeError("payload read failed")
            )
            failure.local_state = lambda: None  # The original exception cannot be pickled.
            calls = []

            class Client:
                def get_meta(self, **kwargs):
                    calls.append("get_meta")
                    if reader and operation == "get_meta":
                        raise failure from cause
                    return types.SimpleNamespace(size=int(reader))

                def get_data(self, meta):
                    calls.append("get_data")
                    raise failure from cause

            with pytest.raises(type(failure) if reader else RuntimeError) as caught:
                stream.get_data_from_transfer_queue(
                    Namespace(),
                    Client(),
                    ["tokens"],
                    None,
                    "train_0",
                    "ref",
                    {},
                    1,
                    broadcast_pp=False,
                    per_rank_fetch=per_rank,
                    token_budget=2048,
                )
            if reader:
                assert caught.value is failure and caught.value.__cause__ is cause
                assert calls == (["get_meta", "get_data"] if operation == "get_data" else ["get_meta"])
            else:
                assert "peer" in str(caught.value) or str(caught.value) == str(failure)
                assert calls == (["get_meta"] if per_rank else [])


def _check_streaming_round(stream, rank, model_group, outcome, control):
    calls = []
    rejected = RuntimeError("padded input exceeds 2048")

    def fetch(index, *, dummy_template=False):
        calls.append((index, dummy_template))
        if index == 0 or (index == 1 and rank == 0 and outcome != "waiting"):
            return {"tokens": [[index]]}, None
        if index > 1 or (index == 1 and rank == 1 and outcome == "end"):
            return None, types.SimpleNamespace(extra_info={"stream_end": True})
        if outcome == "waiting" and rank == 0:
            return None, None
        if calls.count((1, False)) == 1:
            return None, None  # The other rank may already hold this ordinal.
        if outcome in ("rejected", "waiting"):
            raise rejected
        if outcome == "unexpected_stop":
            raise StopIteration("reader stopped")
        if not dummy_template:
            return None, types.SimpleNamespace(extra_info={"dummy_round": True})
        if outcome == "template":
            raise rejected
        return {"tokens": [[index]]}, None

    iterator = _make_iterator(
        stream,
        args=Namespace(dynamic_context_parallel=True),
        get_data_fn=fetch,
        all_consumed_fn=lambda: pytest.fail("entered a pipeline-wide drain"),
        dp_rank=rank,
        dp_size=2,
        per_round_dummy=True,
        round_control_group=control,
        max_empty_sleep=0,
    )
    warmed = []
    iterator._fetch = fetch
    iterator._warm_next_batch_index = warmed.append
    batch, _ = next(iterator)
    assert batch["micro_batch_index"] == 0
    if outcome == "success":
        batch, _ = next(iterator)
        assert batch["micro_batch_index"] == 1 and bool(batch.get("__is_dummy__")) == bool(rank)
        # The real model would enter a separate group after the input vote.
        tokens = torch.tensor(batch["tokens"][0])
        torch.distributed.all_reduce(tokens, group=model_group)
        assert tokens.tolist() == [2]
        with pytest.raises(StopIteration):
            next(iterator)
        assert len(iterator.get_buffer()) == 2 - rank
        assert calls.count((1, False)) == 1 + rank
        assert calls.count((1, True)) == rank
        assert warmed == ([1] if rank else [1, 2])
    else:
        with pytest.raises(RuntimeError) as caught:
            next(iterator)
        if outcome == "end":
            assert "end-of-stream" in str(caught.value)
        elif outcome == "unexpected_stop" and rank == 1:
            assert isinstance(caught.value.__cause__, StopIteration)
        elif rank == 1:
            assert caught.value is rejected
        else:
            assert "peer" in str(caught.value)
        # A rejected ordinal neither enters the model nor advances the buffer,
        # sample counters or background prefetch on the ready rank.
        assert iterator.mb_count == 1
        assert [data["tokens"] for data, _ in iterator.get_buffer()] == [[[0]]]
        assert warmed == [1]
        expected_polls = 2 if outcome != "end" and (rank or outcome == "waiting") else 1
        assert calls.count((1, False)) == expected_polls


def _streaming_group_worker(global_rank, rendezvous):
    dist = torch.distributed
    torch.set_num_threads(1)
    timeout = timedelta(seconds=45)
    dist.init_process_group("gloo", init_method=rendezvous, rank=global_rank, world_size=4, timeout=timeout)
    try:
        # Two independent PP stages deliberately run their rounds in different
        # orders. A pipeline-wide agreement would mismatch work with EOS/error.
        for members in ([0, 2], [1, 3]):
            fetch_group = dist.new_group(members, timeout=timeout)
            model_group = dist.new_group(members, timeout=timeout)
            if global_rank in members:
                local_fetch, local_model = fetch_group, model_group
        rank = global_rank // 2
        with pytest.MonkeyPatch.context() as patch:
            stream = _load_stream_module(patch)
            patch.setattr(stream.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
            _check_reader_and_peer_errors(stream, rank, local_fetch, patch)
            patch.setattr(stream.mpu, "get_tensor_model_parallel_rank", lambda: 1)  # Disable background warm-up.

            def stage_group(with_context_parallel):
                assert with_context_parallel
                return local_fetch

            patch.setattr(stream.mpu, "get_tensor_and_data_parallel_group", stage_group, raising=False)
            control = stream.create_streaming_round_group(dist.group.WORLD, 1)
            assert dist.get_backend(control) == "gloo"
            assert dist.get_process_group_ranks(control) == dist.get_process_group_ranks(local_fetch)
            patch.setattr(stream.device_utils, "make_current_torch_device", lambda: pytest.fail("device vote"))
            outcomes = ("success", "rejected", "waiting", "template", "unexpected_stop", "end")
            for outcome in outcomes if global_rank % 2 == 0 else reversed(outcomes):
                _check_streaming_round(stream, rank, local_model, outcome, control)

            # Reuse the four processes as one TP2 x DP2 stage. A local payload
            # error happens after the TP fetch, so voting on DP alone would
            # release the unaffected TP cohort into its next model collective.
            patch.setattr(stream.mpu, "get_tensor_and_data_parallel_group", lambda **_: dist.group.WORLD)
            assert stream.create_streaming_round_group(dist.group.WORLD, 1) is dist.group.WORLD
            iterator = _make_iterator(
                stream,
                get_data_fn=None,
                all_consumed_fn=None,
                dp_rank=global_rank // 2,
                dp_size=2,
                per_round_dummy=True,
            )
            iterator._fetch = lambda _: ({"tokens": [] if global_rank == 3 else [[0]]}, None)
            with pytest.raises(RuntimeError, match="zero sample-aligned fields" if global_rank == 3 else "peer"):
                next(iterator)
            assert iterator.mb_count == 0 and not iterator.get_buffer()
        reached = torch.ones(1)
        dist.all_reduce(reached)
        assert reached.item() == 4
    finally:
        dist.destroy_process_group()


def test_streaming_fetch_and_round_failures_across_peers_and_independent_pipeline_stages(tmp_path):
    torch.multiprocessing.spawn(_streaming_group_worker, args=((tmp_path / "rounds").as_uri(),), nprocs=4)
