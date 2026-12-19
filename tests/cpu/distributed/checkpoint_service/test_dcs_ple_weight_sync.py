# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise DCS dispatch with Bridge's TP-local shard contract and real Gloo.

The small converter isolates model dependencies; the production DCS handler
must keep both TP ranks in its collectives. Model-specific mapping tests live
in test_bridge_ple_shards.py.
"""

import re
import time
from argparse import Namespace
from datetime import timedelta
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as multiprocessing

from relax.backends.megatron.weight_update.param_filter import WeightSyncFilter
from relax.backends.megatron.weight_update.qwen_ple_filter import frozen_qwen_ple_skip_pattern
from relax.distributed.checkpoint_service.backends import device_direct
from relax.distributed.checkpoint_service.backends.device_direct import DeviceDirectBackend
from relax.models.deepseek_v4.weight_sync import split_fused_weight_pairs


QWEN_PLE_NAME = "module.module.decoder.layers.0.per_layer_embedding.ple_embedding.ngram_embedding.weight"


def _backend(
    converter,
    gather,
    send_hf,
    send_raw,
    *,
    source=True,
    skip_base=False,
    control_group=None,
    tp_size=2,
    use_gloo=True,
):
    backend = DeviceDirectBackend.__new__(DeviceDirectBackend)
    backend.device = torch.device("cpu")
    backend.args = Namespace(
        update_weight_buffer_size=8,
        train_backend="megatron",
        qwen_ple_skip_frozen_sync=False,
        use_gloo_process_groups=use_gloo,
    )
    backend.param_filter = WeightSyncFilter(backend.args, [])
    backend._raw_sync_world_size = 1

    def tensor_data_group(**kwargs):
        assert tp_size > 1 or not use_gloo, "TP1 status must use the existing CPU group"
        return control_group or dist.group.WORLD

    def data_group_gloo(**kwargs):
        assert tp_size == 1 and use_gloo and kwargs["with_context_parallel"]
        return control_group or dist.group.WORLD

    backend._is_pp_src_rank = source
    backend._use_bridge = True
    backend._bridge_converter = converter
    backend.weight_version = 0
    backend._skip_empty_actor_fwd_ref_sync = False
    backend._megatron = SimpleNamespace(
        all_gather_param=gather,
        mpu=SimpleNamespace(
            get_tensor_model_parallel_world_size=lambda: tp_size,
            get_tensor_and_data_parallel_group=tensor_data_group,
            get_data_parallel_group_gloo=data_group_gloo,
        ),
    )
    backend._lora_enabled = False
    backend._lora_merge_mode = False
    backend._lora_skip_rollout_base = skip_base
    backend._rollout_bucket_splitter = None
    backend._update_bucket_weights_from_distributed = send_hf
    backend._update_bucket_weights_from_distributed_for_actor_fwd_ref = send_raw
    return backend


def _collective_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        # HF-only (Hybrid), raw+HF, raw-only, and adapter updates after base sync.
        for rollout_only, actor_fwd_only, skip_base in [
            (True, False, False),
            (False, False, False),
            (False, True, False),
            (True, False, True),
            (False, False, True),
        ]:
            for step in range(2):
                table = torch.arange(24, dtype=torch.float32).reshape(12, 2) + 100 * step
                local_rows = table[rank * 6 : (rank + 1) * 6].clone()
                emitted, raw, shard_events, gathered = [], [], [], []

                def gather(args, name, param):
                    if name == QWEN_PLE_NAME:
                        assert not rollout_only, "Hybrid must not materialize the full PLE table"
                    gathered.append(name)
                    parts = [torch.empty_like(param) for _ in range(2)]
                    dist.all_gather(parts, param, group=dist.group.WORLD)
                    return torch.cat(parts)

                def shards(name, param):
                    assert name == QWEN_PLE_NAME
                    assert param.data_ptr() == local_rows.data_ptr()
                    torch.testing.assert_close(param, table[rank * 6 : (rank + 1) * 6])
                    for index in range(3):
                        if rank == 0:
                            # Each shard must reach the receiver before exporting the next.
                            assert shard_events == ["sent"] * index
                        start, end = index * 4, (index + 1) * 4
                        shard = torch.zeros(4, 2)
                        lo, hi = max(start, rank * 6), min(end, (rank + 1) * 6)
                        if hi > lo:
                            shard[lo - start : hi - start] = param[lo - rank * 6 : hi - rank * 6]
                        dist.all_reduce(shard, group=dist.group.WORLD)
                        yield f"hf.ple.shard_{index}.weight", shard

                def convert(name, param):
                    assert name != QWEN_PLE_NAME, "PLE must use the collective shard iterator"
                    return [(f"hf.{name}", param)]

                def send_hf(weights, pbar=None):
                    assert rank == 0
                    for name, tensor in weights:
                        emitted.append((name, tensor.clone()))
                        if name.startswith("hf.ple."):
                            shard_events.append("sent")

                def send_raw(weights):
                    assert rank == 0
                    raw.extend((name, tensor.clone()) for name, tensor in weights)

                backend = _backend(
                    SimpleNamespace(iter_ple_shards=shards, convert=convert),
                    gather,
                    send_hf,
                    send_raw,
                    source=rank == 0,
                    skip_base=skip_base,
                )
                converted, original, size = [], [], 0
                for name, param in [
                    ("before", torch.tensor([rank + step], dtype=torch.float32)),
                    (QWEN_PLE_NAME, local_rows),
                    ("after", torch.tensor([rank + step + 10], dtype=torch.float32)),
                ]:
                    size = backend._update_weight_from_distributed(
                        name, param, converted, original, size, rollout_only, actor_fwd_only
                    )
                if rank == 0:
                    if original and not rollout_only:
                        send_raw(original)
                    if converted and not actor_fwd_only:
                        send_hf(converted)
                    if not actor_fwd_only and not skip_base:
                        assert [name for name, _ in emitted] == [
                            "hf.before",
                            *(f"hf.ple.shard_{i}.weight" for i in range(3)),
                            "hf.after",
                        ]
                        for index, (_, tensor) in enumerate(emitted[1:4]):
                            torch.testing.assert_close(tensor, table[index * 4 : (index + 1) * 4])
                        torch.testing.assert_close(emitted[0][1], torch.tensor([step, step + 1.0]))
                        torch.testing.assert_close(emitted[-1][1], torch.tensor([step + 10.0, step + 11.0]))
                    else:
                        assert emitted == []
                    if not rollout_only:
                        assert [name for name, _ in raw] == ["before", QWEN_PLE_NAME, "after"]
                        torch.testing.assert_close(raw[1][1], table)
                    else:
                        assert raw == []
                else:
                    assert emitted == raw == []
                assert gathered.count(QWEN_PLE_NAME) == int(not rollout_only)
                dist.barrier(group=dist.group.WORLD)
    finally:
        dist.destroy_process_group()


def _run_workers(worker, tmp_path, nprocs):
    context = multiprocessing.start_processes(
        worker,
        args=((tmp_path / "gloo").as_uri(),),
        nprocs=nprocs,
        join=False,
        start_method="spawn",
    )
    try:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if context.join(timeout=1):
                return
        pytest.fail("DCS PLE collective regression exceeded 90 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)


def test_dcs_ple_all_tp_ranks_stream_updated_shards_and_preserve_raw_consumers(tmp_path):
    _run_workers(_collective_worker, tmp_path, 2)


@pytest.fixture
def single_rank_control(monkeypatch):
    monkeypatch.setattr(device_direct.dist, "get_global_rank", lambda group, rank: 0)
    monkeypatch.setattr(device_direct.dist, "broadcast_object_list", lambda *args, **kwargs: None)


def test_dcs_ple_keeps_pending_fused_weights_across_shards(single_rank_control):
    pending = ("model.layers.0.mlp.experts.w1_weight", torch.ones(2))
    sent = []

    def shards(name, param):
        yield "hf.ple.shard_0.weight", param
        assert sent == ["hf.ple.shard_0.weight"]
        yield "hf.ple.shard_1.weight", param + 1

    backend = _backend(
        SimpleNamespace(iter_ple_shards=shards),
        lambda *args: pytest.fail("unexpected full-table gather"),
        lambda weights, pbar=None: sent.extend(name for name, _ in weights),
        lambda weights: pytest.fail("unexpected raw consumer"),
    )
    backend._rollout_bucket_splitter = partial(
        split_fused_weight_pairs, pair_key=lambda name: "pair" if name == pending[0] else None
    )
    converted, original = [pending], []
    size = backend._update_weight_from_distributed(QWEN_PLE_NAME, torch.ones(2), converted, original, 8, True)
    assert converted == [pending]
    assert size == 8
    assert sent == ["hf.ple.shard_0.weight", "hf.ple.shard_1.weight"]


def test_dcs_ple_closes_export_iterator_when_receiver_fails(single_rank_control):
    state = SimpleNamespace(pp_group=object())
    original_group = state.pp_group

    def shards(name, param):
        state.pp_group = None
        try:
            yield "hf.ple.shard_0.weight", param
            pytest.fail("receiver failure must stop shard export")
        finally:
            state.pp_group = original_group

    def fail_send(weights, pbar=None):
        raise RuntimeError("receiver failed")

    backend = _backend(SimpleNamespace(iter_ple_shards=shards), lambda *args: None, fail_send, lambda weights: None)
    with pytest.raises(RuntimeError, match="receiver failed"):
        backend._update_weight_from_distributed(QWEN_PLE_NAME, torch.ones(2), [], [], 0, True)
    assert state.pp_group is original_group


def _failure_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=8))
    try:
        groups = [
            dist.new_group(ranks=ranks, backend="gloo", timeout=timedelta(seconds=8)) for ranks in ([0, 1], [2, 3])
        ]
        tp_group = groups[rank // 2]
        # Four ranks are necessary to test DP peers outside the source TP group
        # and a PP-local source whose global rank is not zero. Other PP stages
        # need not own a PLE table or enter the same per-shard control sequence.
        for layout in ["tp2_dp2", "pp2_tp2", "tp1_dp4", "pp2_tp1_dp2"]:
            tp_size = 1 if "tp1" in layout else 2
            has_pp = layout.startswith("pp2")
            source = 2 if has_pp else 0
            control = groups[1] if has_pp else dist.group.WORLD
            for phase in ["preflush", "raw", "shard"]:
                if has_pp and rank < 2:
                    dist.barrier(group=dist.group.WORLD)
                    continue
                assert (rank == source) == (dist.get_rank(control) == 0)
                table = torch.arange(24, dtype=torch.float32).reshape(12, 2)
                local_rows = table.clone() if tp_size == 1 else table[(rank % 2) * 6 : (rank % 2 + 1) * 6].clone()
                state = SimpleNamespace(exported=[], closed=False)

                def shards(name, param):
                    try:
                        for index in range(3):
                            state.exported.append(index)
                            start = index * 4
                            if tp_size == 1:
                                shard = param[start : start + 4].clone()
                            else:
                                shard = torch.zeros(4, 2)
                                lo, hi = max(start, rank % 2 * 6), min(start + 4, (rank % 2 + 1) * 6)
                                if hi > lo:
                                    shard[lo - start : hi - start] = param[lo - rank % 2 * 6 : hi - rank % 2 * 6]
                                dist.all_reduce(shard, group=tp_group)
                            yield f"hf.ple.shard_{index}.weight", shard
                    finally:
                        state.closed = True

                def gather(args, name, param):
                    assert phase == "raw"
                    if tp_size == 1:
                        return param.clone()
                    parts = [torch.empty_like(param) for _ in range(2)]
                    dist.all_gather(parts, param, group=tp_group)
                    return torch.cat(parts)

                def fail_send(*args, **kwargs):
                    assert rank == source
                    raise ValueError(f"injected {phase} receiver failure")

                backend = _backend(
                    SimpleNamespace(iter_ple_shards=shards),
                    gather,
                    fail_send,
                    fail_send,
                    source=rank == source,
                    control_group=control,
                    tp_size=tp_size,
                )
                converted = [("before", torch.ones(2))] if phase == "preflush" else []
                # The peer must receive the source's error before requesting a
                # second shard, rather than failing on Gloo's 8-second timeout.
                with pytest.raises((ValueError, RuntimeError), match=f"injected {phase} receiver failure") as error:
                    backend._update_weight_from_distributed(
                        QWEN_PLE_NAME, local_rows, converted, [], 0, rollout_only=phase != "raw"
                    )
                if rank == source:
                    assert type(error.value) is ValueError
                assert state.exported == ([0] if phase == "shard" else [])
                assert state.closed == (phase == "shard")
                dist.barrier(group=dist.group.WORLD)
    finally:
        dist.destroy_process_group()


def test_dcs_ple_send_failures_reach_all_stage_ranks_before_next_collective(tmp_path):
    _run_workers(_failure_worker, tmp_path, 4)


def _consumer_topology_worker(rank: int, rendezvous: str) -> None:
    """Run the actual topology initializer and complete update entrypoint.

    A tiny model converter replaces the optional Megatron dependency, as in the
    existing collective test. TP gather, shard reduction and production control
    barriers are real Gloo operations; network receivers are local recording
    callbacks. No GPU or live Ray/HTTP service is involved.
    """
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        # One trainable rank must veto omission even when every rank owns a table.
        model = torch.nn.Module()
        table = model
        for name in ("per_layer_embedding", "ple_embedding", "ngram_embedding"):
            table.add_module(name, torch.nn.Module())
            table = getattr(table, name)
        table.register_parameter("weight", torch.nn.Parameter(torch.ones(2, 2), requires_grad=rank == 1))
        with patch.dict("os.environ", {"QWEN38_PLE_CPU_OFFLOAD": "1"}):
            assert frozen_qwen_ple_skip_pattern([model], dist.group.WORLD) is None

        # topology sequence, explicit rollout-only, raw-only, raw expected, HF expected
        cases = [
            ((1,), False, False, False, True),
            ((2,), False, False, True, True),
            ((2,), False, True, True, False),
            ((2,), True, False, False, True),
            ((1,), False, True, False, False),
            # A cached source PG must not preserve obsolete receiver presence.
            ((2, 1), False, False, False, True),
            ((1,), True, False, False, True),
            ((2,), False, False, True, True),
        ]
        for case_index, (topologies, rollout_only, actor_fwd_only, expect_raw, expect_hf) in enumerate(cases):
            skip_ple = case_index >= 6
            local_rows = torch.nn.Parameter(torch.zeros(6, 2), requires_grad=False)
            emitted, raw, gathered, exported, requests, metadata, converter_calls, cache_releases = (
                [] for _ in range(8)
            )
            group_creations = []
            fail_send = False

            def gather(args, name, param):
                assert name == QWEN_PLE_NAME
                gathered.append(name)
                parts = [torch.empty_like(param) for _ in range(2)]
                dist.all_gather(parts, param, group=dist.group.WORLD)
                return torch.cat(parts)

            def shards(name, param):
                assert name == QWEN_PLE_NAME and param.data_ptr() == local_rows.data_ptr()
                for index in range(3):
                    if rank == 0:
                        assert len(emitted) == index, "send each shard before materializing its successor"
                    exported.append(index)
                    start, end = index * 4, (index + 1) * 4
                    shard = torch.zeros(4, 2)
                    lo, hi = max(start, rank * 6), min(end, (rank + 1) * 6)
                    if hi > lo:
                        shard[lo - start : hi - start] = param[lo - rank * 6 : hi - rank * 6]
                    dist.all_reduce(shard, group=dist.group.WORLD)
                    yield f"hf.ple.shard_{index}.weight", shard

            def send_hf(weights, pbar=None):
                assert rank == 0 and expect_hf
                emitted.extend((name, tensor.clone()) for name, tensor in weights)
                if fail_send:
                    raise RuntimeError("injected PLE receiver failure")

            def send_raw(weights):
                assert rank == 0 and expect_raw, "raw sender called when raw transfer is disabled"
                raw.extend((name, tensor.clone()) for name, tensor in weights)

            def request(endpoint, payload=None, **kwargs):
                assert rank == 0
                requests.append(endpoint)
                return []

            def post(url, *, json):
                assert rank == 0 and expect_raw, "raw end metadata sent without a receiver"
                metadata.append(json)
                return SimpleNamespace(raise_for_status=lambda: None)

            def create_raw_group(**kwargs):
                assert rank == 0 and kwargs["rank"] == 0
                group_creations.append(kwargs["world_size"])
                return object()

            converter = SimpleNamespace(
                iter_ple_shards=shards,
                init_tasks=lambda: converter_calls.append("init"),
                broadcast_and_apply_configs=lambda: converter_calls.append("configs"),
            )
            backend = _backend(converter, gather, send_hf, send_raw, source=rank == 0)
            if skip_ple:
                backend.param_filter = WeightSyncFilter(
                    Namespace(train_backend="megatron", qwen_ple_skip_frozen_sync=False), []
                )
                backend.param_filter.patterns.append(re.compile(r"ngram_embedding\.weight$"))
            backend.role_info = SimpleNamespace(role_name="actor")
            backend.backend_type = "gloo"
            backend._model_update_groups_for_actor_fwd_ref = None
            backend._megatron.mpu.get_data_parallel_rank = lambda **kwargs: 0
            backend._megatron.mpu.get_tensor_model_parallel_rank = lambda: rank
            backend._megatron.mpu.get_pipeline_model_parallel_rank = lambda: 0
            backend._megatron.named_params_and_buffers = lambda *args, **kwargs: iter([(QWEN_PLE_NAME, local_rows)])
            backend._weights_getter = None
            backend.model = []
            backend.weight_version = 0
            backend._lora_adapter_mode = False
            backend.quantization_config = None
            backend.rollout_engines = {}
            backend._group_name = "cpu-ple-topology"
            backend._batch_request = request
            backend.http_client = SimpleNamespace(post=post)
            backend.coordinator_url = "http://receiver.invalid"
            backend.args.rollout_num_gpus_per_engine = 1
            backend._model_update_groups = None
            backend._rollout_topology_signature = None
            backend._find_free_port_in_range = lambda *args: 11000
            backend._healthcheck_rollout_engines = lambda: set()

            def create_engines(topology):
                for engine_rank in topology:
                    backend.rollout_engines[int(engine_rank)] = SimpleNamespace(
                        flush_cache=SimpleNamespace(remote=lambda: None)
                    )

            backend._create_rollout_engines = create_engines

            with (
                patch.object(device_direct, "init_process_group", create_raw_group),
                patch.object(device_direct, "get_gloo_group", lambda: dist.group.WORLD),
                patch.object(device_direct.ray, "get", lambda value: value),
                patch.object(device_direct.ray, "kill", lambda actor: None),
                patch.object(device_direct.ray._private.services, "get_node_ip_address", lambda: "127.0.0.1"),
                patch.object(device_direct.dist, "destroy_process_group", lambda group: None),
                patch.object(device_direct.time, "sleep", lambda seconds: None),
                patch.object(device_direct.device_module, "empty_cache", lambda: cache_releases.append(True)),
            ):
                for world_size in topologies:
                    backend.init_process_groups_for_actor_fwd_ref(
                        {
                            "global_rank": 0,
                            "world_size": world_size,
                            "pp_groups": {"update_actor_pp_0": "tcp://receiver.invalid:1"},
                        }
                    )
                # Source-only topologies do not create a raw receiver group.
                expected_group = rank == 0 and topologies[0] > 1
                assert group_creations == ([topologies[0]] if expected_group else [])
                assert (backend._model_update_groups_for_actor_fwd_ref is not None) == expected_group
                if skip_ple and not expect_raw:
                    backend.init_process_group_for_rollout(
                        {"nodes": {"rollout": {0: {"metadata": {"actor_id": "first"}}}}}
                    )
                for step in range(4 if skip_ple else 2):
                    if skip_ple and step == 2:
                        if expect_raw:
                            # A reference consumer joins after rollout/actor_fwd bootstrap.
                            backend.init_process_groups_for_actor_fwd_ref(
                                {
                                    "global_rank": 0,
                                    "world_size": 3,
                                    "pp_groups": {"update_actor_pp_0": "tcp://receiver.invalid:1"},
                                }
                            )
                        else:
                            # Only the PP source observes the replacement; the
                            # real initializer invalidates bootstrap for all TP peers.
                            backend.init_process_group_for_rollout(
                                {"nodes": {"rollout": {0: {"metadata": {"actor_id": "replacement"}}}}}
                            )
                    skipped = skip_ple and step in (1, 3)
                    table = torch.arange(24, dtype=torch.float32).reshape(12, 2) + 100 * (4 * case_index + step)
                    local_rows.data.copy_(table[rank * 6 : (rank + 1) * 6])
                    event_lists = (
                        emitted,
                        raw,
                        gathered,
                        exported,
                        requests,
                        metadata,
                        converter_calls,
                        cache_releases,
                    )
                    for events in event_lists:
                        events.clear()
                    if skip_ple and not expect_raw and step in (0, 2):
                        fail_send = True
                        with pytest.raises(RuntimeError, match="injected PLE receiver failure"):
                            backend.update_weights_for_rollout(rollout_only, actor_fwd_only)
                        assert exported == [0], "the failure must occur during an actual PLE send"
                        assert len(emitted) == int(rank == 0)
                        assert "/continue_generation" not in requests
                        fail_send = False
                        for events in event_lists:
                            events.clear()
                    previous_version = backend.weight_version
                    backend.update_weights_for_rollout(rollout_only, actor_fwd_only)

                    assert gathered == ([QWEN_PLE_NAME] if expect_raw and not skipped else [])
                    assert exported == (list(range(3)) if expect_hf and not skipped else [])
                    if rank == 0 and expect_hf and not skipped:
                        assert [name for name, _ in emitted] == [f"hf.ple.shard_{i}.weight" for i in range(3)]
                        for index, (_, tensor) in enumerate(emitted):
                            torch.testing.assert_close(tensor, table[index * 4 : (index + 1) * 4])
                    else:
                        assert emitted == []
                    if rank == 0 and expect_raw:
                        assert [name for name, _ in raw] == ([] if skipped else [QWEN_PLE_NAME])
                        if not skipped:
                            torch.testing.assert_close(raw[0][1], table)
                        assert metadata == [
                            {"names": ["weight_updated_stop"], "dtypes": [], "shapes": [], "group_name": "end"}
                        ]
                    else:
                        assert raw == metadata == []
                    expected_requests = (
                        ["/pause_generation", "/continue_generation"] if rank == 0 and expect_hf else []
                    )
                    if skipped and expected_requests:
                        expected_requests.insert(1, "/update_weight_version")
                    assert requests == expected_requests
                    if expect_raw or expect_hf:
                        assert converter_calls == ["init", "configs"]
                        assert cache_releases == [True]
                        if not actor_fwd_only:
                            # An actor_fwd-only refresh reaches the reference
                            # model only: the ordinal must not advance (F3).
                            assert backend.weight_version == previous_version + 1
                    else:
                        assert converter_calls == cache_releases == []
                    # Only a sync that reaches the rollout engines publishes a new
                    # ordinal: an actor_fwd-only refresh leaves generation on the
                    # previous version. skip_ple steps already assert per-send.
                    if not skip_ple:
                        assert backend.weight_version == (0 if actor_fwd_only else step + 1)
                    dist.barrier(group=dist.group.WORLD)
        from relax.backends.megatron.weight_update import common
        from relax.distributed.checkpoint_service import utils as checkpoint_utils

        table = torch.arange(24, dtype=torch.float32).reshape(12, 2)
        with (
            patch.object(common, "make_current_torch_device", lambda: torch.device("cpu")),
            patch.object(common.mpu, "get_tensor_model_parallel_world_size", lambda: 2),
            patch.object(common.mpu, "get_tensor_model_parallel_rank", lambda: rank),
            patch.object(common.mpu, "get_tensor_model_parallel_group", lambda: dist.group.WORLD),
        ):
            for snapshot in (False, True):
                rows = table[rank * 6 : (rank + 1) * 6].clone()
                if snapshot:
                    rows.tensor_model_parallel = False
                full = common.all_gather_param(Namespace(), QWEN_PLE_NAME, rows)
                torch.testing.assert_close(full, table)
                target = torch.empty_like(rows)
                if snapshot:
                    target.tensor_model_parallel = False
                local = checkpoint_utils.chunk_param(Namespace(), QWEN_PLE_NAME, target, full)
                torch.testing.assert_close(local, table[rank * 6 : (rank + 1) * 6])

    finally:
        dist.destroy_process_group()


def test_dcs_ple_update_entrypoint_respects_raw_consumer_topology(tmp_path):
    # One extra two-process test reuses the bounded Gloo harness. The previous
    # four cases only exercise the per-parameter helper, so they cannot catch
    # the default fully-async call with a source-only raw topology (world_size=1).
    _run_workers(_consumer_topology_worker, tmp_path, 2)


def _snapshot_backend_for_cpu_transfer_test(monkeypatch):
    """Isolate only H2D: execute the production snapshot iterator on real CPU
    tensors."""
    backend = DeviceDirectBackend.__new__(DeviceDirectBackend)
    backend.args = Namespace(
        train_backend="megatron",
        qwen_ple_skip_frozen_sync=False,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        use_megatron_fsdp=False,
    )
    backend.device = torch.device("cuda", 0)
    backend.param_filter = WeightSyncFilter(backend.args, [])
    backend._use_bridge = True
    backend._skip_empty_actor_fwd_ref_sync = True
    backend.quantization_config = None
    rows = torch.arange(24, dtype=torch.bfloat16).reshape(12, 2)
    ordinary = torch.arange(8, dtype=torch.bfloat16).reshape(4, 2)
    ordinary.tensor_model_parallel = True
    ordinary.partition_dim = 0
    ordinary.partition_stride = 1
    ordinary.parallel_mode = "column"
    backend._weights_getter = lambda: {QWEN_PLE_NAME: rows, "embedding.word_embeddings.weight": ordinary}
    moved = []
    original_to = torch.Tensor.to

    def emulate_h2d(tensor, *args, **kwargs):
        target = args[0] if args else kwargs.get("device")
        if target == backend.device:
            moved.append(tensor)
            return tensor.clone()
        return original_to(tensor, *args, **kwargs)

    # No model math, sharding or transport is reimplemented. This CPU unit
    # test observes the external transfer boundary; NCCL is tested separately.
    monkeypatch.setattr(torch.Tensor, "to", emulate_h2d)
    return backend, rows, ordinary, moved


def test_dcs_snapshot_preserves_rollout_only_host_ple_until_shard_export(monkeypatch):
    backend, rows, ordinary, moved = _snapshot_backend_for_cpu_transfer_test(monkeypatch)
    result = dict(backend._named_params_and_buffers(rollout_only=True))
    assert result[QWEN_PLE_NAME] is rows
    assert result[QWEN_PLE_NAME].data_ptr() == rows.data_ptr()
    assert len(moved) == 1 and moved[0] is ordinary
    normal = result["embedding.word_embeddings.weight"]
    assert normal is not ordinary and torch.equal(normal, ordinary)
    assert normal.tensor_model_parallel is True
    assert normal.partition_dim == 0 and normal.partition_stride == 1
    assert normal.parallel_mode == "column"


@pytest.mark.parametrize("unsupported", ["raw_consumer", "tp2", "pp2", "non_bridge", "quantized"])
def test_dcs_snapshot_retains_original_h2d_for_other_paths(monkeypatch, unsupported):
    backend, rows, ordinary, moved = _snapshot_backend_for_cpu_transfer_test(monkeypatch)
    if unsupported == "raw_consumer":
        backend._skip_empty_actor_fwd_ref_sync = False
    elif unsupported == "tp2":
        backend.args.tensor_model_parallel_size = 2
    elif unsupported == "pp2":
        backend.args.pipeline_model_parallel_size = 2
    elif unsupported == "non_bridge":
        backend._use_bridge = False
    else:
        backend.quantization_config = {"quant_method": "test-boundary"}
    result = dict(backend._named_params_and_buffers(rollout_only=unsupported != "raw_consumer"))
    assert result[QWEN_PLE_NAME] is not rows
    assert torch.equal(result[QWEN_PLE_NAME], rows)
    assert len(moved) == 2 and moved[0] is rows and moved[1] is ordinary


def test_dcs_initial_rollout_only_snapshot_does_not_require_raw_topology(monkeypatch, single_rank_control):
    # Execute the public sync entry through the actual snapshot iterator.
    # Stop at the shard-export boundary: this checks routing/H2D, not transport.
    backend, rows, _, moved = _snapshot_backend_for_cpu_transfer_test(monkeypatch)
    backend._skip_empty_actor_fwd_ref_sync = False
    backend.weight_version = 0
    backend._lora_enabled = False
    backend._lora_merge_mode = False
    backend._lora_adapter_mode = False
    backend._is_pp_src_rank = False
    backend.rollout_engines = {}
    backend._bridge_converter = SimpleNamespace(
        init_tasks=lambda: None,
        broadcast_and_apply_configs=lambda: None,
        can_convert=lambda name: True,
    )
    backend._batch_request = lambda *args, **kwargs: []
    observed = []

    class ReachedShardExport(Exception):
        pass

    def inspect_payload(
        name, param, converted, original, size, rollout_only, actor_fwd_only, pbar, *, skip_rollout, src_err_box
    ):
        assert not skip_rollout and src_err_box == [None]
        observed.append((name, param, rollout_only, actor_fwd_only))
        raise ReachedShardExport

    backend._update_weight_from_distributed = inspect_payload
    monkeypatch.setattr(device_direct.ray, "get", lambda value: value)
    monkeypatch.setattr(device_direct.dist, "get_rank", lambda *args, **kwargs: 0)
    monkeypatch.setattr(device_direct.dist, "barrier", lambda **kwargs: None)
    monkeypatch.setattr(device_direct, "get_gloo_group", lambda: None)

    for rollout_only in (True, False):
        observed.clear()
        moved.clear()
        with pytest.raises(RuntimeError, match="native non-expert weight pass failed: ReachedShardExport"):
            backend.update_weights_for_rollout(rollout_only=rollout_only)
        name, payload, actual_rollout_only, actor_fwd_only = observed[0]
        assert name == QWEN_PLE_NAME and actual_rollout_only is rollout_only and not actor_fwd_only
        assert torch.equal(payload, rows)
        if rollout_only:
            assert payload is rows and moved == []
        else:
            assert payload is not rows
            assert len(moved) == 1 and moved[0] is rows


def test_dcs_ple_tp1_keeps_original_group_when_gloo_is_disabled(single_rank_control):
    received = []

    def shards(name, rows):
        yield "hf.ple.shard_0.weight", rows

    backend = _backend(
        SimpleNamespace(iter_ple_shards=shards),
        lambda *args: pytest.fail("HF-only update must not gather the full table"),
        lambda weights, **kwargs: received.extend(weights),
        lambda weights: pytest.fail("HF-only update must not send raw weights"),
        tp_size=1,
        use_gloo=False,
    )
    rows = torch.arange(4)
    backend._update_weight_from_distributed(QWEN_PLE_NAME, rows, [], [], 0, True)
    assert len(received) == 1 and torch.equal(received[0][1], rows)
