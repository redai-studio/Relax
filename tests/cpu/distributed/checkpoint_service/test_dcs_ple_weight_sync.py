# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise DCS dispatch with Bridge's TP-local shard contract and real Gloo.

The small converter isolates model dependencies; the production DCS handler
must keep both TP ranks in its collectives. Model-specific mapping tests live
in test_bridge_ple_shards.py.
"""

import re
import time
from argparse import Namespace
from dataclasses import replace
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


def _backend(converter, gather, send_hf, send_raw, *, source=True, skip_base=False, control_group=None):
    backend = DeviceDirectBackend.__new__(DeviceDirectBackend)
    backend.device = torch.device("cpu")
    backend.args = Namespace(update_weight_buffer_size=8)
    backend.param_filter = WeightSyncFilter(backend.args, [])
    backend._raw_sync_world_size = 1
    backend._is_pp_src_rank = source
    backend._use_bridge = True
    backend._bridge_converter = converter
    backend._megatron = SimpleNamespace(
        all_gather_param=gather,
        mpu=SimpleNamespace(
            get_tensor_and_data_parallel_group=lambda **kw: control_group or dist.group.WORLD,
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
        for layout in ["tp2_dp2", "pp2_tp2"]:
            source = 0 if layout == "tp2_dp2" else 2
            control = dist.group.WORLD if layout == "tp2_dp2" else groups[1]
            for phase in ["preflush", "raw", "shard"]:
                if layout == "pp2_tp2" and rank < 2:
                    dist.barrier(group=dist.group.WORLD)
                    continue
                assert (rank == source) == (dist.get_rank(control) == 0)
                table = torch.arange(24, dtype=torch.float32).reshape(12, 2)
                local_rows = table[(rank % 2) * 6 : (rank % 2 + 1) * 6].clone()
                state = SimpleNamespace(exported=[], closed=False)

                def shards(name, param):
                    try:
                        for index in range(3):
                            state.exported.append(index)
                            shard = torch.zeros(4, 2)
                            start = index * 4
                            lo, hi = max(start, rank % 2 * 6), min(start + 4, (rank % 2 + 1) * 6)
                            if hi > lo:
                                shard[lo - start : hi - start] = param[lo - rank % 2 * 6 : hi - rank % 2 * 6]
                            dist.all_reduce(shard, group=tp_group)
                            yield f"hf.ple.shard_{index}.weight", shard
                    finally:
                        state.closed = True

                def gather(args, name, param):
                    assert phase == "raw"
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
            raw_completion = []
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

            def clear_raw(url):
                assert rank == 0 and expect_raw and url.endswith("/clear_weight_meta")
                raw_completion.append("clear")
                return SimpleNamespace(raise_for_status=lambda: None)

            def raw_status(group, device, failed, *, wait=True):
                assert rank == 0 and expect_raw and group is backend._model_update_groups_for_actor_fwd_ref
                raw_completion.append("status")
                return failed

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
                backend.param_filter = WeightSyncFilter(Namespace(), [])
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
            backend.device = torch.device("cpu")
            backend.http_client = SimpleNamespace(post=post, get=clear_raw)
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
                patch.object(device_direct, "_raw_group_status", raw_status),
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
                        raw_completion,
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
                    assert raw_completion == (["status", "clear", "status"] if rank == 0 and expect_raw else [])
                    if expect_raw or expect_hf:
                        assert converter_calls == ["init", "configs"]
                        assert cache_releases == [True]
                        assert backend.weight_version == previous_version + 1
                    else:
                        assert converter_calls == cache_releases == []
                        assert backend.weight_version == 0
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


def test_lookup_receipt_requires_actual_resume_on_all_original_tp_members():
    from relax.backends.sglang.native_delta_layout import FrozenLookupResidency

    targets = {(0, "same-endpoint", 80, 2, "same-actor")}
    states = [FrozenLookupResidency(), FrozenLookupResidency()]
    identities = [dict(uuid=f"gpu-{rank}", pid=10 + rank, created=100.0, tp_rank=rank, pp_rank=0) for rank in range(2)]
    seed = dict(attempt="v0", seed="v0", base=None, lookups=["lookup.0", "lookup.1"])

    def flush(attempt):
        replies = [state.flush(attempt, ident) for state, ident in zip(states, identities, strict=True)]
        return DeviceDirectBackend._lookup_members({0: replies}, targets)

    first = flush("v0")
    assert DeviceDirectBackend._lookup_members({0: None}, targets) is None
    previous = {"members": first, "publication": seed}
    for state in states:
        state.installed_weights("v0", ["lookup.0"])
        assert not state.can_resume(seed)
        state.installed_weights("v0", ["lookup.1"])
        assert state.can_resume(seed)
        state.resumed_publication(seed)
    second = flush("v1")
    assert DeviceDirectBackend._same_resident_lookups(previous, second)
    step = dict(attempt="v1", seed="v0", base="v0", lookups=[])
    for state in states:
        assert not state.can_resume(step)
        state.installed_weights("v1", ["projection"])
        assert state.can_resume(step)
        state.resumed_publication(step)
    current = {"members": second, "publication": step}
    states[1].invalidate()  # unload/reload on one rank of the same scheduler group
    assert not DeviceDirectBackend._same_resident_lookups(current, flush("v2"))
    # Retain the previously acknowledged markers while substituting a new PID at the same endpoint.
    changed = [
        (identity if i == 0 else (*identity[:-2], 42, 101.0), epoch, "v0", "v1")
        for i, (identity, epoch, _, _) in enumerate(second)
    ]
    assert not DeviceDirectBackend._same_resident_lookups(current, changed)
    assert DeviceDirectBackend._restarted_lookup_engines(second, flush("v2")) == set()
    assert DeviceDirectBackend._restarted_lookup_engines(second, changed) == {"same-actor"}


def test_confirmed_rollout_lookup_still_reaches_actor_fwd(single_rank_control):
    table = torch.arange(8).view(4, 2)
    hf, raw = [], []

    def shards(name, rows):
        yield "hf.table", rows

    converter = SimpleNamespace(iter_ple_shards=shards)
    backend = _backend(
        converter, lambda args, name, value: value, lambda rows, **kw: hf.extend(rows), lambda rows: raw.extend(rows)
    )
    for frozen in (set(), {QWEN_PLE_NAME}):
        backend._skip_rollout_lookups = frozen
        pending = []
        backend._update_weight_from_distributed(QWEN_PLE_NAME, table, [], pending, 0, False)
        raw.extend(pending)
    assert [name for name, _ in hf] == ["hf.table"]
    assert [name for name, _ in raw] == [QWEN_PLE_NAME, QWEN_PLE_NAME]
    assert all(torch.equal(value, table) for _, value in raw)


def _scheduler_lookup_worker(rank: int, rendezvous: str) -> None:
    from sglang.srt.managers.io_struct import (
        ContinueGenerationReqInput,
        DestroyWeightsUpdateGroupReqInput,
        FlushCacheReqInput,
    )
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_components.flush_wrapper import SchedulerFlushWrapper
    from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        model = torch.nn.Linear(1, 1)
        runner = SimpleNamespace(model=model, tp_rank=rank, pp_rank=0)
        scheduler = SimpleNamespace(
            tp_worker=SimpleNamespace(model_runner=runner),
            server_args=Namespace(dp_size=1),
            pp_group=SimpleNamespace(world_size=1),
            _pp_resumes=None,
            tp_group=SimpleNamespace(world_size=dist.get_world_size()),
            tp_cpu_group=dist.group.WORLD,
            draft_worker=None,
            disaggregation_mode=None,
            _engine_paused=False,
        )
        scheduler._prepare_resume_generation = partial(Scheduler._prepare_resume_generation, scheduler)
        scheduler.tp_worker.weight_update_runners = lambda: [("target", runner)]
        scheduler.weight_updater = SchedulerWeightUpdaterManager(
            tp_worker=scheduler.tp_worker,
            draft_worker=None,
            tp_cpu_group=scheduler.tp_cpu_group,
            memory_saver_adapter=None,
            flush_cache=lambda: True,
            is_fully_idle=lambda: True,
            scheduler=scheduler,
        )
        local_flush = [rank == 0]
        wrapper = SchedulerFlushWrapper(
            flush_cache=lambda: local_flush[0],
            is_fully_idle=lambda: True,
            ipc_channels=None,
            lookup_flush=partial(Scheduler._lookup_flush, scheduler),
        )
        # Both ranks must enter the control collective even when one cannot flush.
        assert not wrapper.handle(FlushCacheReqInput(lookup_attempt="not-idle")).success
        local_flush[0] = True
        assert len(wrapper.handle(FlushCacheReqInput(lookup_attempt="seed")).lookup_members) == 2
        assert scheduler._engine_paused
        state = model._relax_lookup_residency
        assert scheduler.weight_updater._relax_lookup_residency is state
        assert replace(scheduler.weight_updater)._relax_lookup_residency is None
        state.installed_weights("seed", ["lookup"])
        publication = dict(attempt="seed", base=None, seed="seed", lookups=["lookup"])
        Scheduler.continue_generation(
            scheduler, ContinueGenerationReqInput(torch_empty_cache=False, lookup_publication=publication)
        )
        assert not scheduler._engine_paused
        report = wrapper.handle(FlushCacheReqInput(lookup_attempt="next"))
        assert all(row["resumed"] == "seed" for row in report.lookup_members)
        state.installed_weights("next", ["projection"])

        def reject_repack(module):
            raise RuntimeError("local install did not finalize")

        model._relax_trtllm_bf16_needs_repack = rank == 1
        model.quant_method = SimpleNamespace(process_weights_after_loading=reject_repack)
        publication.update(attempt="next", base="seed", lookups=[])
        result = Scheduler.continue_generation(
            scheduler, ContinueGenerationReqInput(torch_empty_cache=False, lookup_publication=publication)
        )
        assert not result.success and "Cannot resume frozen lookup publication next" in result.message
        assert scheduler._engine_paused
        report = wrapper.handle(FlushCacheReqInput(lookup_attempt="retry"))
        assert all(row["resumed"] is None and row["seed"] is None for row in report.lookup_members)
        result = Scheduler.continue_generation(scheduler, ContinueGenerationReqInput(torch_empty_cache=False))
        assert not result.success and scheduler._engine_paused

        # A replacement rank lacks the native group but must still observe a surviving peer's retirement failure.
        runner.weight_updater = SimpleNamespace(_model_update_group={"old": object()} if rank == 0 else {})
        req = DestroyWeightsUpdateGroupReqInput(group_name="old", lookup_rebuild=True)
        for success in (True, False):
            scheduler.tp_worker.destroy_weights_update_group = lambda request, result=success: (result, "old")
            result = scheduler.weight_updater.destroy_weights_update_group(req)
            assert result.success is success
    finally:
        dist.destroy_process_group()


def test_dcs_ple_update_entrypoint_respects_raw_consumer_topology(tmp_path):
    # One extra two-process test reuses the bounded Gloo harness. The previous
    # four cases only exercise the per-parameter helper, so they cannot catch
    # the default fully-async call with a source-only raw topology (world_size=1).
    _run_workers(_consumer_topology_worker, tmp_path, 2)


def test_partial_scheduler_flush_and_failed_resume_keep_the_tp_group_together(tmp_path):
    scheduler = pytest.importorskip("sglang.srt.managers.scheduler").Scheduler
    if not hasattr(scheduler, "_lookup_flush"):
        pytest.skip("Requires the tracked SGLang frozen lookup extension")
    _run_workers(_scheduler_lookup_worker, tmp_path, nprocs=2)
