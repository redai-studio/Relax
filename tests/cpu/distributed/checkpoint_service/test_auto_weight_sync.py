# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Auto routing through the real Actor, native DCS and sparse receiver
paths."""

import asyncio
import hashlib
import json
import re
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from relax.backends.megatron.weight_update.delta_weight_sync.projection import McoreParamExport, ShardSpec
from relax.backends.megatron.weight_update.delta_weight_sync.sharded_source import BridgeShardSource
from relax.backends.sglang.delta_weight_sync.delta_loader import DeltaReceiver
from relax.distributed.checkpoint_service.backends import device_direct
from relax.distributed.delta_weight_sync.codec import frame_flushes, schema_digest
from relax.distributed.delta_weight_sync.config import DeltaSyncConfig
from relax.distributed.delta_weight_sync.sync import NativeFullRequired, ShardDeltaExporter
from tests.cpu.distributed.checkpoint_service.test_weights_getter import _import_actor_module


mappings = pytest.importorskip("megatron.bridge.models.conversion.param_mapping", exc_type=ImportError)


class Matrix(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16), requires_grad=False)

    def load_weights(self, entries):
        for name, value in entries:
            getattr(self, name).copy_(value)


class ReceiverWire:
    """Replace remote I/O, retaining the product wire decoder and receiver
    ACK."""

    def __init__(self, model):
        self.receiver = DeltaReceiver(model)
        self.payloads = []
        self.fail_ack = False
        self.reconnected = False

    def connect(self, *args, **kwargs):
        changed, self.reconnected = self.reconnected, False
        return changed

    def begin(self, **control):
        self.frames = 0
        control.pop("defer_apply", None)
        self.receiver.begin(dict(staging_budget_bytes=1024, receiver_gpu_budget_bytes=4096, **control))

    def route_frame(self, metadata, raw):
        return metadata, raw

    def send(self, metadata, raw):
        rows = []
        for spec, positions, values in frame_flushes(metadata, raw):
            rows.append((positions.clone(), values.clone()))
        self.payloads.append(rows)
        self.receiver.consume(
            dict(version=self.receiver.active["control"]["version"], frame=self.frames, metadata=metadata),
            raw,
            torch.zeros(len(metadata["tensors"]), dtype=torch.uint8),
        )
        self.frames += 1
        return set()

    def adopt_native(self, schema, sent_schema, preserve_names):
        data = json.dumps(
            dict(version=self.receiver.active["control"]["version"], schema=sent_schema, preserve_names=preserve_names)
        )
        self.receiver.accept_document(
            dict(kind="frame", id=hashlib.sha256(data.encode()).hexdigest(), index=0, count=1, data=data)
        )
        return self.finalize(schema)

    def finalize(self, schema=None):
        if self.fail_ack:
            raise RuntimeError("injected receiver ACK failure")
        count = len(schema) if schema is not None else 0
        control = dict(version=self.receiver.active["control"]["version"], frames=self.frames)
        if schema is not None:
            control.update(full_required_count=count, full_required_schema=schema_digest(schema))
        self.receiver.finalize(control, torch.empty(1 + count, dtype=torch.uint8))
        return dict(final_full_names=[], receivers=[dict(force_full_seed=False)])


def auto_case(monkeypatch, group, native_group):
    """One fixed Bridge directory; conversion discovery is covered by Bridge
    tests."""
    from relax.utils import distributed_utils

    actor_module = _import_actor_module()
    rank = dist.get_rank(group)
    live = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16), requires_grad=False)
    model = Matrix()
    wire = ReceiverWire(model)
    config = DeltaSyncConfig(stream="auto", auto_select=True, transport="nccl_socket", staging_budget_bytes=1024)
    source = ShardDeltaExporter(BridgeShardSource(SimpleNamespace()), snapshot_budget_bytes=4096, config=config)
    source.transfer = wire
    closed_versions = []
    wire.close = lambda: closed_versions.append(source.acknowledged_version)
    # A native identity mapping keeps the actual raw-word diff, projection and codec.
    source.sharded.schema = {"weight": ((2,), torch.bfloat16)}
    source.sharded.index = [
        McoreParamExport(
            "weight", live, ShardSpec((2,)), mappings.DirectMapping("weight", "weight"), None, [("weight", (2,))]
        )
    ]
    source.sharded.keys = ["weight"]
    source.sharded.dtypes = source.sharded.output_dtypes = [torch.bfloat16]
    source.sharded.group = group

    backend = object.__new__(device_direct.DeviceDirectBackend)
    backend.args = SimpleNamespace(
        fully_async=True,
        hybrid=False,
        bf16=True,
        offload_rollout=False,
        num_experts=0,
        update_weight_buffer_size=1024,
        rollout_http_timeout=10,
    )
    backend.param_filter = device_direct.WeightSyncFilter(backend.args, [])
    source.sharded.param_filter = backend.param_filter
    backend.weight_version = 0
    backend._skip_empty_actor_fwd_ref_sync = True
    backend._use_bridge = True
    backend._lora_enabled = backend._lora_merge_mode = backend._lora_adapter_mode = False
    backend._is_pp_src_rank = rank == 0
    backend._group_name = "test"
    backend.device = torch.device("cpu")
    backend.quantization_config = None
    backend._weights_getter = lambda: {"weight": live}
    backend._bridge_converter = SimpleNamespace(
        init_tasks=lambda: None,
        broadcast_and_apply_configs=lambda: None,
        convert=lambda name, value: [(name, value)],
    )
    backend._megatron = SimpleNamespace(all_gather_param=lambda args, name, value: value)
    backend._rollout_bucket_splitter = None
    backend._model_update_groups = native_group
    backend.rollout_topology = {0: {"metadata": {}}}
    remote = lambda function: SimpleNamespace(remote=function)
    backend.lock = SimpleNamespace(acquire=remote(lambda: True), release=remote(lambda: None))
    backend.rollout_engines = {0: SimpleNamespace(flush_cache=remote(lambda: None))}
    backend.delta_exporter = source
    backend._delta_rollout_recipients = lambda: (True, [], [])
    clock, native, native_versions = [0.0], [], []
    delays = dict(data=0.0, router=0.0)
    failure = dict(router=False, resume=False)

    native_tensors = {"weight": live}

    def install(payload):
        names = payload[0]["names"]
        entries = [(name, native_tensors[name].detach().clone()) for name in names]
        native.append(entries)
        native_versions.append(payload[0]["weight_version"])
        model.load_weights(entries)
        wire.receiver.record_native_full(
            payload[0]["weight_version"], names, payload[0]["shapes"], payload[0]["dtypes"], True
        )

    def request(endpoint, payload=None, **kwargs):
        if endpoint == "/update_weights_from_distributed":
            return [lambda: install(payload)]
        if endpoint == "/continue_generation" and failure["resume"]:
            raise RuntimeError("injected resume failure")
        return []

    def get(value, **kwargs):
        if isinstance(value, list):
            return [get(item) for item in value]
        return value() if callable(value) else value

    def register(ids):
        clock[0] += delays["router"]
        if failure["router"]:
            raise RuntimeError("injected Router failure")

    async def update(rollout_only, actor_fwd_only, **kwargs):
        backend.update_weights_for_rollout(rollout_only, actor_fwd_only)
        clock[0] += delays["data"]
        return ["engine"]

    actor = object.__new__(actor_module.MegatronTrainRayActor)
    actor.args = SimpleNamespace(memory_weight_sync_config="enabled", rollout_http_timeout=10)
    actor._weight_sync_lock = None
    actor.checkpoint_engine_client = SimpleNamespace(backend=backend, update_weights_for_rollout=update)
    actor.rollout_manager = SimpleNamespace(register_recovered_engines=remote(register))
    backend._batch_request = request
    monkeypatch.delenv("QWEN38_PLE_CPU_OFFLOAD", raising=False)
    monkeypatch.setattr(device_direct, "get_gloo_group", lambda: group)
    monkeypatch.setattr(distributed_utils, "get_gloo_group", lambda: group)
    monkeypatch.setattr(actor_module, "get_gloo_group", lambda: group)
    monkeypatch.setattr(actor_module, "print_memory", lambda *args, **kwargs: None)
    monkeypatch.setattr(actor_module, "run", asyncio.run)
    monkeypatch.setattr(actor_module, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(device_direct.ray, "get", get)
    monkeypatch.setattr(device_direct.device_module, "empty_cache", lambda: None)

    def publish(values, seconds=1.0, router_seconds=0.0):
        live.copy_(torch.tensor(values, dtype=torch.bfloat16))
        delays.update(data=seconds, router=router_seconds)
        actor_module.MegatronTrainRayActor.update_weights_fully_async.__wrapped__(actor, 0, rollout_only=True)

    return SimpleNamespace(
        backend=backend,
        source=source,
        model=model,
        wire=wire,
        native=native,
        native_versions=native_versions,
        failure=failure,
        publish=publish,
        native_tensors=native_tensors,
        closed_versions=closed_versions,
    )


@pytest.fixture
def case(monkeypatch, tmp_path):
    dist.init_process_group("gloo", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1)
    try:
        yield auto_case(monkeypatch, dist.group.WORLD, dist.group.WORLD)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("full_seconds,delta_seconds,choice", [(2, 5, "full"), (5, 2, "delta"), (3, 3, "full")])
def test_auto_native_full_probe_commits_the_base_used_by_delta(case, full_seconds, delta_seconds, choice):
    case.backend.param_filter.patterns.append(re.compile(r"ngram_embedding\.weight$"))
    case.backend._batch_request = Mock(wraps=case.backend._batch_request)
    case.publish([1, 1], 100)
    assert len(case.native) == 1 and not case.wire.payloads
    case.publish([2, 1], full_seconds - 1, router_seconds=1)
    assert len(case.native) == 2 and not case.wire.payloads
    assert torch.equal(case.source._acknowledged["weight"], torch.tensor([2, 1], dtype=torch.bfloat16))
    case.publish([1, 3], delta_seconds)
    assert len(case.native) == 2
    assert torch.equal(case.model.weight, torch.tensor([1, 3], dtype=torch.bfloat16))
    [(positions, values)] = [row for frame in case.wire.payloads for row in frame]
    assert positions.view(torch.int32).tolist() == [0, 1]
    assert values.view(torch.bfloat16).tolist() == [1, 3]
    assert case.backend._auto_sync_state == dict(
        phase="selected", full_seconds=full_seconds, delta_seconds=delta_seconds, choice=choice
    )
    case.publish([4, 3], 1000)
    assert len(case.native) == (3 if choice == "full" else 2)
    case.publish([4, 5], 1000)
    assert len(case.native) == (4 if choice == "full" else 2)
    assert case.backend._auto_sync_state["choice"] == choice
    explicit_versions = [
        call.args[1]["new_version"]
        for call in case.backend._batch_request.call_args_list
        if call.args[0] == "/update_weight_version"
    ]
    assert explicit_versions == (["4", "5"] if choice == "full" else [])
    assert torch.equal(case.model.weight, torch.tensor([4, 5], dtype=torch.bfloat16))


@pytest.mark.parametrize("phase,failure", [("full", "resume"), ("delta", "ack"), ("delta", "router")])
def test_auto_failed_publication_keeps_samples_and_acknowledged_snapshot(case, phase, failure):
    case.publish([1, 1])
    if phase == "delta":
        case.publish([2, 1], 3)
    previous = case.source._acknowledged
    version = case.source.acknowledged_version
    state = dict(case.backend._auto_sync_state)
    case.wire.fail_ack = failure == "ack"
    if failure != "ack":
        case.failure[failure] = True
    if failure == "router":
        case.publish([1, 3])  # The real Actor catches this and marks recipients unconfirmed.
    else:
        with pytest.raises(RuntimeError, match="injected"):
            case.publish([1, 3])
    assert case.source._acknowledged is previous and case.source.acknowledged_version == version
    assert case.source._pending is None and case.backend._auto_sync_state == state
    assert case.backend.delta_exporter is case.source and not case.closed_versions
    if failure != "ack":
        case.failure[failure] = False
        native_count = len(case.native)
        case.publish([4, 3])
        assert len(case.native) == native_count + 1
        assert case.backend._auto_sync_state["delta_seconds"] is None
        assert case.backend._auto_sync_state["choice"] is None


def test_auto_selected_full_retires_snapshots_after_ack_and_keeps_native_updates(case):
    case.backend.param_filter.patterns.append(re.compile(r"ngram_embedding\.weight$"))
    case.publish([1, 1])
    case.publish([2, 1], 2)
    case.publish([1, 3], 5)
    assert case.closed_versions == ["3"]
    assert case.backend.delta_exporter is None
    assert not case.source._acknowledged
    assert case.source._ack_bank is None and case.source._spare_bank is None

    def unexpected(*args, **kwargs):
        pytest.fail("Selected FULL must not capture or prepare another Delta publication")

    case.wire.connect = case.wire.begin = case.wire.adopt_native = unexpected
    case.source.begin = unexpected
    case.source.sharded.adopt_schema = case.source.sharded.prepare = unexpected
    case.backend._batch_request = Mock(wraps=case.backend._batch_request)
    case.publish([4, 5])
    assert len(case.native) == 3
    assert torch.equal(case.model.weight, torch.tensor([4, 5], dtype=torch.bfloat16))
    case.publish([6, 7])
    assert len(case.native) == 4
    assert torch.equal(case.model.weight, torch.tensor([6, 7], dtype=torch.bfloat16))
    assert [
        call.args[1]["new_version"]
        for call in case.backend._batch_request.call_args_list
        if call.args[0] == "/update_weight_version"
    ] == ["4", "5"]
    case.failure["resume"] = True
    with pytest.raises(RuntimeError, match="injected resume failure"):
        case.publish([8, 9])
    assert not case.source._acknowledged and case.closed_versions == ["3"]
    assert case.source._pending is None


def test_auto_small_snapshot_budget_uses_native_without_capture_or_receiver_connect(case):
    case.backend.param_filter.patterns.append(re.compile(r"ngram_embedding\.weight$"))
    # Two BF16 values need 4 bytes per bank: the first fits, both require 8.
    case.source.snapshot_budget_bytes = 6
    case.source.begin = Mock(wraps=case.source.begin)
    case.source.sharded.prepare = Mock(wraps=case.source.sharded.prepare)
    case.wire.connect = Mock(wraps=case.wire.connect)
    case.backend._batch_request = Mock(wraps=case.backend._batch_request)
    for version, values in enumerate(([1, 1], [2, 3], [4, 5]), 1):
        case.publish(values)
        assert len(case.native) == version and not case.wire.payloads
        assert torch.equal(case.model.weight, torch.tensor(values, dtype=torch.bfloat16))
    case.source.begin.assert_not_called()
    case.source.sharded.prepare.assert_not_called()
    case.wire.connect.assert_not_called()
    assert case.backend.delta_exporter is None and case.closed_versions == [None]
    assert not case.source._acknowledged and case.source._pending is None
    assert case.source._ack_bank is None and case.source._spare_bank is None
    assert [
        call.args[1]["new_version"]
        for call in case.backend._batch_request.call_args_list
        if call.args[0] == "/update_weight_version"
    ] == ["2", "3"]
    assert case.native_versions == ["1", "2", "3"]


def test_auto_live_snapshot_admission_charges_both_padded_banks(case):
    from dataclasses import replace

    source = case.source
    source.config = replace(source.config, sender_pipeline=True, bucket_bytes=8)
    source.snapshot_budget_bytes = 12
    source._can_read_live = lambda shards: True
    source.begin = Mock(side_effect=AssertionError("Padded bank rejection must precede snapshot capture"))
    case.wire.connect = Mock(side_effect=AssertionError("Padded bank rejection must precede receiver connect"))
    # Six raw bytes fit twice; each real bank rounds to eight bytes.
    with pytest.raises(NativeFullRequired, match="snapshot_budget"):
        source.prepare_native(
            lambda: {"weight": torch.ones(3, dtype=torch.bfloat16)},
            engines=[],
            gpu_counts=[],
            version="1",
            group=dist.group.WORLD,
        )
    assert not source._acknowledged and source._pending is None
    assert source._ack_bank is None and source._spare_bank is None


@pytest.mark.parametrize("failure", [None, "resume", "router"])
def test_auto_unsupported_layout_retires_after_native_ack_without_probes(case, failure):
    case.source.sharded.native_only_reason = "Streamed HF rows require one complete native TP owner group"
    if failure:
        case.failure[failure] = True
        if failure == "router":
            case.publish([1, 1])
        else:
            with pytest.raises(RuntimeError, match="injected resume failure"):
                case.publish([1, 1])
        assert case.backend.delta_exporter is case.source and not case.closed_versions
        case.failure[failure] = False
    case.publish([2, 3])
    assert case.closed_versions == [str(2 if failure else 1)]
    assert case.backend.delta_exporter is None
    assert not case.source._acknowledged and case.source._pending is None
    assert case.source._ack_bank is None and case.source._spare_bank is None
    assert case.backend._auto_sync_state["choice"] == "full"
    case.source.begin = Mock(side_effect=AssertionError("Unexpected snapshot capture after native-only admission"))
    case.source.sharded.prepare = Mock(
        side_effect=AssertionError("Unexpected Delta discovery after native-only admission")
    )
    case.wire.connect = Mock(side_effect=AssertionError("Unexpected Delta reconnect after native-only admission"))
    for values in ([4, 5], [6, 7]):
        case.publish(values)
        assert torch.equal(case.model.weight, torch.tensor(values, dtype=torch.bfloat16))
    assert len(case.native) == (4 if failure else 3) and not case.wire.payloads


def test_auto_reconnected_native_full_does_not_count_as_the_full_probe(case):
    case.publish([1, 1])
    case.wire.reconnected = True
    case.publish([2, 1], 100)
    assert len(case.native) == 2 and not case.wire.payloads
    assert case.backend._auto_sync_state == dict(
        phase="probe_full", full_seconds=None, delta_seconds=None, choice=None
    )
    case.publish([1, 3], 2)
    assert len(case.native) == 3 and not case.wire.payloads
    case.publish([4, 3], 5)
    assert case.backend._auto_sync_state == dict(phase="selected", full_seconds=2, delta_seconds=5, choice="full")
    assert torch.equal(case.model.weight, torch.tensor([4, 3], dtype=torch.bfloat16))


def test_auto_main_frozen_filter_preserves_slots_and_reseeds_new_receivers(case, monkeypatch):
    monkeypatch.setenv("QWEN38_PLE_CPU_OFFLOAD", "1")
    name = "module.per_layer_embedding.ple_embedding.ngram_embedding.weight"
    table = torch.arange(8, dtype=torch.bfloat16).reshape(4, 2)
    training = torch.nn.Module()
    owner = training
    for part in name.split(".")[:-1]:
        owner.add_module(part, torch.nn.Module())
        owner = getattr(owner, part)
    owner.register_buffer("weight", table)
    backend, source = case.backend, case.source
    backend.args.qwen_ple_skip_frozen_sync = True
    backend.param_filter = device_direct.WeightSyncFilter(backend.args, [training])
    source.sharded.param_filter = backend.param_filter
    live = backend._weights_getter()["weight"]
    backend._weights_getter = lambda: {"weight": live, name: table}
    backend._megatron.mpu = SimpleNamespace(get_tensor_and_data_parallel_group=lambda **kwargs: dist.group.WORLD)
    backend._bridge_converter.can_convert = lambda key: key == name

    def export_ple(key, rows):
        yield "lookup", rows

    backend._bridge_converter.iter_ple_shards = export_ple
    source.sharded.iterator.host_ple_sources = {name: name}
    source.sharded.iterator._vanilla_key_map = {name: name}
    source.sharded.iterator._bridge_converter = SimpleNamespace(
        _lookup_task=lambda key: (key, SimpleNamespace(mapping=SimpleNamespace(hf_param={"shard_0": "lookup"})))
    )
    source.sharded.schema["lookup"] = ((4, 2), torch.bfloat16)
    source.sharded.index.append(
        McoreParamExport(
            name, table, ShardSpec((4, 2)), mappings.DirectMapping(name, "lookup"), None, [("lookup", (4, 2))]
        )
    )
    source.sharded.keys.append(name)
    source.sharded.dtypes.append(torch.bfloat16)
    source.snapshot_budget_bytes = 2 * live.nbytes
    case.model.register_buffer("lookup", torch.zeros_like(table))
    case.native_tensors["lookup"] = table

    case.publish([1, 1])
    assert torch.equal(case.model.lookup, table)
    assert source._acknowledged[name].is_set_to(table)
    case.native.clear()
    case.publish([2, 1], 5)
    assert [key for chunk in case.native for key, _ in chunk] == ["weight"]
    assert "lookup" in case.wire.receiver.schema
    case.publish([3, 1], 1)
    assert backend._auto_sync_state["choice"] == "delta"
    assert torch.equal(case.model.weight, torch.tensor([3, 1], dtype=torch.bfloat16))

    # A new receiver during an auto native probe must receive every frozen slot.
    backend._auto_sync_state.update(phase="probe_full", choice=None)
    case.wire.reconnected = True
    case.wire.receiver = DeltaReceiver(case.model)
    case.model.lookup.zero_()
    case.native.clear()
    case.publish([4, 1])
    assert [key for chunk in case.native for key, _ in chunk] == ["weight", "lookup"]
    assert torch.equal(case.model.lookup, table)
    assert backend._auto_sync_state["phase"] == "probe_full"


def test_auto_native_prepare_stops_before_data_on_an_empty_message_exception(case):
    case.publish([1, 1])
    previous = case.source._acknowledged

    def unavailable():
        raise TimeoutError

    case.wire.connect = lambda *args, **kwargs: unavailable()
    with pytest.raises(RuntimeError, match="Native FULL delta baseline.*TimeoutError"):
        case.publish([2, 1])
    assert len(case.native) == 1
    assert case.source.failed and case.source._pending is None
    assert case.source._acknowledged is previous and case.source.acknowledged_version == "1"


def _two_ranks(rank, rendezvous, reject_budget):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    native_group = dist.new_group([0], backend="gloo")
    try:
        with pytest.MonkeyPatch.context() as patch:
            case = auto_case(patch, dist.group.WORLD, native_group)
            if reject_budget:
                if rank == 1:
                    case.source.snapshot_budget_bytes = 6
                case.source.begin = Mock(side_effect=AssertionError("A rejected rank must prevent every snapshot"))
                case.wire.connect = Mock(side_effect=AssertionError("Budget rejection must precede receiver connect"))
            case.publish([1, 1])
            case.publish([2, 1], 2 if rank == 0 else 100)
            case.publish([1, 3], 5 if rank == 0 else 1)
            case.publish([4, 3])
            assert case.backend._auto_sync_state["choice"] == "full"
            assert case.backend.delta_exporter is None
            assert not case.source._acknowledged and case.source._pending is None
            assert len(case.native) == ((4 if reject_budget else 3) if rank == 0 else 0)
            if rank == 0:
                assert torch.equal(case.model.weight, torch.tensor([4, 3], dtype=torch.bfloat16))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("reject_budget", [False, True])
def test_auto_source_ranks_follow_rank_zero_publication_choice(tmp_path, reject_budget):
    torch.multiprocessing.start_processes(
        _two_ranks, args=((tmp_path / "two-ranks").as_uri(), reject_budget), nprocs=2, join=True, start_method="spawn"
    )


def test_auto_config_loads_the_opt_in_and_rejects_ambiguous_modes(tmp_path):
    path = tmp_path / "delta.json"
    path.write_text(json.dumps(dict(stream="auto", auto_select=True)))
    assert DeltaSyncConfig.load(path).auto_select
    for options in (
        dict(auto_select=1),
        dict(auto_select=True, full_only=True),
        dict(auto_select=True, anchor_interval=1),
        dict(auto_select=True, anchor_interval=2),
    ):
        path.write_text(json.dumps(dict(stream="auto", **options)))
        with pytest.raises(ValueError):
            DeltaSyncConfig.load(path)
    path.write_text(json.dumps(dict(stream="auto", auto_select=True, anchor_interval=3)))
    assert DeltaSyncConfig.load(path).anchor_interval == 3


def test_dcs_registered_recipients_ignore_empty_manager_slots(case):
    backend = case.backend
    healthy = SimpleNamespace(_actor_id=SimpleNamespace(hex=lambda: "healthy"))
    backend.args.rollout_num_gpus_per_engine = 1
    backend.rollout_manager = SimpleNamespace(
        get_rollout_engines_and_lock=SimpleNamespace(remote=lambda: ([healthy, None], None, None, [1, None], None))
    )
    backend.rollout_topology = {
        0: dict(ip="127.0.0.1", port=80, metadata=dict(actor_id="healthy", num_gpus_per_engine=1))
    }
    assert backend._use_registered_rollout_controls(backend.rollout_topology)
    assert backend.rollout_engines[0].owner is healthy
    active, engines, counts = device_direct.DeviceDirectBackend._delta_rollout_recipients(backend)
    assert active and engines == [healthy] and counts == [1]
    backend.rollout_topology[0]["metadata"]["actor_id"] = "missing-selected"
    with pytest.raises(RuntimeError, match="DCS recipients differ"):
        device_direct.DeviceDirectBackend._delta_rollout_recipients(backend)
