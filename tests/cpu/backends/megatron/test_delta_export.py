# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Snapshot/ACK regression without Megatron hardware or optional
dependencies."""

import pytest
import torch

from relax.backends.megatron.weight_update.delta_export import ShardDeltaExporter


class LayoutIterator:
    """Conversion boundary: two chunks with a real transpose and numeric
    map."""

    def get_hf_weight_chunks(self, shards):
        yield [("hf.weight", shards["weight"].transpose(0, 1))]
        yield [("hf.derived", shards["derived"].exp())]


def exporter(budget=1 << 20):
    source = ShardDeltaExporter(LayoutIterator(), snapshot_budget_bytes=budget)
    # These isolated tests exercise snapshot lifetimes. The conversion index
    # and sparse gather run against actual Gloo in test_bridge_sharded_publication.
    source.sharded.prepare = lambda _: None
    return source


def test_shard_delta_capture_isolated_and_incomplete_export_cannot_commit():
    source = exporter()
    live = {"weight": torch.ones(2, 2), "derived": torch.zeros(2)}
    source.begin(live)
    live["weight"].zero_()
    stream = source.export(_owner_group=object())
    first = next(stream)[0]
    assert torch.equal(first.values, torch.ones(4))
    with pytest.raises(RuntimeError, match="incomplete"):
        source.commit()
    list(stream)
    source.commit()
    source.invalidate()
    source.begin(live)
    assert all(entry.full for chunk in source.export(_owner_group=object()) for entry in chunk)


def test_shard_delta_admits_both_pending_and_committed_host_allocations():
    source = exporter(budget=24)
    live = {"weight": torch.ones(2, 2), "derived": torch.zeros(2)}
    source.begin(live)
    list(source.export(_owner_group=object()))
    source.commit()
    with pytest.raises(ValueError, match="host budget"):
        source.begin(live)


def test_retired_export_cannot_acknowledge_a_new_pending_snapshot():
    source = exporter()
    live = {"weight": torch.ones(2, 2), "derived": torch.zeros(2)}
    source.begin(live)
    old_stream = source.export(_owner_group=object())
    next(old_stream)
    source.abort()
    live["weight"].fill_(3)
    source.begin(live)
    assert list(old_stream) == []
    with pytest.raises(RuntimeError, match="incomplete"):
        source.commit()
    list(source.export(_owner_group=object()))
    source.commit()


def test_aligned_shard_bank_reuses_bytes_without_changing_payload_bits():
    from relax.backends.megatron.weight_update.shard_snapshot import _view, shard_layout

    shards = {
        "byte": torch.tensor(231, dtype=torch.uint8),
        "nan": torch.tensor([0x7FC00001, -2147483648], dtype=torch.int32).view(torch.float32),
        "empty": torch.empty(0, dtype=torch.bfloat16),
        "integer": torch.tensor(2**60, dtype=torch.int64),
    }
    entries, size = shard_layout(shards.items())
    assert size == 24
    bank = torch.zeros(size, dtype=torch.uint8)
    for name, value, offset, length in entries:
        target = _view(bank, value, offset, length)
        assert target.shape == value.shape
        target.copy_(value)
        assert torch.equal(bank[offset : offset + length], shards[name].reshape(-1).view(torch.uint8))


def test_packed_bank_copies_adjacent_mixed_types_and_skips_nonowners(monkeypatch):
    from torch.utils._python_dispatch import TorchDispatchMode

    from relax.backends.megatron.weight_update import shard_snapshot
    from relax.backends.megatron.weight_update.shard_snapshot import (
        PinnedShardBank,
        _copy_bank_slices,
        _view,
        shard_bank_layout,
        shard_layout,
    )

    raw = {
        "bf16": torch.tensor([0x7FC1], dtype=torch.int16).view(torch.bfloat16),
        "fp32": torch.tensor([-2147483648], dtype=torch.int32).view(torch.float32),
        "unused": torch.ones(13, dtype=torch.uint8),
        "int": torch.tensor([2**60 + 3], dtype=torch.int64),
        "empty": torch.empty(0, dtype=torch.int64),
    }
    entries, charged = shard_bank_layout(raw.items(), 16)
    sizes = tuple(capacity for _, capacity in entries)
    assert sizes == (8, 16, 8) and charged == 32
    monkeypatch.setattr(shard_snapshot, "_allocate_bank", lambda size, **_: torch.full((size,), 17, dtype=torch.uint8))
    bank = PinnedShardBank(sizes)
    selected = []
    for (group, _), slab in zip(entries, bank.slabs, strict=True):
        for name, tensor, offset, length in group:
            host = _view(slab, tensor, offset, length)
            host.copy_(tensor)
            if name != "unused":
                selected.append((name, host))
    layout, size = shard_layout(selected)
    slot = torch.empty(size, dtype=torch.uint8)
    copies = []

    class CountCopies(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.copy_.default:
                copies.append(args[1].numel())
            return func(*args, **(kwargs or {}))

    with CountCopies():
        _copy_bank_slices(bank, slot, layout)
    assert copies == [8, 8]
    for name, host, offset, length in layout:
        actual = _view(slot, host, offset, length)
        assert torch.equal(actual.view(torch.uint8), raw[name].view(torch.uint8))


def test_shard_prefetch_splits_matching_offsets_in_distinct_host_slabs(monkeypatch):
    from relax.backends.megatron.weight_update import shard_snapshot
    from relax.backends.megatron.weight_update.shard_snapshot import PinnedShardBank, _copy_bank_slices, shard_layout

    monkeypatch.setattr(shard_snapshot, "_allocate_bank", lambda size, **_: torch.arange(size, dtype=torch.uint8))
    bank = PinnedShardBank((8, 8))
    first, second = bank.slabs
    second.add_(64)
    # The source and destination offsets alone would allow a single DMA,
    # accidentally reading the second word from the first slab.
    layout, size = shard_layout([("a", first[:4]), ("b", second[4:])])
    slot = torch.empty(size, dtype=torch.uint8)
    _copy_bank_slices(bank, slot, layout)
    assert slot.tolist() == [0, 1, 2, 3, 68, 69, 70, 71]


def test_pipeline_inputs_isolate_inplace_converter_and_preserve_unlocked_snapshot():
    from relax.backends.megatron.weight_update.shard_snapshot import CudaShardInputs

    original = torch.tensor([1, 5, 13])
    mapping = CudaShardInputs({"w": original}, original.device)
    mapping["w"].zero_()
    assert original.tolist() == [1, 5, 13]
    s = exporter()
    s._supports_live_shards = True
    assert not s._can_read_live({"w": original})
    assert not s.sender_pipeline_active


def test_live_publication_reads_source_until_ack_and_preserves_last_bank_on_abort(monkeypatch):
    from types import SimpleNamespace

    from relax.backends.megatron.weight_update import delta_export, shard_snapshot
    from relax.backends.megatron.weight_update.shard_snapshot import PinnedShardBank, _view

    monkeypatch.setattr(shard_snapshot, "_allocate_bank", lambda size, **_: torch.zeros(size, dtype=torch.uint8))

    class DelayedCopy:
        def __init__(self, entries, size, spare, budget, _bucket):
            assert size <= budget
            self.storage = spare if spare is not None else PinnedShardBank(tuple(capacity for _, capacity in entries))
            self.targets, self.inputs = {}, {}
            for (group, _), slab in zip(entries, self.storage.slabs, strict=True):
                slab.zero_()
                for n, t, offset, length in group:
                    self.targets[n] = _view(slab, t, offset, length)
                    self.inputs[n] = t.clone()

        def finish(self):
            for n, copy in self.inputs.items():
                self.targets[n].copy_(copy)

    # Deterministic copy completion at the owner's final gate; physical
    # cross-stream behavior is exercised separately in the single-GPU test.
    monkeypatch.setattr(delta_export, "CudaShardBackup", DelayedCopy)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda _device: SimpleNamespace(record_event=lambda: SimpleNamespace(synchronize=lambda: None)),
    )
    s = exporter()
    s.config = SimpleNamespace(bucket_bytes=256, gpu_budget_bytes=4096)
    live = {"weight": torch.arange(12.0).view(3, 4), "derived": torch.ones(2)}
    s.begin(live, live_locked=True)
    assert s.sender_pipeline_active
    assert s._pending["weight"].count_nonzero() == 0
    seed = [item for chunk in s.export(_owner_group=object()) for item in chunk]
    assert torch.equal(seed[0].values, live["weight"].T.contiguous().flatten())
    s.commit()
    prior = s._ack_bank
    saved = s._acknowledged["weight"].clone()
    live["weight"][0, 0] = 30
    s.begin(live, live_locked=True)
    attempt = s._backup.storage
    stream = s.export(full=True, _owner_group=object())
    assert next(stream)[0].values[0] == 30
    s.abort()
    assert not s.sender_pipeline_active and s._ack_bank is prior
    assert torch.equal(s._acknowledged["weight"], saved)
    s.begin(live, live_locked=True)
    assert s._backup.storage is attempt
    assert all(item.full for chunk in s.export(_owner_group=object()) for item in chunk)
    s.commit()
    assert s._ack_bank is attempt and s._spare_bank is prior
    assert torch.equal(s._acknowledged["weight"], live["weight"])

    s.begin(live, live_locked=True)

    def copy_failure():
        raise RuntimeError("delayed copy error")

    monkeypatch.setattr(s._backup, "finish", copy_failure)
    with pytest.raises(RuntimeError, match="delayed copy error"):
        list(s.export(full=True, _owner_group=object()))
    with pytest.raises(RuntimeError, match="incomplete"):
        s.commit()
    with pytest.raises(RuntimeError, match="delayed copy error"):
        s.abort()
    assert s._ack_bank is attempt and not s.sender_pipeline_active and s._pending is None


@pytest.mark.parametrize(
    "case",
    [
        "reuse",
        "budget",
        "oom",
        "device_error",
        "transfer_error",
        "socket_error",
        "peer_error",
        "empty",
        "mixed",
        "connection_reused",
    ],
)
def test_first_live_seed_prepares_one_spare_under_its_existing_budget(case, monkeypatch):
    from contextlib import nullcontext
    from threading import Event, current_thread
    from types import SimpleNamespace

    from relax.backends.megatron.weight_update import delta_export, shard_snapshot
    from relax.distributed.weight_sync.config import DeltaSyncConfig
    from relax.distributed.weight_sync.transport import DeltaTransfer

    model = {"byte": torch.ones(1, dtype=torch.uint8), "weight": torch.ones(1, 1), "derived": torch.ones(1)}
    # The 9 model bytes require a 12-byte aligned bank.
    source = exporter(23 if case == "budget" else 24)
    transport = "tcp" if case == "transfer_error" else "nccl_socket"
    source.config = DeltaSyncConfig(stream="test", sender_pipeline=True, transport=transport, staging_budget_bytes=8)
    defer = case not in {"transfer_error", "mixed", "connection_reused"}
    if case == "empty":
        monkeypatch.setattr(source.sharded.iterator, "get_hf_weight_chunks", lambda _: iter(()))
    monkeypatch.setattr(source, "_can_read_live", lambda _: True)
    monkeypatch.setattr(delta_export.dist, "get_rank", lambda group: 0)
    world = 2
    monkeypatch.setattr(delta_export.dist, "get_world_size", lambda group: world)
    monkeypatch.setattr(delta_export.dist, "get_process_group_ranks", lambda group: [0])
    monkeypatch.setattr(delta_export.dist, "get_backend", lambda group: "gloo")
    submitted, agreed = Event(), Event()

    def reduce(state, op, group):
        state.mul_(world)
        if submitted.is_set():
            if case == "peer_error":
                state[0] = 1
            else:
                agreed.set()

    def gather(out, obj, group):
        out[:] = [obj] * world
        if case == "peer_error" and submitted.is_set():
            out[1] = "peer rejected the frame"

    monkeypatch.setattr(delta_export.dist, "all_reduce", reduce)
    monkeypatch.setattr(delta_export.dist, "all_gather_object", gather)
    monkeypatch.setattr(delta_export.dist, "broadcast_object_list", lambda *args, **kwargs: None)

    stream = SimpleNamespace(
        wait_stream=lambda _: None, record_event=lambda: SimpleNamespace(synchronize=lambda: None)
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    devices = []
    monkeypatch.setattr(torch.cuda, "device", lambda device: devices.append(device) or nullcontext())

    begun, copying, release = Event(), Event(), Event()
    worker = []
    allocations = []

    def allocate(size, *, spare=False):
        assert size in (8, 4)
        if spare:
            assert begun.is_set() and devices == [model["weight"].device]
            if defer and case != "empty":
                assert agreed.is_set()
            if not worker:
                worker.append(current_thread())
            copying.set()
            assert release.wait(5)
            if case == "oom" and size == 4:
                raise torch.OutOfMemoryError("test host allocation")
            if case == "device_error":
                raise RuntimeError("device unavailable")
        bank = torch.empty(size, dtype=torch.uint8)
        allocations.append(bank)
        return bank

    monkeypatch.setattr(shard_snapshot, "_allocate_bank", allocate)

    def submit(*args, **kwargs):
        assert case != "empty"
        if defer and not submitted.is_set():
            assert not copying.is_set()
        elif not defer:
            assert copying.wait(5)
        if case in {"transfer_error", "socket_error"}:
            raise RuntimeError("delivery interrupted")
        submitted.set()
        release.set()
        return set()

    def begin(**kwargs):
        source.transfer._applying = True
        begun.set()

    if case == "empty":
        release.set()
    source.transfer = DeltaTransfer(source.config, "cpu")
    source.transfer.group = object()
    source.transfer.tcp = object() if case == "mixed" else None
    source.transfer.connect = lambda *args, **kwargs: case != "connection_reused"
    source.transfer.begin = begin
    source.transfer.route_frame = lambda meta, raw: (meta, raw)
    source.transfer.prepare_frame = lambda _: None
    source.transfer.drain_frame = set
    source.transfer.discard_prepared = release.set
    source.transfer.submit_frame = submit
    source.transfer.apply = set
    source.transfer.finalize = lambda: {"receivers": [{"force_full_seed": False}], "final_full_names": []}
    args = dict(engines=[], gpu_counts=[], version="0", group=object())
    errors = {
        "device_error": "device unavailable",
        "transfer_error": "delivery interrupted",
        "socket_error": "delivery interrupted",
        "peer_error": "peer rejected the frame",
    }
    if case in errors:
        message = errors[case]
        with pytest.raises(RuntimeError, match=message):
            source.synchronize(lambda: model, **args)
        assert len(worker) == (case not in {"socket_error", "peer_error"})
        assert all(not thread.is_alive() for thread in worker)
        assert source._ack_bank is None and source._pending is None and source._spare_bank.slabs[0] is allocations[0]
        return
    source.synchronize(lambda: model, **args)
    assert submitted.is_set() == (case != "empty")
    assert len(worker) == (case != "budget") and all(not thread.is_alive() for thread in worker)
    assert source._ack_bank is None and not source._acknowledged
    source.commit()
    assert source._ack_bank.slabs[0] is allocations[0]
    if case == "budget":
        assert source._spare_bank is None and len(allocations) == 2
        with pytest.raises(ValueError, match="host budget"):
            source.begin(model, live_locked=True)
        return
    if case == "oom":
        assert source._spare_bank is None and len(allocations) == 3
    else:
        assert source._spare_bank.slabs[0] is allocations[2]
    source.synchronize(lambda: model, **dict(args, version="1", force_full=True))
    second_bank = source._backup.storage
    assert second_bank.slabs[0] is allocations[-2] and len(allocations) == (5 if case == "oom" else 4)
    assert len(worker) == 1
    source.commit()
    assert source._ack_bank is second_bank and source._spare_bank.slabs[0] is allocations[0]
    if case == "reuse":
        # Equal total bytes with different slab boundaries must replace the spare.
        prior = source._spare_bank
        source.begin({"a": torch.ones(4, dtype=torch.uint8), "b": torch.ones(6, dtype=torch.uint8)}, live_locked=True)
        assert prior.sizes == (8, 4) and source._backup.storage.sizes == (4, 8)
        assert source._backup.storage is not prior
        source.abort()
        assert source._ack_bank is second_bank


def test_distributed_tp_admission_preserves_original_fallbacks(tmp_path):
    from types import SimpleNamespace

    from relax.backends.megatron.weight_update.delta_export import delta_sync_config

    settings = tmp_path / "delta.json"
    settings.write_text('{"stream":"test","transport":"nccl_socket"}')
    args = dict(
        memory_weight_sync_config=settings,
        fully_async=True,
        bf16=True,
        rollout_num_gpus_per_engine=8,
        num_gpus_per_node=4,
    )
    assert delta_sync_config(SimpleNamespace(**args), None).stream == "test"
    for change in (
        dict(fully_async=False),
        dict(hybrid=True),
        dict(use_megatron_fsdp=True),
        dict(sglang_dtype="float16"),
        dict(offload_rollout=True),
        dict(sglang_pp_size=2),
        dict(sglang_dp_size=2),
        dict(num_gpus_per_node=3),
    ):
        assert delta_sync_config(SimpleNamespace(**(args | change)), None) is None
    assert delta_sync_config(SimpleNamespace(**(args | {"bf16": False})), None) is None
    assert delta_sync_config(SimpleNamespace(**args), {"quant_method": "fp8"}) is None


def test_requested_delta_admits_single_node_tp_pp_mesh(tmp_path):
    from types import SimpleNamespace

    from relax.backends.megatron.weight_update.delta_export import delta_sync_config
    from relax.distributed.weight_sync.config import supports_delta_layout

    settings = tmp_path / "delta.json"
    settings.write_text('{"stream":"test"}')
    args = SimpleNamespace(
        memory_weight_sync_config=settings,
        fully_async=True,
        bf16=True,
        sglang_pp_size=2,
        rollout_num_gpus_per_engine=4,
    )
    assert delta_sync_config(args, None).stream == "test"
    args.megatron_to_hf_mode = "raw"
    assert delta_sync_config(args, None) is None
    args.megatron_to_hf_mode = "bridge"
    layout = dict(nnodes=1, pp_size=2, tp_size=2, dp_size=1)
    assert supports_delta_layout(layout, 4)
    assert not supports_delta_layout(layout, 2)
    for changed in [
        dict(nnodes=2),
        dict(dp_size=2),
        dict(quantized=True),
        dict(pp_size=0),
        dict(tp_size=False),
        dict(tp_size=None),
        dict(speculative_algorithm="NEXTN"),
    ]:
        assert not supports_delta_layout(dict(layout, **changed), 4)


@pytest.mark.parametrize(
    "options,expected",
    [
        ({}, ["delta", "delta", "delta", "delta"]),
        ({"staging_budget_bytes": 1024, "receiver_gpu_budget_bytes": 1112}, ["delta"] * 4),
        ({"verify_every": 0, "anchor_interval": 0}, ["delta", "delta", "delta", "delta"]),
        ({"verify_every": 2}, ["delta", "delta_verify", "delta", "delta_verify"]),
        ({"verify_every": 2, "coalesce_delta_frames": False}, ["delta", "delta_verify", "delta", "delta_verify"]),
        ({"anchor_interval": 3, "verify_every": 2}, ["delta", "delta_verify", "periodic_anchor", "delta"]),
        ({"full_only": True}, ["full_only"] * 4),
    ],
)
def test_steady_intervals_and_recovery_run_through_the_receiver(options, expected, tmp_path):
    import json
    from types import SimpleNamespace

    import torch.distributed as dist

    from relax.backends.megatron.weight_update.delta_export import DeltaWeight
    from relax.backends.sglang.delta_loader import VERIFY_ACK_BYTES, DeltaReceiver
    from relax.distributed.weight_sync.config import DeltaSyncConfig

    settings = tmp_path / "config.json"
    settings.write_text(json.dumps(dict(stream="test", transport="nccl_socket", **options)))
    source = exporter()
    source.config = DeltaSyncConfig.load(settings)
    live = {"weight": torch.ones(2, 2), "derived": torch.zeros(2)}
    model = torch.nn.Module()
    model.register_parameter("weight", torch.nn.Parameter(torch.zeros(2, 2), requires_grad=False))
    model.register_buffer("derived", torch.zeros(2))

    def load(weights):
        for name, value in weights:
            getattr(model, name.removeprefix("hf.")).copy_(value)

    model.load_weights = load
    receiver = DeltaReceiver(model)
    frames = []
    next_connection = [True]

    def connect(*args, **kwargs):
        changed, next_connection[0] = next_connection[0], False
        return changed

    def begin(version, base, seed, **kw):
        frames.clear()
        receiver.begin(
            dict(
                version=version,
                base=base,
                seed=seed,
                verify=kw.get("verify", False),
                staging_budget_bytes=source.config.staging_budget_bytes,
                receiver_gpu_budget_bytes=source.config.receiver_gpu_budget_bytes,
            )
        )

    def send(meta, raw):
        receiver.consume(
            dict(version=receiver.active["control"]["version"], frame=len(frames), metadata=meta),
            raw,
            torch.zeros(len(meta["tensors"]), dtype=torch.uint8),
        )
        frames.append(meta.get("verify", False))
        return set()

    compared = []

    def finalize():
        control = receiver.active["control"]
        ack = torch.empty(1 + VERIFY_ACK_BYTES * control["verify"], dtype=torch.uint8)
        receiver.finalize(
            dict(
                version=control["version"], frames=len(frames), verify_ack_bytes=VERIFY_ACK_BYTES * control["verify"]
            ),
            ack,
        )
        compared.append(int.from_bytes(ack[1:].numpy().tobytes(), "little"))
        return dict(final_full_names=[], receivers=[dict(force_full_seed=False)])

    def sparse(current, previous, **kwargs):
        values = current["weight"].T.contiguous().reshape(-1)
        indices = (values != previous["weight"].T.contiguous().reshape(-1)).nonzero().view(-1).int()
        for position in indices.view(-1, 1):
            yield [DeltaWeight("hf.weight", (2, 2), values.dtype, position, values[position.long()])]

    source.transfer = SimpleNamespace(
        connect=connect, begin=begin, send=send, finalize=finalize, route_frame=lambda meta, raw: (meta, raw)
    )
    source.sharded.chunks = sparse
    dist.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1)
    try:

        def publish(step, force=False):
            with source.publication(dist.group.WORLD):
                status = source.synchronize(
                    lambda: live,
                    engines=[],
                    gpu_counts=[],
                    version=str(step),
                    group=dist.group.WORLD,
                    force_full=force,
                )
            reason = status["publication_reason"]
            coalesce = reason != "delta" or options.get("coalesce_delta_frames", True)
            assert status["source_coalescing_enabled"] is coalesce
            if reason != "delta":
                assert status["source_coalesced_peak_bytes"] > 0
            elif not coalesce:
                assert status["source_coalesced_peak_bytes"] == 0
                assert len(frames) == 2
            return reason

        assert publish(0) == "initial_seed"
        for step, reason in enumerate(expected, 1):
            if step != 2:
                live["weight"][step % 2] += 1
            assert publish(step) == reason
            assert compared[-1] == (24 if reason == "delta_verify" else 0)
            assert frames == sorted(frames)
            assert torch.equal(model.weight, live["weight"].T)
        source.invalidate()
        assert publish(5) == "snapshot_invalidated"
        next_connection[0] = True
        assert publish(6) == "recipient_reconnected"
        assert publish(7, force=True) == "requested_reseed"
        assert source._committed_deltas == sum(label.startswith("delta") for label in expected)
        if not options:
            # Exercise the same ACK/receiver lifecycle with one immutable selected
            # input. Only its owner can observe a checkpoint copy into the buffer.
            source.sharded.iterator.host_ple_sources = {"derived": "derived"}
            source.sharded.iterator.frozen_ple_inputs = lambda shards: {
                "derived": (id(shards["derived"]), shards["derived"]._version)
            }
            source.snapshot_budget_bytes = 2 * live["weight"].nbytes + live["derived"].nbytes
            assert publish(8) == "frozen_ple_source_changed"
            source.snapshot_budget_bytes = 2 * live["weight"].nbytes
            assert source._acknowledged["derived"].is_set_to(live["derived"])
            live["weight"][0] += 1
            assert publish(9) == "delta"
            assert torch.equal(model.weight, live["weight"].T)
            live["derived"].fill_(2)
            assert publish(10) == "frozen_ple_source_changed"
            assert torch.equal(model.derived, live["derived"].exp())
            live["derived"] = torch.zeros_like(live["derived"])
            assert publish(11) == "frozen_ple_source_changed"
            assert torch.equal(model.derived, live["derived"].exp())
            source.sharded.native_only_reason = "Streamed HF rows require one complete native TP owner group"
            live["weight"].fill_(5)
            assert publish(12) == "unsupported_streamed_layout"
            assert torch.equal(model.weight, live["weight"].T)
        if options == {"verify_every": 2}:
            assert publish(8) == "delta"
            confirmed = source._acknowledged
            model.derived.zero_()
            with pytest.raises(RuntimeError, match="Installed DELTA differs from native FULL"):
                publish(9)
            assert source.failed and source._pending is None and source._acknowledged is confirmed
            assert source._version == receiver.version == "8" and source._committed_deltas == 5
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("restart", [False, True])
def test_frozen_lookup_flush_after_prestage_replays_only_a_lost_base(monkeypatch, tmp_path, restart):
    from unittest.mock import Mock

    import torch.distributed as dist

    from relax.backends.megatron.weight_update.delta_export import DeltaWeight
    from relax.distributed.weight_sync import transport
    from relax.distributed.weight_sync.config import DeltaSyncConfig

    source = exporter()
    source.config = DeltaSyncConfig(stream="lookup", transport="nccl_socket", receive_overlap=True)
    weights = {"weight": torch.zeros(2, 2), "derived": torch.zeros(2)}
    dist.init_process_group("gloo", init_method=(tmp_path / "gloo").as_uri(), rank=0, world_size=1)
    try:
        source.begin(weights)
        list(source.export(_owner_group=dist.group.WORLD))
        source.commit()
        source._version = "0"
        weights["weight"][0, 0] = 9

        def changed(*args, **kwargs):
            yield [
                DeltaWeight(
                    "hf.weight", (2, 2), torch.float32, torch.tensor([0], dtype=torch.int32), torch.tensor([9.0])
                )
            ]

        source.sharded.chunks = changed
        original, replacement = Mock(), Mock()
        for channel in (original, replacement):
            channel.can_reuse.return_value = True
            channel.connect.return_value = False
            channel.can_stage.return_value = True
            channel.route_frame.side_effect = lambda metadata, raw: (metadata, raw)
            channel.apply.return_value = channel.send.return_value = set()
            channel.finalize.return_value = {"final_full_names": [], "receivers": [{"force_full_seed": False}]}
        source.transfer = original

        def reconnect(*args):
            assert source._version == "0" and not source._acknowledged["weight"].any()
            assert source._pending is None
            return replacement

        monkeypatch.setattr(transport, "DeltaTransfer", reconnect)
        lookup = {"attempt": "new", "same": True, "skip": False, "names": ["hf.lookup"], "publication": {}}

        def flush():
            # The actual exporter has finished prestaging a real encoded frame; no receiver may install it yet.
            assert original.stage.called and not original.activate.called
            lookup["skip"] = not restart

        pause = Mock(side_effect=flush)
        with source.publication(dist.group.WORLD):
            result = source.synchronize_lookups(
                lambda: weights,
                lookup=lookup,
                before_first_apply=pause,
                engines=[],
                gpu_counts=[],
                version="1",
                group=dist.group.WORLD,
            )
        pause.assert_called_once()
        assert result["full"] is restart and source._version == "1"
        if restart:
            original.close.assert_called_once()
            original.activate.assert_not_called()
            original.finalize.assert_not_called()
            assert replacement.begin.call_args.kwargs["seed"] is True
            assert replacement.begin.call_args.kwargs["lookup_attempt"] == "new.seed"
            replacement.finalize.assert_called_once()
        else:
            original.activate.assert_called_once()
            original.close.assert_not_called()
            replacement.begin.assert_not_called()

        # A completed non-overlap flush distinguishes a lost lookup epoch from a new scheduler.
        source.config = DeltaSyncConfig(stream="lookup", transport="nccl_socket", receive_overlap=False)
        lookup.update(attempt="paused", same=True, skip=False, restarted={"same-actor"} if restart else set())
        active = source.transfer
        active.finalize.return_value = {"final_full_names": [], "receivers": [{"force_full_seed": False}]}
        with source.publication(dist.group.WORLD):
            result = source.synchronize_lookups(
                lambda: weights,
                lookup=lookup,
                before_first_apply=None,
                engines=[],
                gpu_counts=[],
                version="2",
                group=dist.group.WORLD,
            )
        assert result["full"] and active.begin.call_args.kwargs["seed"]
        assert active.connect.call_args.kwargs.get("restarted") == ({"same-actor"} if restart else None)
    finally:
        dist.destroy_process_group()


def test_seed_and_verification_preserve_complete_native_loader_groups():
    prefix = "model.layers.0.self_attn."
    q, kv = prefix + "wq_a.weight", prefix + "wkv.weight"
    compressor = [prefix + "compressor." + name + ".weight" for name in ("wkv", "wgate")]
    declared = ["model.layers.0.custom." + name + ".weight" for name in ("a", "b", "c")]
    experts = ["model.layers.0.mlp." + name + ".weight" for name in ("gate_proj", "up_proj")]
    weights = {
        name: torch.full((2, 2), i + 1, dtype=torch.bfloat16)
        for i, name in enumerate(
            [q, experts[0], compressor[0], declared[0], kv, compressor[1], declared[1], experts[1], declared[2]]
        )
    }

    class Iterator:
        _hf_weight_fusion_groups = ((".custom.a.", ".custom.b.", ".custom.c."),)

        def get_hf_weight_chunks(self, shards):
            yield list(shards.items())

    from relax.distributed.weight_sync.config import DeltaSyncConfig

    source = ShardDeltaExporter(Iterator(), snapshot_budget_bytes=4096)
    source.config = DeltaSyncConfig(stream="native-groups-regression")
    source.sharded.prepare = lambda _: None
    source.begin(weights)
    chunks = list(source.export(_owner_group=object()))

    def check(groups, *, verify):
        atomic = {frozenset(row.name for row in group) for group in groups if group[0].atomic}
        assert atomic == {frozenset([q, kv]), frozenset(compressor), frozenset(declared)}
        assert {row.name for group in groups if not group[0].atomic for row in group} == set(experts)
        assert sum(len(group) for group in groups) == len(weights)
        for group in groups:
            assert len({row.atomic for row in group}) == 1
            for row in group:
                assert row.full and row.verify is verify
                assert torch.equal(row.values.view(row.shape), weights[row.name])

    check(chunks, verify=False)
    source.commit()
    source.begin(weights)
    source.sharded.chunks = lambda *args, **kwargs: (row for row in ())
    check(list(source.export(_owner_group=object(), verify=True)), verify=True)


def _native_group_yields(rank, rendezvous):
    from datetime import timedelta

    import torch.distributed as dist

    from relax.distributed.weight_sync.config import DeltaSyncConfig

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        prefix = "model.layers.0.self_attn."
        shards = {
            prefix + name: torch.ones(2, 2, dtype=torch.bfloat16)
            for name in ("q_a_proj.weight", "kv_a_proj_with_mqa.weight", "ordinary.weight")
        }

        class Iterator:
            def get_hf_weight_chunks(self, weights):
                yield list(weights.items()) if rank == 0 else []

        source = ShardDeltaExporter(Iterator(), snapshot_budget_bytes=4096)
        source.config = DeltaSyncConfig(stream="native-group-ranks")
        source.sharded.prepare = lambda _: None
        source.begin(shards)
        first = list(source.export(_owner_group=dist.group.WORLD, emit=rank == 0))
        counts = [None, None]
        dist.all_gather_object(counts, len(first), group=dist.group.WORLD)
        assert counts == [2, 2]
        assert all(not chunk for chunk in first) if rank else all(first)
        source.commit()
        source.begin(shards)
        source.sharded.chunks = lambda *args, **kwargs: (row for row in ())
        verified = list(source.export(_owner_group=dist.group.WORLD, emit=rank == 0, verify=True))
        dist.all_gather_object(counts, len(verified), group=dist.group.WORLD)
        assert counts == [2, 2]
        if rank == 0:
            assert all(row.verify for chunk in verified for row in chunk)
    finally:
        dist.destroy_process_group()


def test_native_seed_and_verification_match_publisher_chunk_count_on_empty_peer(tmp_path):
    torch.multiprocessing.start_processes(
        _native_group_yields, args=((tmp_path / "native-groups").as_uri(),), nprocs=2, join=True, start_method="fork"
    )
