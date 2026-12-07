# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import time
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_remote import send_remote_shards
from relax.distributed.checkpoint_service.backends.shard_p2p.remote.transport import BufferedWriter, RegisteredMemory


@pytest.mark.parametrize("peer_count", [1, 2])
def test_remote_range_dispatch_uses_completion_batch_for_every_peer_count(monkeypatch, peer_count):
    writer = object.__new__(BufferedWriter)
    writer.failed, writer.timeout, writer.profile = False, 120, {}
    writer.targets = {str(i): (f"peer-{i}", "epoch") for i in range(peer_count)}
    writer.agent = SimpleNamespace(get_xfer_descs=Mock(side_effect=lambda values, kind: (values, kind)))
    writer._transfer_many = Mock()
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    tensor = SimpleNamespace(device=torch.device("cuda:0"), data_ptr=lambda: 100)
    writes = [
        (dict(target=str(i), param="w", rows=2, row_bytes=4, dst_stride=4, dst_offset=0), tensor)
        for i in range(peer_count)
    ]
    manifests = {
        str(i): dict(target_memory_type=kind, target_device_id=device, params={"w": dict(address=200)})
        for i, (kind, device) in enumerate((("VRAM", 5), ("DRAM", 0))[:peer_count])
    }
    ready = SimpleNamespace(synchronize=Mock())
    writer._write_ranges(writes, manifests, ready)
    requests, retained_sources, deadline = writer._transfer_many.call_args.args
    assert [request[2] for request in requests] == [f"peer-{i}" for i in range(peer_count)]
    assert [request[1] for request in requests] == [([(200, 8, 5)], "VRAM"), ([(200, 8, 0)], "DRAM")][:peer_count]
    assert retained_sources is writes and deadline > 0
    assert ready.synchronize.call_count == 1 and not writer.failed


@pytest.mark.parametrize("capacity", [10, 32])
def test_remote_chunks_offsets_tail_and_connection_reuse(capacity):
    source = torch.arange(48, dtype=torch.bfloat16)[8:32]
    tensor = SimpleNamespace(is_cuda=True, dtype=source.dtype, is_contiguous=lambda: True, view=source.view)
    target, buffer = torch.zeros(48, dtype=torch.uint8), torch.empty(capacity, dtype=torch.uint8)
    writer = object.__new__(BufferedWriter)
    writer.agent = SimpleNamespace(add_remote_agent=Mock(return_value="peer"), remove_remote_agent=Mock())
    writer.targets, writer.target_registration_keys = {}, {}
    writer._active_range_batch = None
    writer.failed, writer._retained_failure = False, False
    writer.acquire = lambda: (0, buffer)

    def submit(index, writes, manifests):
        for write, payload in writes:
            for row in range(write["rows"]):
                start = write["dst_offset"] + row * write["dst_stride"]
                target[start : start + write["row_bytes"]].copy_(
                    payload[row * write["row_bytes"] : (row + 1) * write["row_bytes"]]
                )

    writer.submit_ranges = submit
    writer.finish = Mock()
    write = dict(
        id="w",
        source_rank=3,
        source="s",
        param="w",
        src_offset=0,
        src_stride=24,
        dst_offset=4,
        dst_stride=20,
        rows=2,
        row_bytes=16,
    )
    plan = {"0": dict(writes=[write], plan_hash="plan")}
    manifest = dict(generation="epoch-1", agent_metadata="YWdlbnQ=", persistent_registration_key="a")
    for version in (1, 2, 3):
        manifest.update(generation=f"epoch-{version}", persistent_registration_key="b" if version == 3 else "a")
        receipts, _ = send_remote_shards({"s": tensor}, plan, {"0": manifest}, rank=3, version=version, writer=writer)
        assert receipts["0"] == dict(
            source_rank=3, version=version, generation=f"epoch-{version}", plan_hash="plan", writes=["w"]
        )
    assert writer.agent.add_remote_agent.call_count == 2 and writer.agent.remove_remote_agent.call_count == 1
    expected = torch.zeros(48, dtype=torch.uint8)
    expected[4:20], expected[24:40] = source.view(torch.uint8)[:16], source.view(torch.uint8)[24:40]
    assert torch.equal(target, expected)


def test_remote_batch_retains_unconfirmed_handle_and_source(monkeypatch):
    from relax.distributed.checkpoint_service.backends.shard_p2p.remote import transport

    retained_writers = []
    monkeypatch.setattr(transport, "_FAILED_WRITERS", retained_writers)
    writer = object.__new__(BufferedWriter)
    writer.failed, writer._retained_failure, writer._active_range_batch = False, False, None
    writer.profile = {}
    writer.agent = SimpleNamespace(
        initialize_xfer=lambda op, source, target, peer: peer,
        transfer=lambda handle: "DONE" if handle == "done" else "PROC",
        check_xfer_state=Mock(return_value="ERR"),
        release_xfer_handle=Mock(),
    )
    source = torch.zeros(2)
    with pytest.raises(RuntimeError, match="ERR"):
        writer._transfer_many([(None, None, "done"), (None, None, "unconfirmed")], source, time.monotonic() + 5)
    writer.agent.release_xfer_handle.assert_called_once_with("done")
    assert retained_writers == [writer] and writer.failed
    assert writer._active_range_batch["sources"] is source


def test_missing_nixl_sender_selects_native_before_receiver_seed(monkeypatch):
    from relax.distributed.checkpoint_service.backends.shard_p2p import synchronizer

    sync = object.__new__(synchronizer.ShardP2PSynchronizer)
    sync.group, sync.rank, sync.session, sync.engines = "gloo", 0, "session", [object()]
    sync.completed_version, sync.disabled, sync.needs_seed = None, False, True
    sync._pending = None
    sync.persistent_targets = False
    sync.geometry = {"source_world_size": 1, "tp_size": 1}
    sync._agent_future = Future()
    sync._agent_future.set_exception(RuntimeError("NIXL UCX plugin missing"))
    write = dict(
        id="0",
        source="w",
        source_rank=0,
        target="tp-0",
        param="w",
        src_offset=0,
        dst_offset=0,
        rows=1,
        row_bytes=8,
        src_stride=8,
        dst_stride=8,
    )
    sync.source = SimpleNamespace(
        has_ordinary=False,
        empty=False,
        raw_recipe_available=True,
        reset=lambda: None,
        local_plan=lambda weights: (weights, [[write]]),
        complete_geometry=lambda plans, geometry: geometry,
        target_layouts=lambda geometry: {"w": {"nbytes": 8}},
    )
    endpoint = dict(
        boot_id="00000000-0000-0000-0000-000000000001",
        hostname="node",
        pid=1,
        gpu_uuid="gpu",
        device_index=0,
        generation="session",
    )
    sync._audit_expert_replicas = lambda _: None
    sync._actor_endpoint = lambda _: endpoint
    sync._gather = lambda value: [value]
    sync._phase = lambda action: action()
    sync._fanout = Mock()
    monkeypatch.setattr(synchronizer, "worker_identity", lambda *args: endpoint)
    monkeypatch.setattr(synchronizer.dist, "broadcast_object_list", lambda *args, **kwargs: None)
    monkeypatch.setattr(synchronizer.dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(synchronizer.dist, "all_gather_object", lambda out, value, **kwargs: out.__setitem__(0, value))

    def negotiate(*_):
        sync._has_remote = True
        sync._remote_local_plans = {"receiver": {"writes": [write]}}

    sync._negotiate_delivery = negotiate
    weights = {"w": torch.zeros(4, dtype=torch.bfloat16)}
    sync.prepare(weights, version=1, audit_native=False)
    sync._fanout.assert_not_called()
    assert sync.disabled and not sync.needs_seed
    sync.update(weights, version=1)
    assert sync.completed_version == 1


def test_target_validation_waits_for_registration(monkeypatch):
    allow_registration, waiting_for_registration = Event(), Event()

    def register(_):
        assert allow_registration.wait(timeout=5)

    agent = SimpleNamespace(get_reg_descs=tuple, register_memory=register, deregister_memory=Mock())
    params = {"w": torch.zeros(4, dtype=torch.bfloat16)}
    memory = RegisteredMemory(agent, params)
    memory.register(batched=True, asynchronous=True)
    original_result = memory._registration_future.result

    def wait_for_registration():
        waiting_for_registration.set()
        return original_result()

    monkeypatch.setattr(memory._registration_future, "result", wait_for_registration)
    with ThreadPoolExecutor(max_workers=1) as pool:
        validation = pool.submit(memory.validate, params)
        try:
            assert waiting_for_registration.wait(timeout=5)
            assert not validation.done()
        finally:
            allow_registration.set()
        validation.result(timeout=5)
    memory.release()
    agent.deregister_memory.assert_called_once()


@pytest.mark.parametrize("persistent,owns_buffer", [(False, True), (False, False), (True, True)])
def test_ack_releases_colocate_staging_collectively_and_preserves_async(persistent, owns_buffer):
    from relax.distributed.checkpoint_service.backends.shard_p2p.synchronizer import (
        ShardP2PSynchronizer,
        _PendingUpdate,
    )

    core = object.__new__(ShardP2PSynchronizer)
    held, observed = {"source": object()}, []
    core.failed, core._has_remote, core._has_ipc, core.persistent_targets = False, True, False, persistent
    core._pending = _PendingUpdate(1, held)
    core._wait_for_receivers = lambda *a, **kw: observed.append("ACK")

    def release():
        assert observed == ["ACK", "collective"] and core.retained_sources is held
        observed.append("release")

    def phase(action):
        observed.append("collective")
        return action()

    core._phase = phase
    core._writer = SimpleNamespace(release_buffers=release) if owns_buffer else None
    core.finish(version=1)
    assert observed == (["ACK"] if persistent else ["ACK", "collective"] + (["release"] if owns_buffer else []))
    assert core.completed_version == 1 and core.retained_sources is None
