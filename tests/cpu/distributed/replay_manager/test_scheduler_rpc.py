# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Real scheduler processes and sockets; isolate only model execution/body
I/O."""

import asyncio
import json
import multiprocessing
import os
import sys
import traceback
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import pytest_asyncio
from omegaconf import OmegaConf

from relax.distributed.replay_manager._scheduler_rpc import SchedulerMetadataClient, SchedulerMetadataServer
from relax.distributed.replay_manager.config import ReplayConfig
from relax.distributed.replay_manager.core import ReplayManager
from relax.distributed.replay_manager.storage import TQReplayStorage, _registry_type
from tests.cpu.distributed.replay_manager.test_reference import MemoryBody


@pytest_asyncio.fixture
async def rpc_registry():
    config = ReplayConfig(delivery="reference", run_id="abcd", chunk_rows=2)
    body = MemoryBody()
    body.partition = "__replay_body__:" + config.run_id
    body.client = lambda: body

    def clear_partition(partition):
        assert partition == body.partition and not body.blocks

    body.clear_partition = clear_partition
    registry = _registry_type()(config, "driver", backend=body)
    registry.configure(
        OmegaConf.create({"controller": {"zmq_info": {}}, "backend": {"storage_backend": "SimpleStorage"}})
    )
    server = SchedulerMetadataServer(config.run_id, registry.invoke)
    endpoint = await server.start("127.0.0.1")
    state = SimpleNamespace(config=config, body=body, registry=registry, server=server, endpoint=endpoint, stores=[])

    def store():
        client = SchedulerMetadataClient(endpoint, config.run_id, timeout=10)
        result = TQReplayStorage(config, metadata_client=client)
        result._backend = body
        state.stores.append(result)
        return result

    state.store = store
    try:
        yield state
    finally:
        for store in state.stores:
            if store._writer is not None:
                await asyncio.to_thread(store._writer.close)
            store._metadata_client.close()
        await server.close()
        await registry.invoke("finish", ("driver",), {})


def _scheduler_child(endpoint, connection):
    try:
        import psutil
        import ray

        from relax.distributed.replay_manager.backend import sglang

        def forbidden_driver(*args, **kwargs):
            raise AssertionError("Scheduler attempted to register a native Ray driver")

        # An old implementation must fail here rather than attach to CI's cluster.
        ray.init = forbidden_driver
        config = ReplayConfig(delivery="reference", run_id=endpoint["run"], chunk_rows=2)
        manager = ReplayManager(config=config)
        sglang.replay_data_manager = manager
        # GPU/TQ topology setup is outside the process-registration contract.
        sglang._install_tq_topology_cache = lambda: None
        os.environ["RELAX_OPTIMIZE_ROUTING_REPLAY"] = "0"
        os.environ["RELAX_REPLAY_RAY_ADDRESS"] = "must-not-connect"
        os.environ["RELAX_REPLAY_ENGINE_PUBLISHER"] = json.dumps([0, "engine"])
        os.environ["RELAX_REPLAY_REGISTRATION"] = json.dumps({"kinds": [], "metadata_endpoint": endpoint})

        def run_model():
            publication = manager.store().begin_publication(kind="moe", layers=1, topk=2)
            publication.abort()
            return {
                "record": publication.record,
                "ray_connected": ray.is_initialized(),
                "children": len(psutil.Process().children()),
            }

        boundary = ModuleType("sglang.srt.managers.scheduler")
        boundary.run_scheduler_process = run_model
        sys.modules[boundary.__name__] = boundary
        connection.send((True, sglang.run_reference_scheduler()))
    except BaseException:
        connection.send((False, traceback.format_exc()))
    finally:
        connection.close()


async def test_scheduler_processes_publish_without_native_ray_drivers(rpc_registry):
    state = rpc_registry
    context = multiprocessing.get_context("spawn")
    workers, readers = [], []
    try:
        for _ in range(2):
            reader, writer = context.Pipe(duplex=False)
            process = context.Process(target=_scheduler_child, args=(state.endpoint, writer))
            process.start()
            writer.close()
            workers.append(process)
            readers.append(reader)
        results = []
        for reader in readers:
            assert await asyncio.to_thread(reader.poll, 30), "scheduler did not complete"
            success, result = reader.recv()
            assert success, result
            results.append(result)
        for process in workers:
            await asyncio.to_thread(process.join, 10)
            assert process.exitcode == 0
        assert len({row["record"] for row in results}) == 2
        assert all(not row["ray_connected"] and row["children"] == 0 for row in results)
        assert not state.registry.snapshot()["objects"] and state.registry._used_bytes == 0
    finally:
        for process in workers:
            if process.is_alive():
                process.terminate()
            await asyncio.to_thread(process.join, 5)
        for reader in readers:
            reader.close()


async def test_scheduler_rpc_preserves_pd_dp_ownership_and_body_transport(rpc_registry):
    import torch

    from relax.distributed.replay_manager.backend.pd_sglang import PDPublication

    state = rpc_registry
    for rank in range(4):
        await state.registry.invoke("register_engine_publisher", (rank, f"engine-{rank}"), {})
    for dp in range(2):
        await state.registry.invoke("open_response_attempt", (f"request-{dp}",), {})
    stores = [state.store() for _ in range(4)]

    def publish(rank):
        dp, decode = divmod(rank, 2)
        phase = "decode" if decode else "prefill"
        output = [13, 14, 15, 16] if decode else [13]
        req = SimpleNamespace(origin_input_ids=[10, 11, 12], output_ids=output, rid=f"request-{dp}", req_pool_idx=0)
        values = torch.full((6, 2, 2), -999, dtype=torch.int32)
        start, stop = (3, 6) if decode else (0, 3)
        values[start:stop] = torch.arange(start, stop).reshape(-1, 1, 1) + 100 * dp
        processor = SimpleNamespace(req_to_token_pool=SimpleNamespace(req_to_token=torch.arange(6).reshape(1, -1)))
        capturer = SimpleNamespace(host_cache=SimpleNamespace(buffer=values))
        manager = ReplayManager(config=state.config, store_factory=lambda: stores[rank])
        publication = PDPublication(phase, req)
        return publication.advance(
            processor, req, stop, capturer, manager, final=True, engine_publisher=(rank, f"engine-{rank}")
        ).result(timeout=10)

    manifests = await asyncio.gather(*(asyncio.to_thread(publish, rank) for rank in range(4)))
    refs = [[span.ref for manifest in manifests[2 * dp : 2 * dp + 2] for span in manifest.segments] for dp in range(2)]
    with pytest.raises(ValueError, match="attempt"):
        await state.registry.invoke("validate_response_attempt", ("request-0", refs[1]), {})
    for dp in range(2):
        await state.registry.invoke("validate_response_attempt", (f"request-{dp}", refs[dp]), {})
        await state.registry.invoke("finish_response_attempt", (f"request-{dp}", [r.record for r in refs[dp]]), {})
        await state.registry.invoke("adopt_response", (refs[dp], f"receiver-{dp}"), {})
        assert len(refs[dp]) == 3
        for manifest in manifests[2 * dp : 2 * dp + 2]:
            for span in manifest.segments:
                for chunk in range((span.ref.rows + 1) // 2):
                    actual = state.body.blocks[f"{span.ref.record}:{chunk}:0"]
                    start = span.start + 2 * chunk
                    expected = np.broadcast_to(np.arange(start, start + len(actual))[:, None] + 100 * dp, actual.shape)
                    np.testing.assert_array_equal(actual, expected)
        await state.registry.invoke("discard", (refs[dp],), {"owner": f"receiver-{dp}"})
    assert not state.body.blocks and state.registry._used_bytes == 0
    assert not state.registry._response_attempts


async def test_scheduler_rpc_lost_reply_keeps_late_seal_fenced(rpc_registry):
    state = rpc_registry
    store = state.store()
    await state.registry.invoke("open_response_attempt", ("cancelled",), {})

    def begin():
        publication = store.begin_publication(kind="moe", layers=1, topk=1)
        publication.append(2, lambda _: np.array([[1], [2]], dtype=np.int32))
        publication._futures[0].result(timeout=5)
        return publication

    publication = await asyncio.to_thread(begin)
    entered, release = asyncio.Event(), asyncio.Event()
    dispatch = state.server.invoke

    async def delayed(method, args, kwargs):
        if method == "finish_publication":
            entered.set()
            await release.wait()
        return await dispatch(method, args, kwargs)

    state.server.invoke = delayed
    # A closed client socket simulates a lost reply after the registry accepted
    # dispatch; it must not cancel or duplicate the admitted metadata operation.
    future = publication.finish_async([10, 11, 12], attempt="cancelled")
    try:
        await asyncio.wait_for(entered.wait(), 5)
        store._metadata_client._socket.shutdown(2)
        await state.registry.invoke("finish_response_attempt", ("cancelled",), {})
        release.set()
        with pytest.raises((OSError, ConnectionError)):
            await asyncio.wrap_future(future)
        await asyncio.to_thread(publication.abort)
        assert not state.registry.snapshot()["objects"] and not state.body.blocks
        assert state.registry._used_bytes == 0 and not state.registry._response_attempts
    finally:
        release.set()


async def test_scheduler_rpc_rejects_wrong_run_capability_and_shutdown(rpc_registry):
    state = rpc_registry
    with pytest.raises(ValueError, match="another run"):
        SchedulerMetadataClient(state.endpoint, "ffff")
    bad = SchedulerMetadataClient({**state.endpoint, "key": "00" * 32}, state.config.run_id, timeout=2)
    try:
        with pytest.raises(ConnectionError):
            await asyncio.to_thread(bad.invoke, "get_connection")
    finally:
        bad.close()
    client = state.store()._metadata_client
    with pytest.raises(PermissionError, match="not available"):
        await asyncio.to_thread(client.invoke, "finish", "driver")
    # A rejected RPC keeps the framed stream aligned for the next real request.
    connection = await asyncio.to_thread(client.invoke, "get_connection")
    assert connection.backend.storage_backend == "SimpleStorage" and not state.registry.state["closed"]


async def test_scheduler_rpc_keeps_mm_deduplication_and_response_holds(rpc_registry):
    from relax.distributed.replay_manager.mm_embedding import MMPublisher, release_media_entries

    state = rpc_registry
    store = state.store()
    publisher = MMPublisher(store, hidden_size=2048)
    bits = np.arange(4 * 4096, dtype=np.uint8).reshape(4, 4096)
    first = await asyncio.to_thread(publisher.publish, "a" * 64, bits, [1, 4, 4])
    second = await asyncio.to_thread(publisher.lookup, "a" * 64, [1, 4, 4])
    assert first["ref"] == second["ref"] and first["lease"] != second["lease"]
    assert len(state.registry.snapshot()["objects"]) == 1
    await asyncio.to_thread(release_media_entries, store, [first])
    assert state.body.blocks
    await asyncio.to_thread(release_media_entries, store, [second])
    assert not state.body.blocks and state.registry._used_bytes == 0
