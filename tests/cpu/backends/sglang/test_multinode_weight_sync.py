# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest
import torch

from relax.backends.sglang.multinode_weight_sync import MultiNodeWeightSyncProxy, bind_owners
from relax.backends.sglang.weight_sync_proxy import _serialize
from relax.distributed.weight_sync.codec import encode


def mesh(monkeypatch):
    import ray

    sources = []
    for node in range(2):
        workers = [
            dict(tp_rank=rank, pp_rank=0, gpu_id=4 + rank % 4, uuid=f"gpu-{rank}", pid=100 + rank, created=1)
            for rank in range(4 * node, 4 * node + 4)
        ]
        sources.append(
            dict(
                nnodes=2,
                tp_size=8,
                pp_size=1,
                dp_size=1,
                dist_init_addr="logical-engine:3030",
                node_rank=node,
                engine_rank=10 + node,
                owner_node_id=f"node-{node}",
                base_gpu_id=4,
                gpu_id_step=1,
                native_delta_layout="kimi_k3_mxfp4",
                native_delta_workers=workers,
            )
        )
    owners = [SimpleNamespace(_actor_id=f"owner-{node}".encode()) for node in range(2)]
    engine = SimpleNamespace(rank=10, _weight_sync_server_args=sources[0])
    monkeypatch.setattr(ray, "get", lambda refs, timeout: refs)
    monkeypatch.setattr(ray, "get_runtime_context", lambda: SimpleNamespace(get_actor_id=owners[0]._actor_id.hex))
    return engine, owners, sources


def endpoints(engine, owners, methods):
    engine.delta_local_owner = methods[0]
    owners[1].delta_local_owner = SimpleNamespace(remote=methods[1])


@pytest.mark.parametrize("fault", ["duplicate GPU", "wrong rank", "stale owner", "unsupported native"])
def test_distributed_engine_rejects_uncertified_tp_mesh(monkeypatch, fault):
    engine, owners, sources = mesh(monkeypatch)
    endpoints(engine, owners, [lambda *args, **kw: sources[0], lambda *args, **kw: sources[1]])
    if fault == "duplicate GPU":
        sources[1]["native_delta_workers"][0]["uuid"] = "gpu-2"
    elif fault == "wrong rank":
        sources[1]["native_delta_workers"][0]["tp_rank"] = 0
    elif fault == "stale owner":
        engine._weight_sync_proxy = object()
        engine._delta_mesh_generation = (owners[0]._actor_id.hex(), "retired")
    else:
        sources[1]["native_delta_reason"] = "runner rejected"
        assert not bind_owners(engine, owners, "kimi_k3_mxfp4", timeout=1)
        return
    with pytest.raises((RuntimeError, ValueError)):
        bind_owners(engine, owners, "kimi_k3_mxfp4", timeout=1)


@pytest.mark.parametrize("missing_ack", [False, True])
def test_two_local_owners_one_native_tp8_request(monkeypatch, missing_ack):
    serializer = pytest.importorskip("sglang.srt.utils").MultiprocessingSerializer
    engine, owners, sources = mesh(monkeypatch)
    events = []

    def run(node, op, generation, **kwargs):
        assert generation == tuple(o._actor_id.hex() for o in owners)
        if op == "describe":
            return sources[node]
        if op == "prepare":
            assert kwargs["nccl_cumem_enable"] == "0"
            return [
                dict(w, rank=member)
                for w, member in zip(sources[node]["native_delta_workers"], kwargs["ranks"], strict=True)
            ]
        assert op == "commands" and len(kwargs["commands"]) == 4
        rows = []
        for offset, command in enumerate(kwargs["commands"]):
            rank = node * 4 + offset
            events.append((command["op"], rank))
            if command["op"] == "export":
                rows.append(dict(serialized=_serialize(command["control"], torch.tensor([rank], dtype=torch.uint8))))
            elif command["op"] == "status":
                if missing_ack and rank == 6:
                    continue
                rows.append(dict(full_required=[0]))
            else:
                rows.append(dict(success=True))
        return rows

    endpoints(engine, owners, [lambda *a, **kw: run(0, *a, **kw), lambda *a, **kw: run(1, *a, **kw)])
    assert bind_owners(engine, owners, "kimi_k3_mxfp4", timeout=3)
    proxy = MultiNodeWeightSyncProxy(engine)
    proxy.prepare(list(range(1, 9)), timeout=3, nccl_cumem_enable="0")
    data, _ = encode(
        [("model.layer.weight", (16,), torch.float32, torch.tensor([1], dtype=torch.int32), torch.tensor([4.0]))],
        max_bytes=4096,
    )
    # Exercise production composition and the native SGLang serializer. The
    # receiver's per-TP indexing must open only the matching node-local handle.
    engine._make_request = lambda endpoint, payload, timeout: consume(endpoint, payload)

    def consume(endpoint, payload):
        assert endpoint == "update_weights_from_tensor"
        serialized = payload["serialized_named_tensors"]
        assert len(serialized) == 8
        for rank in range(8):
            [(_, cpu_payload)] = serializer.deserialize(serialized[rank])
            assert cpu_payload.tolist() == [rank]
        events.append(("HTTP", None))
        return dict(success=True)

    proxy.batch, proxy.version = 0, "1"
    proxy.metrics = dict(consume_calls=0, http_calls=0, control_bytes=0, http_s=0)
    proxy._inline_frame_directory = True
    if missing_ack:
        with pytest.raises(RuntimeError, match="Missing GPU proxy reply"):
            proxy.consume(0, data, timeout=3)
        assert not any(action == "release" for action, _ in events)
        assert proxy._publication_failed
    else:
        proxy.consume(0, data, timeout=3)
        assert {rank for op, rank in events if op == "release"} == set(range(8))
        assert max(i for i, (op, _) in enumerate(events) if op == "status") < min(
            i for i, (op, _) in enumerate(events) if op == "release"
        )
    assert events.count(("HTTP", None)) == 1


def test_follower_probe_binds_global_ranks_to_live_local_processes(tmp_path):
    import json
    import os
    import subprocess
    import sys
    from contextlib import ExitStack

    import psutil

    from relax.backends.sglang.native_delta_layout import read_scheduler_layout

    topology = dict(tp_size=8, base_gpu_id=0, gpu_id_step=1)
    with ExitStack() as cleanup:
        for tp in range(4, 8):
            child = cleanup.enter_context(
                subprocess.Popen([sys.executable, "-c", "import sys;sys.stdin.read()"], stdin=subprocess.PIPE)
            )
            cleanup.callback(child.stdin.close)
            row = dict(
                pid=child.pid,
                created=psutil.Process(child.pid).create_time(),
                tp_rank=tp,
                pp_rank=0,
                gpu_id=tp - 4,
                uuid=f"uuid-{tp}",
                layout="native",
            )
            (tmp_path / f"tp-{tp}.json").write_text(json.dumps(row))

        def inspect():
            return read_scheduler_layout(tmp_path, os.getpid(), topology, "native", local_ranks=range(4, 8), timeout=1)

        assert not inspect()["native_delta_reason"]
        with (tmp_path / "tp-7.json").open("w") as file:
            json.dump(dict(row, created=row["created"] - 100), file)
        assert "stale" in inspect()["native_delta_reason"]
