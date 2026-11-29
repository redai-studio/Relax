# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Node-local GPU producers behind one logical SGLang tensor-parallel
endpoint."""

from __future__ import annotations

import threading
import time
from typing import Any

from relax.distributed.weight_sync.config import supports_multinode_tp
from relax.distributed.weight_sync.gpu_transport import remaining

from .weight_sync_proxy import WeightSyncProxy


def _worker_identity(worker: dict) -> tuple:
    return tuple(worker[key] for key in ("pid", "created", "uuid", "gpu_id", "tp_rank", "pp_rank"))


class _NativeReceiverCandidate:
    """Unbound local processes for the runner generation that passed the native
    layout probe."""

    def __init__(self, engine: Any, *, timeout: float) -> None:
        layout = engine._weight_sync_server_args
        self.server_pid = engine.process.pid
        self.layout = layout["native_delta_layout"]
        self.workers = tuple(_worker_identity(row) for row in layout["native_delta_workers"])
        self.proxy = WeightSyncProxy(engine)
        self.lock = threading.Lock()
        # A native FULL fallback can bypass this Ray actor entirely.
        self.expiry = threading.Timer(timeout, self.close)
        self.expiry.daemon = True

    def start(self, hint: str | None) -> list[int]:
        pids = self.proxy.prewarm(len(self.workers), nccl_cumem_enable=hint)
        self.expiry.start()
        return pids

    def _take(self) -> WeightSyncProxy | None:
        with self.lock:
            self.expiry.cancel()
            proxy, self.proxy = self.proxy, None
            if proxy is not None and getattr(proxy.engine, "_native_receiver_candidate", None) is self:
                proxy.engine._native_receiver_candidate = None
            return proxy

    def close(self) -> None:
        proxy = self._take()
        if proxy is not None:
            proxy.close_unbound()

    def prepare(self, engine: Any, *, ranks: list[int], **kwargs: Any) -> tuple | None:
        import psutil

        proxy = self._take()
        if proxy is None:
            return None
        try:
            layout = engine._weight_sync_server_args
            workers = tuple(_worker_identity(row) for row in layout["native_delta_workers"])
            alive = {p.pid: p.create_time() for p in psutil.Process(engine.process.pid).children(recursive=True)}
            if any(alive.get(pid) != created for pid, created, *_ in workers):
                raise RuntimeError("Native scheduler generation changed before delta preparation")
            if layout.get("native_delta_reason") or not layout.get("native_delta_layout"):
                raise RuntimeError("Target lost its native delta layout before preparation")
            if (
                engine.process.pid == self.server_pid
                and layout["native_delta_layout"] == self.layout
                and workers == self.workers
                and len(ranks) == len(workers)
            ):
                # prepare reconciles CUMEM and child liveness, then checks each actual GPU UUID and TP/PP rank.
                return proxy, proxy.prepare(ranks, **kwargs)
        except BaseException:
            proxy.close_unbound()
            raise
        proxy.close_unbound()
        return None


def local_operation(engine: Any, operation: str, generation: tuple[str, ...], *, timeout: float, **kwargs: Any) -> Any:
    import psutil
    import ray

    topology = engine._weight_sync_server_args
    rank = topology["node_rank"]
    context = ray.get_runtime_context()
    if (
        not 0 <= rank < len(generation)
        or len(generation) != topology["nnodes"]
        or generation[rank] != context.get_actor_id()
    ):
        raise RuntimeError("Delta operation addresses a stale node owner")
    proxy = getattr(engine, "_local_delta_proxy", None)
    if operation == "describe":
        workers = topology["native_delta_workers"]
        # PID plus birth time prevents a replacement from inheriting a recorded UUID.
        alive = {p.pid: p.create_time() for p in psutil.Process(engine.process.pid).children(recursive=True)}
        if any(alive.get(w["pid"]) != w["created"] for w in workers):
            raise RuntimeError("Target scheduler generation changed before delta publication")
        return dict(topology, owner_node_id=context.get_node_id(), engine_rank=engine.rank)
    if proxy is not None and engine._local_delta_generation != generation:
        raise RuntimeError("Cannot reassign a live GPU producer to a different logical engine")
    if operation == "prepare":
        candidate = getattr(engine, "_native_receiver_candidate", None) if proxy is None else None
        prepared = candidate.prepare(engine, timeout=timeout, **kwargs) if candidate is not None else None
        if prepared is None:
            proxy = proxy or WeightSyncProxy(engine)
            result = proxy.prepare(timeout=timeout, **kwargs)
        else:
            proxy, result = prepared
        engine._local_delta_proxy = proxy
        engine._local_delta_generation = generation
        return [
            dict(
                row,
                node_rank=rank,
                owner_actor_id=generation[rank],
                owner_node_id=context.get_node_id(),
                scheduler_pid=w["pid"],
                scheduler_created=w["created"],
            )
            for row, w in zip(result, topology["native_delta_workers"], strict=True)
        ]
    if operation == "close":
        candidate = getattr(engine, "_native_receiver_candidate", None)
        if candidate is not None:
            candidate.close()
        if proxy is not None:
            proxy.close(timeout=timeout, **kwargs)
            engine._local_delta_proxy = None
        return None
    if operation != "commands" or proxy is None:
        raise ValueError("Unprepared local GPU owner or unknown operation")
    deadline = time.monotonic() + timeout
    commands = [dict(c, deadline=deadline) if "deadline" in c else c for c in kwargs["commands"]]
    return proxy._commands(commands, deadline=deadline)


def _on_owners(
    engine: Any,
    peers: tuple | list,
    generation: tuple[str, ...],
    operation: str,
    arguments: list[dict],
    deadline: float,
) -> list:
    import ray

    # Submit peers before executing the head's local operation. NCCL join can
    # block until all other owners enter. Calling the head by RPC here deadlocks.
    pending = [
        owner.delta_local_owner.remote(operation, generation, timeout=remaining(deadline), **kw)
        for owner, kw in zip(peers, arguments[1:], strict=True)
    ]
    try:
        local = engine.delta_local_owner(operation, generation, timeout=remaining(deadline), **arguments[0])
    except Exception as local_error:
        # The peer may already have exported IPC data. Drain its response to this
        # command without interpreting an ambiguous operation as an ACK.
        try:
            ray.get(pending, timeout=remaining(deadline))
        except Exception as peer_error:
            raise local_error from peer_error
        raise
    return [local, *ray.get(pending, timeout=remaining(deadline))]


def bind_owners(engine: Any, owners: list, required_layout: str | None, *, timeout: float) -> bool:
    import ray

    local = engine._weight_sync_server_args
    ids = tuple(owner._actor_id.hex() for owner in owners)
    if not supports_multinode_tp(local) or len(ids) != local["nnodes"] or len(set(ids)) != len(ids):
        raise ValueError("Invalid multi-node TP owner roster")
    if local["node_rank"] != 0 or ids[0] != ray.get_runtime_context().get_actor_id():
        raise ValueError("Only the current logical engine head may coordinate a TP publication")
    previous = getattr(engine, "_delta_mesh_generation", ())
    if previous and previous != ids and getattr(engine, "_weight_sync_proxy", None) is not None:
        raise RuntimeError("Multi-node TP owner changed; retire the previous logical engine generation")
    peers = tuple(owners[1:])
    rows = _on_owners(engine, peers, ids, "describe", [{} for _ in owners], time.monotonic() + timeout)
    if len(rows) != len(owners):
        raise ValueError("Incomplete distributed TP owner description")
    width = local["tp_size"] // len(rows)
    nodes, uuids = set(), set()
    for idx, row in enumerate(rows):
        if any(row[k] != local[k] for k in ("tp_size", "pp_size", "dp_size", "nnodes", "dist_init_addr")):
            raise ValueError("Inconsistent distributed SGLang mesh")
        if (
            row["node_rank"] != idx
            or row["engine_rank"] != engine.rank + idx
            or not row["owner_node_id"]
            or row["owner_node_id"] in nodes
        ):
            raise ValueError("Conflicting engine owner coordinates")
        nodes.add(row["owner_node_id"])
        if row.get("native_delta_reason") or row.get("native_delta_layout") != required_layout:
            return False
        workers = row["native_delta_workers"]
        if len({(w["pid"], w["created"]) for w in workers}) != len(workers):
            raise ValueError("Multiple TP ranks identify the same local scheduler process")
        if [w["tp_rank"] for w in workers] != list(range(idx * width, (idx + 1) * width)):
            raise ValueError("Incomplete global TP scheduler coordinates")
        for offset, worker in enumerate(workers):
            if (
                worker["pp_rank"] != 0
                or worker["uuid"] in uuids
                or not worker["uuid"]
                or worker["gpu_id"] != row["base_gpu_id"] + offset * row["gpu_id_step"]
            ):
                raise ValueError("Duplicate or misaddressed TP scheduler GPU")
            uuids.add(worker["uuid"])
    engine._delta_mesh_owners = peers
    engine._delta_mesh_generation = ids
    return True


class MultiNodeWeightSyncProxy(WeightSyncProxy):
    """Run HTTP installation once at the head while each GPU allocation stays
    on its owner."""

    def __init__(self, engine: Any) -> None:
        super().__init__(engine)
        self.peers = engine._delta_mesh_owners
        self.generation = engine._delta_mesh_generation
        self.tp_size = engine._weight_sync_server_args["tp_size"]

    @property
    def _worker_count(self) -> int:
        return self.tp_size

    def _partition(self, key: str, values: list) -> list[dict]:
        if len(values) != self.tp_size:
            raise ValueError("Commands must cover the complete logical TP group")
        width = self.tp_size // len(self.generation)
        return [{key: values[i : i + width]} for i in range(0, self.tp_size, width)]

    def prepare(self, ranks: list[int], *, timeout: float, nccl_cumem_enable: str | None = None) -> list:
        rows = _on_owners(
            self.engine,
            self.peers,
            self.generation,
            "prepare",
            [dict(part, nccl_cumem_enable=nccl_cumem_enable) for part in self._partition("ranks", ranks)],
            time.monotonic() + timeout,
        )
        flat = [item for node in rows for item in node]
        if [r["rank"] for r in flat] != ranks or [r["tp_rank"] for r in flat] != list(range(self.tp_size)):
            raise ValueError("Producer identities disagree with logical TP order")
        if len({r["uuid"] for r in flat}) != self.tp_size:
            raise ValueError("Conflicting multi-node TP producer UUIDs")
        self.identities = flat
        return flat

    def _commands(self, commands: list[dict], *, deadline: float) -> list:
        rows = _on_owners(
            self.engine, self.peers, self.generation, "commands", self._partition("commands", commands), deadline
        )
        if any(len(batch) != self.tp_size // len(self.generation) for batch in rows):
            raise RuntimeError("Missing GPU proxy reply from a TP node")
        return [item for node in rows for item in node]

    def close(self, *, timeout: float = 10, after_worker_exit: bool = False, abort_group: bool = False) -> None:
        if after_worker_exit:
            # Each Ray engine's shutdown fences its own server tree and producers.
            return
        kwargs = [dict(abort_group=abort_group) for _ in self.generation]
        _on_owners(self.engine, self.peers, self.generation, "close", kwargs, time.monotonic() + timeout)
