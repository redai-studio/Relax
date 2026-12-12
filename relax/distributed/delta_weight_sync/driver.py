# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Transaction driver for BF16 sharded delta weight synchronization."""

from __future__ import annotations

import json
import os
import re
import socket
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import dataclass
from typing import Any

import httpx
import torch
import torch.distributed as dist

from relax.utils.logging_utils import get_logger

from .auto_select import AutoSelectController
from .codec import DeltaWeight, WireBucket, encode, schema_digest
from .config import DeltaSyncConfig
from .snapshot import (
    CudaShardInputs,
    PinnedShardBank,
    ShardBackup,
    preallocate_spare_bank,
    shard_bank_layout,
)
from .transport import GpuSyncGroup, remaining_seconds


logger = get_logger(__name__)


class NativeFullFallback(RuntimeError):
    """Raised when runtime inference topology or NCCL env requires native FULL
    sync."""


@dataclass(frozen=True)
class EngineEndpoint:
    """HTTP control endpoint for one logical SGLang engine (single- or multi-
    node TP)."""

    actor_id: str
    base_url: str
    tp_size: int
    headers: tuple[tuple[str, str], ...] = ()

    @property
    def signature(self) -> tuple[str, str, int]:
        return (self.actor_id, self.base_url, self.tp_size)


def _find_free_port(host: str) -> int:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with closing(socket.socket(family, socket.SOCK_STREAM)) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _format_init_method(host: str, port: int) -> str:
    formatted = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return f"tcp://{formatted}:{port}"


def _normalize_cumem(val: str | None) -> str:
    return "0" if val in (None, "") else str(val).strip()


def _parse_control_reply(body: Any, *, expected_op: str, expected_tp: int) -> list[dict[str, Any]]:
    if not isinstance(body, Mapping) or body.get("success") is False:
        detail = body.get("message") if isinstance(body, Mapping) else repr(body)
        raise RuntimeError(f"SGLang delta control {expected_op} failed: {detail}")
    raw_msg = body.get("message")
    if not isinstance(raw_msg, str) or not raw_msg:
        raise RuntimeError(f"SGLang delta control {expected_op} returned empty reply message")
    stripped = raw_msg.lstrip()
    parsed, end = json.JSONDecoder().raw_decode(stripped)
    tail = stripped[end:].strip()
    if tail and not (expected_op == "finalize" and re.fullmatch(r"Weight version updated to [^\s.]+\.", tail)):
        raise RuntimeError(f"Unexpected trailing data in delta control reply for {expected_op}: {tail!r}")
    if (
        not isinstance(parsed, Mapping)
        or parsed.get("op") != expected_op
        or not isinstance(parsed.get("replies"), list)
    ):
        raise RuntimeError(f"Unexpected delta control reply for {expected_op}: {parsed}")
    replies = parsed["replies"]
    if len(replies) != expected_tp:
        raise RuntimeError(f"Delta control {expected_op} expected {expected_tp} TP replies, got {len(replies)}")
    return replies


def _http_send_rpc(
    client: httpx.Client,
    endpoint: EngineEndpoint,
    serialized: str,
    *,
    timeout_s: float,
    weight_version: str | None = None,
) -> dict[str, Any]:
    from relax.backends.sglang.delta_weight_sync.delta_loader import DELTA_LOADER

    payload: dict[str, Any] = {
        "serialized_named_tensors": [serialized] * endpoint.tp_size,
        "load_format": DELTA_LOADER,
        "flush_cache": False,
    }
    if weight_version is not None:
        payload["weight_version"] = weight_version
    headers = dict(endpoint.headers) if endpoint.headers else None
    resp = client.post(
        f"{endpoint.base_url.rstrip('/')}/update_weights_from_tensor",
        json=payload,
        headers=headers,
        timeout=timeout_s,
    )
    resp.raise_for_status()
    return resp.json()


class ShardDeltaExporter:
    """Coordinate two-phase snapshots, sparse Bridge export, and in-process
    SGLang broadcast."""

    def __init__(
        self,
        source: Any,
        *,
        snapshot_budget_bytes: int,
        config: DeltaSyncConfig,
        rpc_sender: Callable[..., dict[str, Any]] | None = None,
        master_host_fn: Callable[[], str] | None = None,
    ) -> None:
        self.sharded = source
        self.snapshot_budget_bytes = snapshot_budget_bytes
        self.config = config
        self._rpc_sender = rpc_sender
        self._master_host_fn = master_host_fn
        self._http_client: httpx.Client | None = None
        self._pool: ThreadPoolExecutor | None = None

        self.sync_group: GpuSyncGroup | None = None
        self._topology_sig: tuple[tuple[str, str, int], ...] | None = None
        self._endpoints: tuple[EngineEndpoint, ...] = ()

        self._acknowledged_bank: PinnedShardBank | None = None
        self._acknowledged_shards: dict[str, torch.Tensor] | None = None
        self._spare_bank: PinnedShardBank | None = None
        self._pending_bank: PinnedShardBank | None = None
        self._pending_shards: dict[str, torch.Tensor] | None = None
        self._pending_version: str | None = None
        self._pending_seed: bool = False
        self._pending_delivered: bool = False

        self.acknowledged_version: str | None = None
        self._committed_deltas: int = 0
        self._force_full: bool = True
        self.recipients_confirmed: bool = True
        self._inflight_frame: tuple[list[Future], list[EngineEndpoint]] | None = None
        self.auto_select = AutoSelectController(config)
        self._native_schema_accum: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
        self._adopt_native_base_version: str | None = None
        self._pending_adopt_native: bool = False
        self._pub_used_delta: bool = False
        self._pub_started: float = 0.0

    @property
    def needs_native_rollout_group(self) -> bool:
        return self.auto_select.needs_native_rollout_group

    @property
    def pending_retire(self) -> bool:
        return self.auto_select.pending_retire

    def should_run_native_full(self) -> bool:
        return self.auto_select.should_run_native_full()

    def should_record_native_catalog(self) -> bool:
        return self.auto_select.should_record_native_catalog()

    def should_capture_baseline(self) -> bool:
        return self.auto_select.should_capture_baseline()

    def record_native_catalog(self, named_tensors: Sequence[tuple[str, torch.Tensor]]) -> None:
        """Accumulate HF parameter shapes/dtypes published via native FULL."""
        for name, tensor in named_tensors:
            self._native_schema_accum[str(name)] = (tuple(tensor.shape), tensor.dtype)

    def _release_snapshots(self) -> None:
        self._acknowledged_bank = self._spare_bank = self._pending_bank = None
        self._acknowledged_shards = self._pending_shards = None
        self._pending_version = None
        self._pending_adopt_native = False
        self._adopt_native_base_version = None
        self.acknowledged_version = None
        self._force_full = True

    def on_topology_changed(self) -> None:
        self._native_schema_accum.clear()
        self._adopt_native_base_version = None
        self.auto_select.on_topology_changed()

    def _ensure_client(self, max_workers: int) -> tuple[httpx.Client | None, ThreadPoolExecutor]:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=max(4, max_workers))
        if self._rpc_sender is None and self._http_client is None:
            self._http_client = httpx.Client(trust_env=False)
        return self._http_client, self._pool

    def _serialize_cmd(self, op: str, payload: Mapping[str, Any] | None = None) -> str:
        from sglang.srt.utils import MultiprocessingSerializer

        from relax.backends.sglang.delta_weight_sync.delta_loader import encode_command

        return MultiprocessingSerializer.serialize(encode_command(op, payload), output_str=True)

    def _submit_rpc(
        self,
        endpoints: Sequence[EngineEndpoint],
        op: str,
        payloads: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        *,
        timeout_s: float,
        weight_version: str | None = None,
    ) -> list[Future]:
        client, pool = self._ensure_client(len(endpoints))
        futures: list[Future] = []
        if isinstance(payloads, Sequence) and not isinstance(payloads, (str, bytes)):
            serialized_list = [self._serialize_cmd(op, p) for p in payloads]
        else:
            one = self._serialize_cmd(op, payloads)
            serialized_list = [one] * len(endpoints)
        for endpoint, serialized in zip(endpoints, serialized_list, strict=True):
            if self._rpc_sender is not None:
                fut = pool.submit(
                    self._rpc_sender,
                    endpoint,
                    [serialized] * endpoint.tp_size,
                    timeout_s=timeout_s,
                    weight_version=weight_version,
                )
            else:
                assert client is not None
                fut = pool.submit(
                    _http_send_rpc,
                    client,
                    endpoint,
                    serialized,
                    timeout_s=timeout_s,
                    weight_version=weight_version,
                )
            futures.append(fut)
        return futures

    def _await_rpc(
        self,
        futures: list[Future],
        endpoints: Sequence[EngineEndpoint],
        *,
        op: str,
        deadline: float,
    ) -> list[list[dict[str, Any]]]:
        replies: list[list[dict[str, Any]]] = []
        first_err: Exception | None = None
        for fut, ep in zip(futures, endpoints, strict=True):
            try:
                body = fut.result(timeout=remaining_seconds(deadline))
                replies.append(_parse_control_reply(body, expected_op=op, expected_tp=ep.tp_size))
            except Exception as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err
        return replies

    def _abort_or_close_group(self, *, abort: bool) -> None:
        if self.sync_group is None:
            return
        group, self.sync_group = self.sync_group, None
        self._topology_sig = None
        try:
            if abort:
                group.abort()
            else:
                group.close()
        except Exception:
            logger.warning("Failed to %s delta sync group", "abort" if abort else "close", exc_info=True)

    def _drain_inflight(self, *, deadline: float) -> None:
        if self._inflight_frame is None:
            return
        futures, endpoints = self._inflight_frame
        self._inflight_frame = None
        self._await_rpc(futures, endpoints, op="apply_frame", deadline=deadline)

    def _broadcast_and_send_frame(
        self,
        endpoints: Sequence[EngineEndpoint],
        *,
        version: str,
        frame_idx: int,
        directory: dict[str, Any],
        raw: torch.Tensor,
        seed: bool,
        verify: bool,
        deadline: float,
    ) -> None:
        assert self.sync_group is not None
        self._drain_inflight(deadline=deadline)
        payload = {
            "version": version,
            "frame": frame_idx,
            "directory": directory,
            "seed": seed,
            "verify": verify,
            "staging_budget_bytes": self.config.staging_budget_bytes,
            "receiver_gpu_budget_bytes": self.config.receiver_gpu_budget_bytes,
            "timeout_s": remaining_seconds(deadline),
        }
        futures = self._submit_rpc(endpoints, "apply_frame", payload, timeout_s=remaining_seconds(deadline))
        work = self.sync_group.broadcast_async(raw)
        try:
            if work is not None:
                while not work.is_completed():
                    # Poll HTTP futures so a pre-broadcast TP readiness failure cancels immediately.
                    for fut, ep in zip(futures, endpoints, strict=True):
                        if fut.done():
                            _parse_control_reply(fut.result(), expected_op="apply_frame", expected_tp=ep.tp_size)
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Delta broadcast timed out while awaiting receiver readiness")
                    time.sleep(0.005)
                self.sync_group.wait(work, deadline=deadline)
        except BaseException as exc:
            self._abort_or_close_group(abort=True)
            rpc_err: Exception | None = None
            for fut, ep in zip(futures, endpoints, strict=True):
                try:
                    _parse_control_reply(fut.result(timeout=5.0), expected_op="apply_frame", expected_tp=ep.tp_size)
                except Exception as err:
                    if rpc_err is None:
                        rpc_err = err
            if rpc_err is not None:
                raise rpc_err from exc
            raise

        if self.config.sender_pipeline:
            self._inflight_frame = (futures, list(endpoints))
        else:
            self._await_rpc(futures, endpoints, op="apply_frame", deadline=deadline)

    def _connect_if_needed(
        self,
        endpoints: Sequence[EngineEndpoint],
        *,
        device: torch.device,
        deadline: float,
    ) -> tuple[bool, str | None]:
        """Probe inference env and (re)build ``GpuSyncGroup`` on topology
        change.

        Returns ``(reconnected, fallback_reason)``.
        """
        sig = tuple(ep.signature for ep in endpoints)
        if self.sync_group is not None and self._topology_sig == sig and not self._force_full:
            return False, None

        # Step 1: Probe inference workers BEFORE any NCCL init to guarantee zero-hang fallback.
        probe_futures = self._submit_rpc(endpoints, "probe_env", {}, timeout_s=remaining_seconds(deadline))
        all_replies = self._await_rpc(probe_futures, endpoints, op="probe_env", deadline=deadline)

        sender_cumem = _normalize_cumem(os.environ.get("NCCL_CUMEM_ENABLE"))
        sender_net = (os.environ.get("NCCL_NET") or "").strip()
        sender_min_ch = (os.environ.get("NCCL_MIN_NCHANNELS") or "").strip()
        sender_max_ch = (os.environ.get("NCCL_MAX_NCHANNELS") or "").strip()
        if self.config.transport == "nccl_socket" and sender_net not in ("", "Socket"):
            return False, f"Actor rank 0 has conflicting NCCL_NET={sender_net!r} for nccl_socket transport"

        for ep, ep_replies in zip(endpoints, all_replies, strict=True):
            for info in ep_replies:
                if info.get("pp_size", 1) != 1 or info.get("dp_size", 1) != 1:
                    return (
                        False,
                        f"Unsupported inference parallelism pp={info.get('pp_size')} dp={info.get('dp_size')}",
                    )
                if info.get("tp_size") != ep.tp_size:
                    return False, f"Inference TP size mismatch: expected {ep.tp_size}, got {info.get('tp_size')}"
                worker_cumem = _normalize_cumem(info.get("nccl_cumem_enable"))
                if self.config.transport != "gloo" and worker_cumem != sender_cumem:
                    return (
                        False,
                        f"NCCL_CUMEM_ENABLE mismatch: actor={sender_cumem!r} vs inference={worker_cumem!r}",
                    )
                worker_net = (info.get("nccl_net") or "").strip()
                if self.config.transport == "nccl_socket" and worker_net not in ("", "Socket"):
                    return False, f"Inference worker has conflicting NCCL_NET={worker_net!r} for nccl_socket"
                worker_min_ch = (info.get("nccl_min_nchannels") or "").strip()
                worker_max_ch = (info.get("nccl_max_nchannels") or "").strip()
                if self.config.transport != "gloo" and (
                    worker_min_ch != sender_min_ch or worker_max_ch != sender_max_ch
                ):
                    return (
                        False,
                        f"NCCL channel count mismatch: actor=({sender_min_ch!r},{sender_max_ch!r}) "
                        f"vs inference=({worker_min_ch!r},{worker_max_ch!r})",
                    )

        # Step 2: Close previous group cleanly if any, then initialize new dedicated broadcast group.
        self._abort_or_close_group(abort=self._force_full and self.sync_group is not None)
        host = self._master_host_fn() if self._master_host_fn is not None else self._resolve_host()
        port = _find_free_port(host)
        world_size = 1 + sum(ep.tp_size for ep in endpoints)
        conn_base = {
            "init_method": _format_init_method(host, port),
            "world_size": world_size,
            "group_name": f"relax-delta-{uuid.uuid4().hex[:12]}",
            "transport": self.config.transport,
            "timeout_s": self.config.sync_timeout_s,
        }
        payloads = []
        rank_offset = 1
        for ep in endpoints:
            payloads.append({**conn_base, "rank_offset": rank_offset})
            rank_offset += ep.tp_size

        init_futures = self._submit_rpc(endpoints, "init_group", payloads, timeout_s=remaining_seconds(deadline))
        try:
            self.sync_group = GpuSyncGroup(conn_base, rank=0, device=device, timeout_s=remaining_seconds(deadline))
            self._await_rpc(init_futures, endpoints, op="init_group", deadline=deadline)
        except BaseException:
            self._abort_or_close_group(abort=True)
            for fut in init_futures:
                try:
                    fut.result(timeout=5.0)
                except Exception:
                    pass
            raise
        self._topology_sig = sig
        self._endpoints = tuple(endpoints)
        return True, None

    @staticmethod
    def _resolve_host() -> str:
        if os.environ.get("MASTER_ADDR"):
            return os.environ["MASTER_ADDR"]
        try:
            import ray

            return ray._private.services.get_node_ip_address()
        except Exception:
            return "127.0.0.1"

    def _snapshot_shards(
        self, raw_shards: Mapping[str, torch.Tensor], *, frozen: set[str], device: torch.device
    ) -> tuple[ShardBackup, dict[str, torch.Tensor]]:
        trackable = [(name, tensor) for name, tensor in raw_shards.items() if name not in frozen]
        slabs, charged = shard_bank_layout(trackable, self.config.bucket_bytes)
        sizes = tuple(slab.capacity for slab in slabs)
        pin_memory = device.type == "cuda"
        # Release a non-reusable spare bank before accounting/allocating so peak host
        # memory stays strictly within snapshot_budget_bytes across layout changes.
        if self._spare_bank is not None and (
            self._spare_bank.sizes != sizes or self._spare_bank.pin_memory != pin_memory
        ):
            self._spare_bank = None
        ack_bytes = self._acknowledged_bank.nbytes if self._acknowledged_bank is not None else 0
        spare_bytes = 0 if (self._spare_bank is None or self._spare_bank.sizes == sizes) else self._spare_bank.nbytes
        if ack_bytes + spare_bytes + charged > self.snapshot_budget_bytes:
            raise ValueError(
                f"Acknowledged ({ack_bytes} B) + pending ({charged} B) snapshots exceed host budget "
                f"({self.snapshot_budget_bytes} B)"
            )
        backup = ShardBackup(slabs, charged, self._spare_bank, self.snapshot_budget_bytes, self.config.bucket_bytes)
        if backup.storage is self._spare_bank:
            self._spare_bank = None
        if self._spare_bank is None and self._acknowledged_bank is None:
            if 2 * charged <= self.snapshot_budget_bytes:
                self._spare_bank = preallocate_spare_bank(sizes, device, pin_memory=pin_memory)
        return backup, dict(raw_shards)

    @contextmanager
    def publication(self, group: dist.ProcessGroup) -> Iterator[None]:
        """Outer two-phase commit boundary (wraps DCS sync + engine resume +
        router update)."""
        self._pending_delivered = False
        self.recipients_confirmed = True
        self._pub_used_delta = False
        self._pub_started = time.monotonic()
        try:
            yield
        except BaseException:
            self._abort_pending()
            self.auto_select.on_publication_aborted(used_delta=self._pub_used_delta)
            raise
        if self._pending_shards is not None:
            ok = self._commit_or_abort(group)
        else:
            local_ok = int(self.recipients_confirmed)
            flag = torch.tensor([local_ok], dtype=torch.int32)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
            ok = bool(flag.item())
        if not ok:
            self.auto_select.on_publication_aborted(used_delta=self._pub_used_delta)
            return
        elapsed_s = time.monotonic() - self._pub_started
        decision = self.auto_select.on_publication_committed(elapsed_s, used_delta=self._pub_used_delta, group=group)
        if decision == "full":
            # Free sender pinned snapshot banks immediately; defer receiver
            # retire RPC to the next pause window (zero model_update_lock race).
            self._release_snapshots()

    def finish_delivery(self) -> None:
        self._pending_delivered = True

    def _abort_pending(self) -> None:
        if self._pending_bank is not None:
            if self._spare_bank is None:
                self._spare_bank = self._pending_bank
            self._pending_bank = None
        self._pending_shards = None
        self._pending_version = None
        self._pending_adopt_native = False
        self._pending_delivered = False
        self._force_full = True

    def _commit_or_abort(self, group: dist.ProcessGroup) -> bool:
        local_ok = int(self._pending_delivered and self.recipients_confirmed and self._pending_shards is not None)
        flag = torch.tensor([local_ok], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
        if not bool(flag.item()):
            self._abort_pending()
            return False
        if self._acknowledged_bank is not None and self._spare_bank is None:
            self._spare_bank = self._acknowledged_bank
        self._acknowledged_bank = self._pending_bank
        self._acknowledged_shards = self._pending_shards
        self.acknowledged_version = self._pending_version
        self._adopt_native_base_version = self._pending_version if self._pending_adopt_native else None
        self._committed_deltas = 0 if self._pending_seed else self._committed_deltas + 1
        self._pending_bank = None
        self._pending_shards = None
        self._pending_version = None
        self._pending_adopt_native = False
        self._pending_delivered = False
        self._force_full = False
        return True

    @torch.no_grad()
    def capture_native_baseline(
        self,
        weights_getter: Callable[[], Mapping[str, torch.Tensor]],
        *,
        version: str,
        group: dist.ProcessGroup,
    ) -> None:
        """Stage a training-side baseline snapshot during PROBE_FULL so the
        following PROBE_DELTA step can run sparse delta without re-seeding."""
        rank = dist.get_rank(group)
        world = dist.get_world_size(group)
        gathered: list[dict[str, tuple[tuple[int, ...], torch.dtype]]] = [{} for _ in range(world)]
        if world > 1:
            dist.all_gather_object(gathered, dict(self._native_schema_accum), group=group)
        else:
            gathered[0] = dict(self._native_schema_accum)
        merged: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
        for part in gathered:
            merged.update(part)
        self.sharded.schema = merged

        raw_shards = weights_getter()
        first_tensor = next(iter(raw_shards.values()))
        device = first_tensor.device
        frozen = self.sharded.frozen_shards()
        backup: ShardBackup | None = None
        err: BaseException | None = None
        try:
            backup, _ = self._snapshot_shards(raw_shards, frozen=frozen, device=device)
            backup.finish()
        except BaseException as exc:
            err = exc
        self._sync_group_error(group, rank, err)
        assert backup is not None
        self._pending_bank = backup.storage
        self._pending_shards = backup.targets
        self._pending_version = version
        self._pending_seed = True
        self._pending_adopt_native = True

    def retire_in_pause_window(
        self,
        endpoints: Sequence[EngineEndpoint],
        *,
        group: dist.ProcessGroup,
    ) -> None:
        """Retire receivers and destroy GpuSyncGroup safely while rollout
        generation is paused (no model_update_lock contention)."""
        self._release_snapshots()
        if dist.get_rank(group) == 0:
            targets = endpoints or self._endpoints
            if targets:
                self._retire_receivers_best_effort(targets, timeout_s=15.0)
            self._endpoints = ()
            self._abort_or_close_group(abort=False)
            if self._http_client is not None:
                self._http_client.close()
                self._http_client = None
            if self._pool is not None:
                self._pool.shutdown(wait=False)
                self._pool = None
        else:
            self._endpoints = ()
        self.auto_select.pending_retire = False
        self._native_schema_accum.clear()
        dist.barrier(group=group)

    def _retire_receivers_best_effort(self, endpoints: Sequence[EngineEndpoint], *, timeout_s: float = 10.0) -> None:
        if not endpoints:
            return
        try:
            futs = self._submit_rpc(endpoints, "retire", {}, timeout_s=timeout_s)
            self._await_rpc(futs, endpoints, op="retire", deadline=time.monotonic() + timeout_s)
        except Exception:
            logger.warning("Receiver retire RPC failed during cleanup", exc_info=True)

    @staticmethod
    def _sync_group_error(group: dist.ProcessGroup, rank: int, err: BaseException | None) -> None:
        """All-reduce local rank errors so no training rank advances into the
        next collective after any peer fails."""
        world = dist.get_world_size(group)
        if world <= 1:
            if err is not None:
                raise err
            return
        flag = torch.tensor([1 if err is not None else 0], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group)
        if not int(flag.item()):
            return
        gathered: list[Any] = [None] * world
        local_info = (
            (isinstance(err, NativeFullFallback), f"rank {rank}: {type(err).__name__}: {err}") if err else None
        )
        dist.all_gather_object(gathered, local_info, group=group)
        if err is not None:
            raise err
        fallbacks = [item[1] for item in gathered if item is not None and item[0]]
        if fallbacks:
            raise NativeFullFallback("; ".join(fallbacks))
        errors = [item[1] for item in gathered if item is not None]
        raise RuntimeError(f"Delta training peer failed: {'; '.join(errors)}")

    def disconnect(self, *, group: dist.ProcessGroup | None = None) -> None:
        """Close delta communicator and free snapshot banks."""
        if group is None or dist.get_rank(group) == 0:
            endpoints, self._endpoints = self._endpoints, ()
            if endpoints:
                self._retire_receivers_best_effort(endpoints, timeout_s=15.0)
            self._abort_or_close_group(abort=False)
            if self._http_client is not None:
                self._http_client.close()
                self._http_client = None
            if self._pool is not None:
                self._pool.shutdown(wait=False)
                self._pool = None
        else:
            self._endpoints = ()
        self._acknowledged_bank = self._spare_bank = self._pending_bank = None
        self._acknowledged_shards = self._pending_shards = None
        self.acknowledged_version = None
        self._force_full = True

    @torch.no_grad()
    def synchronize(
        self,
        weights_getter: Callable[[], Mapping[str, torch.Tensor]],
        *,
        endpoints: Sequence[EngineEndpoint],
        version: str,
        group: dist.ProcessGroup,
        force_full: bool = False,
    ) -> dict[str, Any]:
        """Execute one seed or steady delta synchronization across all training
        and inference ranks."""
        started = time.perf_counter()
        self._pub_used_delta = True
        rank = dist.get_rank(group)
        root = dist.get_process_group_ranks(group)[0]
        deadline = time.monotonic() + self.config.sync_timeout_s

        # 1. Rank 0 probes inference environment and establishes GpuSyncGroup if needed.
        raw_shards = weights_getter()
        first_tensor = next(iter(raw_shards.values()))
        device = first_tensor.device
        conn_state: list[Any] = [None]
        if rank == 0:
            try:
                reconnected, fallback = self._connect_if_needed(endpoints, device=device, deadline=deadline)
                conn_state[0] = (reconnected, fallback, None)
            except Exception as exc:
                conn_state[0] = (False, None, f"{type(exc).__name__}: {exc}")
        dist.broadcast_object_list(conn_state, src=root, group=group)
        reconnected, fallback, conn_err = conn_state[0]
        if conn_err is not None:
            self._force_full = True
            raise RuntimeError(f"Delta transport setup failed: {conn_err}")
        if fallback is not None:
            raise NativeFullFallback(fallback)

        # 2. Decide publication mode identically on every training rank.
        anchor_due = (
            self.config.anchor_interval > 0 and (self._committed_deltas + 1) % self.config.anchor_interval == 0
        )
        adopt_native = False
        mode_box: list[tuple[str, bool]] = [("", False)]
        if rank == 0:
            can_adopt = (
                self._adopt_native_base_version is not None
                and self._adopt_native_base_version == self.acknowledged_version
                and self._acknowledged_shards is not None
                and bool(self.sharded.schema)
                and not force_full
                and not self._force_full
                and not self.config.full_only
                and not anchor_due
            )
            if can_adopt:
                mode_box[0] = ("delta", True)
            elif (
                self.acknowledged_version is None
                or self._acknowledged_shards is None
                or force_full
                or reconnected
                or self._force_full
                or self.config.full_only
                or anchor_due
            ):
                mode_box[0] = ("seed", False)
            elif self.config.verify_every > 0 and (self._committed_deltas + 1) % self.config.verify_every == 0:
                mode_box[0] = ("delta_verify", False)
            else:
                mode_box[0] = ("delta", False)
        dist.broadcast_object_list(mode_box, src=root, group=group)
        mode, adopt_native = mode_box[0]
        seed = mode == "seed"
        verify = mode == "delta_verify"

        # 3. Start async host snapshot backup (coordinated across training ranks).
        # Skip frozen host PLE and streamed trainable PLE from snapshot banks even
        # during seed so live_shards still publishes them while pinned budget stays bounded.
        frozen = self.sharded.frozen_shards()
        backup: ShardBackup | None = None
        live_shards: dict[str, torch.Tensor] = {}
        snap_err: str | None = None
        try:
            backup, live_shards = self._snapshot_shards(raw_shards, frozen=frozen, device=device)
        except Exception as exc:
            snap_err = f"rank {rank}: {type(exc).__name__}: {exc}"
        if dist.get_world_size(group) > 1:
            snap_errs: list[str | None] = [None] * dist.get_world_size(group)
            dist.all_gather_object(snap_errs, snap_err, group=group)
            failed_snaps = [e for e in snap_errs if e is not None]
            if failed_snaps:
                if backup is not None:
                    backup.finish()
                self._abort_pending()
                raise RuntimeError(f"Delta host snapshot failed: {failed_snaps}")
        elif snap_err is not None:
            self._abort_pending()
            raise RuntimeError(f"Delta host snapshot failed: [{snap_err}]")
        assert backup is not None
        backup_done = backup.events[-1] if backup.events else None

        frame_idx = 0
        wire_bytes = 0
        changed_elems = 0
        total_elems = sum(int(torch.Size(shape).numel()) for shape, _ in self.sharded.schema.values())
        workspace_budget = self.config.receiver_gpu_budget_bytes - self.config.staging_budget_bytes
        bucket = WireBucket(
            self.config.staging_budget_bytes,
            coalesce=self.config.coalesce_delta_frames and not seed,
            workspace_budget_bytes=workspace_budget,
            dense_limit=self.config.receiver_gpu_budget_bytes,
        )

        def emit_frame(directory: dict[str, Any], raw: torch.Tensor, *, is_verify: bool = False) -> None:
            nonlocal frame_idx, wire_bytes
            if rank != 0:
                return
            self._broadcast_and_send_frame(
                endpoints,
                version=version,
                frame_idx=frame_idx,
                directory=directory,
                raw=raw,
                seed=seed,
                verify=is_verify,
                deadline=deadline,
            )
            frame_idx += 1
            wire_bytes += int(raw.numel())

        def offer_weights(weights: list[DeltaWeight], *, is_verify: bool = False) -> BaseException | None:
            nonlocal changed_elems
            if rank != 0 or not weights:
                return None
            try:
                is_atomic = any(w.atomic for w in weights)
                all_dense = all(w.full for w in weights)
                if not seed and not is_verify:
                    changed_elems += sum(int(w.values.numel()) for w in weights)
                total_raw = sum(w.values.numel() * w.dtype.itemsize for w in weights)
                if all_dense and total_raw > self.config.receiver_gpu_budget_bytes:
                    raise NativeFullFallback(
                        f"Dense frame ({total_raw} B) exceeds receiver_gpu_budget_bytes "
                        f"({self.config.receiver_gpu_budget_bytes} B)"
                    )
                directory, raw = encode(
                    weights,
                    max_bytes=self.config.staging_budget_bytes,
                    atomic=is_atomic,
                    dense_max_bytes=self.config.receiver_gpu_budget_bytes,
                )
                if is_verify:
                    directory["verify"] = True
                ready = bucket.offer(directory, raw)
                if ready is not None:
                    emit_frame(ready[0], ready[1], is_verify=bool(ready[0].get("verify", False)))
                return None
            except BaseException as exc:
                return exc

        def flush_bucket() -> BaseException | None:
            if rank != 0:
                return None
            try:
                tail = bucket.finish()
                if tail is not None:
                    emit_frame(tail[0], tail[1], is_verify=bool(tail[0].get("verify", False)))
                return None
            except BaseException as exc:
                return exc

        try:
            # 4. Begin publication on receivers.
            begin_err: list[str | None] = [None]
            if rank == 0:
                try:
                    begin_payload: dict[str, Any] = {
                        "version": version,
                        "seed": seed,
                        "base": self.acknowledged_version,
                        "verify": verify,
                    }
                    if adopt_native:
                        begin_payload["adopt_native_base"] = True
                        begin_payload["expected_schema_digest"] = schema_digest(
                            {
                                k: (list(s), str(dt).removeprefix("torch."))
                                for k, (s, dt) in self.sharded.schema.items()
                            }
                        )
                        begin_payload["expected_schema_count"] = len(self.sharded.schema)
                    futs = self._submit_rpc(endpoints, "begin", begin_payload, timeout_s=remaining_seconds(deadline))
                    self._await_rpc(futs, endpoints, op="begin", deadline=deadline)
                except Exception as exc:
                    begin_err[0] = f"{type(exc).__name__}: {exc}"
            dist.broadcast_object_list(begin_err, src=root, group=group)
            if begin_err[0] is not None:
                raise RuntimeError(f"Delta begin failed: {begin_err[0]}")

            # 5. Stream weights (seed FULL or steady sparse Delta), synchronizing
            # rank-0 send errors across all training ranks before each next collective.
            if seed:
                self.sharded.param_filter_override(active=False)
                try:
                    for hf_chunk in self.sharded.seed(live_shards, backup_done=backup_done):
                        send_err: BaseException | None = None
                        if rank == 0:
                            try:
                                for group_weights in self.sharded.dense_chunks(
                                    hf_chunk, max_bytes=self.config.staging_budget_bytes
                                ):
                                    send_err = offer_weights(group_weights)
                                    if send_err is not None:
                                        break
                            except BaseException as exc:
                                send_err = exc
                        self._sync_group_error(group, rank, send_err)
                    self._sync_group_error(group, rank, flush_bucket())
                finally:
                    self.sharded.param_filter_override(active=None)
                total_elems = sum(int(torch.Size(shape).numel()) for shape, _ in self.sharded.schema.values())
                changed_elems = total_elems
                self.sharded.prepare(group)
            else:
                self.sharded.prepare(group)
                assert self._acknowledged_shards is not None
                prev_inputs = CudaShardInputs(
                    self._acknowledged_shards,
                    device,
                    slot_bytes=min(self.config.bucket_bytes, self.config.gpu_budget_bytes // 8),
                    bank=self._acknowledged_bank,
                )
                try:
                    for delta_chunk in self.sharded.chunks(
                        live_shards,
                        prev_inputs,
                        metadata_group=group,
                        device=device,
                        max_round_bytes=min(self.config.bucket_bytes, self.config.staging_budget_bytes),
                        staging_budget_bytes=self.config.staging_budget_bytes,
                        gpu_budget_bytes=self.config.gpu_budget_bytes,
                        dense_budget_bytes=self.config.receiver_gpu_budget_bytes,
                    ):
                        send_err = offer_weights(delta_chunk)
                        self._sync_group_error(group, rank, send_err)
                    self._sync_group_error(group, rank, flush_bucket())
                finally:
                    if device.type == "cuda":
                        prev_inputs.join_prefetch(torch.cuda.current_stream(device))

                if verify:
                    # Wait for all Delta frames to finish installing, then replay native FULL for byte check.
                    drain_err: BaseException | None = None
                    if rank == 0:
                        try:
                            self._drain_inflight(deadline=deadline)
                        except BaseException as exc:
                            drain_err = exc
                    self._sync_group_error(group, rank, drain_err)
                    for hf_chunk in self.sharded.native_chunks(live_shards, backup_done=backup_done):
                        send_err = None
                        if rank == 0:
                            try:
                                for group_weights in self.sharded.dense_chunks(
                                    hf_chunk, verify=True, max_bytes=self.config.staging_budget_bytes
                                ):
                                    send_err = offer_weights(group_weights, is_verify=True)
                                    if send_err is not None:
                                        break
                            except BaseException as exc:
                                send_err = exc
                        self._sync_group_error(group, rank, send_err)
                    self._sync_group_error(group, rank, flush_bucket())

            # 6. Wait for D2H snapshot backup (agreed across all ranks) + final pipelined frame, then finalize.
            backup_err: BaseException | None = None
            try:
                backup.finish()
            except BaseException as exc:
                backup_err = exc
            self._sync_group_error(group, rank, backup_err)
            preserved = sorted(self.sharded.preserved_native_names()) if not seed else []
            fin_box: list[Any] = [None]
            if rank == 0:
                try:
                    self._drain_inflight(deadline=deadline)
                    fin_payload = {
                        "version": version,
                        "frames": frame_idx,
                        "schema_digest": schema_digest(
                            {
                                k: (list(s), str(dt).removeprefix("torch."))
                                for k, (s, dt) in self.sharded.schema.items()
                            }
                        ),
                        "schema_count": len(self.sharded.schema),
                        "preserve_names": preserved,
                    }
                    futs = self._submit_rpc(
                        endpoints,
                        "finalize",
                        fin_payload,
                        timeout_s=remaining_seconds(deadline),
                        weight_version=version,
                    )
                    fin_replies = self._await_rpc(futs, endpoints, op="finalize", deadline=deadline)
                    verified_bytes = sum(int(r.get("verified_bytes", 0)) for ep_r in fin_replies for r in ep_r)
                    fin_box[0] = (verified_bytes, None)
                except Exception as exc:
                    fin_box[0] = (0, f"{type(exc).__name__}: {exc}")
            dist.broadcast_object_list(fin_box, src=root, group=group)
            verified_bytes, fin_err = fin_box[0]
            if fin_err is not None:
                raise RuntimeError(f"Delta finalize failed: {fin_err}")

            # 7. Stage pending snapshot (committed only after outer publication() completes).
            self._pending_bank = backup.storage
            self._pending_shards = backup.targets
            self._pending_version = version
            self._pending_seed = seed

            elapsed = time.perf_counter() - started
            change_pct = (100.0 * changed_elems / total_elems) if total_elems else 0.0
            if rank == 0:
                logger.info(
                    "Delta weight sync summary: version=%s mode=%s frames=%d wire_bytes=%d "
                    "changed_elems=%d total_elems=%d change_pct=%.4f%% sync_s=%.4f verified_bytes=%d",
                    version,
                    mode,
                    frame_idx,
                    wire_bytes,
                    changed_elems,
                    total_elems,
                    change_pct,
                    elapsed,
                    verified_bytes,
                )
            return {
                "version": version,
                "mode": mode,
                "full": seed,
                "frames": frame_idx,
                "wire_bytes": wire_bytes,
                "changed_elems": changed_elems,
                "total_elems": total_elems,
                "change_pct": change_pct,
                "sync_s": elapsed,
                "verified_bytes": verified_bytes,
            }
        except BaseException:
            try:
                backup.finish()
            except Exception:
                logger.warning("Host snapshot finish failed during delta error cleanup", exc_info=True)
            if rank == 0:
                self._inflight_frame = None
                self._abort_or_close_group(abort=True)
                self._retire_receivers_best_effort(endpoints, timeout_s=5.0)
            self._abort_pending()
            raise
