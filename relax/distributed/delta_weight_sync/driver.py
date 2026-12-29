# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Transaction driver for BF16 sharded delta weight synchronization."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import httpx
import torch
import torch.distributed as dist

from relax.utils.http_utils import _wrap_ipv6
from relax.utils.logging_utils import get_logger

from .auto_select import AutoSelectController
from .codec import DeltaWeight, WireBucket, encode, schema_digest
from .snapshot import CudaShardInputs, PinnedShardBank, ShardBackup, preallocate_spare_bank, shard_bank_layout
from .transport import GpuSyncGroup, remaining_seconds


if TYPE_CHECKING:
    from .config import DeltaSyncConfig


logger = get_logger(__name__)


class NativeFullFallback(RuntimeError):
    """Raised when runtime inference topology or NCCL env requires native FULL
    sync."""


@dataclass(frozen=True)
class EngineEndpoint:
    """HTTP control endpoint for one logical SGLang engine."""

    actor_id: str
    base_url: str
    tp_size: int
    headers: tuple[tuple[str, str], ...] = ()
    api_headers: tuple[tuple[str, str], ...] = ()

    @property
    def signature(self) -> tuple[str, str, int]:
        return (self.actor_id, self.base_url, self.tp_size)


def _normalize_cumem(val: str | None) -> str:
    return "0" if val in (None, "") else str(val).strip()


class _ControlReplyError(RuntimeError):
    """Raised when an inference engine returns an invalid or failed Delta
    control reply."""


def _parse_control_reply(body: Any, *, expected_op: str, expected_tp: int | None) -> list[dict[str, Any]]:
    if not isinstance(body, Mapping) or body.get("success") is False:
        detail = body.get("message") if isinstance(body, Mapping) else repr(body)
        raise _ControlReplyError(f"SGLang delta control {expected_op} failed: {detail}")
    raw_msg = body.get("message")
    if not isinstance(raw_msg, str) or not raw_msg:
        raise _ControlReplyError(f"SGLang delta control {expected_op} returned empty reply message")
    stripped = raw_msg.lstrip()
    parsed, end = json.JSONDecoder().raw_decode(stripped)
    tail = stripped[end:].strip()
    if tail and not (expected_op == "finalize" and re.fullmatch(r"Weight version updated to [^\s.]+\.", tail)):
        raise _ControlReplyError(f"Unexpected trailing data in delta control reply for {expected_op}: {tail!r}")
    if (
        not isinstance(parsed, Mapping)
        or parsed.get("op") != expected_op
        or not isinstance(parsed.get("replies"), list)
    ):
        raise _ControlReplyError(f"Unexpected delta control reply for {expected_op}: {parsed}")
    replies = parsed["replies"]
    if expected_tp is not None and len(replies) != expected_tp:
        raise _ControlReplyError(f"Delta control {expected_op} expected {expected_tp} TP replies, got {len(replies)}")
    return replies


def _http_get_server_info(client: httpx.Client, ep: EngineEndpoint, *, timeout_s: float) -> dict[str, Any]:
    hdrs = dict(ep.api_headers) if ep.api_headers else None
    resp = client.get(f"{ep.base_url.rstrip('/')}/server_info", headers=hdrs, timeout=timeout_s)
    resp.raise_for_status()
    return resp.json()


def _http_send_rpc(
    client: httpx.Client,
    ep: EngineEndpoint,
    serialized: str,
    *,
    timeout_s: float,
    weight_version: str | None = None,
) -> dict[str, Any]:
    from relax.backends.sglang.delta_weight_sync.delta_loader import DELTA_LOADER

    payload: dict[str, Any] = {
        "serialized_named_tensors": [serialized] * ep.tp_size,
        "load_format": DELTA_LOADER,
        "flush_cache": False,
    }
    if weight_version is not None:
        payload["weight_version"] = weight_version
    hdrs = dict(ep.headers) if ep.headers else None
    resp = client.post(
        f"{ep.base_url.rstrip('/')}/update_weights_from_tensor", json=payload, headers=hdrs, timeout=timeout_s
    )
    if resp.status_code == 400:
        try:
            body = resp.json()
        except ValueError:
            body = None
        if isinstance(body, Mapping) and "success" in body:
            return dict(body)
    resp.raise_for_status()
    return resp.json()


def _check_server_info(ep: EngineEndpoint, info: Any, delta_loader: str) -> str | None:
    if not isinstance(info, Mapping):
        return f"Inference engine {ep.actor_id} returned invalid /server_info payload"
    raw_loaders = info.get("custom_weight_loader")
    loaders = [raw_loaders] if isinstance(raw_loaders, str) else list(raw_loaders or ())
    if delta_loader not in loaders:
        return f"Inference engine {ep.actor_id} does not register Delta custom_weight_loader"
    for field, label in (
        ("speculative_algorithm", "speculative_algorithm"),
        ("quantization", "quantization"),
        ("enable_lora", "LoRA serving"),
    ):
        if info.get(field):
            return f"Inference engine {ep.actor_id} enables {label}={info.get(field)!r}"
    if info.get("dtype") not in (None, "auto", "bfloat16", "bf16"):
        return f"Inference engine {ep.actor_id} uses unsupported dtype={info.get('dtype')!r}"
    pp = int(info.get("pp_size", 1) or 1)
    dp = max(int(info.get("dp_size", 1) or 1), int(info.get("attn_dp_size", 1) or 1))
    if pp != 1 or dp != 1:
        return f"Unsupported inference parallelism on {ep.actor_id}: pp={pp} dp={dp}"
    return None


def _check_probe_replies(
    ep: EngineEndpoint,
    ep_replies: list[dict[str, Any]],
    *,
    transport: str,
    sender_cumem: str,
    sender_ch: tuple[str, str],
) -> str | None:
    if not ep_replies:
        return f"Inference engine {ep.actor_id} returned empty probe_env replies"
    for info in ep_replies:
        if info.get("pp_size", 1) != 1 or info.get("dp_size", 1) != 1:
            return f"Unsupported inference parallelism pp={info.get('pp_size')} dp={info.get('dp_size')}"
        if info.get("tp_size") != ep.tp_size:
            return f"Inference TP size mismatch: expected {ep.tp_size}, got {info.get('tp_size')}"
        reordered = (info.get("reordered_weight_layout") or "").strip()
        if reordered:
            return (
                f"Inference model uses in-place reordered weight layout ({reordered}) incompatible with sparse delta"
            )
        worker_cumem = _normalize_cumem(info.get("nccl_cumem_enable"))
        if transport != "gloo" and worker_cumem != sender_cumem:
            return f"NCCL_CUMEM_ENABLE mismatch: actor={sender_cumem!r} vs inference={worker_cumem!r}"
        worker_net = (info.get("nccl_net") or "").strip()
        if transport == "nccl_socket" and worker_net not in ("", "Socket"):
            return f"Inference worker has conflicting NCCL_NET={worker_net!r} for nccl_socket"
        w_ch = ((info.get("nccl_min_nchannels") or "").strip(), (info.get("nccl_max_nchannels") or "").strip())
        if transport != "gloo" and w_ch != sender_ch:
            return f"NCCL channel count mismatch: actor={sender_ch!r} vs inference={w_ch!r}"
    if len(ep_replies) != ep.tp_size:
        return f"Inference TP reply count mismatch for {ep.actor_id}: expected {ep.tp_size}, got {len(ep_replies)}"
    return None


def _rank0_broadcast_call(
    group: dist.ProcessGroup, root: int, rank: int, fn: Callable[[], Any], *, error_prefix: str
) -> Any:
    box: list[Any] = [None]
    if rank == 0:
        try:
            box[0] = (fn(), None)
        except Exception as exc:
            box[0] = (None, f"{type(exc).__name__}: {exc}")
    dist.broadcast_object_list(box, src=root, group=group)
    value, err = box[0]
    if err is not None:
        raise RuntimeError(f"{error_prefix}: {err}")
    return value


class ShardDeltaExporter:
    """Coordinate two-phase snapshots, sparse Bridge export, and in-process
    SGLang broadcast."""

    def __init__(self, source: Any, *, snapshot_budget_bytes: int, config: DeltaSyncConfig) -> None:
        self.sharded = source
        self.snapshot_budget_bytes = snapshot_budget_bytes
        self.config = config
        self._http_client: httpx.Client | None = None
        self._pool: ThreadPoolExecutor | None = None
        self._pool_workers: int = 0
        self.sync_group: GpuSyncGroup | None = None
        self._topology_sig: tuple[tuple[str, str, int], ...] | None = None
        self._endpoints: tuple[EngineEndpoint, ...] = ()
        self._observed_endpoints: tuple[EngineEndpoint, ...] = ()
        self._acknowledged_bank: PinnedShardBank | None = None
        self._acknowledged_shards: dict[str, torch.Tensor] | None = None
        self._spare_bank: PinnedShardBank | None = None
        self._spare_pool: ThreadPoolExecutor | None = None
        self._spare_future: tuple[tuple[int, ...], bool, Future[PinnedShardBank | None]] | None = None
        self._pending_bank: PinnedShardBank | None = None
        self._pending_shards: dict[str, torch.Tensor] | None = None
        self._pending_version: str | None = None
        self._pending_seed: bool = False
        self._pending_delivered: bool = False
        self.acknowledged_version: str | None = None
        self._committed_deltas: int = 0
        self._verify_delta_count: int = 0
        self._force_full: bool = True
        self.recipients_confirmed: bool = True
        self._inflight_frame: tuple[list[Future], list[EngineEndpoint]] | None = None
        self.auto_select = AutoSelectController(config)
        self._native_schema_accum: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
        self._adopt_native_base_version: str | None = None
        self._pending_adopt_native: bool = False
        self._pub_used_delta: bool = False
        self._pub_fallback_to_full: bool = False
        self._pub_started: float = 0.0

    def record_native_catalog(self, named_tensors: Sequence[tuple[str, torch.Tensor]]) -> None:
        """Accumulate HF parameter shapes/dtypes published via native FULL."""
        for name, tensor in named_tensors:
            self._native_schema_accum[str(name)] = (tuple(tensor.shape), tensor.dtype)

    def _release_snapshots(self) -> None:
        self._collect_spare_bank()
        if self._spare_pool is not None:
            self._spare_pool.shutdown(wait=True)
            self._spare_pool = None
        if hasattr(self.sharded, "clear_cache"):
            self.sharded.clear_cache()
        self._acknowledged_bank = self._spare_bank = self._pending_bank = None
        self._acknowledged_shards = self._pending_shards = self._pending_version = self.acknowledged_version = None
        self._pending_adopt_native = False
        self._adopt_native_base_version = None
        self._committed_deltas = self._verify_delta_count = 0
        self._force_full = True

    def on_topology_changed(self) -> None:
        # A rollback can replace the recipients and retry within the same publication.
        if self._pending_shards is not None:
            self._abort_pending()
        self._native_schema_accum.clear()
        self._adopt_native_base_version = None
        self.auto_select.on_topology_changed()

    def mark_permanent_fallback(self) -> None:
        """Lock permanently onto native FULL for the remainder of the run."""
        self._pub_used_delta = False
        self._pub_fallback_to_full = True
        self.auto_select.on_permanent_fallback()

    def mark_recipients_unconfirmed(self) -> None:
        """Record that recipient registration/publication did not confirm."""
        self.recipients_confirmed = False

    def _ensure_client(self, max_workers: int) -> tuple[httpx.Client, ThreadPoolExecutor]:
        needed = max(4, max_workers)
        if self._pool is None or needed > self._pool_workers:
            old_pool = self._pool
            self._pool = ThreadPoolExecutor(max_workers=needed, thread_name_prefix="relax-delta-rpc")
            self._pool_workers = needed
            if old_pool is not None:
                old_pool.shutdown(wait=True)
                if self._http_client is not None:
                    self._http_client.close()
                    self._http_client = None
        if self._http_client is None:
            limits = httpx.Limits(max_connections=max(16, needed * 2), max_keepalive_connections=max(8, needed))
            self._http_client = httpx.Client(trust_env=False, limits=limits)
        return self._http_client, self._pool

    def _submit_rpc(
        self,
        endpoints: Sequence[EngineEndpoint],
        op: str,
        payloads: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        *,
        timeout_s: float,
        weight_version: str | None = None,
    ) -> list[Future]:
        from sglang.srt.utils import MultiprocessingSerializer

        from relax.backends.sglang.delta_weight_sync.delta_loader import encode_command

        def _ser(p: Mapping[str, Any] | None) -> str:
            return MultiprocessingSerializer.serialize(encode_command(op, p), output_str=True)

        client, pool = self._ensure_client(len(endpoints))
        if isinstance(payloads, Sequence) and not isinstance(payloads, (str, bytes)):
            serialized_list = [_ser(p) for p in payloads]
        else:
            serialized_list = [_ser(payloads)] * len(endpoints)
        return [
            pool.submit(_http_send_rpc, client, ep, ser, timeout_s=timeout_s, weight_version=weight_version)
            for ep, ser in zip(endpoints, serialized_list, strict=True)
        ]

    def _await_rpc(
        self, futures: list[Future], endpoints: Sequence[EngineEndpoint], *, op: str, deadline: float
    ) -> list[list[dict[str, Any]]]:
        replies: list[list[dict[str, Any]]] = []
        first_err: Exception | None = None
        for fut, ep in zip(futures, endpoints, strict=True):
            try:
                body = fut.result(timeout=0) if fut.done() else fut.result(timeout=remaining_seconds(deadline))
                replies.append(_parse_control_reply(body, expected_op=op, expected_tp=ep.tp_size))
            except Exception as exc:
                first_err = first_err or exc
        if first_err is not None:
            raise first_err
        return replies

    def _abort_or_close_group(self, *, abort: bool, keep_on_error: bool = False, raise_on_error: bool = False) -> None:
        if self.sync_group is None:
            return
        group = self.sync_group
        if not keep_on_error and not raise_on_error:
            self.sync_group = self._topology_sig = None
        try:
            group.abort() if abort else group.close()
            if keep_on_error or raise_on_error:
                self.sync_group = self._topology_sig = None
        except Exception:
            if raise_on_error:
                raise
            logger.warning("Failed to %s delta sync group", "abort" if abort else "close", exc_info=True)

    def _drain_inflight(self, *, deadline: float) -> None:
        if self._inflight_frame is not None:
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
                    rpc_err = rpc_err or err
            if rpc_err is not None:
                raise rpc_err from exc
            raise
        if self.config.sender_pipeline:
            self._inflight_frame = (futures, list(endpoints))
        else:
            self._await_rpc(futures, endpoints, op="apply_frame", deadline=deadline)

    def _collect_probe_stage(
        self,
        endpoints: Sequence[EngineEndpoint],
        futures: Sequence[Future],
        *,
        deadline: float,
        parse_and_check: Callable[[EngineEndpoint, Any], tuple[Any, str | None]],
        unsupported_statuses: tuple[int, ...],
        rejected_sigs: set[tuple[str, str, int]],
        stage_label: str,
    ) -> tuple[list[Any], str | None]:
        """Collect per-endpoint probe futures, prioritizing real transport
        errors over unsupported-engine fallbacks."""
        results: list[Any] = []
        transport_err: BaseException | None = None
        unsupported: str | None = None
        for fut, ep in zip(futures, endpoints, strict=True):
            try:
                parsed, reason = parse_and_check(ep, fut.result(timeout=remaining_seconds(deadline)))
                if reason is not None:
                    rejected_sigs.add(ep.signature)
                    unsupported = unsupported or reason
                else:
                    results.append(parsed)
            except (_ControlReplyError, ValueError) as exc:
                if "Delta receiver control failed:" in str(exc):
                    transport_err = transport_err or exc
                else:
                    rejected_sigs.add(ep.signature)
                    unsupported = unsupported or f"Inference engine {ep.actor_id} failed {stage_label}: {exc}"
            except httpx.HTTPStatusError as exc:
                resp = exc.response
                if (
                    resp is not None
                    and resp.status_code in unsupported_statuses
                    and "Delta receiver control failed:" not in resp.text
                ):
                    rejected_sigs.add(ep.signature)
                    unsupported = unsupported or f"Inference engine {ep.actor_id} unsupported in {stage_label}: {exc}"
                else:
                    transport_err = transport_err or exc
            except BaseException as exc:
                transport_err = transport_err or exc
        if transport_err is not None:
            raise transport_err
        return results, unsupported

    def _connect_if_needed(
        self, endpoints: Sequence[EngineEndpoint], *, device: torch.device, deadline: float
    ) -> tuple[bool, str | None]:
        """Probe inference env and (re)build ``GpuSyncGroup`` on topology
        change."""
        sig = tuple(ep.signature for ep in endpoints)
        if self.sync_group is not None and self._topology_sig == sig and not self._force_full:
            return False, None
        current_sigs, rejected_sigs = set(sig), set()

        def _fallback(reason: str) -> tuple[bool, str]:
            keep = lambda ep: ep.signature in current_sigs and ep.signature not in rejected_sigs
            self._endpoints = tuple(ep for ep in self._endpoints if keep(ep))
            self._observed_endpoints = tuple(ep for ep in self._observed_endpoints if keep(ep))
            return False, reason

        from relax.backends.sglang.delta_weight_sync.delta_loader import DELTA_LOADER

        client, pool = self._ensure_client(len(endpoints))
        info_t = remaining_seconds(deadline)
        info_futs = [pool.submit(_http_get_server_info, client, ep, timeout_s=info_t) for ep in endpoints]
        _, info_err = self._collect_probe_stage(
            endpoints,
            info_futs,
            deadline=deadline,
            parse_and_check=lambda ep, info: (info, _check_server_info(ep, info, DELTA_LOADER)),
            unsupported_statuses=(404, 405),
            rejected_sigs=rejected_sigs,
            stage_label="/server_info",
        )
        if info_err is not None:
            return _fallback(info_err)

        probe_futs = self._submit_rpc(endpoints, "probe_env", {}, timeout_s=remaining_seconds(deadline))
        all_replies, probe_err = self._collect_probe_stage(
            endpoints,
            probe_futs,
            deadline=deadline,
            parse_and_check=lambda ep, body: (
                _parse_control_reply(body, expected_op="probe_env", expected_tp=None),
                None,
            ),
            unsupported_statuses=(400, 404, 405, 422),
            rejected_sigs=rejected_sigs,
            stage_label="probe_env",
        )
        if probe_err is not None:
            return _fallback(probe_err)

        sender_cumem = _normalize_cumem(os.environ.get("NCCL_CUMEM_ENABLE"))
        sender_net = (os.environ.get("NCCL_NET") or "").strip()
        min_ch = (os.environ.get("NCCL_MIN_NCHANNELS") or "").strip()
        max_ch = (os.environ.get("NCCL_MAX_NCHANNELS") or "").strip()
        if self.config.transport == "nccl_socket" and sender_net not in ("", "Socket"):
            return _fallback(f"Actor rank 0 has conflicting NCCL_NET={sender_net!r} for nccl_socket transport")
        for ep, ep_replies in zip(endpoints, all_replies, strict=True):
            reason = _check_probe_replies(
                ep, ep_replies, transport=self.config.transport, sender_cumem=sender_cumem, sender_ch=(min_ch, max_ch)
            )
            if reason is not None:
                return _fallback(reason)

        self._abort_or_close_group(abort=self._force_full and self.sync_group is not None)
        host = self._resolve_host()
        world_size = 1 + sum(ep.tp_size for ep in endpoints)
        # Bind before publishing the endpoint. Receivers cannot join until init_group is sent.
        store = dist.TCPStore(
            host,
            0,
            world_size=world_size,
            is_master=True,
            wait_for_workers=False,
            timeout=timedelta(seconds=remaining_seconds(deadline)),
            use_libuv=os.environ.get("USE_LIBUV", "1") == "1",
        )
        conn_base = {
            "init_method": f"tcp://{_wrap_ipv6(host)}:{store.port}",
            "world_size": world_size,
            "group_name": f"relax-delta-{uuid.uuid4().hex[:12]}",
            "transport": self.config.transport,
            "timeout_s": self.config.sync_timeout_s,
        }
        payloads, rank_offset = [], 1
        for ep in endpoints:
            payloads.append({**conn_base, "rank_offset": rank_offset})
            rank_offset += ep.tp_size
        init_futs = self._submit_rpc(endpoints, "init_group", payloads, timeout_s=remaining_seconds(deadline))
        try:
            self.sync_group = GpuSyncGroup(
                conn_base, rank=0, device=device, timeout_s=remaining_seconds(deadline), store=store
            )
            self._await_rpc(init_futs, endpoints, op="init_group", deadline=deadline)
        except BaseException:
            self._abort_or_close_group(abort=True)
            for fut in init_futs:
                try:
                    fut.result(timeout=5.0)
                except Exception:
                    pass
            raise
        self._topology_sig, self._endpoints = sig, tuple(endpoints)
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

    def _collect_spare_bank(
        self, expected_sizes: tuple[int, ...] | None = None, expected_pin: bool | None = None
    ) -> None:
        if self._spare_future is None:
            return
        sizes, pin_memory, fut = self._spare_future
        self._spare_future = None
        try:
            bank = fut.result()
        except Exception:
            logger.warning("Background host shard bank preallocation failed", exc_info=True)
            return
        if (
            bank is not None
            and self._spare_bank is None
            and (expected_sizes is None or sizes == expected_sizes)
            and (expected_pin is None or pin_memory == expected_pin)
        ):
            self._spare_bank = bank

    def _snapshot_shards(
        self, raw_shards: Mapping[str, torch.Tensor], *, frozen: set[str], device: torch.device
    ) -> tuple[ShardBackup, dict[str, torch.Tensor]]:
        trackable = [(name, tensor) for name, tensor in raw_shards.items() if name not in frozen]
        slabs, charged = shard_bank_layout(trackable, self.config.bucket_bytes)
        sizes, pin_mem = tuple(slab.capacity for slab in slabs), device.type == "cuda"
        self._collect_spare_bank(expected_sizes=sizes, expected_pin=pin_mem)
        if self._spare_bank is not None and (
            self._spare_bank.sizes != sizes or self._spare_bank.pin_memory != pin_mem
        ):
            self._spare_bank = None
        ack_bytes = self._acknowledged_bank.nbytes if self._acknowledged_bank is not None else 0
        budget = self.snapshot_budget_bytes
        if self._acknowledged_bank is None and 2 * charged > budget:
            raise NativeFullFallback(f"Double snapshot requirement (2 * {charged} B) exceeds host budget ({budget} B)")
        if ack_bytes + charged > budget:
            raise ValueError(f"Acknowledged ({ack_bytes} B) + pending ({charged} B) exceed host budget ({budget} B)")
        backup = ShardBackup(slabs, charged, self._spare_bank, budget)
        if backup.storage is self._spare_bank:
            self._spare_bank = None
        if self._spare_bank is None and self._acknowledged_bank is None and self._spare_future is None:
            if 2 * charged <= budget:
                if self._spare_pool is None:
                    self._spare_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="relax-delta-spare")
                fut = self._spare_pool.submit(preallocate_spare_bank, sizes, device, pin_memory=pin_mem)
                self._spare_future = (sizes, pin_mem, fut)
        return backup, dict(raw_shards)

    @contextmanager
    def publication(self, group: dist.ProcessGroup) -> Iterator[None]:
        """Outer two-phase commit boundary (wraps DCS sync + engine resume +
        router update)."""
        self._pending_delivered = False
        self.recipients_confirmed = True
        self._pub_used_delta = False
        self._pub_fallback_to_full = False
        self._pub_started = time.monotonic()
        try:
            yield
        except BaseException:
            self._abort_pending()
            self.auto_select.on_publication_aborted(used_delta=self._pub_used_delta)
            raise
        if self._pub_fallback_to_full:
            self._abort_pending()
            self.auto_select.on_permanent_fallback()
            return
        if not self._commit_or_abort(group):
            self.auto_select.on_publication_aborted(used_delta=self._pub_used_delta)
            return
        elapsed_s = time.monotonic() - self._pub_started
        decision = self.auto_select.on_publication_committed(elapsed_s, used_delta=self._pub_used_delta, group=group)
        if decision == "full":
            self._release_snapshots()

    def finish_delivery(self) -> None:
        self._pending_delivered = True

    def _abort_pending(self) -> None:
        if self._pending_bank is not None:
            if self._spare_bank is None:
                self._spare_bank = self._pending_bank
            self._pending_bank = None
        self._pending_shards = self._pending_version = None
        self._pending_adopt_native = self._pending_delivered = False
        self._force_full = True

    def _commit_or_abort(self, group: dist.ProcessGroup) -> bool:
        has_pending = self._pending_shards is not None
        local_ok = int(self.recipients_confirmed and (not has_pending or self._pending_delivered))
        flag = torch.tensor([local_ok], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
        if not bool(flag.item()):
            if has_pending:
                self._abort_pending()
            return False
        if not has_pending:
            return True
        if self._acknowledged_bank is not None and self._spare_bank is None:
            self._spare_bank = self._acknowledged_bank
        self._acknowledged_bank, self._acknowledged_shards = self._pending_bank, self._pending_shards
        self.acknowledged_version = self._pending_version
        self._adopt_native_base_version = self._pending_version if self._pending_adopt_native else None
        self._committed_deltas = 0 if self._pending_seed else self._committed_deltas + 1
        if not self._pending_seed:
            self._verify_delta_count += 1
        self._pending_bank = self._pending_shards = self._pending_version = None
        self._pending_adopt_native = self._pending_delivered = self._force_full = False
        return True

    @torch.no_grad()
    def capture_native_baseline(
        self,
        weights_getter: Callable[[], Mapping[str, torch.Tensor]],
        *,
        version: str,
        group: dist.ProcessGroup,
    ) -> None:
        """Stage a training-side baseline snapshot during PROBE_FULL so
        PROBE_DELTA can run sparse delta without re-seeding."""
        rank, world = dist.get_rank(group), dist.get_world_size(group)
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
        device = next(iter(raw_shards.values())).device
        backup: ShardBackup | None = None
        err: BaseException | None = None
        try:
            backup, _ = self._snapshot_shards(raw_shards, frozen=self.sharded.frozen_shards(), device=device)
            backup.finish()
        except BaseException as exc:
            err = exc
        self._sync_group_error(group, rank, err)
        assert backup is not None
        self._pending_bank, self._pending_shards = backup.storage, backup.targets
        self._pending_version, self._pending_seed, self._pending_adopt_native = version, True, True

    def enable_native_observation(self, endpoints: Sequence[EngineEndpoint], *, group: dist.ProcessGroup) -> None:
        """Probe `/server_info` and enable native catalog observation on
        verified receivers for `auto_select` SEED/PROBE_FULL steps."""
        rank = dist.get_rank(group)
        err: BaseException | None = None
        if rank == 0:
            try:
                if not endpoints:
                    raise NativeFullFallback("No healthy rollout endpoints available for delta native observation")
                active_sigs = {ep.signature for ep in endpoints}
                self._observed_endpoints = tuple(ep for ep in self._observed_endpoints if ep.signature in active_sigs)
                observed_sigs = {ep.signature for ep in self._observed_endpoints}
                pending = [ep for ep in endpoints if ep.signature not in observed_sigs]
                if pending:
                    from relax.backends.sglang.delta_weight_sync.delta_loader import DELTA_LOADER

                    deadline = time.monotonic() + self.config.sync_timeout_s
                    client, pool = self._ensure_client(len(pending))
                    info_t = remaining_seconds(deadline)
                    info_futs = [pool.submit(_http_get_server_info, client, ep, timeout_s=info_t) for ep in pending]
                    rejected_sigs: set[tuple[str, str, int]] = set()
                    _, info_err = self._collect_probe_stage(
                        pending,
                        info_futs,
                        deadline=deadline,
                        parse_and_check=lambda ep, info: (info, _check_server_info(ep, info, DELTA_LOADER)),
                        unsupported_statuses=(404, 405),
                        rejected_sigs=rejected_sigs,
                        stage_label="/server_info",
                    )
                    if info_err is not None:
                        raise NativeFullFallback(info_err)
                    obs_futs = self._submit_rpc(
                        pending, "observe_native", {"enabled": True}, timeout_s=remaining_seconds(deadline)
                    )
                    _, obs_err = self._collect_probe_stage(
                        pending,
                        obs_futs,
                        deadline=deadline,
                        parse_and_check=lambda ep, body: (
                            _parse_control_reply(body, expected_op="observe_native", expected_tp=None),
                            None,
                        ),
                        unsupported_statuses=(400, 404, 405, 422),
                        rejected_sigs=rejected_sigs,
                        stage_label="observe_native",
                    )
                    confirmed = [ep for ep in pending if ep.signature not in rejected_sigs]
                    self._observed_endpoints = tuple(
                        {ep.signature: ep for ep in (*self._observed_endpoints, *confirmed)}.values()
                    )
                    if obs_err is not None:
                        raise NativeFullFallback(obs_err)
            except BaseException as exc:
                err = exc
        self._sync_group_error(group, rank, err)

    def retire_in_pause_window(self, endpoints: Sequence[EngineEndpoint], *, group: dist.ProcessGroup) -> None:
        """Retire receivers and destroy GpuSyncGroup safely while rollout
        generation is paused."""
        self._release_snapshots()
        rank, root = dist.get_rank(group), dist.get_process_group_ranks(group)[0]
        if rank == 0:
            tracked_by_sig = {ep.signature: ep for ep in (*self._observed_endpoints, *self._endpoints)}
            if tracked_by_sig and endpoints:
                active_sigs = {ep.signature for ep in endpoints}
                targets = tuple(ep for sig, ep in tracked_by_sig.items() if sig in active_sigs)
            else:
                targets = tuple(tracked_by_sig.values())
            failed = self._retire_receivers_best_effort(targets, timeout_s=15.0) if targets else ()
            failed_sigs = {ep.signature for ep in failed}
            self._endpoints = tuple(ep for ep in self._endpoints if ep.signature in failed_sigs)
            self._observed_endpoints = tuple(ep for ep in self._observed_endpoints if ep.signature in failed_sigs)
            self._abort_or_close_group(abort=False, keep_on_error=True)
            self._close_http_resources()
        else:
            self._endpoints = ()
            self._observed_endpoints = ()
        still_pending = (
            [bool(self._endpoints) or bool(self._observed_endpoints) or self.sync_group is not None]
            if rank == 0
            else [False]
        )
        if dist.get_world_size(group) > 1:
            dist.broadcast_object_list(still_pending, src=root, group=group)
        self.auto_select.pending_retire = bool(still_pending[0])
        self._native_schema_accum.clear()

    def _retire_receivers_best_effort(
        self, endpoints: Sequence[EngineEndpoint], *, timeout_s: float = 10.0
    ) -> tuple[EngineEndpoint, ...]:
        if not endpoints:
            return ()
        deadline = time.monotonic() + timeout_s
        try:
            futs = self._submit_rpc(endpoints, "retire", {}, timeout_s=timeout_s)
        except Exception:
            logger.warning("Receiver retire RPC submission failed during cleanup", exc_info=True)
            return tuple(endpoints)
        failed: list[EngineEndpoint] = []
        for fut, ep in zip(futs, endpoints, strict=True):
            try:
                self._await_rpc([fut], [ep], op="retire", deadline=deadline)
            except Exception:
                failed.append(ep)
                logger.warning("Receiver retire RPC failed for %s during cleanup", ep.actor_id, exc_info=True)
        return tuple(failed)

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
        info = (isinstance(err, NativeFullFallback), f"rank {rank}: {type(err).__name__}: {err}") if err else None
        dist.all_gather_object(gathered, info, group=group)
        hard = [item[1] for item in gathered if item is not None and not item[0]]
        if hard:
            if err is not None and not isinstance(err, NativeFullFallback):
                raise err
            raise RuntimeError(f"Delta training peer failed: {'; '.join(hard)}")
        if err is not None:
            raise err
        raise NativeFullFallback("; ".join(item[1] for item in gathered if item is not None and item[0]))

    def _close_http_resources(self) -> None:
        if self._http_client is not None:
            self._http_client.close()
            self._http_client = None
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
            self._pool_workers = 0

    def disconnect(
        self,
        *,
        group: dist.ProcessGroup | None = None,
        retire_receivers: bool = True,
        active_endpoints: Sequence[EngineEndpoint] | None = None,
        raise_on_close_error: bool = False,
        permanent_fallback: bool = True,
    ) -> None:
        """Close delta communicator and free snapshot banks."""
        close_err: BaseException | None = None
        if permanent_fallback:
            self.mark_permanent_fallback()
        else:
            self._pub_used_delta = False
            self._pub_fallback_to_full = False
        self.auto_select.pending_retire = False
        if group is None or dist.get_rank(group) == 0:
            endpoints = tuple({ep.signature: ep for ep in (*self._observed_endpoints, *self._endpoints)}.values())
            self._endpoints = ()
            self._observed_endpoints = ()
            if active_endpoints is not None:
                active_sigs = {ep.signature for ep in active_endpoints}
                endpoints = tuple(ep for ep in endpoints if ep.signature in active_sigs)
            if retire_receivers and endpoints:
                self._retire_receivers_best_effort(endpoints, timeout_s=15.0)
            try:
                self._abort_or_close_group(abort=False, raise_on_error=raise_on_close_error)
            except BaseException as exc:
                close_err = exc
            self._close_http_resources()
        else:
            self._endpoints = ()
        self._release_snapshots()
        if close_err is not None:
            raise close_err

    @torch.no_grad()
    def synchronize(
        self,
        weights_getter: Callable[[], Mapping[str, torch.Tensor]],
        *,
        endpoints: Sequence[EngineEndpoint],
        version: str,
        group: dist.ProcessGroup,
    ) -> dict[str, Any]:
        """Execute one seed or steady delta synchronization across all training
        and inference ranks."""
        started = time.perf_counter()
        self._pub_used_delta = True
        rank, root = dist.get_rank(group), dist.get_process_group_ranks(group)[0]
        deadline = time.monotonic() + self.config.sync_timeout_s

        def sync_call(fn: Callable[[], Any], *, rank0_only: bool = False) -> None:
            err: BaseException | None = None
            if not rank0_only or rank == 0:
                try:
                    fn()
                except BaseException as exc:
                    err = exc
            self._sync_group_error(group, rank, err)

        # 1. Probe inference environment and establish GpuSyncGroup if needed.
        raw_shards = weights_getter()
        device = next(iter(raw_shards.values())).device
        try:
            reconnected, fallback = _rank0_broadcast_call(
                group,
                root,
                rank,
                lambda: self._connect_if_needed(endpoints, device=device, deadline=deadline),
                error_prefix="Delta transport setup failed",
            )
        except RuntimeError:
            self._force_full = True
            raise
        if fallback is not None:
            raise NativeFullFallback(fallback)

        # 2. Decide publication mode identically on every training rank.
        cfg = self.config
        anchor_due = cfg.anchor_interval > 0 and (self._committed_deltas + 1) % cfg.anchor_interval == 0
        can_adopt = (
            self._adopt_native_base_version is not None
            and self._adopt_native_base_version == self.acknowledged_version
            and self._acknowledged_shards is not None
            and bool(self.sharded.schema)
            and not self._force_full
            and not cfg.full_only
            and not anchor_due
        )
        need_seed = (
            self.acknowledged_version is None
            or self._acknowledged_shards is None
            or reconnected
            or self._force_full
            or cfg.full_only
            or anchor_due
        )
        need_verify = cfg.verify_every > 0 and (self._verify_delta_count + 1) % cfg.verify_every == 0
        mode_box: list[tuple[str, bool]] = (
            [
                ("delta", True)
                if can_adopt
                else (("seed", False) if need_seed else (("delta_verify", False) if need_verify else ("delta", False)))
            ]
            if rank == 0
            else [("", False)]
        )
        dist.broadcast_object_list(mode_box, src=root, group=group)
        mode, adopt_native = mode_box[0]
        seed, verify = mode == "seed", mode == "delta_verify"

        # 3. Start async host snapshot backup (coordinated across training ranks).
        backup: ShardBackup | None = None
        live_shards: dict[str, torch.Tensor] = {}

        def _do_snapshot() -> None:
            nonlocal backup, live_shards
            backup, live_shards = self._snapshot_shards(raw_shards, frozen=self.sharded.frozen_shards(), device=device)

        try:
            sync_call(_do_snapshot)
        except BaseException:
            if backup is not None:
                backup.finish()
            self._abort_pending()
            raise
        assert backup is not None
        backup_done = backup.done_event

        frame_idx = wire_bytes = changed_elems = ple_full_elems = 0
        total_elems = sum(int(torch.Size(s).numel()) for s, _ in self.sharded.schema.values())
        bucket = WireBucket(
            cfg.staging_budget_bytes,
            coalesce=cfg.coalesce_delta_frames and not seed,
            workspace_budget_bytes=cfg.receiver_gpu_budget_bytes - cfg.staging_budget_bytes,
            dense_limit=cfg.receiver_gpu_budget_bytes,
        )

        def emit_ready(ready: tuple[dict[str, Any], torch.Tensor] | None) -> None:
            nonlocal frame_idx, wire_bytes
            if ready is None or rank != 0:
                return
            directory, raw = ready
            self._broadcast_and_send_frame(
                endpoints,
                version=version,
                frame_idx=frame_idx,
                directory=directory,
                raw=raw,
                seed=seed,
                verify=bool(directory.get("verify", False)),
                deadline=deadline,
            )
            frame_idx += 1
            wire_bytes += int(raw.numel())

        def offer_weights(weights: list[DeltaWeight], *, is_verify: bool = False) -> None:
            nonlocal changed_elems, ple_full_elems
            if rank != 0 or not weights:
                return
            if not is_verify:
                for w in weights:
                    if w.always_full:
                        ple_full_elems += int(w.values.numel())
                    elif not seed:
                        changed_elems += int(w.values.numel())
            total_raw = sum(w.values.numel() * w.dtype.itemsize for w in weights)
            is_atomic = any(w.atomic for w in weights)
            required_bytes = (2 * total_raw) if is_atomic else total_raw
            if all(w.full for w in weights) and required_bytes > cfg.receiver_gpu_budget_bytes:
                raise NativeFullFallback(
                    f"Dense {'atomic ' if is_atomic else ''}frame peak ({required_bytes} B) "
                    f"exceeds receiver_gpu_budget_bytes ({cfg.receiver_gpu_budget_bytes} B)"
                )
            directory, raw = encode(
                weights,
                max_bytes=cfg.staging_budget_bytes,
                atomic=any(w.atomic for w in weights),
                dense_max_bytes=cfg.receiver_gpu_budget_bytes,
            )
            if is_verify:
                directory["verify"] = True
            try:
                ready = bucket.offer(directory, raw)
            except ValueError as exc:
                if "receiver workspace budget" in str(exc):
                    raise NativeFullFallback(str(exc)) from exc
                raise
            emit_ready(ready)

        def stream_dense_chunks(chunks: Iterable[Any], *, is_verify: bool = False) -> None:
            for hf_chunk in chunks:

                def _send_chunk(c=hf_chunk) -> None:
                    for gw in self.sharded.dense_chunks(c, verify=is_verify, max_bytes=cfg.staging_budget_bytes):
                        offer_weights(gw, is_verify=is_verify)

                sync_call(_send_chunk, rank0_only=True)
                del hf_chunk
            sync_call(lambda: emit_ready(bucket.finish()), rank0_only=True)

        def stream_ple(*, is_verify: bool, record_schema: bool) -> None:
            if not getattr(self.sharded, "ple_exports", None):
                return
            with closing(
                self.sharded.stream_trainable_ple(
                    live_shards,
                    metadata_group=group,
                    device=device,
                    max_bytes=min(cfg.bucket_bytes, cfg.staging_budget_bytes),
                    verify=is_verify,
                    record_schema=record_schema,
                )
            ) as ple_stream:
                for ple_chunk in ple_stream:
                    sync_call(lambda c=ple_chunk: offer_weights(c, is_verify=is_verify), rank0_only=True)
                    del ple_chunk
            sync_call(lambda: emit_ready(bucket.finish()), rank0_only=True)

        try:
            # 4. Begin publication on receivers.
            begin_payload: dict[str, Any] = {
                "version": version,
                "seed": seed,
                "base": self.acknowledged_version,
                "verify": verify,
            }
            if adopt_native:
                digest_map = {
                    k: (list(s), str(dt).removeprefix("torch.")) for k, (s, dt) in self.sharded.schema.items()
                }
                begin_payload["adopt_native_base"] = True
                begin_payload["expected_schema_digest"] = schema_digest(digest_map)
                begin_payload["expected_schema_count"] = len(self.sharded.schema)
            _rank0_broadcast_call(
                group,
                root,
                rank,
                lambda: self._await_rpc(
                    self._submit_rpc(endpoints, "begin", begin_payload, timeout_s=remaining_seconds(deadline)),
                    endpoints,
                    op="begin",
                    deadline=deadline,
                ),
                error_prefix="Delta begin failed",
            )

            # 5. Stream weights (seed FULL or steady sparse Delta).
            if seed:
                if hasattr(self.sharded, "ensure_trainable_ple_exports"):
                    self.sharded.ensure_trainable_ple_exports(group)
                self.sharded.param_filter_override(active=False)
                try:
                    stream_dense_chunks(self.sharded.seed(live_shards, backup_done=backup_done))
                    stream_ple(is_verify=False, record_schema=True)
                finally:
                    self.sharded.param_filter_override(active=None)
                total_elems = sum(int(torch.Size(s).numel()) for s, _ in self.sharded.schema.values())
                changed_elems = max(0, total_elems - ple_full_elems)
                self.sharded.prepare(group)
            else:
                self.sharded.prepare(group)
                assert self._acknowledged_shards is not None
                prev_inputs = CudaShardInputs(
                    self._acknowledged_shards,
                    device,
                    slot_bytes=min(cfg.bucket_bytes, cfg.gpu_budget_bytes // 8),
                    bank=self._acknowledged_bank,
                )
                try:
                    with closing(
                        self.sharded.chunks(
                            live_shards,
                            prev_inputs,
                            metadata_group=group,
                            device=device,
                            max_round_bytes=min(cfg.bucket_bytes, cfg.staging_budget_bytes),
                            staging_budget_bytes=cfg.staging_budget_bytes,
                            dense_budget_bytes=cfg.receiver_gpu_budget_bytes,
                        )
                    ) as delta_stream:
                        for delta_chunk in delta_stream:
                            sync_call(lambda c=delta_chunk: offer_weights(c), rank0_only=True)
                            del delta_chunk
                    sync_call(lambda: emit_ready(bucket.finish()), rank0_only=True)
                finally:
                    if device.type == "cuda":
                        prev_inputs.join_prefetch(torch.cuda.current_stream(device))
                if verify:
                    sync_call(lambda: self._drain_inflight(deadline=deadline), rank0_only=True)
                    stream_dense_chunks(
                        self.sharded.native_chunks(live_shards, backup_done=backup_done), is_verify=True
                    )
                    stream_ple(is_verify=True, record_schema=False)

            # 6. Wait for D2H snapshot backup + final pipelined frame, then finalize.
            sync_call(backup.finish)
            preserved = sorted(self.sharded.preserved_native_names()) if not seed else []

            def _do_finalize() -> int:
                self._drain_inflight(deadline=deadline)
                digest_map = {
                    k: (list(s), str(dt).removeprefix("torch.")) for k, (s, dt) in self.sharded.schema.items()
                }
                fin_payload = {
                    "version": version,
                    "frames": frame_idx,
                    "schema_digest": schema_digest(digest_map),
                    "schema_count": len(self.sharded.schema),
                }
                futs = self._submit_rpc(
                    endpoints, "finalize", fin_payload, timeout_s=remaining_seconds(deadline), weight_version=version
                )
                fin_replies = self._await_rpc(futs, endpoints, op="finalize", deadline=deadline)
                return sum(int(r.get("verified_bytes", 0)) for ep_r in fin_replies for r in ep_r)

            verified_bytes = _rank0_broadcast_call(
                group, root, rank, _do_finalize, error_prefix="Delta finalize failed"
            )

            # 7. Stage pending snapshot (committed only after outer publication() completes).
            self._pending_bank, self._pending_shards = backup.storage, backup.targets
            self._pending_version, self._pending_seed = version, seed
            elapsed = time.perf_counter() - started
            frozen_elems = (
                sum(int(torch.Size(self.sharded.schema[n][0]).numel()) for n in preserved if n in self.sharded.schema)
                if not seed
                else 0
            )
            tracked = max(0, total_elems - frozen_elems - ple_full_elems)
            change_pct = (100.0 * changed_elems / tracked) if tracked else 0.0
            summary = {
                "version": version,
                "mode": mode,
                "full": seed,
                "frames": frame_idx,
                "wire_bytes": wire_bytes,
                "changed_elems": changed_elems,
                "ple_full_elems": ple_full_elems,
                "total_elems": total_elems,
                "change_pct": change_pct,
                "sync_s": elapsed,
                "verified_bytes": verified_bytes,
            }
            if rank == 0:
                logger.info("Delta weight sync summary: %s", summary)
            return summary
        except BaseException as exc:
            if isinstance(exc, NativeFullFallback):
                try:
                    sync_call(lambda: self._drain_inflight(deadline=deadline), rank0_only=True)
                except BaseException as synced_err:
                    exc = synced_err
            try:
                backup.finish()
            except Exception:
                logger.warning("Host snapshot finish failed during delta error cleanup", exc_info=True)
            if rank == 0:
                self._inflight_frame = None
                if not isinstance(exc, NativeFullFallback):
                    self._abort_or_close_group(abort=True)
                    failed_retire = self._retire_receivers_best_effort(endpoints, timeout_s=5.0)
                    self._endpoints = failed_retire
                    retired_sigs = {ep.signature for ep in endpoints} - {ep.signature for ep in failed_retire}
                    self._observed_endpoints = tuple(
                        ep for ep in self._observed_endpoints if ep.signature not in retired_sigs
                    )
            self._abort_pending()
            raise exc
        finally:
            if hasattr(self.sharded, "clear_cache"):
                self.sharded.clear_cache()
