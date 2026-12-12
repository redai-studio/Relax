# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Mooncake-TENT in-place seed weight cloning for SGLang scale-out replicas.

Build & Runtime Availability Notes:
- Standard PyPI ``mooncake-transfer-engine-cuda13==0.3.13`` wheels in the base
  SGLang v0.5.21 image are built with ``USE_TENT=OFF`` and do not ship the
  top-level ``tent`` Python binding. When ``import tent`` raises ``ImportError``,
  this loader reports ``TentSeedSyncPhase.PRE_WRITE`` with
  ``all_terminated_confirmed=True`` so ``RolloutManager`` falls back cleanly to
  NCCL before any target weight mutation occurs.
- Standard CUDA training images build ``kvcache-ai/Mooncake`` (pinned at
  community commit ``df4fa10146799029ee4bbc30a12eb7dac7e82afb``) with
  ``USE_TENT=ON`` via ``docker/scripts/build_mooncake_tent.py`` and install the
  resulting ``mooncake_tent`` wheel into the Python environment.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable, Sequence
from functools import wraps
from typing import Any

import torch
import torch.distributed as dist

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

TENT_SEED_SYNC_LOADER = "relax.backends.sglang.tent_seed_sync.tent_seed_sync_loader"
_MAX_MR_CHUNK_BYTES = 8 * 1024**3
_MAX_COALESCED_SPAN_BYTES = 512 * 1024**2
_SUBMIT_CHUNK_SIZE = 256


class TentSeedSyncPhase:
    """Lifecycle phases for TENT seed synchronization failure
    classification."""

    LAYOUT_MISMATCH = "layout_mismatch"
    PRE_WRITE = "pre_write"
    IN_FLIGHT_TERMINATED = "in_flight_terminated"
    IN_FLIGHT_UNCERTAIN = "in_flight_uncertain"
    COMPLETED = "completed"


def is_pure_fully_async_rollout(args: Any) -> bool:
    """Return True only for pure Fully Async rollout (excluding Hybrid and
    Colocate).

    ``--hybrid`` normalizes ``args.fully_async = True``, so checking
    ``args.fully_async`` alone would inadvertently include Hybrid mode.
    External rollout engines (``args.rollout_external``) are also excluded.
    """
    if args is None:
        return False
    if bool(getattr(args, "hybrid", False)) or bool(getattr(args, "colocate", False)):
        return False
    if bool(getattr(args, "rollout_external", False)):
        return False
    return bool(getattr(args, "fully_async", False))


def resolve_scale_weight_sync_backend(args: Any = None) -> str:
    """Resolve the effective scale-out weight-sync backend ('tent', 'auto', or
    'nccl').

    PR 1 scope covers only single-node-per-replica pure Fully Async rollout
    replicas without trainable MTP draft models (``--enable-mtp-training``).
    Hybrid, Colocate, external SGLang engines, multi-node single-replica TP
    topologies, or trainable draft configurations always resolve to ``'nccl'``.
    """
    raw = getattr(Envs, "RELAX_SCALE_WEIGHT_SYNC_BACKEND", "auto")
    backend = str(raw).strip().lower()
    if backend not in ("auto", "tent", "nccl"):
        backend = "auto"
    if backend == "nccl":
        return "nccl"
    if args is not None:
        if bool(getattr(args, "enable_mtp_training", False)):
            return "nccl"
        if int(getattr(args, "sglang_pp_size", 1) or 1) > 1:
            return "nccl"
        num_gpus_per_engine = int(getattr(args, "rollout_num_gpus_per_engine", 1) or 1)
        num_gpus_per_node = int(getattr(args, "num_gpus_per_node", 8) or 8)
        if num_gpus_per_engine > num_gpus_per_node:
            return "nccl"
        if not is_pure_fully_async_rollout(args):
            return "nccl"
    return backend


def is_tent_seed_sync_enabled(args: Any = None) -> bool:
    """Return True when TENT seed weight cloning is enabled for ``args``."""
    return resolve_scale_weight_sync_backend(args) in ("auto", "tent")


def named_model_tensors(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Return deterministic name -> parameter mapping for in-place weight
    sync."""
    return dict(model.named_parameters())


def compute_layout_digest(tensors: dict[str, torch.Tensor], tp_rank: int, tp_size: int) -> str:
    """Compute a rank-specific SHA-256 digest of parameter names, shapes,
    strides, contiguity, and dtypes."""
    hasher = hashlib.sha256()
    hasher.update(f"tp={tp_rank}/{tp_size};count={len(tensors)};".encode("utf-8"))
    for name, tensor in tensors.items():
        hasher.update(
            f"{name}:{tuple(tensor.shape)}:{tuple(tensor.stride())}:{int(tensor.is_contiguous())}:{tensor.dtype};".encode(
                "utf-8"
            )
        )
    return hasher.hexdigest()[:16]


def get_cuda_malloc_segments(
    tensors: dict[str, torch.Tensor],
    max_chunk_bytes: int = _MAX_MR_CHUNK_BYTES,
    snapshot_provider: Callable[[], list[dict[str, Any]]] | None = None,
) -> list[tuple[int, int]]:
    """Extract underlying cudaMalloc segments covering all model tensors.

    CUDA IPC (NVLink) and RDMA memory registration require registering the
    physical cudaMalloc segment base and size rather than arbitrary sub-
    allocated tensor offsets. Falls back to per-tensor spans when no snapshot
    is available.
    """
    ptrs = {t.data_ptr() for t in tensors.values() if t.numel() > 0}
    if not ptrs:
        return []
    if snapshot_provider is not None:
        snapshot = snapshot_provider()
    elif torch.cuda.is_available() and any(t.is_cuda for t in tensors.values()):
        snapshot = torch.cuda.memory.memory_snapshot()
    else:
        snapshot = []

    segments: list[tuple[int, int]] = []
    covered: set[int] = set()
    for seg in snapshot:
        blocks = seg.get("blocks", [])
        matching = [
            int(b["address"])
            for b in blocks
            if b.get("state") == "active_allocated" and int(b.get("address", -1)) in ptrs
        ]
        if matching:
            addr = int(seg["address"])
            total_size = int(seg["total_size"])
            if 0 < total_size <= max_chunk_bytes:
                segments.append((addr, total_size))
                covered.update(matching)

    for tensor in tensors.values():
        if tensor.numel() > 0 and tensor.data_ptr() not in covered:
            segments.append((int(tensor.data_ptr()), int(tensor.numel() * tensor.element_size())))
    return sorted(set(segments))


def _find_segment_id(segments: list[tuple[int, int]], starts: list[int], ptr: int) -> int:
    idx = bisect.bisect_right(starts, ptr) - 1
    if idx >= 0 and segments[idx][0] <= ptr < segments[idx][0] + segments[idx][1]:
        return idx
    return -1


def coalesce_transfer_spans(
    src_ptrs: Sequence[int],
    dst_ptrs: Sequence[int],
    lengths: Sequence[int],
    src_segments: list[tuple[int, int]],
    dst_segments: list[tuple[int, int]],
    max_span_bytes: int = _MAX_COALESCED_SPAN_BYTES,
) -> tuple[list[int], list[int], list[int]]:
    """Coalesce contiguous (src, dst, len) triples bounded by cudaMalloc
    segment IDs.

    Two distinct cudaMalloc segments may happen to have adjacent virtual
    addresses, but they correspond to separate TENT Memory Regions (MRs). A
    single TENT Request must never cross an MR boundary on either endpoint.
    """
    if not src_ptrs:
        return [], [], []
    if not (len(src_ptrs) == len(dst_ptrs) == len(lengths)):
        raise ValueError("src_ptrs, dst_ptrs, and lengths must have identical lengths")

    src_starts = [s[0] for s in src_segments]
    dst_starts = [s[0] for s in dst_segments]
    triples = sorted(
        (
            int(s),
            int(d),
            int(length),
            _find_segment_id(src_segments, src_starts, int(s)),
            _find_segment_id(dst_segments, dst_starts, int(d)),
        )
        for s, d, length in zip(src_ptrs, dst_ptrs, lengths)
        if length > 0
    )
    if not triples:
        return [], [], []

    c_src = [triples[0][0]]
    c_dst = [triples[0][1]]
    c_len = [triples[0][2]]
    c_sseg = triples[0][3]
    c_dseg = triples[0][4]

    for s, d, length, sseg, dseg in triples[1:]:
        if (
            sseg >= 0
            and sseg == c_sseg
            and dseg >= 0
            and dseg == c_dseg
            and s == c_src[-1] + c_len[-1]
            and d == c_dst[-1] + c_len[-1]
            and (c_len[-1] + length) <= max_span_bytes
        ):
            c_len[-1] += length
        else:
            c_src.append(s)
            c_dst.append(d)
            c_len.append(length)
            c_sseg = sseg
            c_dseg = dseg
    return c_src, c_dst, c_len


def build_tent_config(hostname: str, transport_mode: str = "auto") -> tuple[dict[str, Any], str]:
    """Build Mooncake-TENT configuration dict and human-readable protocol
    label."""
    mode = (transport_mode or Envs.RELAX_SCALE_TENT_TRANSPORT or "auto").strip().lower()
    if mode not in ("auto", "rdma", "tcp", "nvlink"):
        raise ValueError(f"Unsupported TENT transport mode: {mode!r}")

    enable_nvlink = mode in ("auto", "nvlink")
    enable_rdma = mode in ("auto", "rdma", "nvlink")
    enable_tcp = mode in ("auto", "tcp")

    cfg = {
        "metadata_type": "p2p",
        "rpc_server_hostname": hostname,
        "rpc_server_port": 0,
        "log_level": "warning",
        "metrics": {"enabled": False},
        "transports": {
            "nvlink": {"enable": enable_nvlink},
            "rdma": {"enable": enable_rdma},
            "tcp": {"enable": enable_tcp},
            "hp_tcp": {"enable": False},
            "shm": {"enable": False},
            "mnnvl": {"enable": False},
            "gds": {"enable": False},
            "io_uring": {"enable": False},
        },
    }
    protocol = f"tent:{mode}(nvlink={enable_nvlink},rdma={enable_rdma},tcp={enable_tcp})"
    return cfg, protocol


def create_tent_engine(hostname: str, transport_mode: str = "auto") -> tuple[Any, str, str]:
    """Instantiate a Mooncake-TENT TransferEngine and return (engine,
    session_id, protocol).

    Requires a Mooncake build compiled with ``-DUSE_TENT=ON`` (e.g. ``kvcache-
    ai/Mooncake`` commit ``cb23c122918e7b83e58711f7e0c6097e4f10c07a``).
    """
    import tent

    cfg, protocol = build_tent_config(hostname, transport_mode=transport_mode)
    with tempfile.NamedTemporaryFile("w", prefix="relax-tent-seed-", suffix=".json", delete=False) as f:
        json.dump(cfg, f)
        cfg_path = f.name
    try:
        eng = tent.TransferEngine(cfg_path)
    finally:
        try:
            os.unlink(cfg_path)
        except OSError:
            pass
    if not eng.available():
        raise RuntimeError(f"TENT TransferEngine unavailable on {hostname} (mode={transport_mode})")
    session_id = f"{hostname}:{eng.get_rpc_server_port()}"
    return eng, session_id, protocol


def execute_tent_batch_transfer(
    eng: Any,
    opcode_name: str,
    peer_session_id: str,
    local_ptrs: Sequence[int],
    remote_ptrs: Sequence[int],
    lengths: Sequence[int],
    chunk_size: int = _SUBMIT_CHUNK_SIZE,
    timeout_s: float | None = 60.0,
) -> tuple[bool, bool, str]:
    """Submit and wait for a batched TENT transfer with a bounded polling
    deadline.

    Returns:
        (succeeded, terminated_confirmed, error_message)
        Because Mooncake's ``getTransferStatus`` aggregates ``FAILED`` over
        ``TIMEOUT`` within a batch and RDMA ``freeSubBatch`` defers slices with
        outstanding CQEs (``completions_owed > 0``) to ``orphan_slices_`` while
        returning ``Status::OK()``, a batch status other than ``COMPLETED``
        cannot prove all DMA writes have drained. ``terminated_confirmed`` is
        therefore True only when either no ``submit_transfer`` was invoked
        (pre-write failure) or every submitted batch reached ``COMPLETED`` and
        was cleanly freed via ``free_transfer_batch``.
    """
    import tent

    terminal_failure_states = (
        tent.TransferStatusEnum.FAILED,
        tent.TransferStatusEnum.CANCELED,
        tent.TransferStatusEnum.INVALID,
    )
    in_progress_states = tuple(
        s
        for name in ("INITIAL", "PENDING", "IN_PROGRESS", "RUNNING", "SUBMITTED")
        if (s := getattr(tent.TransferStatusEnum, name, None)) is not None
    )

    opcode = tent.OpCode.WRITE if opcode_name.upper() == "WRITE" else tent.OpCode.READ
    allocated_bids: list[int] = []
    submitted_bids: list[int] = []
    submit_attempted = False
    submit_error = ""
    try:
        handle = eng.open_segment(peer_session_id)
        for start in range(0, len(local_ptrs), chunk_size):
            end = start + chunk_size
            # Pass None (never "") for policy_name; "" looks up an empty-named policy and fails.
            reqs = [
                tent.Request(
                    opcode,
                    int(l_ptr),
                    handle,
                    int(r_ptr),
                    int(length),
                    tent.PRIO_HIGH,
                    tent.TransportType.UNSPEC,
                    None,
                    0,
                    tent.IntentType.WEIGHT_LOADING,
                )
                for l_ptr, r_ptr, length in zip(local_ptrs[start:end], remote_ptrs[start:end], lengths[start:end])
            ]
            bid = eng.allocate_transfer_batch(len(reqs))
            if not bid:
                raise RuntimeError("allocate_transfer_batch returned 0")
            allocated_bids.append(bid)
            submit_attempted = True
            eng.submit_transfer(bid, reqs)
            submitted_bids.append(bid)
    except Exception as exc:
        submit_error = f"{type(exc).__name__}: {exc}"

    all_submitted_completed = True
    all_completed = not submit_error
    first_error = submit_error
    deadline = time.monotonic() + float(timeout_s) if timeout_s is not None and float(timeout_s) > 0 else None

    # Poll EVERY submitted batch to a terminal state (or deadline) before freeing or returning.
    for bid in submitted_bids:
        try:
            while True:
                status = eng.get_transfer_status_overall(bid).state
                if status == tent.TransferStatusEnum.COMPLETED:
                    break
                if status == tent.TransferStatusEnum.TIMEOUT:
                    all_submitted_completed = False
                    all_completed = False
                    if not first_error:
                        first_error = f"TENT transfer batch {bid} timed out"
                    break
                if status in terminal_failure_states:
                    all_submitted_completed = False
                    all_completed = False
                    if not first_error:
                        first_error = f"TENT transfer batch {bid} failed with terminal status {status}"
                    break
                if status not in in_progress_states:
                    all_submitted_completed = False
                    all_completed = False
                    if not first_error:
                        first_error = f"TENT transfer batch {bid} returned unknown status {status}"
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    all_submitted_completed = False
                    all_completed = False
                    if not first_error:
                        first_error = f"TENT transfer batch {bid} polling timed out after {timeout_s}s"
                    break
                time.sleep(0.0005)
        except Exception as exc:
            all_submitted_completed = False
            all_completed = False
            if not first_error:
                first_error = f"{type(exc).__name__}: {exc}"

    all_freed_cleanly = True
    for bid in allocated_bids:
        try:
            rc = eng.free_transfer_batch(bid)
            if rc not in (None, 0):
                all_freed_cleanly = False
                all_completed = False
                if not first_error:
                    first_error = f"free_transfer_batch({bid}) returned non-zero status {rc}"
        except Exception as exc:
            all_freed_cleanly = False
            all_completed = False
            if not first_error:
                first_error = f"free_transfer_batch({bid}) failed: {type(exc).__name__}: {exc}"

    no_writes_submitted = not submit_attempted and len(submitted_bids) == 0
    terminated_confirmed = (no_writes_submitted and all_freed_cleanly) or (
        all_completed and all_submitted_completed and all_freed_cleanly
    )
    if not terminated_confirmed:
        all_completed = False
    return all_completed, terminated_confirmed, first_error


def _retire_state(model: torch.nn.Module, attr_name: str) -> bool:
    """Deregister local memory regions owned by ``attr_name`` on ``model``.

    Preserves ``attr_name`` on ``model`` if deregistration fails so a
    subsequent call cannot falsely report that the memory regions were retired.
    """
    state = getattr(model, attr_name, None)
    if state is None:
        return True
    eng = state.get("engine")
    segs = state.get("segments") or []
    ok = True
    if eng is not None and segs:
        try:
            rc = eng.unregister_local_memory_batch([s[0] for s in segs], [s[1] for s in segs])
            if isinstance(rc, int) and rc != 0:
                raise RuntimeError(f"unregister_local_memory_batch failed with rc={rc}")
        except Exception as exc:
            logger.warning(f"[ScaleOut][TENT] Failed to unregister memory regions ({attr_name}): {exc}")
            ok = False
    if ok:
        model.__dict__.pop(attr_name, None)
    return ok


def _run_rank_command(model: torch.nn.Module, command: dict[str, Any], tp_rank: int, tp_size: int) -> dict[str, Any]:
    """Execute one per-rank TENT seed sync command without raising across the
    TP barrier."""
    op = command.get("op")
    hostname = command.get("hostname") or "127.0.0.1"
    transport_mode = command.get("transport_mode", "auto")
    tensors = named_model_tensors(model)
    if op in ("export_seed", "prepare_target", "transfer_push"):
        non_contiguous = [name for name, t in tensors.items() if not t.is_contiguous()]
        if non_contiguous:
            return {
                "tp_rank": tp_rank,
                "ok": False,
                "phase": TentSeedSyncPhase.PRE_WRITE,
                "terminated_confirmed": True,
                "error": (
                    f"Non-contiguous model parameter(s) unsupported by TENT seed sync "
                    f"on tp_rank={tp_rank}: {non_contiguous[:5]}"
                ),
            }
    layout_digest = compute_layout_digest(tensors, tp_rank, tp_size)
    storage_ids = {name: t.untyped_storage()._cdata for name, t in tensors.items()}

    if op == "export_seed":
        state = getattr(model, "_relax_tent_seed_state", None)
        if state is not None and (
            state.get("layout_digest") != layout_digest
            or state.get("storage_ids") != storage_ids
            or state.get("transport_mode") != transport_mode
        ):
            _retire_state(model, "_relax_tent_seed_state")
            state = None
        if state is None:
            t0 = time.perf_counter()
            eng, sid, protocol = create_tent_engine(hostname, transport_mode=transport_mode)
            segs = get_cuda_malloc_segments(tensors)
            eng.register_local_memory_batch([s[0] for s in segs], [s[1] for s in segs])
            t_reg_ms = (time.perf_counter() - t0) * 1e3
            state = {
                "engine": eng,
                "session_id": sid,
                "protocol": protocol,
                "transport_mode": transport_mode,
                "layout_digest": layout_digest,
                "segments": segs,
                "storage_ids": storage_ids,
                "t_reg_ms": round(t_reg_ms, 2),
            }
            model._relax_tent_seed_state = state
        for peer_sid in command.get("warmup_peer_session_ids") or []:
            if peer_sid:
                try:
                    state["engine"].open_segment(peer_sid)
                except Exception as exc:
                    logger.debug(f"[ScaleOut][TENT] Out-of-lock open_segment warmup skipped for {peer_sid}: {exc}")
        return {
            "tp_rank": tp_rank,
            "ok": True,
            "phase": TentSeedSyncPhase.PRE_WRITE,
            "terminated_confirmed": True,
            "session_id": state["session_id"],
            "protocol": state["protocol"],
            "layout_digest": layout_digest,
            "segments": state["segments"],
            "ptrs": [int(t.data_ptr()) for t in tensors.values()],
            "lengths": [int(t.numel() * t.element_size()) for t in tensors.values()],
            "t_reg_ms": state["t_reg_ms"],
        }

    if op == "prepare_target":
        if not _retire_state(model, "_relax_tent_target_state"):
            return {
                "tp_rank": tp_rank,
                "ok": False,
                "phase": TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN,
                "terminated_confirmed": False,
                "error": f"Failed to retire previous target TENT memory regions on tp_rank={tp_rank}",
            }
        t0 = time.perf_counter()
        eng, sid, protocol = create_tent_engine(hostname, transport_mode=transport_mode)
        segs = get_cuda_malloc_segments(tensors)
        eng.register_local_memory_batch([s[0] for s in segs], [s[1] for s in segs])
        t_reg_ms = (time.perf_counter() - t0) * 1e3
        model._relax_tent_target_state = {
            "engine": eng,
            "session_id": sid,
            "protocol": protocol,
            "transport_mode": transport_mode,
            "layout_digest": layout_digest,
            "segments": segs,
            "storage_ids": storage_ids,
        }
        return {
            "tp_rank": tp_rank,
            "ok": True,
            "phase": TentSeedSyncPhase.PRE_WRITE,
            "terminated_confirmed": True,
            "session_id": sid,
            "protocol": protocol,
            "layout_digest": layout_digest,
            "segments": segs,
            "ptrs": [int(t.data_ptr()) for t in tensors.values()],
            "lengths": [int(t.numel() * t.element_size()) for t in tensors.values()],
            "t_reg_ms": round(t_reg_ms, 2),
        }

    if op == "transfer_push":
        state = getattr(model, "_relax_tent_seed_state", None)
        if state is None:
            return {
                "tp_rank": tp_rank,
                "ok": False,
                "phase": TentSeedSyncPhase.PRE_WRITE,
                "terminated_confirmed": True,
                "error": "Seed TENT state is not initialized",
            }
        peer = command["peer_rank_info"]
        if peer.get("layout_digest") != layout_digest or len(peer.get("ptrs", [])) != len(tensors):
            return {
                "tp_rank": tp_rank,
                "ok": False,
                "phase": TentSeedSyncPhase.LAYOUT_MISMATCH,
                "terminated_confirmed": True,
                "error": (
                    f"Layout mismatch on tp_rank={tp_rank}: seed={layout_digest} vs target={peer.get('layout_digest')}"
                ),
            }
        my_ptrs = [int(t.data_ptr()) for t in tensors.values()]
        my_lens = [int(t.numel() * t.element_size()) for t in tensors.values()]
        if peer.get("lengths") != my_lens:
            return {
                "tp_rank": tp_rank,
                "ok": False,
                "phase": TentSeedSyncPhase.LAYOUT_MISMATCH,
                "terminated_confirmed": True,
                "error": f"Parameter byte length mismatch on tp_rank={tp_rank}",
            }
        s_ptrs, d_ptrs, req_lens = coalesce_transfer_spans(
            my_ptrs, peer["ptrs"], my_lens, state["segments"], peer["segments"]
        )
        xfer_timeout_s = command.get("timeout_s", 60.0)
        t0 = time.perf_counter()
        ok, terminated, err = execute_tent_batch_transfer(
            state["engine"],
            "WRITE",
            peer["session_id"],
            s_ptrs,
            d_ptrs,
            req_lens,
            timeout_s=xfer_timeout_s,
        )
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception as exc:
                ok = False
                sync_msg = f"{type(exc).__name__}: {exc}"
                err = f"{err}; {sync_msg}" if err else sync_msg
        t_xfer_ms = (time.perf_counter() - t0) * 1e3
        if not ok:
            return {
                "tp_rank": tp_rank,
                "ok": False,
                "phase": (
                    TentSeedSyncPhase.IN_FLIGHT_TERMINATED if terminated else TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN
                ),
                "terminated_confirmed": terminated,
                "error": err,
                "t_transfer_ms": round(t_xfer_ms, 2),
            }
        return {
            "tp_rank": tp_rank,
            "ok": True,
            "phase": TentSeedSyncPhase.COMPLETED,
            "terminated_confirmed": True,
            "num_requests": len(s_ptrs),
            "t_transfer_ms": round(t_xfer_ms, 2),
        }

    if op == "finalize_target":
        has_target_state = getattr(model, "_relax_tent_target_state", None) is not None
        sync_ok = True
        sync_err = ""
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception as exc:
                sync_ok = False
                sync_err = f"{type(exc).__name__}: {exc}"
        dereg_ok = _retire_state(model, "_relax_tent_target_state") and sync_ok and has_target_state
        return {
            "tp_rank": tp_rank,
            "ok": dereg_ok,
            "phase": TentSeedSyncPhase.COMPLETED if dereg_ok else TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN,
            "terminated_confirmed": dereg_ok,
            "error": (
                ""
                if dereg_ok
                else (
                    sync_err
                    or (
                        f"Target TENT state missing before finalize on tp_rank={tp_rank}"
                        if not has_target_state
                        else f"Failed to deregister target TENT memory on tp_rank={tp_rank}"
                    )
                )
            ),
        }

    if op == "retire_target":
        dereg_ok = _retire_state(model, "_relax_tent_target_state")
        return {
            "tp_rank": tp_rank,
            "ok": dereg_ok,
            "phase": TentSeedSyncPhase.PRE_WRITE if dereg_ok else TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN,
            "terminated_confirmed": dereg_ok,
        }

    raise ValueError(f"Unsupported TENT seed sync op: {op!r}")


def aggregate_rank_results(gathered: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-TP-rank results into a single fail-closed collective
    response."""
    ordered = sorted(gathered, key=lambda item: int(item.get("tp_rank", 0)))
    failed_ranks = [int(r["tp_rank"]) for r in ordered if not r.get("ok", False)]
    all_ok = len(failed_ranks) == 0
    all_terminated = all(bool(r.get("terminated_confirmed", False)) for r in ordered)

    if all_ok:
        phase = ordered[0].get("phase", TentSeedSyncPhase.COMPLETED) if ordered else TentSeedSyncPhase.COMPLETED
    else:
        phases = {r.get("phase") for r in ordered if not r.get("ok", False)}
        if TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN in phases or not all_terminated:
            phase = TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN
        elif TentSeedSyncPhase.LAYOUT_MISMATCH in phases:
            phase = TentSeedSyncPhase.LAYOUT_MISMATCH
        elif TentSeedSyncPhase.IN_FLIGHT_TERMINATED in phases:
            phase = TentSeedSyncPhase.IN_FLIGHT_TERMINATED
        else:
            phase = TentSeedSyncPhase.PRE_WRITE

    errors = [f"rank {r['tp_rank']}: {r.get('error')}" for r in ordered if not r.get("ok", False) and r.get("error")]
    return {
        "success": all_ok,
        "phase": phase,
        "all_terminated_confirmed": all_terminated,
        "failed_ranks": failed_ranks,
        "error": "; ".join(errors),
        "ranks": ordered,
    }


def _install_runner_weight_updater_hook(runner_updater_type: type | None = None) -> None:
    """Wrap SGLang's WeightUpdater.update_weights_from_tensor so custom loader
    replies and failures return ``(reply['success'], json_reply)`` directly to
    ``SchedulerWeightUpdaterManager``."""
    if runner_updater_type is None:
        try:
            from sglang.srt.model_executor.model_runner_components.weight_updater import WeightUpdater

            runner_updater_type = WeightUpdater
        except ImportError:
            return

    original = getattr(runner_updater_type, "update_weights_from_tensor", None)
    if original is None or getattr(original, "_relax_tent_seed_sync_hooked", False):
        return

    @wraps(original)
    def wrapped_runner_update(self, named_tensors, load_format=None):
        success, message = original(self, named_tensors, load_format=load_format)
        if load_format == TENT_SEED_SYNC_LOADER:
            get_mdl = getattr(self, "get_model", None)
            model = get_mdl() if callable(get_mdl) else None
            reply = getattr(model, "_relax_tent_seed_sync_reply", None) if model is not None else None
            if isinstance(reply, dict):
                return bool(reply.get("success", False)), json.dumps(reply, separators=(",", ":"))
        return success, message

    wrapped_runner_update._relax_tent_seed_sync_hooked = True
    setattr(runner_updater_type, "update_weights_from_tensor", wrapped_runner_update)


def _is_readonly_tent_seed_request(obj: Any) -> bool:
    """Return True when ``obj`` is a read-only TENT seed command
    (``export_seed`` or ``transfer_push``) that does not mutate the seed's
    weights, version, or KV cache."""
    if getattr(obj, "load_format", None) != TENT_SEED_SYNC_LOADER:
        return False
    if getattr(obj, "weight_version", None) is not None or bool(getattr(obj, "flush_cache", False)):
        return False
    if bool(getattr(obj, "abort_all_requests", False)):
        return False
    payloads = getattr(obj, "serialized_named_tensors", None)
    if not isinstance(payloads, (list, tuple)) or not payloads:
        return False
    try:
        from sglang.srt.utils import MultiprocessingSerializer

        for item in payloads:
            marker = MultiprocessingSerializer.deserialize(item)
            if not isinstance(marker, (list, tuple)) or len(marker) != 1:
                return False
            cmd = json.loads(marker[0][0])
            if not isinstance(cmd, dict) or cmd.get("op") not in ("export_seed", "transfer_push"):
                return False
        return True
    except Exception:
        return False


class _NullAsyncLockContext:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


class _BypassWriterLockProxy:
    """Proxy for ``TokenizerManager.model_update_lock`` that turns
    ``writer_lock`` into a no-op async context manager for a single read-only
    TENT seed command while delegating all other attributes."""

    def __init__(self, underlying: Any) -> None:
        self._underlying = underlying
        self.writer_lock = _NullAsyncLockContext()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._underlying, name)


def _resolve_tokenizer_control_types(tokenizer_control_type: type | None = None) -> list[type]:
    if tokenizer_control_type is not None:
        return [tokenizer_control_type]
    resolved: list[type] = []
    for mod_name, cls_name in (
        ("sglang.srt.managers.tokenizer_control_mixin", "TokenizerControlMixin"),
        ("sglang.srt.managers.tokenizer_communicator_mixin", "TokenizerCommunicatorMixin"),
        ("sglang.srt.managers.tokenizer_manager", "TokenizerManager"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            cls = getattr(mod, cls_name, None)
            if isinstance(cls, type) and "update_weights_from_tensor" in cls.__dict__ and cls not in resolved:
                resolved.append(cls)
        except ImportError:
            continue
    return resolved


def _install_tokenizer_control_hook(tokenizer_control_type: type | None = None) -> None:
    """Wrap ``TokenizerControlMixin`` / ``TokenizerCommunicatorMixin``
    ``update_weights_from_tensor`` in the parent ``TokenizerManager`` process
    so read-only seed commands (``export_seed``, ``transfer_push``) dispatch
    directly to the scheduler without waiting on
    ``model_update_lock.writer_lock`` behind active generations, while
    preserving target-side write protection."""
    for target_cls in _resolve_tokenizer_control_types(tokenizer_control_type):
        original = getattr(target_cls, "update_weights_from_tensor", None)
        if original is None or getattr(original, "_relax_tent_seed_sync_hooked", False):
            continue

        @wraps(original)
        async def wrapped_tokenizer_update(self, obj, request=None, _orig=original):
            if not _is_readonly_tent_seed_request(obj):
                return await _orig(self, obj, request)

            orig_lock = getattr(self, "model_update_lock", None)
            if orig_lock is not None:
                self.model_update_lock = _BypassWriterLockProxy(orig_lock)
            try:
                return await _orig(self, obj, request)
            finally:
                if orig_lock is not None:
                    self.model_update_lock = orig_lock

        wrapped_tokenizer_update._relax_tent_seed_sync_hooked = True
        setattr(target_cls, "update_weights_from_tensor", wrapped_tokenizer_update)


def _run_and_aggregate_tp_flush_cache(
    manager: Any,
    recv_req: Any,
    reply: dict[str, Any],
) -> dict[str, Any]:
    """Run ``flush_cache_after_weight_update`` on this TP rank and aggregate
    all-rank flush status across ``manager.tp_cpu_group``."""
    recv_req.flush_cache = True
    flush_ok = True
    flush_err = ""
    try:
        manager.flush_cache_after_weight_update(recv_req)
    except Exception as exc:
        flush_ok = False
        flush_err = str(exc) or f"{type(exc).__name__}: cache flush failed"
    tp_cpu_group = getattr(manager, "tp_cpu_group", None)
    tp_rank = 0
    tp_size = 1
    if tp_cpu_group is not None and dist.is_initialized():
        try:
            tp_rank = dist.get_rank(group=tp_cpu_group)
            tp_size = dist.get_world_size(group=tp_cpu_group)
        except Exception:
            tp_rank, tp_size = 0, 1
    local_flush = {"tp_rank": tp_rank, "ok": flush_ok, "error": flush_err}
    if tp_size > 1 and tp_cpu_group is not None:
        flush_gathered: list[dict[str, Any]] = [None] * tp_size  # type: ignore[list-item]
        dist.all_gather_object(flush_gathered, local_flush, group=tp_cpu_group)
    else:
        flush_gathered = [local_flush]
    if all(bool(item and item.get("ok", False)) for item in flush_gathered):
        return reply
    ranks_by_id = {
        int(r.get("tp_rank", idx)): dict(r) for idx, r in enumerate(reply.get("ranks") or []) if isinstance(r, dict)
    }
    for item in flush_gathered:
        if not isinstance(item, dict) or item.get("ok", False):
            continue
        r_id = int(item.get("tp_rank", 0))
        entry = ranks_by_id.get(r_id, {"tp_rank": r_id})
        entry["ok"] = False
        entry["phase"] = TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN
        entry["terminated_confirmed"] = False
        entry["error"] = item.get("error") or "Cache flush failed after updating weights"
        ranks_by_id[r_id] = entry
    return aggregate_rank_results(list(ranks_by_id.values()))


def install_tent_seed_sync_hook(
    manager_type: type | None = None,
    runner_updater_type: type | None = None,
    tokenizer_control_type: type | None = None,
) -> None:
    """Wrap SGLang's WeightUpdater, SchedulerWeightUpdaterManager, and
    TokenizerControlMixin to propagate collective TENT replies and errors back
    to RolloutManager.

    Installed at scheduler process startup (before ``Scheduler`` binds
    ``self.weight_updater.update_weights_from_tensor`` into
    ``TypeBasedDispatcher``), and also hooks ``WeightUpdater`` and
    ``TokenizerControlMixin`` so that read-only seed commands bypass
    ``model_update_lock.writer_lock`` and target ``weight_version`` commits
    only after all TP ranks pass both the loader command and ``flush_cache``.
    """
    _install_runner_weight_updater_hook(runner_updater_type)
    _install_tokenizer_control_hook(tokenizer_control_type)

    if manager_type is None:
        try:
            from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager

            manager_type = SchedulerWeightUpdaterManager
        except ImportError:
            return

    original = getattr(manager_type, "update_weights_from_tensor", None)
    if original is None or getattr(original, "_relax_tent_seed_sync_hooked", False):
        return

    @wraps(original)
    def wrapped(self, recv_req):
        if getattr(recv_req, "load_format", None) != TENT_SEED_SYNC_LOADER:
            return original(self, recv_req)

        requested_version = getattr(recv_req, "weight_version", None)
        requested_flush = getattr(recv_req, "flush_cache", False)
        recv_req.weight_version = None
        recv_req.flush_cache = False
        has_session_attr = hasattr(self, "_session")
        prev_session = getattr(self, "_session", None)
        if has_session_attr and prev_session is None:
            selector_val = getattr(recv_req, "selector", "all") or "all"
            try:
                from sglang.srt.managers.scheduler_components.weight_updater import _WeightUpdateSession

                self._session = _WeightUpdateSession(selector=selector_val, loaded_weights=False)
            except Exception:
                self._session = SimpleNamespace(selector=selector_val, loaded_weights=False)
        try:
            result = original(self, recv_req)
            selector = getattr(self, "_select_runners", None)
            models = (
                [runner.weight_updater.get_model() for _, runner in selector("all")]
                if callable(selector)
                else [self.tp_worker.model_runner.model]
            )
            replies = [m.__dict__.pop("_relax_tent_seed_sync_reply", None) for m in models]
            replies = [r for r in replies if r is not None]
            reply = replies[-1] if replies else None
            if reply is None and isinstance(getattr(result, "message", None), str):
                try:
                    parsed, _ = json.JSONDecoder().raw_decode(result.message.strip())
                    if isinstance(parsed, dict) and "ranks" in parsed:
                        reply = parsed
                except Exception:
                    reply = None
            if isinstance(reply, dict):
                if bool(reply.get("success", False)) and requested_flush:
                    reply = _run_and_aggregate_tp_flush_cache(self, recv_req, reply)
                result.success = bool(reply.get("success", False))
                result.message = json.dumps(reply, separators=(",", ":"))
                if result.success and requested_version is not None:
                    recv_req.weight_version = requested_version
                    self.record_weight_version_after_update(requested_version)
            return result
        finally:
            if has_session_attr:
                self._session = prev_session
            recv_req.weight_version = requested_version
            recv_req.flush_cache = requested_flush

    wrapped._relax_tent_seed_sync_hooked = True
    setattr(manager_type, "update_weights_from_tensor", wrapped)


def run_scheduler_with_tent_seed_sync_hook(
    *args: Any,
    scheduler_entrypoint: Callable[..., Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Scheduler subprocess wrapper that installs TENT hooks before Scheduler
    binds request handlers into ``TypeBasedDispatcher``."""
    install_tent_seed_sync_hook()
    if scheduler_entrypoint is None:
        from sglang.srt.managers.scheduler import run_scheduler_process

        scheduler_entrypoint = run_scheduler_process
    return scheduler_entrypoint(*args, **kwargs)


def tent_seed_sync_loader(
    model: torch.nn.Module,
    weights: Sequence[tuple[str, torch.Tensor]],
    *,
    tp_rank: int | None = None,
    tp_size: int | None = None,
    tp_cpu_group: Any = None,
) -> dict[str, Any]:
    """Custom weight loader entrypoint executed on every SGLang TP rank.

    Catches all local exceptions prior to collective gathering so no single
    rank failure can strand peers at SGLang's ``tp_cpu_group`` barrier.
    """
    install_tent_seed_sync_hook()
    pp_size = 1
    if tp_rank is None or tp_size is None or (tp_cpu_group is None and (tp_size is None or tp_size > 1)):
        try:
            from sglang.srt.runtime_context import get_parallel

            parallel = get_parallel()
            pp_size = int(getattr(parallel, "pp_size", 1) or 1)
            if tp_rank is None:
                tp_rank = parallel.tp_rank
            if tp_size is None:
                tp_size = parallel.tp_size
            if tp_cpu_group is None and tp_size > 1:
                tp_cpu_group = parallel.tp_group.cpu_group
        except Exception:
            if dist.is_initialized():
                tp_cpu_group = dist.group.WORLD if tp_cpu_group is None else tp_cpu_group
                tp_rank = dist.get_rank(tp_cpu_group) if tp_rank is None else tp_rank
                tp_size = dist.get_world_size(tp_cpu_group) if tp_size is None else tp_size
            else:
                tp_rank = 0 if tp_rank is None else tp_rank
                tp_size = 1 if tp_size is None else tp_size

    local_result: dict[str, Any]
    op_name: str | None = None
    try:
        if len(weights) != 1:
            raise ValueError(f"Expected 1 control tensor, got {len(weights)}")
        command = json.loads(weights[0][0])
        if isinstance(command, dict):
            op_name = command.get("op")
        if pp_size > 1:
            raise RuntimeError(f"TENT seed sync requires pp_size == 1, got pp_size={pp_size}")
        local_result = _run_rank_command(model, command, tp_rank=tp_rank, tp_size=tp_size)
    except Exception as exc:
        # Once a write/finalize command is entered, any uncaught exception must
        # fail closed as IN_FLIGHT_UNCERTAIN rather than downgrading to PRE_WRITE.
        uncertain_op = op_name in ("transfer_push", "finalize_target", "retire_target")
        local_result = {
            "tp_rank": tp_rank,
            "ok": False,
            "phase": TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN if uncertain_op else TentSeedSyncPhase.PRE_WRITE,
            "terminated_confirmed": not uncertain_op,
            "error": f"{type(exc).__name__}: {exc}",
        }

    if tp_cpu_group is not None and tp_size > 1:
        gathered: list[dict[str, Any]] = [None] * tp_size  # type: ignore[list-item]
        dist.all_gather_object(gathered, local_result, group=tp_cpu_group)
    else:
        gathered = [local_result]

    reply = aggregate_rank_results(gathered)
    model._relax_tent_seed_sync_reply = reply
    return reply


def encode_tent_control_payload(per_rank_commands: Sequence[dict[str, Any]]) -> list[str]:
    """Serialize one ``[(json_command, empty_tensor)]`` list per TP rank for
    SGLang's custom ``update_weights_from_tensor`` loader path."""
    from sglang.srt.utils import MultiprocessingSerializer
    from torch.multiprocessing import reductions

    empty = torch.empty(0, dtype=torch.uint8)
    orig_reduce = getattr(reductions, "_reduce_tensor_original", None)
    cur_reduce = getattr(reductions, "reduce_tensor", None)
    needs_restore = orig_reduce is not None and cur_reduce is not orig_reduce
    if needs_restore:
        reductions.reduce_tensor = orig_reduce
        reductions.init_reductions()
    try:
        payloads: list[str] = []
        for cmd in per_rank_commands:
            encoded = json.dumps(cmd, separators=(",", ":"), sort_keys=True)
            marker = [(encoded, empty)]
            payloads.append(MultiprocessingSerializer.serialize(marker, output_str=True))
        return payloads
    finally:
        if needs_restore and cur_reduce is not None:
            reductions.reduce_tensor = cur_reduce
            reductions.init_reductions()


def decode_tent_control_response(
    response: dict[str, Any] | None,
    *,
    op: str = "",
    expected_tp_size: int | None = None,
) -> dict[str, Any]:
    """Parse the structured JSON reply from
    ``UpdateWeightsFromTensorReqOutput``.

    Handles SGLang v0.5.21 ``TokenizerControlMixin`` wrappers (such as
    ``FanOutCommunicator.merge_results`` joining with ``' | '`` and
    ``update_weights_from_tensor`` appending ``' Weight version updated to
    <ver>.'``). When a write/finalize operation lacks a valid per-rank receipt
    list, fails closed as ``IN_FLIGHT_UNCERTAIN``.
    """
    in_flight_op = op in ("transfer_push", "finalize_target", "retire_target")
    fallback_phase = TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN if in_flight_op else TentSeedSyncPhase.PRE_WRITE
    if not isinstance(response, dict):
        return {
            "success": False,
            "phase": fallback_phase,
            "all_terminated_confirmed": not in_flight_op,
            "failed_ranks": [],
            "error": f"Unexpected TENT control response: {response!r}",
            "ranks": [],
        }

    msg = response.get("message")
    parsed: dict[str, Any] | None = None
    if isinstance(msg, str):
        idx = msg.find("{")
        if idx >= 0:
            try:
                candidate, _ = json.JSONDecoder().raw_decode(msg, idx)
                if isinstance(candidate, dict) and "phase" in candidate:
                    parsed = candidate
            except ValueError:
                parsed = None
    elif "phase" in response and isinstance(response.get("ranks"), list):
        parsed = response

    if parsed is not None:
        ranks = parsed.get("ranks")
        has_valid_ranks = (
            isinstance(ranks, list)
            and len(ranks) > 0
            and all(isinstance(r, dict) and "tp_rank" in r for r in ranks)
            and (expected_tp_size is None or len(ranks) == expected_tp_size)
        )
        if has_valid_ranks:
            if not response.get("success", True) and parsed.get("success", False):
                parsed = dict(parsed)
                parsed["success"] = False
                if in_flight_op:
                    parsed["phase"] = TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN
                    parsed["all_terminated_confirmed"] = False
            return parsed

        if not in_flight_op and not parsed.get("success", False):
            return parsed

    return {
        "success": False,
        "phase": fallback_phase,
        "all_terminated_confirmed": not in_flight_op,
        "failed_ranks": (parsed.get("failed_ranks") or []) if isinstance(parsed, dict) else [],
        "error": (parsed.get("error") if isinstance(parsed, dict) else None)
        or str(msg or "Missing structured per-rank TENT receipt"),
        "ranks": [],
    }
