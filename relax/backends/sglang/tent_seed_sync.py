# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Mooncake-TENT in-place seed weight cloning for SGLang scale-out replicas."""

from __future__ import annotations

import bisect
import contextvars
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

from relax.backends.sglang.native_expert_layout import expert_location_fingerprint, is_eplb_dynamic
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
    """Return True only for pure Fully Async local rollout (excluding Hybrid,
    Colocate, and external engines)."""
    if args is None:
        return False
    if bool(getattr(args, "hybrid", False)) or bool(getattr(args, "colocate", False)):
        return False
    if bool(getattr(args, "rollout_external", False)):
        return False
    return bool(getattr(args, "fully_async", False))


def resolve_scale_weight_sync_backend(args: Any = None) -> str:
    """Resolve the effective scale-out weight-sync backend ('tent', 'auto', or
    'nccl')."""
    raw = getattr(args, "scale_weight_sync_backend", None) or getattr(Envs, "RELAX_SCALE_WEIGHT_SYNC_BACKEND", "auto")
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
        if num_gpus_per_engine > num_gpus_per_node or not is_pure_fully_async_rollout(args):
            return "nccl"
    return backend


def is_tent_seed_sync_enabled(args: Any = None) -> bool:
    """Return True when TENT seed weight cloning is enabled for ``args``."""
    return resolve_scale_weight_sync_backend(args) in ("auto", "tent")


def named_model_tensors(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Return deterministic name -> parameter mapping for in-place weight
    sync."""
    return dict(model.named_parameters())


def compute_layout_digest(
    tensors: dict[str, torch.Tensor],
    tp_rank: int,
    tp_size: int,
    *,
    eplb_fingerprint: str | None = None,
) -> str:
    """Compute a rank-specific SHA-256 digest of parameter names, shapes,
    strides, contiguity, dtypes, and physical EPLB expert mapping."""
    hasher = hashlib.sha256()
    hasher.update(f"tp={tp_rank}/{tp_size};count={len(tensors)};".encode())
    if eplb_fingerprint:
        hasher.update(f"eplb={eplb_fingerprint};".encode())
    for name, tensor in tensors.items():
        hasher.update(
            f"{name}:{tuple(tensor.shape)}:{tuple(tensor.stride())}:{int(tensor.is_contiguous())}:{tensor.dtype};".encode()
        )
    return hasher.hexdigest()[:16]


def get_cuda_malloc_segments(
    tensors: dict[str, torch.Tensor],
    max_chunk_bytes: int = _MAX_MR_CHUNK_BYTES,
    snapshot_provider: Callable[[], list[dict[str, Any]]] | None = None,
) -> list[tuple[int, int]]:
    """Extract underlying cudaMalloc segments covering all model tensors."""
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
        matching = [
            int(b["address"])
            for b in seg.get("blocks", [])
            if b.get("state") == "active_allocated" and int(b.get("address", -1)) in ptrs
        ]
        if matching:
            addr, total_size = int(seg["address"]), int(seg["total_size"])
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
    segment IDs so no TENT request crosses an MR boundary."""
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

    c_src, c_dst, c_len = [triples[0][0]], [triples[0][1]], [triples[0][2]]
    c_sseg, c_dseg = triples[0][3], triples[0][4]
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
            c_sseg, c_dseg = sseg, dseg
    return c_src, c_dst, c_len


def build_tent_config(hostname: str, transport_mode: str = "auto") -> tuple[dict[str, Any], str]:
    """Build Mooncake-TENT configuration dict and protocol label."""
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
    return cfg, f"tent:{mode}(nvlink={enable_nvlink},rdma={enable_rdma},tcp={enable_tcp})"


def create_tent_engine(hostname: str, transport_mode: str = "auto") -> tuple[Any, str, str]:
    """Instantiate a Mooncake-TENT TransferEngine and return (engine,
    session_id, protocol)."""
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
    return eng, f"{hostname}:{eng.get_rpc_server_port()}", protocol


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
    """Submit and poll batched TENT transfers to completion or bounded
    deadline, returning ``(succeeded, terminated_confirmed, error)``."""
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
    first_error = ""
    segment_handle: Any = None
    try:
        segment_handle = eng.open_segment(peer_session_id)
        for start in range(0, len(local_ptrs), chunk_size):
            end = start + chunk_size
            reqs = [
                tent.Request(
                    opcode,
                    int(l_ptr),
                    segment_handle,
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
        first_error = f"{type(exc).__name__}: {exc}"

    all_submitted_completed = True
    all_completed = not first_error
    deadline = time.monotonic() + float(timeout_s) if timeout_s is not None and float(timeout_s) > 0 else None

    for bid in submitted_bids:
        try:
            while True:
                status = eng.get_transfer_status_overall(bid).state
                if status == tent.TransferStatusEnum.COMPLETED:
                    break
                if status == tent.TransferStatusEnum.TIMEOUT:
                    msg = f"TENT transfer batch {bid} timed out"
                elif status in terminal_failure_states:
                    msg = f"TENT transfer batch {bid} failed with terminal status {status}"
                elif status not in in_progress_states:
                    msg = f"TENT transfer batch {bid} returned unknown status {status}"
                elif deadline is not None and time.monotonic() >= deadline:
                    msg = f"TENT transfer batch {bid} polling timed out after {timeout_s}s"
                else:
                    time.sleep(0.0005)
                    continue
                all_submitted_completed = False
                all_completed = False
                first_error = first_error or msg
                break
        except Exception as exc:
            all_submitted_completed = False
            all_completed = False
            first_error = first_error or f"{type(exc).__name__}: {exc}"

    all_freed_cleanly = True
    for bid in allocated_bids:
        try:
            rc = eng.free_transfer_batch(bid)
            if rc not in (None, 0):
                all_freed_cleanly = False
                all_completed = False
                first_error = first_error or f"free_transfer_batch({bid}) returned non-zero status {rc}"
        except Exception as exc:
            all_freed_cleanly = False
            all_completed = False
            first_error = first_error or f"free_transfer_batch({bid}) failed: {type(exc).__name__}: {exc}"

    no_writes_submitted = not submit_attempted and not submitted_bids
    terminated_confirmed = (no_writes_submitted and all_freed_cleanly) or (
        all_completed and all_submitted_completed and all_freed_cleanly
    )
    if not terminated_confirmed:
        all_completed = False
    elif segment_handle is not None and callable(getattr(eng, "close_segment", None)):
        try:
            eng.close_segment(segment_handle)
        except Exception as exc:
            logger.warning(f"close_segment({peer_session_id}) failed after confirmed transfer: {exc}")
    return all_completed, terminated_confirmed, first_error


def _retire_state(model: torch.nn.Module, attr_name: str) -> bool:
    """Deregister local memory regions owned by ``attr_name`` on ``model``."""
    state = getattr(model, attr_name, None)
    if state is None:
        return True
    eng, segs = state.get("engine"), state.get("segments") or []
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


def _unsupported_derived_weight_error(model: torch.nn.Module) -> str | None:
    """Return a pre-write incompatibility message when ``model`` owns non-
    refreshable derived weight caches or dynamic EPLB physical slot
    remapping."""
    if is_eplb_dynamic():
        return "Dynamic EPLB is incompatible with physical-slot seed weight cloning"
    try:
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _unsupported_derived_weight_cache_error,
        )

        upstream_err = _unsupported_derived_weight_cache_error(model)
        if upstream_err:
            return str(upstream_err)
    except Exception:
        pass

    has_post_load = callable(getattr(model, "post_load_weights", None))
    modules_iter = model.modules() if callable(getattr(model, "modules", None)) else (model,)
    for module in modules_iter:
        cache_err = getattr(module, "_derived_weight_cache_error", None)
        if cache_err:
            return str(cache_err)
        if any(
            (name.startswith(("_hc_attn_", "_hc_ffn_")) and name.endswith("_parts") and val is not None)
            for name, val in vars(module).items()
        ):
            return (
                f"{type(module).__name__} caches HyperConnection residual splits during load_weights; "
                "direct in-place parameter cloning cannot refresh those derived tensors."
            )
        direct_err = getattr(module, "_direct_weight_update_error", None)
        if (
            direct_err
            and not has_post_load
            and not callable(getattr(module, "_refresh_after_direct_weight_update", None))
        ):
            return str(direct_err)
    return None


def _snapshot_module_tensor_ptrs(model: torch.nn.Module) -> dict[tuple[int, str], int]:
    """Snapshot tensor attribute, parameter, and buffer data pointers across
    submodules to detect storage rebinding during post-load refresh."""
    ptrs: dict[tuple[int, str], int] = {}
    modules_iter = model.modules() if callable(getattr(model, "modules", None)) else (model,)
    for module in modules_iter:
        mod_id = id(module)
        for attr_name, val in vars(module).items():
            if not attr_name.startswith("_relax_tent_") and isinstance(val, torch.Tensor):
                ptrs[(mod_id, attr_name)] = int(val.data_ptr())
        for prefix, table_name in (("param:", "_parameters"), ("buf:", "_buffers")):
            table = getattr(module, table_name, None)
            if isinstance(table, dict):
                for name, val in table.items():
                    if isinstance(val, torch.Tensor):
                        ptrs[(mod_id, f"{prefix}{name}")] = int(val.data_ptr())
    return ptrs


def _refresh_post_load_derived_weights(model: torch.nn.Module) -> bool:
    """Refresh model-level and submodule-level derived inference weights after
    direct parameter cloning, returning True if any tensor pointer changed."""
    before_ptrs = _snapshot_module_tensor_ptrs(model)
    post_load_ran = False
    try:
        from sglang.srt.model_loader.loader import post_load_weights as sglang_post_load_weights
    except ImportError:
        sglang_post_load_weights = None

    if callable(sglang_post_load_weights):
        try:
            sglang_post_load_weights(model)
            post_load_ran = True
        except TypeError:
            model_cfg = getattr(model, "model_config", None) or getattr(model, "config", None)
            if model_cfg is not None:
                sglang_post_load_weights(model, model_cfg)
                post_load_ran = True
    if not post_load_ran and callable(getattr(model, "post_load_weights", None)):
        model.post_load_weights()

    modules_iter = model.modules() if callable(getattr(model, "modules", None)) else (model,)
    for module in modules_iter:
        refresh_fn = getattr(module, "_refresh_after_direct_weight_update", None)
        if callable(refresh_fn):
            refresh_fn()
    return before_ptrs != _snapshot_module_tensor_ptrs(model)


def _rank_reply(
    tp_rank: int,
    *,
    ok: bool,
    phase: str,
    terminated_confirmed: bool,
    error: str = "",
    **extra: Any,
) -> dict[str, Any]:
    res: dict[str, Any] = {
        "tp_rank": tp_rank,
        "ok": ok,
        "phase": phase,
        "terminated_confirmed": terminated_confirmed,
    }
    if error:
        res["error"] = error
    res.update(extra)
    return res


def _register_or_reuse_rank_state(
    model: torch.nn.Module,
    attr_name: str,
    *,
    reuse: bool,
    hostname: str,
    transport_mode: str,
    tensors: dict[str, torch.Tensor],
    layout_digest: str,
    storage_ids: dict[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    state = getattr(model, attr_name, None) if reuse else None
    if state is not None and (
        state.get("layout_digest") != layout_digest
        or state.get("storage_ids") != storage_ids
        or state.get("transport_mode") != transport_mode
    ):
        state = None
    if state is None:
        if not _retire_state(model, attr_name):
            return None, f"Failed to retire previous TENT memory regions ({attr_name})"
        t0 = time.perf_counter()
        eng, sid, protocol = create_tent_engine(hostname, transport_mode=transport_mode)
        segs = get_cuda_malloc_segments(tensors)
        eng.register_local_memory_batch([s[0] for s in segs], [s[1] for s in segs])
        state = {
            "engine": eng,
            "session_id": sid,
            "protocol": protocol,
            "transport_mode": transport_mode,
            "layout_digest": layout_digest,
            "segments": segs,
            "storage_ids": storage_ids,
            "t_reg_ms": round((time.perf_counter() - t0) * 1e3, 2),
        }
        setattr(model, attr_name, state)
    return state, ""


def _run_rank_command(model: torch.nn.Module, command: dict[str, Any], tp_rank: int, tp_size: int) -> dict[str, Any]:
    """Execute one per-rank TENT seed sync command without raising across the
    TP barrier."""
    op = command.get("op")
    hostname = command.get("hostname") or "127.0.0.1"
    transport_mode = command.get("transport_mode", "auto")
    tensors = named_model_tensors(model)
    if op in ("export_seed", "prepare_target", "transfer_push"):
        derived_err = _unsupported_derived_weight_error(model)
        if derived_err:
            return _rank_reply(
                tp_rank,
                ok=False,
                phase=TentSeedSyncPhase.PRE_WRITE,
                terminated_confirmed=True,
                error=f"Unsupported derived weight cache on tp_rank={tp_rank}: {derived_err}",
            )
        non_contiguous = [name for name, t in tensors.items() if not t.is_contiguous()]
        if non_contiguous:
            return _rank_reply(
                tp_rank,
                ok=False,
                phase=TentSeedSyncPhase.PRE_WRITE,
                terminated_confirmed=True,
                error=(
                    f"Non-contiguous model parameter(s) unsupported by TENT seed sync "
                    f"on tp_rank={tp_rank}: {non_contiguous[:5]}"
                ),
            )

    eplb_fp = expert_location_fingerprint() or None
    layout_digest = compute_layout_digest(tensors, tp_rank, tp_size, eplb_fingerprint=eplb_fp)
    storage_ids = {name: t.untyped_storage()._cdata for name, t in tensors.items()}

    if op in ("export_seed", "prepare_target"):
        is_seed = op == "export_seed"
        attr_name = "_relax_tent_seed_state" if is_seed else "_relax_tent_target_state"
        state, retire_err = _register_or_reuse_rank_state(
            model,
            attr_name,
            reuse=is_seed,
            hostname=hostname,
            transport_mode=transport_mode,
            tensors=tensors,
            layout_digest=layout_digest,
            storage_ids=storage_ids,
        )
        if state is None:
            return _rank_reply(
                tp_rank,
                ok=False,
                phase=TentSeedSyncPhase.PRE_WRITE if is_seed else TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN,
                terminated_confirmed=is_seed,
                error=f"{retire_err} on tp_rank={tp_rank}",
            )
        if is_seed:
            for peer_sid in command.get("warmup_peer_session_ids") or []:
                if peer_sid:
                    try:
                        state["engine"].open_segment(peer_sid)
                    except Exception as exc:
                        logger.debug(f"[ScaleOut][TENT] Out-of-lock open_segment warmup skipped for {peer_sid}: {exc}")
        return _rank_reply(
            tp_rank,
            ok=True,
            phase=TentSeedSyncPhase.PRE_WRITE,
            terminated_confirmed=True,
            session_id=state["session_id"],
            protocol=state["protocol"],
            layout_digest=layout_digest,
            segments=state["segments"],
            ptrs=[int(t.data_ptr()) for t in tensors.values()],
            lengths=[int(t.numel() * t.element_size()) for t in tensors.values()],
            t_reg_ms=state["t_reg_ms"],
        )

    if op == "transfer_push":
        state = getattr(model, "_relax_tent_seed_state", None)
        if state is None:
            return _rank_reply(
                tp_rank,
                ok=False,
                phase=TentSeedSyncPhase.PRE_WRITE,
                terminated_confirmed=True,
                error="Seed TENT state is not initialized",
            )
        peer = command["peer_rank_info"]
        if peer.get("layout_digest") != layout_digest or len(peer.get("ptrs", [])) != len(tensors):
            return _rank_reply(
                tp_rank,
                ok=False,
                phase=TentSeedSyncPhase.LAYOUT_MISMATCH,
                terminated_confirmed=True,
                error=f"Layout mismatch on tp_rank={tp_rank}: seed={layout_digest} vs target={peer.get('layout_digest')}",
            )
        my_ptrs = [int(t.data_ptr()) for t in tensors.values()]
        my_lens = [int(t.numel() * t.element_size()) for t in tensors.values()]
        if peer.get("lengths") != my_lens:
            return _rank_reply(
                tp_rank,
                ok=False,
                phase=TentSeedSyncPhase.LAYOUT_MISMATCH,
                terminated_confirmed=True,
                error=f"Parameter byte length mismatch on tp_rank={tp_rank}",
            )
        s_ptrs, d_ptrs, req_lens = coalesce_transfer_spans(
            my_ptrs, peer["ptrs"], my_lens, state["segments"], peer["segments"]
        )
        t0 = time.perf_counter()
        ok, terminated, err = execute_tent_batch_transfer(
            state["engine"],
            "WRITE",
            peer["session_id"],
            s_ptrs,
            d_ptrs,
            req_lens,
            timeout_s=command.get("timeout_s", 60.0),
        )
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception as exc:
                ok = False
                sync_msg = f"{type(exc).__name__}: {exc}"
                err = f"{err}; {sync_msg}" if err else sync_msg
        t_xfer_ms = round((time.perf_counter() - t0) * 1e3, 2)
        if not ok:
            return _rank_reply(
                tp_rank,
                ok=False,
                phase=TentSeedSyncPhase.IN_FLIGHT_TERMINATED if terminated else TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN,
                terminated_confirmed=terminated,
                error=err,
                t_transfer_ms=t_xfer_ms,
            )
        return _rank_reply(
            tp_rank,
            ok=True,
            phase=TentSeedSyncPhase.COMPLETED,
            terminated_confirmed=True,
            num_requests=len(s_ptrs),
            t_transfer_ms=t_xfer_ms,
        )

    if op in ("finalize_target", "refresh_post_load"):
        is_finalize = op == "finalize_target"
        if not is_finalize:
            derived_err = _unsupported_derived_weight_error(model)
            if derived_err:
                return _rank_reply(
                    tp_rank,
                    ok=False,
                    phase=TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN,
                    terminated_confirmed=False,
                    recapture_cuda_graph=False,
                    error=f"Unsupported derived weight cache on tp_rank={tp_rank}: {derived_err}",
                )
        has_target_state = (getattr(model, "_relax_tent_target_state", None) is not None) if is_finalize else True
        sync_ok, err = True, ""
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception as exc:
                sync_ok, err = False, f"{type(exc).__name__}: {exc}"
        dereg_ok = (_retire_state(model, "_relax_tent_target_state") and has_target_state) if is_finalize else True
        ready_ok = dereg_ok and sync_ok
        if not ready_ok and not err:
            err = (
                f"Target TENT state missing before finalize on tp_rank={tp_rank}"
                if not has_target_state
                else f"Failed to deregister target TENT memory on tp_rank={tp_rank}"
            )
        recapture_cuda_graph = False
        if ready_ok:
            try:
                recapture_cuda_graph = _refresh_post_load_derived_weights(model)
            except Exception as exc:
                ready_ok = False
                err = f"post_load_weights failed on tp_rank={tp_rank}: {type(exc).__name__}: {exc}"
        return _rank_reply(
            tp_rank,
            ok=ready_ok,
            phase=TentSeedSyncPhase.COMPLETED if ready_ok else TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN,
            terminated_confirmed=ready_ok,
            recapture_cuda_graph=recapture_cuda_graph,
            error="" if ready_ok else err,
        )

    if op == "retire_target":
        dereg_ok = _retire_state(model, "_relax_tent_target_state")
        return _rank_reply(
            tp_rank,
            ok=dereg_ok,
            phase=TentSeedSyncPhase.PRE_WRITE if dereg_ok else TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN,
            terminated_confirmed=dereg_ok,
        )

    raise ValueError(f"Unsupported TENT seed sync op: {op!r}")


def aggregate_rank_results(gathered: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-TP-rank results into a single fail-closed collective
    response."""
    ordered = sorted(gathered, key=lambda item: int(item.get("tp_rank", 0)))
    failed_ranks = [int(r["tp_rank"]) for r in ordered if not r.get("ok", False)]
    all_ok = not failed_ranks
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
    replies propagate directly back to SchedulerWeightUpdaterManager."""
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
        get_mdl = getattr(self, "get_model", None)
        model = get_mdl() if callable(get_mdl) else None
        success, message = original(self, named_tensors, load_format=load_format)
        if load_format == TENT_SEED_SYNC_LOADER:
            if model is None and callable(get_mdl):
                model = get_mdl()
            reply = getattr(model, "_relax_tent_seed_sync_reply", None) if model is not None else None
            if isinstance(reply, dict):
                return bool(reply.get("success", False)), json.dumps(reply, separators=(",", ":"))
        return success, message

    wrapped_runner_update._relax_tent_seed_sync_hooked = True
    setattr(runner_updater_type, "update_weights_from_tensor", wrapped_runner_update)


def _is_readonly_tent_seed_request(obj: Any) -> bool:
    """Return True when ``obj`` is a read-only TENT seed command
    (``export_seed`` or ``transfer_push``)."""
    if getattr(obj, "load_format", None) != TENT_SEED_SYNC_LOADER:
        return False
    if (
        getattr(obj, "weight_version", None) is not None
        or bool(getattr(obj, "flush_cache", False))
        or bool(getattr(obj, "abort_all_requests", False))
    ):
        return False
    payloads = getattr(obj, "serialized_named_tensors", None)
    if not isinstance(payloads, (list, tuple)) or not payloads:
        return False
    try:
        from sglang.srt.utils import MultiprocessingSerializer

        new_payloads: list[Any] = []
        is_readonly = True
        for item in payloads:
            marker = MultiprocessingSerializer.deserialize(item)
            new_payloads.append(MultiprocessingSerializer.serialize(marker, output_str=isinstance(item, str)))
            if not isinstance(marker, (list, tuple)) or len(marker) != 1:
                is_readonly = False
            else:
                try:
                    cmd = json.loads(marker[0][0])
                except Exception:
                    cmd = None
                if not isinstance(cmd, dict) or cmd.get("op") not in ("export_seed", "transfer_push"):
                    is_readonly = False
        if new_payloads:
            try:
                obj.serialized_named_tensors = new_payloads if isinstance(payloads, list) else tuple(new_payloads)
            except Exception:
                pass
        return is_readonly
    except Exception:
        return False


_TENT_READONLY_LOCK_BYPASS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_TENT_READONLY_LOCK_BYPASS",
    default=False,
)


class _NullAsyncLockContext:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


class _ContextScopedModelUpdateLock:
    """Task-scoped ``model_update_lock`` wrapper allowing read-only seed tasks
    to bypass ``writer_lock`` without affecting concurrent mutating updates."""

    def __init__(self, underlying: Any) -> None:
        self._underlying = underlying
        self._noop_writer_lock = _NullAsyncLockContext()

    @property
    def writer_lock(self) -> Any:
        return self._noop_writer_lock if _TENT_READONLY_LOCK_BYPASS.get() else self._underlying.writer_lock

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
    """Wrap TokenizerControlMixin.update_weights_from_tensor so read-only seed
    commands dispatch without blocking behind active generations."""
    for target_cls in _resolve_tokenizer_control_types(tokenizer_control_type):
        original = getattr(target_cls, "update_weights_from_tensor", None)
        if original is None or getattr(original, "_relax_tent_seed_sync_hooked", False):
            continue

        @wraps(original)
        async def wrapped_tokenizer_update(self, obj, request=None, _orig=original):
            if not _is_readonly_tent_seed_request(obj):
                return await _orig(self, obj, request)
            lock = getattr(self, "model_update_lock", None)
            if lock is not None and not isinstance(lock, _ContextScopedModelUpdateLock):
                self.model_update_lock = _ContextScopedModelUpdateLock(lock)
            token = _TENT_READONLY_LOCK_BYPASS.set(True)
            try:
                return await _orig(self, obj, request)
            finally:
                _TENT_READONLY_LOCK_BYPASS.reset(token)

        wrapped_tokenizer_update._relax_tent_seed_sync_hooked = True
        setattr(target_cls, "update_weights_from_tensor", wrapped_tokenizer_update)


def _aggregate_tp_step_status(
    manager: Any,
    reply: dict[str, Any],
    *,
    local_ok: bool,
    local_err: str,
    step_label: str,
) -> dict[str, Any]:
    """Gather per-rank post-update step status across ``manager.tp_cpu_group``
    and mark any failure as ``IN_FLIGHT_UNCERTAIN``."""
    tp_cpu_group = getattr(manager, "tp_cpu_group", None)
    expected_ranks = len(reply.get("ranks") or [])
    tp_rank, tp_size = 0, 1
    if tp_cpu_group is not None and dist.is_initialized():
        try:
            tp_rank = int(dist.get_rank(group=tp_cpu_group))
            tp_size = int(dist.get_world_size(group=tp_cpu_group))
        except Exception as exc:
            local_ok = False
            local_err = (
                local_err or f"Failed to query TP process group during {step_label}: {type(exc).__name__}: {exc}"
            )
    elif expected_ranks > 1:
        local_ok = False
        local_err = local_err or f"TP process group unavailable for multi-rank {step_label} aggregation"

    local_item = {"tp_rank": tp_rank, "ok": local_ok, "error": local_err}
    if tp_size > 1 and tp_cpu_group is not None:
        try:
            gathered: list[dict[str, Any]] = [None] * tp_size  # type: ignore[list-item]
            dist.all_gather_object(gathered, local_item, group=tp_cpu_group)
        except Exception as exc:
            gathered = [
                {
                    "tp_rank": tp_rank,
                    "ok": False,
                    "error": local_err or f"Failed to gather TP {step_label} status: {type(exc).__name__}: {exc}",
                }
            ]
    else:
        gathered = [local_item]

    if all(bool(item and item.get("ok", False)) for item in gathered):
        return reply

    ranks_by_id = {
        int(r.get("tp_rank", idx)): dict(r) for idx, r in enumerate(reply.get("ranks") or []) if isinstance(r, dict)
    }
    for item in gathered:
        if not isinstance(item, dict) or item.get("ok", False):
            continue
        r_id = int(item.get("tp_rank", 0))
        entry = ranks_by_id.get(r_id, {"tp_rank": r_id})
        entry["ok"] = False
        entry["phase"] = TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN
        entry["terminated_confirmed"] = False
        entry["error"] = item.get("error") or f"{step_label.capitalize()} failed after updating weights"
        ranks_by_id[r_id] = entry
    return aggregate_rank_results(list(ranks_by_id.values()))


def _run_and_aggregate_tp_flush_cache(
    manager: Any,
    recv_req: Any,
    reply: dict[str, Any],
) -> dict[str, Any]:
    """Run ``flush_cache_after_weight_update`` and aggregate status across
    TP."""
    recv_req.flush_cache = True
    flush_ok, flush_err = True, ""
    try:
        try:
            flush_res = manager.flush_cache_after_weight_update(recv_req, True, "")
        except TypeError:
            flush_res = manager.flush_cache_after_weight_update(recv_req)
        if isinstance(flush_res, tuple) and len(flush_res) >= 2 and not bool(flush_res[0]):
            flush_ok = False
            flush_err = str(flush_res[1] or "")
    except Exception as exc:
        flush_ok = False
        flush_err = str(exc) or f"{type(exc).__name__}: cache flush failed"
    return _aggregate_tp_step_status(
        manager,
        reply,
        local_ok=flush_ok,
        local_err=flush_err,
        step_label="cache flush",
    )


def _resolve_runner_recapture_fn(runner: Any) -> Callable[[], Any] | None:
    weight_updater = getattr(runner, "weight_updater", None)
    wu_recapture = getattr(weight_updater, "recapture_cuda_graph", None) if weight_updater is not None else None
    if callable(wu_recapture):
        return wu_recapture
    for attr_name in ("recapture_decode_cuda_graph", "recapture_cuda_graph"):
        fn = getattr(runner, attr_name, None)
        if callable(fn):
            return fn
    return None


def _resolve_spec_draft_head_refresh_fns(manager: Any) -> list[Callable[[], Any]]:
    """Collect draft-head/embedding refresh callbacks on speculative
    workers."""
    scheduler = getattr(manager, "scheduler", None)
    spec_worker = getattr(manager, "draft_worker", None) or getattr(scheduler, "draft_worker", None)
    if spec_worker is None:
        return []
    mgr_refresh = getattr(manager, "_refresh_draft_weight_copies", None)
    if callable(mgr_refresh):
        return [mgr_refresh]
    inner_draft = getattr(spec_worker, "draft_worker", None) or getattr(spec_worker, "_draft_worker", None)
    fn = getattr(inner_draft if inner_draft is not None else spec_worker, "init_lm_head", None)
    return [fn] if callable(fn) else []


def _recapture_spec_draft_cuda_graphs(manager: Any) -> None:
    """Recapture speculative draft CUDA graphs without clobbering adaptive per-
    step runtime states."""
    scheduler = getattr(manager, "scheduler", None)
    spec_worker = getattr(manager, "draft_worker", None) or getattr(scheduler, "draft_worker", None)
    if spec_worker is None:
        return
    inner_draft = (
        getattr(spec_worker, "draft_worker", None) or getattr(spec_worker, "_draft_worker", None) or spec_worker
    )
    adaptive_ctrl = getattr(spec_worker, "adaptive_controller", None)
    states = getattr(adaptive_ctrl, "_states", None) if adaptive_ctrl is not None else None
    has_draft_graph = (
        getattr(inner_draft, "cuda_graph_runner", None) is not None
        or getattr(inner_draft, "cuda_graph_runner_for_draft_extend", None) is not None
        or (
            isinstance(states, dict)
            and any(
                getattr(st, "cuda_graph_runner", None) is not None
                or getattr(st, "cuda_graph_runner_for_draft_extend", None) is not None
                for st in states.values()
            )
        )
    )
    if not has_draft_graph:
        return

    if adaptive_ctrl is not None:
        spec_init = getattr(spec_worker, "init_cuda_graphs", None)
        if callable(spec_init):
            if isinstance(states, dict):
                states.clear()
            spec_init()
            return
        if isinstance(states, dict) and len(states) > 1:
            raise RuntimeError(
                "Adaptive speculative worker exposes multiple step states without spec_worker.init_cuda_graphs()"
            )

    for fn_owner, fn_name in (
        (spec_worker, "init_cuda_graphs"),
        (inner_draft, "_capture_cuda_graphs"),
        (inner_draft, "init_cuda_graphs"),
    ):
        fn = getattr(fn_owner, fn_name, None)
        if callable(fn):
            fn()
            return


def _run_and_aggregate_tp_post_finalize_actions(
    manager: Any,
    runners: Sequence[Any],
    reply: dict[str, Any],
) -> dict[str, Any]:
    """Refresh draft-runner shared embeddings / ``lm_head`` and recapture CUDA
    graphs when any tensor storage pointer changed, aggregating across TP."""
    needs_recapture = any(
        isinstance(r, dict) and bool(r.get("recapture_cuda_graph", False)) for r in (reply.get("ranks") or [])
    )
    draft_refresh_fns = _resolve_spec_draft_head_refresh_fns(manager)
    recapture_fns = [fn for fn in (_resolve_runner_recapture_fn(runner) for runner in runners) if fn is not None]
    if not (needs_recapture and recapture_fns) and not draft_refresh_fns:
        return reply

    action_ok, action_err = True, ""
    try:
        draft_ptrs_changed = False
        if draft_refresh_fns:
            before_ptrs = [
                _snapshot_module_tensor_ptrs(runner.model)
                for runner in runners
                if getattr(runner, "model", None) is not None
            ]
            for fn in draft_refresh_fns:
                fn()
            after_ptrs = [
                _snapshot_module_tensor_ptrs(runner.model)
                for runner in runners
                if getattr(runner, "model", None) is not None
            ]
            draft_ptrs_changed = before_ptrs != after_ptrs
        if needs_recapture or draft_ptrs_changed:
            for recapture in recapture_fns:
                recapture()
            _recapture_spec_draft_cuda_graphs(manager)
    except Exception as exc:
        action_ok, action_err = False, f"{type(exc).__name__}: {exc}"

    return _aggregate_tp_step_status(
        manager,
        reply,
        local_ok=action_ok,
        local_err=action_err,
        step_label="post-load refresh",
    )


def _extract_requested_tent_op(recv_req: Any) -> str:
    payloads = getattr(recv_req, "serialized_named_tensors", None)
    if not isinstance(payloads, (list, tuple)) or not payloads:
        return ""
    first = payloads[0]
    try:
        if isinstance(first, (list, tuple)) and first:
            raw_cmd = first[0][0]
        else:
            from sglang.srt.utils import MultiprocessingSerializer

            entries = MultiprocessingSerializer.deserialize(first)
            if isinstance(payloads, list):
                payloads[0] = MultiprocessingSerializer.serialize(entries, output_str=isinstance(first, str))
            raw_cmd = entries[0][0] if isinstance(entries, (list, tuple)) and entries else ""
        cmd = json.loads(raw_cmd) if isinstance(raw_cmd, str) else None
        return str(cmd.get("op") or "") if isinstance(cmd, dict) else ""
    except Exception:
        return ""


def install_tent_seed_sync_hook(
    manager_type: type | None = None,
    runner_updater_type: type | None = None,
    tokenizer_control_type: type | None = None,
) -> None:
    """Wrap SGLang's WeightUpdater, SchedulerWeightUpdaterManager, and
    TokenizerControlMixin to propagate collective TENT replies and errors."""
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

        requested_op = _extract_requested_tent_op(recv_req)
        requested_version = getattr(recv_req, "weight_version", None)
        requested_flush = getattr(recv_req, "flush_cache", False)
        recv_req.weight_version = None
        recv_req.flush_cache = False
        has_session_attr = hasattr(self, "_session")
        prev_session = getattr(self, "_session", None)
        if has_session_attr and prev_session is None:
            from sglang.srt.managers.scheduler_components.weight_updater import _WeightUpdateSession

            self._session = _WeightUpdateSession(
                selector=getattr(recv_req, "selector", "all") or "all",
                loaded_weights=False,
            )
        try:
            selector = getattr(self, "_select_runners", None)
            runners = (
                [runner for _, runner in selector("all")] if callable(selector) else [self.tp_worker.model_runner]
            )
            models = [
                (
                    runner.weight_updater.get_model()
                    if callable(getattr(getattr(runner, "weight_updater", None), "get_model", None))
                    else runner.model
                )
                for runner in runners
            ]
            result = original(self, recv_req)
            replies = [m.__dict__.pop("_relax_tent_seed_sync_reply", None) for m in models if m is not None]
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
                if not requested_op:
                    ranks_list = reply.get("ranks") or []
                    if any(isinstance(r, dict) and "recapture_cuda_graph" in r for r in ranks_list):
                        requested_op = "refresh_post_load"
                is_finalize_commit = (
                    requested_op in ("finalize_target", "refresh_post_load")
                    or requested_flush
                    or requested_version is not None
                )
                if bool(reply.get("success", False)) and is_finalize_commit:
                    reply = _run_and_aggregate_tp_post_finalize_actions(self, runners, reply)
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
    """Scheduler subprocess wrapper installing TENT hooks before Scheduler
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
    """Custom weight loader entrypoint executed on every SGLang TP rank."""
    install_tent_seed_sync_hook()
    pp_size = 1
    if tp_rank is None or tp_size is None or (tp_cpu_group is None and (tp_size is None or tp_size > 1)):
        try:
            from sglang.srt.runtime_context import get_parallel

            parallel = get_parallel()
            pp_size = int(getattr(parallel, "pp_size", 1) or 1)
            tp_rank = parallel.tp_rank if tp_rank is None else tp_rank
            tp_size = parallel.tp_size if tp_size is None else tp_size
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
        uncertain_op = op_name in ("transfer_push", "finalize_target", "refresh_post_load", "retire_target")
        local_result = _rank_reply(
            tp_rank or 0,
            ok=False,
            phase=TentSeedSyncPhase.IN_FLIGHT_UNCERTAIN if uncertain_op else TentSeedSyncPhase.PRE_WRITE,
            terminated_confirmed=not uncertain_op,
            error=f"{type(exc).__name__}: {exc}",
        )

    if tp_cpu_group is not None and tp_size > 1:
        gathered: list[dict[str, Any]] = [None] * tp_size  # type: ignore[list-item]
        dist.all_gather_object(gathered, local_result, group=tp_cpu_group)
    else:
        gathered = [local_result]

    reply = aggregate_rank_results(gathered)
    model._relax_tent_seed_sync_reply = reply
    return reply


def encode_tent_control_payload(per_rank_commands: Sequence[dict[str, Any]]) -> list[str]:
    """Serialize one ``[(json_command, empty_tensor)]`` list per TP rank."""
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
        return [
            MultiprocessingSerializer.serialize(
                [(json.dumps(cmd, separators=(",", ":"), sort_keys=True), empty)],
                output_str=True,
            )
            for cmd in per_rank_commands
        ]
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
    """Parse structured JSON reply from ``UpdateWeightsFromTensorReqOutput``,
    failing closed as ``IN_FLIGHT_UNCERTAIN`` when a write/finalize operation
    lacks a valid per-rank receipt list."""
    in_flight_op = op in ("transfer_push", "finalize_target", "refresh_post_load", "retire_target")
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
