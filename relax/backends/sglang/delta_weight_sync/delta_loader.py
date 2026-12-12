# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""In-process SGLang custom weight loader for BF16 sharded delta weight sync.

Replaces the external proxy subprocess with direct scheduler-process execution:
- ``probe_env``: gather TP/PP/DP & NCCL env across all TP ranks before NCCL init.
- ``init_group``: join dedicated ``GpuSyncGroup`` at ``rank = rank_offset + tp_rank``.
- ``begin`` / ``apply_frame`` / ``finalize``: two-step pre-broadcast readiness
  vote across TP CPU group (zero-deadlock rollback on single-rank prepare/OOM
  error), direct NCCL/Gloo broadcast into temporary receive slab, NaN-masked
  native ``model.load_weights``, immediate staging release on finalize.
- ``retire``: release buffers and destroy ``GpuSyncGroup``.
"""

from __future__ import annotations

import base64
import json
import math
import os
import time
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import wraps
from typing import Any

import torch
import torch.distributed as dist

from relax.distributed.delta_weight_sync.codec import NAN_CHUNK_BYTES, frame_flushes, schema_digest
from relax.distributed.delta_weight_sync.transport import GpuSyncGroup
from relax.utils.logging_utils import get_logger

from .nan_mask import apply_flush
from .verify import InstalledWeightVerifier


logger = get_logger(__name__)

DELTA_LOADER = "relax.backends.sglang.delta_weight_sync.delta_loader.control"
_CMD_PREFIX = "relax.delta_sync:"


@dataclass
class _ActivePublication:
    version: str
    seed: bool
    base: str | None
    verify: bool
    frames: int = 0
    schema: dict[str, tuple[list[int], str]] | None = None
    verifier: InstalledWeightVerifier | None = None
    receive_slab: torch.Tensor | None = None
    decode_workspace: torch.Tensor | None = None
    reassembly: dict[str, tuple[torch.Tensor, int]] = field(default_factory=dict)


@dataclass
class _DeltaReceiverState:
    sync_group: GpuSyncGroup | None = None
    active: _ActivePublication | None = None
    committed_version: str | None = None
    triton_warmed: bool = False
    native_catalog: dict[str, tuple[list[int], str]] = field(default_factory=dict)
    native_version: str | None = None


def encode_command(op: str, payload: Mapping[str, Any] | None = None) -> list[tuple[str, torch.Tensor]]:
    """Encode a control RPC into SGLang's ``(name, empty_tensor)``
    convention."""
    body = json.dumps({"op": op, **(dict(payload) if payload else {})}, separators=(",", ":"))
    if len(body) > 65536:
        b64 = base64.b64encode(zlib.compress(body.encode("utf-8"), level=1)).decode("ascii")
        return [(_CMD_PREFIX + "z:" + b64, torch.empty(0, dtype=torch.uint8))]
    return [(_CMD_PREFIX + body, torch.empty(0, dtype=torch.uint8))]


def decode_command(weights: Sequence[tuple[str, torch.Tensor]]) -> dict[str, Any]:
    if len(weights) != 1 or not weights[0][0].startswith(_CMD_PREFIX):
        raise ValueError("Invalid delta weight sync control command payload")
    payload = weights[0][0][len(_CMD_PREFIX) :]
    if payload.startswith("z:"):
        raw = zlib.decompress(base64.b64decode(payload[2:]))
        return json.loads(raw.decode("utf-8"))
    return json.loads(payload)


def _parallel_context(model: torch.nn.Module) -> tuple[int, int, int, int, Any, torch.device]:
    """Return ``(tp_rank, tp_size, pp_size, dp_size, tp_cpu_group,
    device)``."""
    tp_rank, tp_size, pp_size, dp_size, cpu_group = 0, 1, 1, 1, None
    override = getattr(model, "_relax_delta_tp_context", None)
    if override is not None:
        tp_rank, tp_size, pp_size, dp_size, cpu_group = override
    else:
        try:
            from sglang.srt.distributed import parallel_state as ps

            tp_group = ps.get_tp_group()
            tp_rank = int(tp_group.rank_in_group)
            tp_size = int(tp_group.world_size)
            cpu_group = tp_group.cpu_group
            pp_size = int(ps.get_pp_group().world_size)
            try:
                dp_size = int(ps.get_dp_group().world_size)
            except Exception:
                dp_size = 1
        except Exception:
            pass
    first = next(iter(model.parameters()), None)
    if first is None:
        first = next(iter(model.buffers()), None)
    device = first.device if first is not None else torch.device("cpu")
    return tp_rank, tp_size, pp_size, dp_size, cpu_group, device


def _get_state(model: torch.nn.Module) -> _DeltaReceiverState:
    state = getattr(model, "_relax_delta_state", None)
    if state is None:
        state = _DeltaReceiverState()
        model._relax_delta_state = state
    return state


def _release_active(state: _DeltaReceiverState) -> None:
    active = state.active
    state.active = None
    if active is None:
        return
    if active.verifier is not None:
        try:
            active.verifier.close()
        except Exception:
            pass
        active.verifier = None
    active.receive_slab = None
    active.decode_workspace = None


def _close_group(state: _DeltaReceiverState, *, abort: bool = False) -> None:
    group, state.sync_group = state.sync_group, None
    if group is None:
        return
    try:
        if abort:
            group.abort()
        else:
            group.close()
    except Exception:
        logger.warning("Failed to %s receiver delta sync group", "abort" if abort else "close", exc_info=True)


def _all_gather_tp(entry: dict[str, Any], cpu_group: Any) -> list[dict[str, Any]]:
    if cpu_group is not None and dist.is_initialized() and dist.get_world_size(cpu_group) > 1:
        entries: list[dict[str, Any] | None] = [None] * dist.get_world_size(cpu_group)
        dist.all_gather_object(entries, entry, group=cpu_group)
        return [e for e in entries if e is not None]
    return [entry]


def _raise_if_tp_errors(entries: list[dict[str, Any]], op: str) -> None:
    errors = [item for item in entries if not item.get("ok", False)]
    if errors:
        detail = "; ".join(f"tp_rank={item.get('tp_rank')} op={op}: {item.get('error')}" for item in errors)
        raise RuntimeError(f"Delta receiver control failed: {detail}")


def _maybe_warmup_triton(model: torch.nn.Module, state: _DeltaReceiverState, device: torch.device) -> None:
    if state.triton_warmed or device.type != "cuda" or torch.version.cuda is None:
        return
    from torch.utils._triton import has_triton

    if not has_triton():
        state.triton_warmed = True
        return
    from .masked_copy_kernel import warmup_copy_present

    for param in model.parameters():
        if (
            param.is_cuda
            and param.is_contiguous()
            and param.dtype in (torch.bfloat16, torch.float16)
            and param.numel()
        ):
            warmup_copy_present(param.detach())
            state.triton_warmed = True
            return


def _prepare_frame(
    state: _DeltaReceiverState,
    cmd: Mapping[str, Any],
    device: torch.device,
) -> tuple[int, dict[str, Any], float]:
    """Step 1 of ``apply_frame``: validate and allocate receive storage before
    any broadcast."""
    active = state.active
    if active is None:
        raise RuntimeError("apply_frame received without an active begin()")
    if state.sync_group is None:
        raise RuntimeError("apply_frame received without an initialized sync_group")
    if cmd["version"] != active.version:
        raise RuntimeError(f"Frame version mismatch: got {cmd['version']!r}, active {active.version!r}")
    if int(cmd["frame"]) != active.frames:
        raise RuntimeError(f"Frame sequence mismatch: got {cmd['frame']}, expected {active.frames}")

    directory = cmd["directory"]
    total_bytes = int(directory["bytes"])
    staging_limit = int(cmd.get("staging_budget_bytes", 512 << 20))
    receiver_budget = int(cmd.get("receiver_gpu_budget_bytes", 12 << 30))
    all_dense = all(f.get("encoding") == "dense" for f in directory.get("flushes", ()))
    if all_dense:
        # Release any prior sparse decode workspace before allocating a dense slab
        # so the two temporary buffers never coexist against receiver_gpu_budget_bytes.
        active.decode_workspace = None
    effective_limit = max(staging_limit, receiver_budget) if all_dense else staging_limit
    if total_bytes < 0 or total_bytes > effective_limit:
        raise RuntimeError(f"Frame payload ({total_bytes} B) exceeds receiver limit ({effective_limit} B)")

    if total_bytes > 0 and (active.receive_slab is None or active.receive_slab.numel() < total_bytes):
        active.receive_slab = None
        active.receive_slab = torch.empty(total_bytes, dtype=torch.uint8, device=device)

    # Pre-allocate decode workspace for sparse tensors larger than CHUNK_BYTES if within budget.
    max_sparse_bytes = max(
        (
            math.prod(e["shape"]) * getattr(torch, e["dtype"]).itemsize
            for e in directory.get("tensors", ())
            if not e.get("full", False)
        ),
        default=0,
    )
    workspace_limit = max(0, receiver_budget - staging_limit)
    if max_sparse_bytes > NAN_CHUNK_BYTES and max_sparse_bytes <= workspace_limit:
        if active.decode_workspace is None or active.decode_workspace.numel() < max_sparse_bytes:
            active.decode_workspace = None
            active.decode_workspace = torch.empty(max_sparse_bytes, dtype=torch.uint8, device=device)

    timeout_s = float(cmd.get("timeout_s", 300.0))
    return total_bytes, directory, time.monotonic() + timeout_s


def control(model: torch.nn.Module, weights: Sequence[tuple[str, torch.Tensor]]) -> None:
    """SGLang custom weight loader entry point for delta weight sync."""
    cmd = decode_command(weights)
    op = str(cmd["op"])
    tp_rank, tp_size, pp_size, dp_size, cpu_group, device = _parallel_context(model)
    state = _get_state(model)

    if op == "apply_frame":
        # Two-step pre-broadcast readiness vote: if ANY TP rank fails validation
        # or receive-slab allocation, ALL ranks skip broadcast and fail fast.
        prep_ok = True
        prep_err: str | None = None
        prepared: tuple[int, dict[str, Any], float] | None = None
        try:
            prepared = _prepare_frame(state, cmd, device)
        except Exception as exc:
            prep_ok = False
            prep_err = f"{type(exc).__name__}: {exc}"

        vote_entries = _all_gather_tp({"ok": prep_ok, "tp_rank": tp_rank, "error": prep_err}, cpu_group)
        if any(not item.get("ok", False) for item in vote_entries):
            _release_active(state)
            _close_group(state, abort=True)
            _raise_if_tp_errors(vote_entries, op)

        assert prepared is not None and state.active is not None and state.sync_group is not None
        total_bytes, directory, deadline = prepared
        apply_entry: dict[str, Any]
        try:
            raw = (
                state.active.receive_slab[:total_bytes]
                if total_bytes > 0
                else torch.empty(0, dtype=torch.uint8, device=device)
            )
            work = state.sync_group.receive_async(raw)
            state.sync_group.wait(work, deadline=deadline)

            is_verify_frame = bool(cmd.get("verify", False) or directory.get("verify", False))
            if is_verify_frame and state.active.verifier is None:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                state.active.verifier = InstalledWeightVerifier(model)

            for spec, positions, values in frame_flushes(directory, raw):
                apply_flush(
                    model,
                    spec,
                    positions,
                    values,
                    decode_workspace=state.active.decode_workspace,
                    reassembly=state.active.reassembly,
                )
                if state.active.seed and state.active.schema is not None:
                    for p in spec["params"]:
                        if "slice_start" not in p or int(p["slice_end"]) == math.prod(p["shape"]):
                            state.active.schema[p["name"]] = (list(p["shape"]), str(p["dtype"]))

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            # Release oversized one-off dense slabs (e.g. large embeddings) immediately.
            if total_bytes > int(cmd.get("staging_budget_bytes", 512 << 20)):
                state.active.receive_slab = None
            state.active.frames += 1
            apply_entry = {"ok": True, "reply": {"tp_rank": tp_rank, "frame": state.active.frames - 1}}
        except Exception as exc:
            _release_active(state)
            _close_group(state, abort=True)
            apply_entry = {"ok": False, "tp_rank": tp_rank, "error": f"{type(exc).__name__}: {exc}"}

        done_entries = _all_gather_tp(apply_entry, cpu_group)
        if any(not item.get("ok", False) for item in done_entries):
            _release_active(state)
            _close_group(state, abort=True)
            _raise_if_tp_errors(done_entries, op)
        replies = [item["reply"] for item in done_entries]
        model._relax_delta_reply = json.dumps({"op": op, "replies": replies}, separators=(",", ":"))
        return

    entry: dict[str, Any]
    try:
        if op == "probe_env":
            reply = {
                "tp_rank": tp_rank,
                "tp_size": tp_size,
                "pp_size": pp_size,
                "dp_size": dp_size,
                "nccl_cumem_enable": os.environ.get("NCCL_CUMEM_ENABLE", ""),
                "nccl_net": os.environ.get("NCCL_NET", ""),
                "nccl_min_nchannels": os.environ.get("NCCL_MIN_NCHANNELS", ""),
                "nccl_max_nchannels": os.environ.get("NCCL_MAX_NCHANNELS", ""),
                "device_type": device.type,
            }
        elif op == "init_group":
            _release_active(state)
            _close_group(state, abort=False)
            state.committed_version = None
            rank = int(cmd["rank_offset"]) + tp_rank
            timeout_s = float(cmd.get("timeout_s", 300.0))
            state.sync_group = GpuSyncGroup(dict(cmd), rank=rank, device=device, timeout_s=timeout_s)
            reply = {"tp_rank": tp_rank, "group_rank": rank}
        elif op == "begin":
            _release_active(state)
            seed = bool(cmd["seed"])
            base = cmd.get("base")
            if not seed and bool(cmd.get("adopt_native_base", False)):
                exp_digest = cmd.get("expected_schema_digest")
                exp_count = int(cmd.get("expected_schema_count", -1))
                if (
                    not state.native_catalog
                    or state.native_version != base
                    or len(state.native_catalog) != exp_count
                    or schema_digest(state.native_catalog) != exp_digest
                ):
                    raise RuntimeError(
                        "Cannot adopt native FULL base: "
                        f"expected version={base!r} count={exp_count} digest={exp_digest!r}, "
                        f"receiver has version={state.native_version!r} count={len(state.native_catalog)}"
                    )
                _maybe_warmup_triton(model, state, device)
                state.committed_version = str(base) if base is not None else None
            elif not seed and base != state.committed_version:
                raise RuntimeError(
                    f"Delta base version mismatch: sender expects {base!r}, receiver has {state.committed_version!r}"
                )
            state.active = _ActivePublication(
                version=str(cmd["version"]),
                seed=seed,
                base=base,
                verify=bool(cmd.get("verify", False)),
                schema={} if seed else None,
            )
            reply = {"tp_rank": tp_rank, "version": state.active.version}
        elif op == "finalize":
            active = state.active
            if active is None:
                raise RuntimeError("finalize received without an active begin()")
            version = str(cmd["version"])
            if active.version != version:
                raise RuntimeError(f"Finalize version mismatch: got {version!r}, active {active.version!r}")
            expected_frames = int(cmd["frames"])
            if active.frames != expected_frames:
                raise RuntimeError(
                    f"Finalize frame count mismatch: received {active.frames}, expected {expected_frames}"
                )
            if active.reassembly:
                raise RuntimeError(f"Incomplete reassembled tensors at finalize: {sorted(active.reassembly)}")
            if active.seed and active.schema is not None:
                got_digest = schema_digest(active.schema)
                if got_digest != cmd.get("schema_digest") or len(active.schema) != int(cmd.get("schema_count", -1)):
                    raise RuntimeError(
                        f"Seed schema mismatch: receiver count={len(active.schema)}, expected={cmd.get('schema_count')}"
                    )
                _maybe_warmup_triton(model, state, device)
            verified_bytes = 0
            if active.verify:
                if active.verifier is None:
                    raise RuntimeError("Delta verify mode finalized without native FULL verification replay")
                verified_bytes = active.verifier.finish(model)
                active.verifier = None
            _release_active(state)
            state.committed_version = version
            reply = {"tp_rank": tp_rank, "version": version, "verified_bytes": verified_bytes}
        elif op == "retire":
            _release_active(state)
            _close_group(state, abort=False)
            state.committed_version = None
            reply = {"tp_rank": tp_rank, "retired": True}
        else:
            raise ValueError(f"Unsupported delta weight sync control op: {op!r}")
        entry = {"ok": True, "reply": reply}
    except Exception as exc:
        if op in ("init_group", "begin", "finalize"):
            _release_active(state)
        entry = {"ok": False, "tp_rank": tp_rank, "error": f"{type(exc).__name__}: {exc}"}

    entries = _all_gather_tp(entry, cpu_group)
    _raise_if_tp_errors(entries, op)
    replies = [item["reply"] for item in entries]
    model._relax_delta_reply = json.dumps({"op": op, "replies": replies}, separators=(",", ":"))


def _resolve_manager_models(manager: Any) -> tuple[Any, ...]:
    selector = getattr(manager, "_select_runners", None)
    if callable(selector):
        return tuple(runner.weight_updater.get_model() for _, runner in selector("all"))
    models = []
    if hasattr(manager, "tp_worker") and hasattr(manager.tp_worker, "model_runner"):
        models.append(manager.tp_worker.model_runner.model)
    return tuple(models)


def install_reply_forwarder(manager_type: type | None = None) -> None:
    """Attach a minimal reply forwarder on ``update_weights_from_tensor``."""
    if manager_type is None:
        from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager

        manager_type = SchedulerWeightUpdaterManager
    original = getattr(manager_type, "update_weights_from_tensor", None)
    if original is None or getattr(original, "_relax_delta_reply_forwarder", False):
        return

    @wraps(original)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        models = _resolve_manager_models(self)
        for model in models:
            model.__dict__.pop("_relax_delta_reply", None)
        try:
            result = original(self, *args, **kwargs)
            replies = [r for model in models if (r := model.__dict__.pop("_relax_delta_reply", None)) is not None]
            if replies and getattr(result, "success", True) is True:
                result.message = replies[0]
            return result
        finally:
            for model in models:
                model.__dict__.pop("_relax_delta_reply", None)

    wrapped._relax_delta_reply_forwarder = True
    setattr(manager_type, "update_weights_from_tensor", wrapped)
    _install_native_catalog_observer(manager_type)


def _install_native_catalog_observer(manager_type: type) -> None:
    """Record native distributed FULL parameter metadata so auto_select can
    adopt the native baseline without touching SGLang patches."""
    orig_dist = getattr(manager_type, "update_weights_from_distributed", None)
    if orig_dist is not None and not getattr(orig_dist, "_relax_delta_catalog_observer", False):

        @wraps(orig_dist)
        def wrapped_dist(self: Any, recv_req: Any, *args: Any, **kwargs: Any) -> Any:
            result = orig_dist(self, recv_req, *args, **kwargs)
            ok = result[0] if isinstance(result, tuple) else getattr(result, "success", False)
            if ok:
                names = getattr(recv_req, "names", None) or ()
                shapes = getattr(recv_req, "shapes", None) or ()
                dtypes = getattr(recv_req, "dtypes", None) or ()
                version = getattr(recv_req, "weight_version", None)
                for model in _resolve_manager_models(self):
                    st = _get_state(model)
                    for name, shape, dtype in zip(names, shapes, dtypes, strict=False):
                        st.native_catalog[str(name)] = ([int(x) for x in shape], str(dtype).removeprefix("torch."))
                    if version is not None:
                        st.native_version = str(version)
            return result

        wrapped_dist._relax_delta_catalog_observer = True
        setattr(manager_type, "update_weights_from_distributed", wrapped_dist)

    orig_ver = getattr(manager_type, "record_weight_version_after_update", None)
    if orig_ver is not None and not getattr(orig_ver, "_relax_delta_version_observer", False):

        @wraps(orig_ver)
        def wrapped_ver(self: Any, weight_version: Any, *args: Any, **kwargs: Any) -> Any:
            result = orig_ver(self, weight_version, *args, **kwargs)
            if weight_version is not None:
                for model in _resolve_manager_models(self):
                    _get_state(model).native_version = str(weight_version)
            return result

        wrapped_ver._relax_delta_version_observer = True
        setattr(manager_type, "record_weight_version_after_update", wrapped_ver)
