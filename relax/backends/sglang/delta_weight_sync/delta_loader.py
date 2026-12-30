# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""In-process SGLang custom weight loader for BF16 sharded delta weight
sync."""

from __future__ import annotations

import base64
import json
import math
import os
import time
import zlib
from dataclasses import dataclass, field
from functools import wraps
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from relax.distributed.delta_weight_sync.codec import NAN_CHUNK_BYTES, frame_flushes, schema_digest
from relax.distributed.delta_weight_sync.transport import GpuSyncGroup
from relax.utils.logging_utils import get_logger

from .nan_mask import apply_flush
from .verify import InstalledWeightVerifier


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


logger = get_logger(__name__)

DELTA_LOADER = "relax.backends.sglang.delta_weight_sync.delta_loader.control"
_CMD_PREFIX = "relax.delta_sync:"


@dataclass
class _ActivePublication:
    version: str
    seed: bool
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
    native_active_version: str | None = None
    native_tainted: bool = False
    observe_native: bool = False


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
        return json.loads(zlib.decompress(base64.b64decode(payload[2:])).decode("utf-8"))
    return json.loads(payload)


def _parallel_context(model: torch.nn.Module) -> tuple[int, int, int, int, Any, torch.device]:
    """Return ``(tp_rank, tp_size, pp_size, dp_size, tp_cpu_group,
    device)``."""
    override = getattr(model, "_relax_delta_tp_context", None)
    if override is not None:
        tp_rank, tp_size, pp_size, dp_size, cpu_group = override
    else:
        tp_rank, tp_size, pp_size, dp_size, cpu_group = 0, 1, 1, 1, None
        try:
            from sglang.srt.runtime_context import get_parallel

            p = get_parallel()
            tp_rank, tp_size, pp_size = int(p.tp_rank), int(p.tp_size), int(p.pp_size)
            dp_size = max(int(p.dp_size), int(getattr(p, "attn_dp_size", 1)))
            cpu_group = p.tp_group.cpu_group
        except Exception:
            pass
    first = next(iter(model.parameters()), None)
    if first is None:
        first = next(iter(model.buffers()), None)
    return tp_rank, tp_size, pp_size, dp_size, cpu_group, (first.device if first is not None else torch.device("cpu"))


def _get_state(model: torch.nn.Module) -> _DeltaReceiverState:
    state = getattr(model, "_relax_delta_state", None)
    if state is None:
        state = _DeltaReceiverState()
        model._relax_delta_state = state
    return state


def _release_active(state: _DeltaReceiverState) -> None:
    active, state.active = state.active, None
    if active is None:
        return
    if active.verifier is not None:
        try:
            active.verifier.close()
        except Exception:
            pass
        active.verifier = None
    active.receive_slab = active.decode_workspace = None
    active.reassembly.clear()


def _close_group(state: _DeltaReceiverState, *, abort: bool = False, raise_on_error: bool = False) -> None:
    group = state.sync_group
    if group is None:
        return
    if raise_on_error:
        group.abort() if abort else group.close()
        state.sync_group = None
        return
    state.sync_group = None
    try:
        group.abort() if abort else group.close()
    except Exception:
        logger.warning("Failed to %s receiver delta sync group", "abort" if abort else "close", exc_info=True)


def _detect_reordered_weight_layout(model: Any) -> str | None:
    """Detect SGLang in-place post-load weight reorders incompatible with
    sparse NaN-masked updates."""
    if not callable(getattr(model, "modules", None)):
        return None
    for mod in model.modules():
        for obj in (mod, getattr(mod, "quant_method", None)):
            if obj is None:
                continue
            for attr in ("use_flashinfer_trtllm_moe", "w13_swiglu_interleaved"):
                if getattr(obj, attr, False):
                    return attr
    return None


def _all_gather_tp(entry: dict[str, Any], cpu_group: Any) -> list[dict[str, Any]]:
    if cpu_group is not None and dist.is_initialized() and dist.get_world_size(cpu_group) > 1:
        entries: list[dict[str, Any] | None] = [None] * dist.get_world_size(cpu_group)
        dist.all_gather_object(entries, entry, group=cpu_group)
        return [e for e in entries if e is not None]
    return [entry]


class _DeltaControlError(RuntimeError):
    """Raised after TP-wide error aggregation inside ``control()``."""


def _finish_tp_reply(
    model: torch.nn.Module,
    op: str,
    entry: dict[str, Any],
    cpu_group: Any,
    *,
    abort_state: _DeltaReceiverState | None = None,
) -> None:
    entries = _all_gather_tp(entry, cpu_group)
    errors = [item for item in entries if not item.get("ok", False)]
    if errors:
        if abort_state is not None:
            _release_active(abort_state)
            _close_group(abort_state, abort=True)
        detail = "; ".join(f"tp_rank={i.get('tp_rank')} op={op}: {i.get('error')}" for i in errors)
        raise _DeltaControlError(f"Delta receiver control failed: {detail}")
    model._relax_delta_reply = json.dumps({"op": op, "replies": [i["reply"] for i in entries]}, separators=(",", ":"))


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
    state: _DeltaReceiverState, cmd: Mapping[str, Any], device: torch.device
) -> tuple[int, dict[str, Any], float]:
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
        active.decode_workspace = None
    effective_limit = max(staging_limit, receiver_budget) if all_dense else staging_limit
    if total_bytes < 0 or total_bytes > effective_limit:
        raise RuntimeError(f"Frame payload ({total_bytes} B) exceeds receiver limit ({effective_limit} B)")

    atomic_bytes = max(
        (int(f["end"]) - int(f["value_offset"]) for f in directory.get("flushes", ()) if f.get("atomic")),
        default=0,
    )
    if all_dense and atomic_bytes > 0 and total_bytes + atomic_bytes > receiver_budget:
        raise RuntimeError(
            f"Atomic dense frame peak ({total_bytes + atomic_bytes} B) exceeds receiver limit ({receiver_budget} B)"
        )
    if active.receive_slab is not None and (
        active.receive_slab.numel() > effective_limit
        or (active.receive_slab.numel() > total_bytes and active.receive_slab.numel() + atomic_bytes > receiver_budget)
    ):
        active.receive_slab = None
    if total_bytes > 0 and (active.receive_slab is None or active.receive_slab.numel() < total_bytes):
        active.receive_slab = None
        active.receive_slab = torch.empty(total_bytes, dtype=torch.uint8, device=device)

    max_sparse_bytes = max(
        (
            math.prod(e["shape"]) * getattr(torch, e["dtype"]).itemsize
            for e in directory.get("tensors", ())
            if not e.get("full", False)
        ),
        default=0,
    )
    if NAN_CHUNK_BYTES < max_sparse_bytes <= max(0, receiver_budget - staging_limit):
        if active.decode_workspace is None or active.decode_workspace.numel() < max_sparse_bytes:
            active.decode_workspace = None
            active.decode_workspace = torch.empty(max_sparse_bytes, dtype=torch.uint8, device=device)
    return total_bytes, directory, time.monotonic() + float(cmd.get("timeout_s", 300.0))


def _handle_apply_frame(
    model: torch.nn.Module,
    state: _DeltaReceiverState,
    cmd: Mapping[str, Any],
    *,
    tp_rank: int,
    cpu_group: Any,
    device: torch.device,
) -> None:
    prep_ok, prep_err, prepared = True, None, None
    try:
        prepared = _prepare_frame(state, cmd, device)
    except Exception as exc:
        prep_ok, prep_err = False, f"{type(exc).__name__}: {exc}"
    vote_entries = _all_gather_tp({"ok": prep_ok, "tp_rank": tp_rank, "error": prep_err}, cpu_group)
    if any(not item.get("ok", False) for item in vote_entries):
        _release_active(state)
        _close_group(state, abort=True)
        detail = "; ".join(
            f"tp_rank={i.get('tp_rank')} op=apply_frame: {i.get('error')}" for i in vote_entries if not i.get("ok")
        )
        raise _DeltaControlError(f"Delta receiver control failed: {detail}")

    assert prepared is not None and state.active is not None and state.sync_group is not None
    total_bytes, directory, deadline = prepared
    try:
        raw = (
            state.active.receive_slab[:total_bytes]
            if total_bytes > 0
            else torch.empty(0, dtype=torch.uint8, device=device)
        )
        state.sync_group.wait(state.sync_group.receive_async(raw), deadline=deadline)
        if bool(cmd.get("verify", False) or directory.get("verify", False)) and state.active.verifier is None:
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
        if total_bytes > int(cmd.get("staging_budget_bytes", 512 << 20)):
            state.active.receive_slab = None
        state.active.frames += 1
        entry = {"ok": True, "reply": {"tp_rank": tp_rank, "frame": state.active.frames - 1}}
    except Exception as exc:
        entry = {"ok": False, "tp_rank": tp_rank, "error": f"{type(exc).__name__}: {exc}"}
    _finish_tp_reply(model, "apply_frame", entry, cpu_group, abort_state=state)


def control(model: torch.nn.Module, weights: Sequence[tuple[str, torch.Tensor]]) -> None:
    """SGLang custom weight loader entry point for delta weight sync."""
    cmd = decode_command(weights)
    op = str(cmd["op"])
    tp_rank, tp_size, pp_size, dp_size, cpu_group, device = _parallel_context(model)
    state = _get_state(model)
    if op == "apply_frame":
        _handle_apply_frame(model, state, cmd, tp_rank=tp_rank, cpu_group=cpu_group, device=device)
        return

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
                "reordered_weight_layout": _detect_reordered_weight_layout(model) or "",
            }
        elif op == "init_group":
            _release_active(state)
            _close_group(state, abort=False)
            state.committed_version = None
            rank = int(cmd["rank_offset"]) + tp_rank
            state.sync_group = GpuSyncGroup(
                dict(cmd), rank=rank, device=device, timeout_s=float(cmd.get("timeout_s", 300.0))
            )
            reply = {"tp_rank": tp_rank, "group_rank": rank}
        elif op == "begin":
            _release_active(state)
            seed, base = bool(cmd["seed"]), cmd.get("base")
            if seed:
                state.native_tainted = False
            elif bool(cmd.get("adopt_native_base", False)):
                exp_digest = cmd.get("expected_schema_digest")
                exp_count = int(cmd.get("expected_schema_count", -1))
                if (
                    state.native_tainted
                    or not state.native_catalog
                    or state.native_version != base
                    or len(state.native_catalog) != exp_count
                    or schema_digest(state.native_catalog) != exp_digest
                ):
                    raise RuntimeError(
                        "Cannot adopt native FULL base: "
                        f"expected version={base!r} count={exp_count} digest={exp_digest!r}, "
                        f"receiver has version={state.native_version!r} count={len(state.native_catalog)} "
                        f"tainted={state.native_tainted}"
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
            if active.frames != int(cmd["frames"]):
                raise RuntimeError(
                    f"Finalize frame count mismatch: received {active.frames}, expected {int(cmd['frames'])}"
                )
            if active.reassembly:
                raise RuntimeError(f"Incomplete reassembled tensors at finalize: {sorted(active.reassembly)[:8]}")
            if active.seed and active.schema is not None:
                if schema_digest(active.schema) != cmd.get("schema_digest") or len(active.schema) != int(
                    cmd.get("schema_count", -1)
                ):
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
        elif op == "observe_native":
            enabled = bool(cmd.get("enabled", True))
            if not enabled:
                state.native_catalog.clear()
                state.native_version = None
                state.native_active_version = None
                state.native_tainted = False
            reply = {"tp_rank": tp_rank, "observe_native": enabled}
        elif op == "retire":
            _release_active(state)
            _close_group(state, abort=False, raise_on_error=True)
            state.committed_version = None
            state.native_catalog.clear()
            state.native_version = None
            state.native_active_version = None
            state.native_tainted = False
            reply = {"tp_rank": tp_rank, "retired": True}
        else:
            raise ValueError(f"Unsupported delta weight sync control op: {op!r}")
        entry = {"ok": True, "reply": reply}
    except Exception as exc:
        if op in ("init_group", "begin", "finalize"):
            _release_active(state)
        entry = {"ok": False, "tp_rank": tp_rank, "error": f"{type(exc).__name__}: {exc}"}
    _finish_tp_reply(model, op, entry, cpu_group)
    if op == "retire":
        state.observe_native = False
    elif op == "observe_native":
        state.observe_native = bool(cmd.get("enabled", True))


def _resolve_manager_models(manager: Any) -> tuple[Any, ...]:
    return tuple(runner.weight_updater.get_model() for _, runner in manager._select_runners("all"))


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
            try:
                result = original(self, *args, **kwargs)
            except _DeltaControlError as exc:
                from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqOutput

                return UpdateWeightsFromTensorReqOutput(success=False, message=str(exc))
            replies = [r for model in models if (r := model.__dict__.pop("_relax_delta_reply", None)) is not None]
            if replies and getattr(result, "success", True) is True:
                result.message = replies[0]
            return result
        finally:
            for model in models:
                model.__dict__.pop("_relax_delta_reply", None)

    wrapped._relax_delta_reply_forwarder = True
    manager_type.update_weights_from_tensor = wrapped
    _install_native_catalog_observer(manager_type)


def _install_native_catalog_observer(manager_type: type) -> None:
    """Record native distributed FULL parameter metadata so auto_select can
    adopt the native baseline without touching SGLang patches."""
    orig_dist = getattr(manager_type, "update_weights_from_distributed", None)
    if orig_dist is not None and not getattr(orig_dist, "_relax_delta_catalog_observer", False):

        @wraps(orig_dist)
        def wrapped_dist(self: Any, recv_req: Any, *args: Any, **kwargs: Any) -> Any:
            models = _resolve_manager_models(self)
            if models and all(not _get_state(model).observe_native for model in models):
                return orig_dist(self, recv_req, *args, **kwargs)
            version = None if recv_req.weight_version is None else str(recv_req.weight_version)
            for model in models:
                st = _get_state(model)
                new_pub = (version is not None and version != st.native_active_version) or (
                    version is None and st.native_version is not None and not st.native_tainted
                )
                if new_pub:
                    if st.native_tainted:
                        st.native_catalog.clear()
                    st.native_active_version = version
                    st.native_version = None
                    st.native_tainted = False
            result: Any = None
            local_exc: Exception | None = None
            local_ok = False
            local_err: str | None = None
            try:
                result = orig_dist(self, recv_req, *args, **kwargs)
                local_ok = bool(result.success)
                if not local_ok:
                    local_err = str(getattr(result, "message", "") or "update_weights_from_distributed failed")
            except Exception as exc:
                local_exc = exc
                local_err = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            except BaseException:
                for model in models:
                    st = _get_state(model)
                    st.native_tainted = True
                    st.native_catalog.clear()
                    st.native_version = None
                raise

            cpu_group = _parallel_context(models[0])[4] if models else None
            if cpu_group is None:
                cpu_group = getattr(self, "tp_cpu_group", None) or getattr(
                    getattr(self, "scheduler", None), "tp_cpu_group", None
                )
            gathered = _all_gather_tp({"ok": local_ok, "err": local_err}, cpu_group)
            failed = [
                str(g.get("err") or "update_weights_from_distributed failed") for g in gathered if not g.get("ok")
            ]
            if not failed:
                names, shapes, dtypes = recv_req.names or (), recv_req.shapes or (), recv_req.dtypes or ()
                for model in models:
                    st = _get_state(model)
                    if st.native_tainted:
                        continue
                    for name, shape, dtype in zip(names, shapes, dtypes, strict=False):
                        st.native_catalog[str(name)] = ([int(x) for x in shape], str(dtype).removeprefix("torch."))
                    if version is not None:
                        st.native_version = version
                return result

            combined_err = "; ".join(dict.fromkeys(failed))
            for model in models:
                st = _get_state(model)
                st.native_tainted = True
                st.native_catalog.clear()
                st.native_version = None
            if local_exc is not None:
                raise local_exc
            return type(result)(success=False, message=combined_err)

        wrapped_dist._relax_delta_catalog_observer = True
        manager_type.update_weights_from_distributed = wrapped_dist

    orig_ver = getattr(manager_type, "record_weight_version_after_update", None)
    if orig_ver is not None and not getattr(orig_ver, "_relax_delta_version_observer", False):

        @wraps(orig_ver)
        def wrapped_ver(self: Any, weight_version: Any, *args: Any, **kwargs: Any) -> Any:
            result = orig_ver(self, weight_version, *args, **kwargs)
            if weight_version is not None:
                for model in _resolve_manager_models(self):
                    st = _get_state(model)
                    if st.observe_native and not st.native_tainted:
                        st.native_version = str(weight_version)
                        st.native_active_version = str(weight_version)
            return result

        wrapped_ver._relax_delta_version_observer = True
        manager_type.record_weight_version_after_update = wrapped_ver
