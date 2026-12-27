# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Reuse each forward expert schedule for the same checkpoint's
recomputation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import triton
import triton.language as tl


_MICROBATCH_CALLS = ("recorded", "hits", "fresh_peak", "fc2_forward", "fc2_recompute", "used_column")


def _key(module: Any) -> tuple:
    policy = module._nvfp4_native_owner_policy
    if (
        policy.state != "ACTIVE"
        or not policy.controller.active
        or policy.in_optimizer_step
        or not module._fsdp_nvfp4_cache_enabled
        or module._routed_weight_view_cache is None
    ):
        raise RuntimeError("MoK schedule does not belong to a live weight generation")
    return (id(module), id(policy), policy.controller.generation, policy.owner_install_epoch, policy.load_epoch)


@dataclass
class Frame:
    key: tuple
    schedule: Any
    versions: tuple
    ready: torch.cuda.Event
    used: bool = False


def _versions(s: Any) -> tuple:
    return tuple(
        (t.data_ptr(), t._version)
        for t in (s.peer_rank, s.peer_token_idx, s.num_tokens, s.tokens_per_expert, s.top_experts)
    )


def _dedup(top: torch.Tensor, w: Any, experts: int) -> torch.Tensor:
    # No unique(), host indices, bincount() with a data-dependent result length, or per-route downloads.
    valid = top >= 0
    card = (top.clamp_min(0) // experts).long()
    counts = torch.zeros((top.shape[0], w.ep_size), dtype=torch.int32, device=top.device)
    counts.scatter_add_(1, card, valid.int())
    local = counts[:, w.ep_rank]
    total = counts.sum()
    unique = (counts > 0).sum()
    return torch.stack((total, total - local.sum(), unique, unique - (local > 0).sum()))


def _validate_routes(old: Any, fresh: Any) -> torch.Tensor:
    # The allocator can leave unused capacity undefined. Compare all padded rows, ignoring the
    # unused slot field only where both peers are the padding sentinel.
    m = old.tokens_per_expert.sum()
    rows = torch.arange(old.peer_rank.numel(), device=old.peer_rank.device, dtype=torch.int32)
    live = rows < m
    return torch.stack(
        (
            (old.tokens_per_expert == fresh.tokens_per_expert).all(),
            (old.num_tokens == fresh.num_tokens).all(),
            (old.top_experts == fresh.top_experts).all(),
            ((old.peer_rank == fresh.peer_rank) | (~live)).all(),
            ((old.peer_token_idx == fresh.peer_token_idx) | (~live) | (old.peer_rank < 0)).all(),
        )
    )


def _save(st: dict, key: str, value: torch.Tensor) -> None:
    host = torch.empty_like(value, device="cpu", pin_memory=True)
    host.copy_(value, non_blocking=True)
    st["readbacks"].append((key, torch.cuda.current_stream(value.device).record_event(), host))


def plan(module: Any, w: Any, top: torch.Tensor, *, recompute: bool) -> Any:
    from mok import functional

    from .runtime import _fence

    tape = module._nvfp4_tape()
    if tape is None or tape.replay != recompute or w.ep_size != 8:
        raise RuntimeError("NVFP4 X replay needs the native one-layer checkpoint tape on EP8")
    update = module._nvfp4_update
    key = (_key(module), id(w), w.ep_rank, w.group_name, update)
    st = getattr(module, "_x_replay_stats", None)
    if st is None:
        st = dict.fromkeys(_MICROBATCH_CALLS, 0)
        st.update(update=update, rebuilt=0, planes=0, bytes=0, readbacks=[])
        module._x_replay_stats = st
    if update != st["update"]:
        raise RuntimeError("Cross-update X schedule reuse")

    def build() -> Any:
        return functional.build_schedule(w, module.mok_config, top, num_local_experts=module.num_local_experts)

    def record() -> Frame:
        if recompute:
            raise RuntimeError("Missing forward MoK assignment")
        s = build()
        st["recorded"] += 1
        st["bytes"] = sum(
            t.numel() * t.element_size()
            for t in (s.peer_rank, s.peer_token_idx, s.num_tokens, s.tokens_per_expert, s.top_experts)
        )
        if update == 1:
            _save(st, "routes", _dedup(top, w, module.num_local_experts))
        return Frame(key, s, _versions(s), torch.cuda.current_stream(top.device).record_event())

    frame = tape.get(("mok_nvfp4_x_plan", id(module)), record)
    if frame.used or frame.key != key or _versions(frame.schedule) != frame.versions:
        raise RuntimeError("Consumed or modified NVFP4 assignment")
    if not recompute:
        return frame.schedule
    frame.used = True
    torch.cuda.current_stream(top.device).wait_event(frame.ready)
    if update <= 2:
        # Includes the original cross-rank input publication barrier.
        fresh = build()
        _save(st, "schedule", _validate_routes(frame.schedule, fresh))
        st["rebuilt"] += 1
    else:
        # Publish the FP8 X buffer before other EP ranks read it. No routing collective.
        _fence(w)
        torch._assert_async((frame.schedule.top_experts == top).all(), "Recomputed expert choices changed")
    st["hits"] += 1
    return frame.schedule


def finish(modules: list, update: int, micro: int) -> dict:
    report = dict.fromkeys((*_MICROBATCH_CALLS, "rebuilt", "planes", "bytes_per_frame"), 0)
    volumes = []
    for layer, module in enumerate(modules):
        st = module._x_replay_stats
        expected = micro if update <= 2 else 0
        if (
            st["update"] != update
            or any(st[k] != micro for k in _MICROBATCH_CALLS)
            or st["rebuilt"] != expected
            or st["planes"] != int(update == 1)
        ):
            raise RuntimeError(f"Incomplete MoK schedule or projections on local layer {layer} at update {update}")
        if len(st["readbacks"]) != expected + int(update == 1) * (micro + 1):
            raise RuntimeError("Missing replay qualification data")
        for kind, event, value in st["readbacks"]:
            if not event.query():
                raise RuntimeError("Asynchronous qualification incomplete at optimizer boundary")
            a = value.numpy()
            if kind == "routes":
                volumes.append([layer, *map(int, a)])
            elif not a.all():
                raise RuntimeError(f"Changed {kind} on layer {layer} at update {update}, correct={a}")
        for k in (*_MICROBATCH_CALLS, "rebuilt", "planes"):
            report[k] += st[k]
        report["bytes_per_frame"] = max(report["bytes_per_frame"], st["bytes"])
        for key in ("fc2_extreme", "dx_extreme"):
            report.setdefault(key, []).append(st[key])
        if update in (1, 5):
            import math

            for name in ["x_check", "fc2_check", "dx_check", "dy_check"]:
                event, host = st[name]
                if not event.query():
                    raise RuntimeError("Delayed error diagnostic incomplete")
                metrics = list(map(float, host.numpy()))
                if not all(math.isfinite(v) for v in metrics):
                    raise RuntimeError("Non-finite peer result")
                report.setdefault(name, []).append(metrics)
        module._x_replay_stats = None
    for key in ("fc2_extreme", "dx_extreme"):
        host = torch.empty(len(modules), dtype=torch.int64, device="cpu", pin_memory=True)
        data = torch.cat(report[key])
        host.copy_(data, non_blocking=True)
        report[key] = (torch.cuda.current_stream(data.device).record_event(), host)
    report["route_samples"] = volumes
    return report


@triton.jit
def _check_bytes(Old, New, Ends, Flags, E: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    n = tl.load(Ends + E - 1).to(tl.int64) * WIDTH
    for tile in range(tl.program_id(0), tl.cdiv(n, BLOCK), tl.num_programs(0)):
        idx = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        a = tl.load(Old + idx, idx < n, 0)
        b = tl.load(New + idx, idx < n, 0)
        if tl.max((a != b).to(tl.int32), 0) != 0:
            tl.atomic_or(Flags, 1, sem="relaxed")


def quantize_x(run: Any, raw: torch.Tensor) -> Any:
    if getattr(run.module, "ddp_nvfp4_compute", False):
        # DDP publishes the recompute input with a fresh schedule and has no owner replay tape.
        run._wire_x = 128
        return run.cast(1, run.h, column=True)
    st = run.module._x_replay_stats
    test = st["update"] == 1 and st["planes"] == 0
    ref = None
    if test:
        from .dy_dispatch import publish_x
        from .runtime import _fence

        publish_x(run.w, raw, 128, local=True)
        _fence(run.w)
        ref = run.cast(1, run.h, column=True)
        _fence(run.w)
        publish_x(run.w, raw, 128)
        _fence(run.w)
    run._wire_x = 128
    st["fresh_peak"] += 1
    result = run.cast(1, run.h, column=True)
    if ref is not None:
        errors = torch.zeros(6, dtype=torch.int32, device=run.device)
        for j, (r, q) in enumerate(((ref.row, result.row), (ref.col, result.col))):
            for i, div in enumerate((2, 16)):
                _check_bytes[(4 * run.sm,)](
                    r[i], q[i], run.ends, errors[j * 3 + i :], E=run.e, WIDTH=run.h // div, BLOCK=8192, num_warps=4
                )
            errors[3 * j + 2].copy_(torch.any(r[2].view(torch.int32) != q[2].view(torch.int32)))
        _save(st, "FP4 X, scales or maxima", errors == 0)
        st["planes"] += 1
    return result
