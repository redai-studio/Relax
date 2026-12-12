# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Opportunistic local result reuse inside native Megatron checkpoints."""

from __future__ import annotations

import sys
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial, wraps
from pathlib import Path
from threading import Thread
from typing import Any, Callable

import torch

from relax.utils.activation_replay import Compute, Values, active_replay, replay_or_run
from relax.utils.activation_transfer import Transfer, TransferQueue, TransferRequest, priority_scalar
from relax.utils.logging_utils import get_logger

from .activation_policy import Cost, Key, choose


logger = get_logger(__name__)
_MIB = 1 << 20
_COPY_BYTES = 64 * _MIB


def _host_budget(local_ranks: int) -> int:
    """Share at most half the currently available node/container RAM between
    local ranks."""
    with Path("/proc/meminfo").open() as info:
        available = next(int(line.split()[1]) * 1024 for line in info if line.startswith("MemAvailable:"))
    for maximum, used in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        try:
            available = min(available, int(Path(maximum).read_text()) - int(Path(used).read_text()))
        except (OSError, ValueError):
            continue
    return max(0, available) // (2 * max(1, local_ranks))


def _stamp() -> torch.cuda.Event:
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


@dataclass
class _Probe:
    key: Key
    size: int
    start: torch.cuda.Event
    end: torch.cuda.Event


@dataclass
class _Entry:
    """One lease per invocation.

    A missed prefetch still owns its buffers until DMA completes.
    """

    signature: tuple
    host: torch.Tensor
    specs: list[tuple[torch.Size, torch.dtype, int] | None] = field(default_factory=list)
    tickets: list[Transfer] = field(default_factory=list)
    values: Values | None = None
    released: bool = False
    complete: bool = False

    def ready(self) -> bool:
        if not self.complete:
            self.complete = all(ticket.query() for ticket in self.tickets)
        return self.complete

    def spill(self, values: Values, gate: torch.cuda.Event, label: str, batch: list[TransferRequest]) -> None:
        offset = 0
        for tensor in values:
            if tensor is None:
                self.specs.append(None)
                continue
            size = tensor.nbytes
            self.specs.append((tensor.shape, tensor.dtype, size))
            src = tensor.detach().view(-1).view(torch.uint8)
            req = TransferRequest(self.host[offset : offset + size], src, _COPY_BYTES, (gate,), label)
            batch.append(req)
            self.tickets.append(req.ticket)
            offset += size

    def prefetch(self, rt: _Runtime, label: str, batch: list[TransferRequest]) -> None:
        values = []
        offset = 0
        self.complete = False
        self.tickets.clear()
        # Reuse compute-stream allocator blocks. The gate protects their previous uses.
        gate = torch.cuda.current_stream(rt.device).record_event()
        for spec in self.specs:
            if spec is None:
                values.append(None)
                continue
            shape, dtype, size = spec
            value = torch.empty(shape, dtype=dtype, device=rt.device)
            values.append(value)
            req = TransferRequest(
                value.view(-1).view(torch.uint8), self.host[offset : offset + size], _COPY_BYTES, (gate,), label
            )
            batch.append(req)
            self.tickets.append(req.ticket)
            offset += size
        self.values = tuple(values)


class _Runtime:
    """One per decoder.

    Decisions and leases are owned by the training thread.
    """

    def __init__(self, device: torch.device, local_ranks: int):
        self.device = device
        self.downloads = TransferQueue(torch.cuda.Stream(device=device), "d2h")
        self.h2d = torch.cuda.Stream(device=device)
        self.uploads = TransferQueue(self.h2d, "h2d")
        self.host_limit = _host_budget(local_ranks)
        self.slots: dict[Key, torch.Tensor] = {}
        self.allocated_host = 0
        self.allocating: Thread | None = None
        self.leases: dict[Key, _Entry] = {}
        self.costs: dict[Key, Cost] = {}
        self.plan: dict[Key, int] = {}
        self.samples: list[tuple[_Group, _Group]] = []
        self.stats: Counter = Counter()
        self.attempts: Counter = Counter()
        self.hits: Counter = Counter()
        self.peak = 0
        self.reserved = 0
        self.budget = 0
        self.slack = 0
        self.steps = 0
        self.paused = False
        self.rates = {"d2h": 0.0, "h2d": 0.0}
        self.timings: list[tuple[str, int, Transfer]] = []

    def room(self, needed: int) -> bool:
        if self.paused or not 0 < needed <= self.budget:
            return False
        held = 0
        for key, lease in list(self.leases.items()):
            if not lease.ready():
                held += lease.host.nbytes
            elif lease.released:
                del self.leases[key]
            elif lease.values is not None:
                held += lease.host.nbytes
        # The baseline peak includes the native fallback. Keep additional
        # slack for allocator rounding, dynamic MoE workspaces and delayed frees.
        return (
            held + needed <= self.budget
            and torch.cuda.memory_allocated(self.device) + held + 2 * needed + self.slack < self.peak
        )

    def _prime(self) -> None:
        if self.allocating is not None and self.allocating.is_alive():
            return
        missing = [(k, n) for k, n in self.plan.items() if k not in self.slots]
        if not missing:
            return

        def allocate() -> None:
            with torch.cuda.device(self.device):
                for key, size in missing:
                    if self.allocated_host + size > self.host_limit:
                        continue
                    try:
                        self.slots[key] = torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=True)
                        self.allocated_host += size
                    except (RuntimeError, MemoryError) as exc:
                        logger.warning("Activation host allocation declined: %s", exc)
                        return

        self.allocating = Thread(target=allocate, name="activation-pin", daemon=True)
        self.allocating.start()

    def _measure(self) -> None:
        remaining = []
        for group, later in self.samples:
            if not all(p.end.query() for p in group.probes) or not later.end.query() or not later.backward.query():
                remaining.append((group, later))
                continue
            fwd = group.end.elapsed_time(later.end)
            bwd = later.backward.elapsed_time(group.backward)
            for probe in group.probes:
                ms = probe.start.elapsed_time(probe.end)
                if probe.key in self.costs:
                    self.costs[probe.key].observe(probe.size, ms, fwd, bwd)
                else:
                    self.costs[probe.key] = Cost(group.index, probe.size, ms, fwd, bwd)
        self.samples = remaining
        pending = []
        for direction, size, ticket in self.timings:
            if not ticket.query():
                pending.append((direction, size, ticket))
                continue
            ms = ticket.start.elapsed_time(ticket.result())
            if ms > 0:
                rate = size / ms
                prev = self.rates[direction]
                self.rates[direction] = 0.9 * prev + 0.1 * rate if prev else rate
        self.timings = pending

    def finish_step(self) -> None:
        self._measure()
        allocated = torch.cuda.max_memory_allocated(self.device)
        reserved = torch.cuda.max_memory_reserved(self.device)
        self.steps += 1
        if self.steps <= 2:
            # No speculative allocations in the two native calibration steps.
            self.peak = max(self.peak, allocated)
            self.reserved = max(self.reserved, reserved)
            self.budget = self.slack = self.peak // 64
        elif self.attempts and (allocated > self.peak or reserved > self.reserved):
            # Repeated overshoots progressively reduce speculation, not the safety margin.
            self.budget //= 2
            self.paused = True
        else:
            self.paused = False
        for key, count in self.attempts.items():
            cost = self.costs[key]
            cost.benefit = 0.5 * (cost.benefit + self.hits[key] / count)
            if cost.benefit <= 0.25:
                cost.benefit = 0.0
        if self.steps >= 2:
            # Bootstrap with a conservative rate until the worker has recorded real DMA times.
            self.plan = choose(
                self.costs, self.host_limit, self.budget, self.rates["d2h"] or 8 * _MIB, self.rates["h2d"] or 8 * _MIB
            )
            self._prime()
        logger.info(
            "Activation replay step=%d allocated=%d peak_limit=%d budget=%d paused=%s next=%s counters=%s GB/s=%s",
            self.steps,
            allocated,
            self.peak,
            self.budget,
            self.paused,
            dict(Counter(k[1] for k in self.plan)),
            dict(self.stats),
            {k: round(v / 1e6, 2) for k, v in self.rates.items()},
        )
        self.stats.clear()
        self.hits.clear()
        self.attempts.clear()
        for lease in self.leases.values():
            lease.released = True
            lease.values = None


class _Group:
    """Captured by exactly one checkpoint closure, never shared by
    microbatches."""

    def __init__(self, rt: _Runtime, index: int, previous: _Group | None):
        self.rt = rt
        self.index = index
        self.previous = previous
        self.occurrences: Counter = Counter()
        self.entries: dict[Key, _Entry] = {}
        self.probes: list[_Probe] = []
        self.replaying = False
        self.later: _Group | None = None
        self.backward: torch.cuda.Event | None = None
        self.end: torch.cuda.Event | None = None
        self.batch: list[TransferRequest] = []

    def _publish(self, queue: TransferQueue) -> None:
        if self.batch:
            for request in self.batch:
                if request.src.nbytes >= _MIB:
                    self.rt.timings.append((queue.direction, request.src.nbytes, request.ticket))
            queue.submit_many(self.batch)
            self.batch = []

    def prefetch(self) -> None:
        for key, entry in self.entries.items():
            if entry.ready() and self.rt.room(entry.host.nbytes):
                entry.prefetch(self.rt, f"{key[1]}/H2D/L{key[0]}", self.batch)
                self.rt.stats["h2d_bytes"] += sum(spec[2] for spec in entry.specs if spec is not None)
        self._publish(self.rt.uploads)

    def run(self, fn: Callable, *args: Any, **kwargs: Any) -> Any:
        replay = torch.is_grad_enabled()
        self.occurrences.clear()
        if replay:
            self.replaying = True
            if self.rt.steps < 2:
                self.backward = _stamp()
            if self.previous is not None:
                self.previous.prefetch()
                if self.previous.end is not None and self.rt.steps < 2:
                    self.previous.later = self
        token = _group.set(self)
        try:
            return fn(*args, **kwargs)
        finally:
            _group.reset(token)
            if replay:
                if self.later is not None and self.probes:
                    self.rt.samples.append((self, self.later))
                for entry in self.entries.values():
                    entry.values = None
                    entry.released = True
                self.entries.clear()
                self.previous = None
            else:
                if self.rt.steps < 2:
                    self.end = _stamp()
                self._publish(self.rt.downloads)

    def invoke(self, layer: int, name: str, signature: tuple, compute: Compute, required_bytes: int) -> Values:
        rt = self.rt
        key = (layer, name, self.occurrences[layer, name])
        self.occurrences[layer, name] += 1
        if self.replaying:
            entry = self.entries.get(key)
            if entry is not None:
                if entry.signature == signature and entry.values is not None and entry.ready():
                    consumer = torch.cuda.current_stream(rt.device)
                    for value in entry.values:
                        if value is not None:
                            value.record_stream(consumer)
                    rt.hits[key] += 1
                    rt.stats[f"{name}/hit"] += 1
                    with torch.profiler.record_function(f"Replay/hit/{name}/L{layer}"):
                        return entry.values
                rt.stats[f"{name}/late"] += 1
            if rt.steps < 2:
                start = _stamp()
                result = compute(False)
                end = _stamp()
                size = sum(x.nbytes for x in result if x is not None)
                self.probes.append(_Probe(key, size, start, end))
                return result
            return compute(False)

        slot = rt.slots.get(key)
        if (
            key not in rt.plan
            or slot is None
            or not rt.room(slot.nbytes)
            or key in rt.leases
            or required_bytes > slot.nbytes
        ):
            rt.stats[f"{name}/skip"] += 1
            return compute(False)
        result = compute(True)
        tensors = [x for x in result if x is not None]
        if (
            not tensors
            or sum(x.nbytes for x in tensors) > slot.nbytes
            or any(
                x.nbytes == 0
                or x.device != rt.device
                or not x.is_contiguous()
                or x.untyped_storage().nbytes() != x.nbytes
                or x.storage_offset()
                or x.is_conj()
                or x.is_neg()
                for x in tensors
            )
        ):
            rt.stats[f"{name}/ineligible"] += 1
            return result
        entry = _Entry(signature, slot)
        entry.spill(result, torch.cuda.current_stream(rt.device).record_event(), f"{name}/D2H/L{layer}", self.batch)
        self.entries[key] = rt.leases[key] = entry
        rt.stats["d2h_bytes"] += sum(x.nbytes for x in tensors)
        rt.attempts[key] += 1
        return result


_group: ContextVar[_Group | None] = ContextVar("activation_group", default=None)
_stack: ContextVar[tuple[_Runtime, list[_Group]] | None] = ContextVar("activation_groups", default=None)


def _install_checkpoint_scope(tp: Any) -> None:
    native = tp.checkpoint
    if getattr(native, "_relax_replay", False):
        return

    @wraps(native)
    def checkpoint(function: Callable, *args: Any, **kwargs: Any) -> Any:
        scope = _stack.get()
        if scope is None or _group.get() is not None:
            return native(function, *args, **kwargs)
        rt, groups = scope
        group = _Group(rt, len(groups), groups[-1] if groups else None)
        groups.append(group)
        return native(partial(group.run, function), *args, **kwargs)

    checkpoint._relax_replay = True
    tp.checkpoint = checkpoint


def _install_fla_scope() -> None:
    # FLA's custom autograd function owns the VJP. Only its pure local
    # subroutine is replaceable, never CP state exchange or persistent state.
    module = sys.modules.get("fla.ops.gated_delta_rule.chunk")
    native = getattr(module, "chunk_gated_delta_rule_fwd", None)
    if native is None or getattr(native, "_relax_replay", False):
        return

    @wraps(native)
    def forward(*args: Any, **kwargs: Any) -> Values:
        if (
            args
            or active_replay.get() is None
            or kwargs.get("cp_context") is not None
            or kwargs.get("initial_state") is not None
            or kwargs.get("output_final_state", True)
            or kwargs.get("use_gate_in_kernel", False)
        ):
            return native(*args, **kwargs)
        q = kwargs["q"]
        signature = (q.shape, q.dtype, kwargs["v"].shape, kwargs.get("chunk_size"), kwargs.get("scale"))
        return replay_or_run("delta_rule", signature, lambda _: native(**kwargs))

    forward._relax_replay = True
    module.chunk_gated_delta_rule_fwd = forward


def _validation_rejected(value: Any) -> bool:
    if isinstance(value, torch.Tensor) and value.is_cuda and value.numel() == 1:
        return bool(priority_scalar(value))
    return bool(value)


def _prioritize_metadata(model: torch.nn.Module, get_runtime: Callable[[], _Runtime | None]) -> None:
    """Give control scalars and MoE metadata priority on their native copy
    paths."""

    from megatron.core import rerun_state_machine

    if hasattr(rerun_state_machine, "_validation_rejected"):
        rerun_state_machine._validation_rejected = _validation_rejected
    qsa = sys.modules.get("megatron.core.transformer.experimental_attention_variant.qsa")
    if hasattr(qsa, "_read_host_scalar"):
        qsa._read_host_scalar = priority_scalar

    def wrap_dispatch(dispatcher: Any) -> None:
        native = dispatcher._maybe_dtoh_and_synchronize

        @wraps(native)
        def dispatch(point: str, *args: Any, **kwargs: Any) -> Any:
            rt = get_runtime()
            if rt is None or dispatcher.drop_and_pad or point != dispatcher.cuda_dtoh_point:
                return native(point, *args, **kwargs)
            with rt.downloads.priority(lambda: dispatcher.d2h_event):
                return native(point, *args, **kwargs)

        dispatcher._maybe_dtoh_and_synchronize = dispatch

    seen = set()
    for module in model.modules():
        dispatcher = getattr(module, "token_dispatcher", None)
        if id(dispatcher) not in seen and callable(getattr(dispatcher, "_maybe_dtoh_and_synchronize", None)):
            wrap_dispatch(dispatcher)
            seen.add(id(dispatcher))


def install(
    model: torch.nn.Module,
    local_ranks: int,
    *,
    modules: tuple[str, ...] | list[str],
) -> None:
    """Restrict optional operator reuse to selected decoder scopes.

    MTP keeps its own checkpoint policy.
    """
    decoder = getattr(getattr(model, "language_model", model), "decoder", None)
    if decoder is None or not hasattr(decoder, "layers"):
        raise ValueError("Activation offload requires a Megatron decoder with an ordered layer stack")
    cfg = decoder.config
    if (
        not cfg.bf16
        or getattr(cfg, "virtual_pipeline_model_parallel_size", None)
        or getattr(cfg, "fp8", None)
        or getattr(cfg, "fp4", None)
        or getattr(cfg, "cuda_graph_impl", "none") not in ("none", None)
        or getattr(cfg, "cpu_offloading", False)
        or getattr(cfg, "fine_grained_activation_offloading", False)
        or cfg.recompute_granularity != "full"
        or cfg.recompute_method != "uniform"
    ):
        raise ValueError("Activation offload requires BF16 with full uniform checkpoints, without VPP or CUDA graphs")
    aliases = {"qsa": "QwenSparseSelfAttention", "gdn": "GatedDeltaNet", "attention": "self_attention"}
    selectors = {aliases.get(name, name) for name in modules}

    def matches(module: torch.nn.Module, boundary: str) -> set[str]:
        names = {t.__name__ for t in type(module).__mro__ if t not in (object, torch.nn.Module)}
        return selectors.intersection(names | {boundary})

    matched = selectors.intersection({"auto"})
    if "auto" in selectors and len(selectors) != 1:
        raise ValueError("Use auto alone or specify an explicit module list")
    targets = []
    for layer in decoder.layers:
        attention = getattr(layer, "self_attention", None)
        whole = matches(layer, "layer")
        selected = matches(attention, "self_attention") if isinstance(attention, torch.nn.Module) else set()
        matched.update(whole | selected)
        if "auto" in selectors or whole:
            targets.append((layer, layer.layer_number))
        elif selected:
            targets.append((attention, layer.layer_number))

    if cfg.pipeline_model_parallel_size > 1:
        from megatron.core import parallel_state

        group = parallel_state.get_pipeline_model_parallel_group()
        stage_matches = [None] * torch.distributed.get_world_size(group)
        torch.distributed.all_gather_object(stage_matches, matched, group=group)
        matched = set().union(*stage_matches)
    missing = selectors - matched
    if missing:
        raise ValueError(f"No decoder layer or self-attention matched: {', '.join(sorted(missing))}")
    if not targets:
        return

    from megatron.core import tensor_parallel

    _install_checkpoint_scope(tensor_parallel)
    _install_fla_scope()
    runtime = None

    def wrap(target: torch.nn.Module, number: int) -> None:
        native = target.forward

        @wraps(native)
        def scoped(*args: Any, **kwargs: Any) -> Any:
            group = _group.get()
            if group is None:
                return native(*args, **kwargs)
            token = active_replay.set(partial(group.invoke, number))
            try:
                return native(*args, **kwargs)
            finally:
                active_replay.reset(token)

        target.forward = scoped

    for module, number in targets:
        wrap(module, number)
    _prioritize_metadata(model, lambda: runtime)
    original = decoder.forward

    @wraps(original)
    def forward(*args: Any, **kwargs: Any) -> Any:
        nonlocal runtime
        if not decoder.training or not torch.is_grad_enabled():
            return original(*args, **kwargs)
        if runtime is None:
            hidden = args[0] if args else kwargs.get("hidden_states")
            device = (
                hidden.device
                if isinstance(hidden, torch.Tensor)
                else torch.device("cuda", torch.cuda.current_device())
            )
            runtime = _Runtime(device, local_ranks)
            model._relax_activation_runtime = runtime
        token = _stack.set((runtime, []))
        try:
            return original(*args, **kwargs)
        finally:
            _stack.reset(token)

    decoder.forward = forward
