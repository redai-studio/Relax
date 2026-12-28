# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Three-way scheduling of local decoder kernels inside PP1 native
checkpoints."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from contextvars import ContextVar
from functools import wraps
from statistics import median
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from relax.backends.megatron.adaptive_offload_ops import CORE, GROUPED, operator, wrap_operator
from relax.backends.megatron.adaptive_offload_plan import Candidate, Key, choose_tiers, net_gain, resident_gain
from relax.backends.megatron.adaptive_offload_pool import Pool, align
from relax.utils.distributed_utils import get_gloo_group
from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from relax.backends.megatron.checkpoint_saved_tensors import CheckpointActivationOffload

log = get_logger(__name__)
MIB = 1 << 20


def _pad(size: int) -> int:
    return (size + 255) & ~255


def _gather(value: Any) -> list:
    if not dist.is_initialized():
        return [value]
    group = get_gloo_group()
    data = [None] * dist.get_world_size(group)
    dist.all_gather_object(data, value, group=group)
    return data


def _sorted_topk() -> ContextVar:
    from megatron.core.transformer.moe.moe_utils import checkpoint_sorted_topk

    return checkpoint_sorted_topk


class AdaptiveOffloadRuntime:
    def __init__(
        self,
        manager: CheckpointActivationOffload,
        layers: list[torch.nn.Module],
        capacity: int,
        *,
        native_mok: bool = False,
        width: int = 1,
        max_tokens: int | None = None,
    ) -> None:
        self.manager = manager
        self.step, self.micro = 0, -1
        self.samples = defaultdict(list)
        self.native_mok, self.width, self.max_tokens = native_mok, width, max_tokens
        if capacity < 2 << 30:
            raise ValueError("PP1 activation offload needs a 2 GiB ring")
        if not layers or width < 1:
            raise ValueError("Adaptive offload requires decoder layers and a positive checkpoint width")
        # PP1 runs one microbatch at a time. The ring is reused in both
        # directions. Only allocate selected residents after calibration.
        self.pool = Pool(2 << 30, manager.device)
        self.resident_capacity = capacity - self.pool.capacity
        self.resident = {}
        self.resident_buffer = None
        self.local_gain = {}
        self.groups = (len(layers) + width - 1) // width
        self.producers, self.launches, self.offsets = {}, {}, {}
        self.previous_replay = None
        self.checking = False
        self.host = manager.arena.pool
        self.plan, self.spec = {}, {}
        self.gdn_train_layout: set[int] = set()
        self.ready, self.packed, self.consumed = {}, Counter(), set()
        self.rejected, self.pressure = set(), set()
        self.slack, self.replay_ms = {}, {}
        self.count, self.checks = Counter(), []
        self.measure = {}
        self.sizes = {}
        self.active_layer: int | None = None
        self.compute_stream: torch.cuda.Stream | None = None
        self.kinds: dict[Key, str] = {}
        self.signatures, self.returns = {}, {}
        self.seen, self.ambiguous = set(), set()
        self.gdn_dependencies = defaultdict(set)
        self.gdn_seen = set()
        self.sorted_topk = None if native_mok else _sorted_topk()
        # Do not wrap tied modules multiple times or attribute them to the first layer.
        uses = Counter(id(m) for layer in layers for m in layer.modules())
        for n, layer in enumerate(layers, 1):
            for path, mod in layer.named_modules():
                if uses[id(mod)] != 1:
                    continue
                rule = getattr(mod, "gated_delta_rule", None)
                if (
                    getattr(mod, "cp_size", None) == 1
                    and callable(rule)
                    and (
                        getattr(mod, "gdn_backend", None) == "fla"
                        or getattr(rule, "__module__", "").startswith(("fla.", "flash_qla."))
                    )
                ):
                    mod.gated_delta_rule = self._consistent_gdn(mod, n)
                match = operator(mod, path)
                if match is None:
                    continue
                kind, backend = match
                key = n, path or type(mod).__name__
                self.kinds[key] = kind
                mod.forward = wrap_operator(self, key, kind, backend, mod.forward)
            layer.forward = self._layer(layer, n)
        log.info(
            "ADAPTIVE_OFFLOAD_POOL cap=%s allocated=%s pinned=%s operators=%s",
            capacity,
            self.pool.buffer.nbytes,
            self.host.nbytes,
            dict(Counter(self.kinds.values())),
        )

    def _layer(self, layer: torch.nn.Module, index: int) -> Callable:
        """Both passes enter the decoder layer, including delayed checkpoint
        replay."""
        fn = layer.forward

        @wraps(fn)
        def call(*args, **kwargs):
            if not layer.training or torch.is_inference_mode_enabled():
                return fn(*args, **kwargs)
            replay = torch.is_grad_enabled()
            if not replay:
                if index == 1:
                    self.start_micro()
                if (index - 1) % self.width == 0:
                    self.gdn_seen.clear()
            self.enter(index, replay)
            previous, self.active_layer = self.active_layer, index
            try:
                return fn(*args, **kwargs)
            finally:
                self.active_layer = previous

        return call

    def _consistent_gdn(self, att: torch.nn.Module, layer: int) -> Callable:
        """Match FlashQLA's training dispatch only upstream of a cached
        result."""
        rule = att.gated_delta_rule

        @wraps(rule)
        def call(*args, **kwargs):
            if self.step < 3 and not torch.is_grad_enabled():
                self.gdn_seen.add(layer)
            if (
                torch.is_grad_enabled()
                or layer not in self.gdn_train_layout
                or not att.training
                or torch.is_inference_mode_enabled()
                or kwargs.get("cu_seqlens") is None
                or kwargs.get("cp_context") is not None
                or args
                or kwargs["v"].shape[0] != 1
            ):
                return rule(*args, **kwargs)

            # FlashQLA needs both grad mode and one differentiable input for training
            # AutoCP and bidirectional warmup. Keep its graph local to this call.
            with torch.enable_grad():
                kwargs["q"] = kwargs["q"].detach().requires_grad_(True)
                out, state = rule(**kwargs)
            return out.detach(), None if state is None else state.detach()

        return call

    def kernel(self, key: Key, replay: bool, signature: tuple, compute: Callable) -> Any:
        """Only reuse a unique, compatible call from this microbatch.

        Store tensor payloads in the budgeted pools. Keep small scalar fields
        (e.g. FlashAttention sequence lengths) outside the tensor payload.
        """
        # Pool leases retire on the decoder stream. Overlapped shared experts
        # may run on another stream and must not consume or release those leases.
        if self.compute_stream is not None and torch.cuda.current_stream() != self.compute_stream:
            if self.checking:
                self.rejected.add(key)
            return compute()
        call = key, replay
        if call in self.seen or key in self.ambiguous:
            self.ambiguous.add(key)
            self.spec.pop(key, None)
            if self.checking:
                self.rejected.add(key)
            return compute()
        self.seen.add(call)
        if replay and key in self.spec:
            if signature != self.signatures[key]:
                self.count["fallback", "signature"] += 1
                if self.checking:
                    self.rejected.add(key)
                return compute()
            if self.hit(key):
                saved = iter(self.read(key))
                fields = self.returns[key]
                if fields is None:
                    return next(saved)
                return tuple(next(saved) if field is torch.Tensor else field for field in fields)
        timer = self.timer(key, replay)
        result = compute()
        outputs = result if isinstance(result, tuple) else (result,)
        tensors = tuple(t for t in outputs if isinstance(t, torch.Tensor))
        if (
            not tensors
            or any(not isinstance(t, (torch.Tensor, int, float, type(None))) for t in outputs)
            or any(
                t.device != self.pool.buffer.device
                or (not t.is_contiguous() and torch._debug_has_internal_overlap(t) != 0)
                for t in tensors
            )
        ):
            if timer is not None:
                timer.record()
            self.ambiguous.add(key)
            if self.checking:
                self.rejected.add(key)
            return result
        fields = (
            tuple(torch.Tensor if isinstance(t, torch.Tensor) else t for t in outputs)
            if isinstance(result, tuple)
            else None
        )
        if replay and self.checking and key in self.spec and fields != self.returns[key]:
            self.rejected.add(key)
            return result
        self.finish(key, replay, timer, tensors)
        if not replay and key in self.spec:
            self.signatures[key], self.returns[key] = signature, fields
        return result

    def timer(self, key: Key, enabled: bool) -> torch.cuda.Event | None:
        if not enabled or self.step >= 3 or self.micro > 3:
            return None
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        self.samples[key].append((a, b))
        return b

    def hit(self, key: Key) -> bool:
        return not self.checking and key in self.plan and key in self.spec

    def produced(self, key: Key) -> None:
        if self.step < 3 and self.micro <= 3:
            self.gdn_dependencies[key].update(self.gdn_seen)
            self.producers[key] = torch.cuda.Event(enable_timing=True)
            self.producers[key].record()

    def finish(
        self, key: Key, replay: bool, timer: torch.cuda.Event | None, tensors: tuple[torch.Tensor, ...]
    ) -> None:
        if not replay:
            self.produced(key)
        if timer is not None:
            timer.record()
            size = sum(x.nbytes for x in tensors)
            if self.kinds.get(key) == GROUPED:
                size = align(size)  # Expert loads vary across ranks and microbatches.
            elif self.max_tokens:
                # Packed batches may only use a subset of the allowed tokens.
                x = tensors[0]
                rows = x.numel() // x.shape[-1] if x.ndim and x.shape[-1] else 0
                if self.kinds.get(key) == CORE and x.ndim >= 3:
                    rows //= max(1, x.shape[-2])
                if rows and size % rows == 0:
                    size = max(size, size // rows * self.max_tokens)
            self.sizes[key] = max(self.sizes.get(key, 0), size)
        if key not in self.plan:
            return
        if replay:
            if self.checking and key in self.spec:
                old = self.read(key)
                if len(old) != len(tensors):
                    self.rejected.add(key)
                    return
                for new, saved in zip(tensors, old, strict=True):
                    if new.shape != saved.shape or new.dtype != saved.dtype:
                        self.rejected.add(key)
                        return
                    self.checks.append((key, torch.all(new == saved)))
            return
        w = self.plan[key]
        n = sum(t.nbytes for t in tensors)
        if not n or n > self.sizes[key]:
            self.count["fallback", "size"] += 1
            return

        resident = key in self.resident
        if resident:
            buffer = self.resident_buffer
            pos = dst = self.resident[key]
        else:
            # Only local kernels are replayed. TP/EP collectives always execute,
            # so any rank may safely recompute when the ring is full.
            buffer = self.pool.buffer
            pos = self.pool.take(_pad(n))
            if pos is None:
                self.pressure.add(w)
                self.count["fallback", "ring"] += 1
                return
            rel = self.packed[w]
            dst = self.offsets[w] + rel
            self.packed[w] += _pad(n)

        # Pack wider dtypes first to align every view without extra bytes.
        # Return fields in kernel order with independent version counters.
        items = [None] * len(tensors)
        offset = 0
        for i in sorted(range(len(tensors)), key=lambda j: -tensors[j].element_size()):
            x = tensors[i]
            view = torch.empty(0, device=x.device, dtype=x.dtype).set_(
                buffer.untyped_storage(), (dst + offset) // x.element_size(), x.shape, x.stride()
            )
            target = buffer.narrow(0, pos + offset, x.nbytes).view(x.dtype).as_strided(x.shape, x.stride())
            target.copy_(x.detach())
            items[i] = view
            offset += x.nbytes
        if not resident:
            done = self._copy(w, False, pos, self.host_start[w] + rel, n)
            self.pool.retire(pos, [done])
        self.spec[key] = items
        self.count["resident" if resident else "save", key[1]] += 1

    def read(self, key: Key) -> tuple[torch.Tensor, ...]:
        w = self.plan[key]
        if key not in self.resident and w not in self.consumed:
            event = self.ready[w]
            stream = torch.cuda.current_stream()
            start = stream.record_event(torch.cuda.Event(enable_timing=True))
            stream.wait_event(event)
            end = stream.record_event(torch.cuda.Event(enable_timing=True))
            self.samples[w, "wait"].append((start, end))
            self.consumed.add(w)
        self.count["read", key[1]] += 1
        return tuple(t.detach() for t in self.spec[key])

    def enter(self, layer: int, replay: bool) -> None:
        """Prefetch at checkpoint boundaries after previous consumers
        retire."""
        if not replay:
            if self.step < 3 and self.micro == 0 and layer == 1:
                self.probe_bandwidth()
            return
        if (layer - 1) % self.width:
            return
        group = (layer - 1) // self.width
        if self.step < 3:
            if self.micro <= 3:
                mark = torch.cuda.Event(enable_timing=True)
                mark.record()
                if group == self.groups - 1:
                    for key, start in self.producers.items():
                        self.samples["slack", key].append((start, mark))
                elif self.previous_replay is not None:
                    self.samples["gap", group + 1].append((self.previous_replay, mark))
                self.previous_replay = mark
            return
        for target in self.launches.get(group, ()):
            self.transfer(target)

    def transfer(self, w: int) -> None:
        if w in self.ready or not self.packed[w]:
            return
        n = self.packed[w]
        if not self.ready:
            # The two directions reuse exactly the same storage. Do not overwrite
            # the tail of an outstanding forward copy, even from another window.
            self.manager.h2d.wait_stream(self.manager.d2h)
        self.ready[w] = self._copy(w, True, self.offsets[w], self.host_start[w], n)

    def _copy(self, w: int, reload: bool, pos: int, begin: int, n: int) -> torch.cuda.Event:
        gpu = self.pool.buffer.narrow(0, pos, n)
        cpu = self.host.narrow(0, begin, n)
        stream = self.manager.h2d if reload else self.manager.d2h
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            start = stream.record_event(torch.cuda.Event(enable_timing=True))
            dst, src = (gpu, cpu) if reload else (cpu, gpu)
            dst.copy_(src, non_blocking=True)
            end = stream.record_event(torch.cuda.Event(enable_timing=True))
        self.samples[w, "h2d" if reload else "d2h"].append((start, end))
        self.manager.stats["h2d_bytes" if reload else "d2h_bytes"] += n
        return end

    def probe_bandwidth(self) -> None:
        """Time local staging and a PCIe round trip during the first decoder
        layer."""
        local_size = min((128 << self.step) * MIB, self.pool.capacity // 2)
        size = min(256 * MIB, self.host.nbytes, self.pool.capacity)
        gpu = self.pool.buffer[:size]
        cpu = self.host[:size]
        d2h, h2d = self.manager.d2h, self.manager.h2d
        d2h.wait_stream(torch.cuda.current_stream())
        if self.samples["h2d"]:
            d2h.wait_event(self.samples["h2d"][-1][1])
        with torch.cuda.stream(d2h):
            self.pool.buffer[: max(size, local_size)].zero_()

        def copy(tag, stream, dst, src):
            with torch.cuda.stream(stream):
                start = stream.record_event(torch.cuda.Event(enable_timing=True))
                dst.copy_(src, non_blocking=True)
                end = stream.record_event(torch.cuda.Event(enable_timing=True))
            self.samples[tag].append((start, end))
            return end

        # The ring is idle during calibration. Keep both slices disjoint and
        # serialize with the PCIe probes so their timings exclude this copy.
        ring = self.pool.buffer
        copy(("d2d", local_size / MIB), d2h, ring[local_size : 2 * local_size], ring[:local_size])
        h2d.wait_event(copy("d2h", d2h, cpu, gpu))
        copy("h2d", h2d, gpu, cpu)
        self.probe_mib = size / MIB

    def calibrate(self) -> None:
        metrics = {k: median(a.elapsed_time(b) for a, b in pairs) for k, pairs in self.samples.items() if pairs}
        local_rates = [ms / tag[1] for tag, ms in metrics.items() if isinstance(tag, tuple) and tag[0] == "d2d"]
        if local_rates:
            metrics["d2d"] = median(local_rates)
        for key, kind in self.kinds.items():
            if key in self.sizes:
                metrics["kind", key] = kind
        for tag in ("d2h", "h2d"):
            if tag in metrics:
                metrics[tag] /= self.probe_mib
        peers = _gather((metrics, {k: v for k, v in self.sizes.items() if k not in self.ambiguous}))

        def common(key):
            return min(m.get(key, 0) for m, _ in peers)

        if any(common(tag) <= 0 for tag in ("d2h", "h2d", "d2d")):
            raise RuntimeError("Missing adaptive offload transfer calibration")
        self.speeds = [max(m[tag] for m, _ in peers) for tag in ("d2h", "h2d")]
        self.d2d_ms_per_mib = max(m["d2d"] for m, _ in peers)
        self.gaps = [common(("gap", g)) for g in range(self.groups)]
        for key in sorted(self.sizes):
            if not all(s.get(key, 0) and m.get(("kind", key)) == self.kinds.get(key) for m, s in peers):
                continue
            self.sizes[key] = max(s[key] for _, s in peers)
            mib = self.sizes[key] / MIB
            replay = common(key)
            # GroupedLinear has a caller-owned output requiring a second local copy.
            copies = 2 if self.kinds.get(key) == GROUPED else 1
            local = resident_gain(mib, replay, d2d_ms_per_mib=self.d2d_ms_per_mib, copies=copies)
            if local > 0:
                self.local_gain[key] = local
                self.measure[key] = net_gain(mib, local, tuple(self.speeds))
                self.slack[key] = common(("slack", key))
                self.replay_ms[key] = max(m[key] for m, _ in peers)
        log.info("ADAPTIVE_OFFLOAD_D2D ms_per_mib=%s", self.d2d_ms_per_mib)
        log.info("ADAPTIVE_OFFLOAD_CALIB speeds=%s gaps=%s sizes=%s", self.speeds, self.gaps, self.sizes)

    def select(self) -> None:
        costs = {
            k: Candidate(
                _pad(self.sizes[k]),
                gain,
                self.slack[k],
                self.replay_ms[k],
                self.local_gain.get(k, 0),
            )
            for k, gain in self.measure.items()
        }
        schedule, self.resident = choose_tiers(
            costs,
            self.gaps,
            tuple(self.speeds),
            self.pool.capacity,
            int(self.host.nbytes * 0.9 / 1.1),
            self.resident_capacity,
            self.width,
        )
        self.plan = schedule.plan | {key: (key[0] - 1) // self.width for key in self.resident}
        allocated = sum(costs[key].size for key in self.resident)
        self.resident_buffer = (
            torch.empty(allocated, device=self.pool.buffer.device, dtype=torch.uint8) if allocated else None
        )
        self.offsets = schedule.offsets
        self.launches = defaultdict(list)
        for target, group in sorted(schedule.trigger.items(), reverse=True):
            self.launches[group].append(target)
        log.info("ADAPTIVE_OFFLOAD_PREFETCH triggers=%s offsets=%s", schedule.trigger, self.offsets)
        self.checking = bool(self.plan)
        self.layout()

    def layout(self) -> None:
        # Dependencies are observed in execution order, including any earlier
        # FlashQLA layer within the same checkpoint. Never infer them from a layer number.
        self.gdn_train_layout = set().union(*(self.gdn_dependencies[key] for key in self.plan))
        self.used = Counter()
        self.resident = {k: pos for k, pos in self.resident.items() if k in self.plan}
        for key, w in self.plan.items():
            if key not in self.resident:
                self.used[w] += _pad(self.sizes[key])
        self.host_start = {w: sum(v for i, v in self.used.items() if i < w) for w in self.used}
        log.info(
            "ADAPTIVE_OFFLOAD_PLAN step=%d counts=%s bytes=%s layers=%s resident_bytes=%d resident=%s",
            self.step + 1,
            dict(Counter(self.kinds.get(key, key[1]) for key in self.plan)),
            dict(self.used),
            sorted(self.plan),
            self.resident_buffer.nbytes if self.resident_buffer is not None else 0,
            sorted(self.resident),
        )

    def finish_shadow(self) -> None:
        if not self.checking:
            return
        # A missing check on any rank is also a rejection. Never admit a partial replay.
        flags = torch.stack([v for _, v in self.checks]).tolist() if self.checks else []
        failed = self.rejected | (self.plan.keys() - {k for k, _ in self.checks})
        self.rejected.clear()
        failed.update(k for (k, _), good in zip(self.checks, flags, strict=True) if not good)
        bad = set().union(*_gather(failed))
        log.info("ADAPTIVE_OFFLOAD_SHADOW checked=%s mismatch=%s", len(flags), sorted(bad))
        self.checks.clear()
        self.checking = False
        for key in bad:
            self.plan.pop(key, None)
        self.layout()

    def start_micro(self) -> None:
        if self.pool.buffer.is_cuda:
            self.compute_stream = torch.cuda.current_stream()
        # A local replay may decline a prefetched result (e.g. changed expert splits).
        # Its H2D must still finish before forward overwrites the shared arena.
        for w in self.ready.keys() - self.consumed:
            torch.cuda.current_stream().wait_event(self.ready[w])
        self.producers.clear()
        self.previous_replay = None
        self.micro += 1
        self.consumed, self.spec, self.ready = set(), {}, {}
        self.seen.clear()
        self.signatures.clear()
        self.returns.clear()
        self.packed.clear()

    def run(self, start: int, native: Callable) -> Any:
        if self.native_mok:
            return native()
        token = self.sorted_topk.set(True)
        try:
            return native()
        finally:
            self.sorted_topk.reset(token)

    def report(self) -> dict[int, float]:
        vals = {}
        for key, events in self.samples.items():
            if events and all(end.query() for _, end in events):
                vals[key] = [a.elapsed_time(b) for a, b in events]
        waits = {w: max(ts) for (w, tag), ts in vals.items() if tag == "wait"}
        times = {
            tag: round(sum(sum(ts) for (_, t), ts in vals.items() if t == tag), 4) for tag in ("d2h", "h2d", "wait")
        }
        self.count["wait", "ring_reuse"] = self.pool.waits
        self.pool.waits = 0
        log.info(
            "ADAPTIVE_OFFLOAD_ACTUAL step=%d micro=%d counts=%s dma_ms=%s peak_wait_ms=%s",
            self.step + 1,
            self.micro + 1,
            dict(self.count),
            times,
            waits,
        )
        return waits

    def remove_slow(self, waits: dict[int, float]) -> None:
        slow = self.pressure | {w for w, ms in waits.items() if ms > 0.1}
        self.pressure.clear()
        for w in sorted(set().union(*_gather(slow))):
            candidates = [k for k, i in self.plan.items() if i == w and k not in self.resident]
            if candidates:
                key = min(candidates, key=lambda k: self.measure[k] / self.sizes[k])
                del self.plan[key]
                log.info("ADAPTIVE_OFFLOAD_DROP checkpoint=%d key=%s", w, key)

    def advance(self, step: int) -> None:
        if self.step == step:
            return
        if step < 3:
            self.step, self.micro = step, -1
            return
        for events in self.samples.values():
            if events and not events[-1][1].query():
                events[-1][1].synchronize()
        if step == 3:
            self.step, self.micro = step, -1
            self.calibrate()
            self.select()
        else:
            self.finish_shadow()  # Only change the shared plan at a step boundary.
            self.remove_slow(self.report())
            self.step, self.micro = step, -1
            self.layout()
        self.samples.clear()
        self.count.clear()
