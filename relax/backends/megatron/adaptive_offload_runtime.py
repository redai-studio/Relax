# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Three-way scheduling of saved activations at PP1 checkpoint boundaries."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from contextvars import ContextVar
from functools import partial, wraps
from statistics import median
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from relax.backends.megatron.adaptive_offload_ops import OutputSpec, replay_factories, replay_group
from relax.backends.megatron.adaptive_offload_plan import Candidate, Key, choose_tiers, net_gain
from relax.backends.megatron.adaptive_offload_pool import Pool
from relax.backends.megatron.adaptive_offload_submodules import (
    _checkpoint,
    _Payload,
    _saved_hooks,
    bind_boundary,
    boundaries,
)
from relax.backends.megatron.checkpoint_saved_tensors import _Capture
from relax.backends.megatron.sm_metadata import use_sm_metadata
from relax.utils.distributed_utils import get_gloo_group
from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from relax.backends.megatron.adaptive_offload_dma import PendingCopy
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
    ring_bytes = 4 << 30

    def __init__(
        self,
        manager: CheckpointActivationOffload,
        layers: list[torch.nn.Module],
        capacity: int,
        *,
        native_mok: bool = False,
        width: int = 1,
    ) -> None:
        self.manager = manager
        self.dma = None
        self.step, self.micro = 0, -1
        self.samples = defaultdict(list)
        self.width = width
        if capacity < 2 << 30:
            raise ValueError("PP1 activation offload needs a 2 GiB ring")
        if not layers or width < 1:
            raise ValueError("Adaptive offload requires decoder layers and a positive checkpoint width")
        # PP1 runs one microbatch at a time. The ring is reused in both
        # directions. Resident graphs keep their original storage in place.
        self.pool = Pool(min(capacity, self.ring_bytes), manager.device)
        self.resident_capacity = capacity - self.pool.capacity
        self.resident = {}
        self.local_gain = {}
        self.groups = (len(layers) + width - 1) // width
        self.producers, self.launches, self.offsets = {}, {}, {}
        self.previous_replay = None
        self.checking = False
        self.shadow_keys: set[Key] = set()
        self.host = manager.arena.pool
        self.plan, self.spec = {}, {}
        self.ready, self.packed, self.consumed = {}, Counter(), set()
        self.rejected, self.pressure = set(), set()
        self.checked_resident: set[Key] = set()
        self.slack, self.replay_ms = {}, {}
        self.count, self.checks = Counter(), []
        self.measure = {}
        self.sizes = {}
        self.compute_stream: torch.cuda.Stream | None = None
        self.kinds: dict[Key, str] = {}
        self.seen, self.ambiguous = set(), set()
        self.sorted_topk = None if native_mok else _sorted_topk()
        self.operator_keys: dict[Key, OutputSpec] = {}
        self.expert_shapes = {}
        self.layout_callbacks = []
        self.reserve = 0
        self._install_layers(layers)
        log.info(
            "ADAPTIVE_OFFLOAD_POOL cap=%s allocated=%s pinned=%s operators=%s",
            capacity,
            self.pool.buffer.nbytes,
            self.host.nbytes,
            dict(Counter(self.kinds.values())),
        )

    def _install_layers(self, layers: list[torch.nn.Module]) -> None:
        self.live = False
        self.moe_keys: set[Key] = set()
        self.invalid: set[Key] = set()
        self.selected_groups: set[int] = set()
        uses = Counter(id(m) for layer in layers for _, m in layer.named_modules(remove_duplicate=False))
        bindings = []
        installers = {}
        factories = replay_factories(layers)
        self.boundary_signatures = {}
        for start in range(0, len(layers), self.width):
            group = layers[start : start + self.width]
            # Megatron's own replay wrappers need the native no-grad forward to
            # populate their queues. Do not split or override those checkpoints.
            if any(
                getattr(getattr(layer, "config", None), flag, False)
                for layer in group
                for flag in ("_relax_moe_reuse", "_relax_retain_activations")
            ):
                continue
            operators = replay_group(self, group, start, factories, uses)
            if operators:
                signature = []
                for ops in operators:
                    self.operator_keys.update(ops.outputs)
                    self.kinds.update({k: k[1] for k in ops.outputs})
                    self.layout_callbacks.extend(ops.layouts)
                    installers.update(dict.fromkeys(ops.installers))
                    bindings.extend(ops.bindings)
                    layer_type = type(layers[ops.index - 1])
                    signature.append(
                        ("replay", layer_type.__module__, layer_type.__qualname__, tuple(ops.outputs.items()))
                    )
                self.boundary_signatures[start // self.width] = signature
                continue
            parts = [list(boundaries(layer)) for layer in group]
            # Splitting a group leaves every uncovered sibling live. Keep an
            # unsupported or shared boundary inside its original checkpoint.
            if any(not part for part in parts) or any(uses[id(layer)] > 1 for layer in group):
                continue
            if any(uses[id(m)] > 1 for part in parts for _, _, _, m in part if m is not None):
                continue
            signature = []
            for index, part in enumerate(parts, start + 1):
                layer = layers[index - 1]
                for owner, name, kind, module in part:
                    fn, keys = bind_boundary(module, getattr(owner, name), index, kind, self, layer)
                    bindings.append((owner, name, fn))
                    self.kinds.update(keys)
                    signature.append((name, type(module).__module__, type(module).__qualname__, tuple(keys)))
                    if kind != "self_attention" and (
                        getattr(layer, "is_moe_layer", False) or hasattr(module, "experts")
                    ):
                        self.moe_keys.update(keys)
            self.boundary_signatures[start // self.width] = signature
        # Validate every registration before mutating any decoder instance.
        for install in installers:
            install()
        for owner, name, fn in bindings:
            setattr(owner, name, fn)
        log.info(
            "ADAPTIVE_OFFLOAD_BUDGET moe_candidates=%d moe_margin=0.15 resident=%d",
            len(self.moe_keys),
            self.resident_capacity,
        )

    def _wrap(self, layer: torch.nn.Module, key: Key, fn: Callable) -> Callable:
        # Megatron replays the callable later, outside the forward's metadata scope.
        scoped = partial(self.run, fn)

        @wraps(fn)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if self.micro < 0 or not layer.training or torch.is_inference_mode_enabled():
                return fn(*args, **kwargs)
            if self.live:
                if key not in self.plan:
                    return _checkpoint(scoped, layer, args, kwargs)
                return self._capture(key, scoped, args, kwargs)
            if self.step < 3 or key in self.shadow_keys:
                if not torch.is_grad_enabled():
                    result = scoped(*args, **kwargs)
                    self.produced(key)
                    return result
                if self.micro <= 3:
                    return self._capture(key, scoped, args, kwargs)
            return scoped(*args, **kwargs)

        return wrapped

    def _capture(self, key: Key, fn: Callable, args: tuple, kwargs: dict) -> Any:
        if key in self.seen:
            self.ambiguous.add(key)
            self.invalid.add(key)
            return fn(*args, **kwargs)
        self.seen.add(key)
        if torch._C._autograd._top_saved_tensors_default_hooks(False) is not None:
            raise RuntimeError("Submodule offload cannot replace an active saved-tensor hook")
        capture = _Capture(self.manager, None, min_elems=1)
        payload = _Payload(self, key)
        timer = self.timer(key)
        with _saved_hooks(capture.pack, payload.unpack):
            result = fn(*args, **kwargs)
        if timer is not None:
            timer.record()
        group = capture.group
        # The PP1 ring retires at decoder-stream boundaries. A submodule
        # saving from an auxiliary stream must keep its original graph.
        if self.compute_stream is not None and (
            torch.cuda.current_stream() != self.compute_stream
            or any(sid != self.compute_stream.stream_id for sid, _, _ in group.producers)
        ):
            self.ambiguous.add(key)
            self.invalid.add(key)
            return result
        batches = group.candidates()
        tickets = [saved for batch in batches.values() for saved in batch]
        # Charge backing storage for views, and the physical span for DMA.
        storage = {s.source.untyped_storage()._cdata: s.source.untyped_storage().nbytes() for s in tickets}
        tensors = tuple(s.source.as_strided((s.span,), (1,)) for s in tickets)
        size = max(sum(storage.values()), sum(_pad(t.nbytes) for t in tensors))
        if self.step < 3:
            if size:
                # Reserve for routing variability once, before the rank-wise maximum.
                # DMA still copies only the actual payload of this microbatch.
                if key in self.moe_keys:
                    size = _pad((size * 115 + 99) // 100)
                self.sizes[key] = max(size, self.sizes.get(key, 0))
            return result
        if not size or size > self.sizes[key]:
            # Forward may already have executed collectives. Never run it twice
            # on one rank. Keep this graph intact and retire the key globally.
            if key not in self.invalid:
                log.info(
                    "ADAPTIVE_OFFLOAD_SIZE step=%d key=%s actual=%d reserved=%d",
                    self.step + 1,
                    key,
                    size,
                    self.sizes[key],
                )
            self.invalid.add(key)
            self.count["fallback", "size"] += 1
            return result
        if key in self.resident:
            self.count["resident", key[1]] += 1
            return result
        shadow = key in self.shadow_keys
        if shadow:
            # Forward writes and backward prefetches reuse the same arena.
            stream = torch.cuda.current_stream()
            if self.dma is None:
                stream.wait_stream(self.manager.d2h)
            elif self.dma["d2h"].tail is not None:
                self.dma["d2h"].tail.wait(stream)
            # A deeper group might never unpack its prefetched tensors.
            for index in self.ready.keys() - self.consumed:
                if index > self.plan[key]:
                    stream.wait_event(self.ready[index])
        self._stage(key, tensors)
        if key not in self.spec:
            # This key is retired globally. Don't also evict its checkpoint neighbour.
            self.pressure.discard(self.plan[key])
            self.invalid.add(key)
            return result
        if shadow:
            # Validate the entire round trip during native replay. Return the
            # original tensors to backward, even on a corrupt transfer.
            w = self.plan[key]
            if self.dma is None and self.ready:
                # transfer() only fences the first live prefetch. This write
                # was submitted later, in the shadow group's native replay.
                self.manager.h2d.wait_stream(self.manager.d2h)
            self.transfer(w)
            # Shadow has no prefetch lead. Do not feed this deliberate wait
            # into the live scheduler's 0.1 ms slowdown detector.
            torch.cuda.current_stream().wait_event(self.ready.pop(w))
            for before, after in zip(tensors, self.spec[key], strict=True):
                # Bound comparison scratch even for multi-GiB submodules.
                src, dst = before.view(torch.uint8), after.view(torch.uint8)
                chunk = 16 << 20
                for start in range(0, src.numel(), chunk):
                    ok = (src[start : start + chunk] == dst[start : start + chunk]).all()
                    self.checks.append((key, ok))
            self.packed[w] = 0
            return result
        for i, ticket in enumerate(tickets):
            payload.indices[ticket] = i
            # Preserve the version counter without retaining the source storage.
            ticket.source.data = self.manager.empty.view(ticket.source.dtype)
        return result

    def checkpoint(self, start: int, forward: Callable, inputs: tuple, native: Callable) -> Any:
        if start == 0:
            self.start_micro()
        self.enter(start + 1, False)
        group = start // self.width
        self.live = group in self.selected_groups
        try:
            result = self.run((lambda: forward(*inputs)) if self.live else native)
        finally:
            self.live = False
        # A live graph has no replay entry. The output gradient marks the
        # same boundary for native, split and fully resident checkpoints.
        hidden = result[0] if isinstance(result, (tuple, list)) else result
        if (
            isinstance(hidden, torch.Tensor)
            and hidden.requires_grad
            and (not self.checking or self.selected_groups or self.operator_keys)
        ):
            hidden.register_hook(lambda grad: self.enter(start + 1, True))
        return result

    def timer(self, key: Key, enabled: bool = True) -> torch.cuda.Event | None:
        if not enabled or self.step >= 3 or self.micro > 3:
            return None
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        self.samples[key].append((a, b))
        return b

    def produced(self, key: Key) -> None:
        if self.step < 3 and self.micro <= 3:
            self.producers[key] = torch.cuda.Event(enable_timing=True)
            self.producers[key].record()

    def hit(self, key: Key) -> bool:
        if key not in self.plan or key in self.shadow_keys:
            return False
        if key not in self.spec and self.operator_keys[key].collective:
            raise RuntimeError(f"Missing planned collective replay {key}")
        return key in self.spec

    def finish(
        self, key: Key, replay: bool, timer: torch.cuda.Event | None, tensors: tuple[torch.Tensor, ...]
    ) -> None:
        """Record one native forward output or compare its checkpoint replay."""
        if timer is not None:
            timer.record()
        if not replay:
            if key in self.producers:
                self.ambiguous.add(key)
            self.produced(key)
        policy = self.operator_keys[key]
        if timer is not None:
            size = sum(_pad(t.nbytes) for t in tensors)
            if policy.dynamic:
                self.sizes[key] = max(self.sizes.get(key, 0), _pad((size * 115 + 99) // 100))
            elif self.sizes.setdefault(key, size) != size:
                self.ambiguous.add(key)
        if key not in self.plan:
            return
        if replay:
            if key in self.shadow_keys and key in self.spec:
                saved = self.read(key)
                if len(saved) != len(tensors):
                    self.rejected.add(key)
                    return
                for x, cached in zip(tensors, saved, strict=True):
                    if x.shape != cached.shape or x.dtype != cached.dtype:
                        self.rejected.add(key)
                    else:
                        self.checks.append((key, torch.all(x == cached)))
            return
        if key in self.spec:
            raise RuntimeError(f"Duplicate operator output {key}")
        n = sum(_pad(t.nbytes) for t in tensors)
        if policy.collective and not 0 < n <= self.sizes[key]:
            raise RuntimeError(f"Planned collective changed shape {key}")
        if not n or n > self.sizes[key]:
            self.count["fallback", "size"] += 1
            return
        if key in self.resident:
            self.spec[key] = [x.detach().clone(memory_format=torch.contiguous_format) for x in tensors]
            self.count["resident", key[1]] += 1
        else:
            self._stage(key, tensors)

    def _stage(self, key: Key, tensors: tuple[torch.Tensor, ...]) -> None:
        """Pack saved storage spans into a ring lease and submit one D2H."""
        w = self.plan[key]
        n = sum(_pad(x.nbytes) for x in tensors)
        # Shadow runs during replay. Only its scheduled slot is free then.
        shadow = key in self.shadow_keys and key not in self.operator_keys
        op = self.operator_keys.get(key)
        mandatory = op is not None and op.collective
        if shadow:
            pos = self.offsets[w]
        elif mandatory:
            waits = self.pool.waits
            pos = self.pool.take(n, torch.cuda.current_stream())
            if pos is None:
                raise RuntimeError(f"Cannot stage planned collective {key}")
            if self.pool.waits != waits:
                self.pressure.add(w)
        else:
            pos = self.pool.take(n, reserve=self.reserve)
        if pos is None:
            self.pressure.add(w)
            self.count["fallback", "ring"] += 1
            return
        rel = self.packed[w]
        self.packed[w] += n
        dst = self.offsets[w] + rel
        buffer = self.pool.buffer
        items = []
        offset = 0
        for x in tensors:
            # Each prefetch destination needs an independent version counter.
            view = torch.empty(0, device=x.device, dtype=x.dtype).set_(
                buffer.untyped_storage(), (dst + offset) // x.element_size(), x.shape
            )
            buffer.narrow(0, pos + offset, x.nbytes).view(x.dtype).view(x.shape).copy_(x.detach())
            items.append(view)
            offset += _pad(x.nbytes)
        done = self._copy(w, False, pos, self.host_start[w] + rel, n)
        if not shadow:
            self.pool.retire(pos, [done])
        self.spec[key] = items
        self.count["save", key[1]] += 1

    def read(self, key: Key) -> tuple[torch.Tensor, ...]:
        w = self.plan[key]
        if key not in self.resident and w not in self.consumed:
            event = self.ready[w]
            stream = torch.cuda.current_stream()
            start = stream.record_event(torch.cuda.Event(enable_timing=True))
            stream.wait_event(event)
            end = stream.record_event(torch.cuda.Event(enable_timing=True))
            if key not in self.shadow_keys:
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
        if not self.ready and self.dma is None:
            # The two directions reuse exactly the same storage. Do not overwrite
            # the tail of an outstanding forward copy, even from another window.
            self.manager.h2d.wait_stream(self.manager.d2h)
        self.ready[w] = self._copy(w, True, self.offsets[w], self.host_start[w], n)

    def _copy(self, w: int, reload: bool, pos: int, begin: int, n: int) -> torch.cuda.Event | PendingCopy:
        gpu = self.pool.buffer.narrow(0, pos, n)
        cpu = self.host.narrow(0, begin, n)
        tag = "h2d" if reload else "d2h"
        dst, src = (gpu, cpu) if reload else (cpu, gpu)
        self.manager.stats[tag + "_bytes"] += n
        if self.dma is not None:
            # PP1 reuses the whole forward ring for prefetch. Include even
            # D2H chunks not yet submitted when the backward starts.
            dependency = self.dma["d2h"].tail if reload else None
            return self.dma[tag].submit(dst, src, self.samples[w, tag], dependency)
        stream = self.manager.h2d if reload else self.manager.d2h
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            start = stream.record_event(torch.cuda.Event(enable_timing=True))
            dst.copy_(src, non_blocking=True)
            end = stream.record_event(torch.cuda.Event(enable_timing=True))
        self.samples[w, tag].append((start, end))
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
        if self.dma is None:
            h2d.wait_event(copy("d2h", d2h, cpu, gpu))
            copy("h2d", h2d, gpu, cpu)
        else:
            written = self.dma["d2h"].submit(cpu, gpu, self.samples["d2h"])
            self.dma["h2d"].submit(gpu, cpu, self.samples["h2d"], written)
        self.probe_mib = size / MIB

    def calibrate(self) -> None:
        metrics = {k: median(a.elapsed_time(b) for a, b in pairs) for k, pairs in self.samples.items() if pairs}
        local_rates = [ms / tag[1] for tag, ms in metrics.items() if isinstance(tag, tuple) and tag[0] == "d2d"]
        if local_rates:
            metrics["d2d"] = median(local_rates)
        # Rank agreement must cover unselected siblings too: they replay
        # inside the split group and may themselves execute collectives.
        metrics["boundaries"] = self.boundary_signatures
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
            group = (key[0] - 1) // self.width
            signature = self.boundary_signatures.get(group)
            if not signature or not all(s.get(key, 0) and m["boundaries"].get(group) == signature for m, s in peers):
                continue
            spec = self.operator_keys.get(key)
            if spec and not spec.dynamic and any(s[key] != self.sizes[key] for _, s in peers):
                continue
            self.sizes[key] = max(s[key] for _, s in peers)
            mib = self.sizes[key] / MIB
            replay = common(key)
            # Native replay snapshots outputs even in HBM, while hooks can
            # retain the original graph. TE grouped GEMM also writes a caller buffer.
            copies = spec.copies if spec else 1
            rebuild = max(m.get(("rebuild", key), 0) for m, _ in peers)
            local = replay - rebuild - copies * mib * self.d2d_ms_per_mib
            resident = local if spec else replay
            if resident > 0:
                self.local_gain[key] = resident
                self.measure[key] = net_gain(mib, local, tuple(self.speeds))
                self.slack[key] = common(("slack", key))
                self.replay_ms[key] = max(m[key] for m, _ in peers)
        log.info("ADAPTIVE_OFFLOAD_D2D ms_per_mib=%s", self.d2d_ms_per_mib)
        log.info("ADAPTIVE_OFFLOAD_CALIB speeds=%s gaps=%s sizes=%s", self.speeds, self.gaps, self.sizes)

    def select(self) -> None:
        previous = {key: key in self.resident for key in self.plan}
        costs = {
            k: Candidate(
                _pad(self.sizes[k]),
                gain,
                self.slack[k],
                self.replay_ms[k],
                self.local_gain.get(k, 0),
                collective=k in self.operator_keys and self.operator_keys[k].collective,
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
        self.offsets = schedule.offsets
        self.launches = defaultdict(list)
        for target, group in sorted(schedule.trigger.items(), reverse=True):
            self.launches[group].append(target)
        log.info("ADAPTIVE_OFFLOAD_PREFETCH triggers=%s offsets=%s", schedule.trigger, self.offsets)
        self.layout()
        # A replacement or a change of tier needs a validated round trip before use.
        self.shadow_keys = {key for key in self.plan if previous.get(key) != (key in self.resident)}
        self.checking = bool(self.shadow_keys)
        # Keep the native checkpoint for changed groups only. Its slots must
        # not be shared with a live sibling during backward validation.
        self.selected_groups.difference_update(self.plan[key] for key in self.shadow_keys)
        log.info(
            "ADAPTIVE_OFFLOAD_SELECTION step=%d shadow=%s pending=%s reused=%d",
            self.step + 1,
            self.checking,
            sorted(self.shadow_keys),
            len(self.plan) - len(self.shadow_keys),
        )

    def layout(self) -> None:
        for key, spec in self.operator_keys.items():
            if spec.requires and (key[0], spec.requires) not in self.plan:
                self.plan.pop(key, None)
        for callback in self.layout_callbacks:
            callback(self.plan)
        # Operator adapters always replay the native checkpoint. Only saved
        # tensor groups switch to live graphs after their shadow validation.
        self.selected_groups = {w for k, w in self.plan.items() if k not in self.operator_keys}
        self.reserve = max(
            (
                _pad(self.sizes[k])
                for k in self.plan
                if k not in self.resident and k in self.operator_keys and self.operator_keys[k].collective
            ),
            default=0,
        )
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
            sum(_pad(self.sizes[k]) for k in self.resident),
            sorted(self.resident),
        )

    def finish_shadow(self) -> None:
        if not self.checking:
            return
        # A missing check on any rank is also a rejection. Never admit a partial replay.
        flags = torch.stack([v for _, v in self.checks]).tolist() if self.checks else []
        checked = self.checked_resident | {k for k, _ in self.checks}
        required = self.shadow_keys
        failed = self.rejected | (required - checked)
        self.shadow_keys.clear()
        self.checked_resident.clear()
        self.rejected.clear()
        failed.update(k for (k, _), good in zip(self.checks, flags, strict=True) if not good)
        bad = set().union(*_gather(failed))
        log.info("ADAPTIVE_OFFLOAD_SHADOW checked=%s mismatch=%s", len(checked), sorted(bad))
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
        self.expert_shapes.clear()
        self.packed.clear()

    def run(self, native: Callable, /, *args: Any, **kwargs: Any) -> Any:
        token = self.sorted_topk.set(True) if self.sorted_topk is not None else None
        meta = use_sm_metadata.set(self.dma is None)
        try:
            return native(*args, **kwargs)
        finally:
            use_sm_metadata.reset(meta)
            if token is not None:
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

    def _retire_candidates(self) -> bool:
        previous = set(self.plan)
        if self.checking:
            self.rejected.update(self.invalid)
        else:
            for key in set().union(*_gather(self.invalid)):
                self.plan.pop(key, None)
        self.invalid.clear()
        self.finish_shadow()
        self.remove_slow(self.report())
        retired = previous - self.plan.keys()
        if not retired:
            return False
        # Never readmit a rejected key. Rebuild the ring offsets and prefetch
        # deadlines from the original calibration for all remaining candidates.
        for key in retired:
            self.measure.pop(key, None)
        log.info("ADAPTIVE_OFFLOAD_REPLAN after_step=%d retired=%s", self.step + 1, sorted(retired))
        return bool(self.measure)

    def advance(self, step: int) -> None:
        if self.step == step:
            return
        if self.dma is not None:
            for channel in self.dma.values():
                channel.flush()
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
            replan = self._retire_candidates()
            self.step, self.micro = step, -1
            if replan:
                self.select()
            else:
                self.layout()
        self.samples.clear()
        self.count.clear()
