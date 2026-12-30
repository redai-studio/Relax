# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Static PP1 checkpoint policies with direct D2H and one-group lookahead."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Callable
from functools import partial, wraps
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from relax.backends.megatron.adaptive_offload_ops import Key, replay_factories, replay_group
from relax.backends.megatron.adaptive_offload_submodules import _checkpoint, _saved_hooks, bind_boundary, boundaries
from relax.backends.megatron.checkpoint_saved_tensors import _Capture, _Saved, _unpack
from relax.backends.megatron.sm_metadata import use_sm_metadata
from relax.utils.distributed_utils import get_gloo_group
from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from relax.backends.megatron.checkpoint_saved_tensors import CheckpointActivationOffload

log = get_logger(__name__)


def _check_ranks(signature: list) -> None:
    if dist.is_initialized():
        group = get_gloo_group()
        gathered = [None] * dist.get_world_size(group)
        dist.all_gather_object(gathered, signature, group=group)
        if any(other != signature for other in gathered):
            raise RuntimeError("Offload registrations differ across ranks")


class AdaptiveOffloadRuntime:
    def __init__(
        self,
        manager: CheckpointActivationOffload,
        layers: list[torch.nn.Module],
        capacity: int,
        *,
        native_mok: bool = False,
        width: int = 1,
    ) -> None:
        if not layers or width < 1 or capacity <= 0:
            raise ValueError("Offload requires decoder layers, a positive checkpoint width and copy budget")
        self.manager, self.width, self.capacity = manager, width, capacity
        self.dma = self.sorted_topk = None
        if not native_mok:
            from megatron.core.transformer.moe.moe_utils import checkpoint_sorted_topk

            self.sorted_topk = checkpoint_sorted_topk
        self.micro, self.live = -1, False
        self.plan, self.operator_keys = {}, {}
        self.resident, self.split = set(), set()
        self.count = Counter()
        self._install_layers(layers)

    def _install_layers(self, layers: list[torch.nn.Module]) -> None:
        uses = Counter(id(m) for layer in layers for _, m in layer.named_modules(remove_duplicate=False))
        factories = replay_factories(layers)
        bindings, signatures, layouts = [], [(len(layers), self.width)], []
        installers = {}
        for start in range(0, len(layers), self.width):
            group = layers[start : start + self.width]
            if any(
                getattr(getattr(layer, "config", None), flag, False)
                for layer in group
                for flag in ("_relax_moe_reuse", "_relax_retain_activations")
            ):
                continue
            operators = replay_group(self, group, start, factories, uses)
            modes = {}
            if operators:
                for ops in operators:
                    self.operator_keys.update(ops.outputs)
                    modes.update({key: spec.mode for key, spec in ops.outputs.items()})
                    layouts.extend(ops.layouts)
                    installers.update(dict.fromkeys(ops.installers))
                    bindings.extend(ops.bindings)
                    signatures.append(("replay", type(layers[ops.index - 1]).__qualname__, tuple(ops.outputs.items())))
            else:
                parts = [list(boundaries(layer)) for layer in group]
                if any(not part for part in parts) or any(uses[id(layer)] > 1 for layer in group):
                    continue
                if any(uses[id(m)] > 1 for part in parts for _, _, _, m in part if m is not None):
                    continue
                for index, part in enumerate(parts, start + 1):
                    for owner, name, kind, module in part:
                        fn, policies = bind_boundary(
                            module, getattr(owner, name), index, kind, self, layers[index - 1]
                        )
                        bindings.append((owner, name, fn))
                        modes.update(policies)
                        signatures.append((name, type(module).__qualname__, tuple(policies.items())))
            for key, mode in modes.items():
                if mode == "recompute":
                    continue
                self.plan[key] = start // self.width
                if mode == "resident":
                    self.resident.add(key)
                if not operators:
                    self.split.add(start // self.width)

        # Check once, before any rank can skip a collective or install a hook.
        _check_ranks(signatures)
        for layout in layouts:
            layout(self.plan)
        for install in installers:
            install()
        for owner, name, fn in bindings:
            setattr(owner, name, fn)
        log.info("Offload registrations: cpu=%d resident=%d", len(self.plan) - len(self.resident), len(self.resident))

    def _wrap(self, layer: torch.nn.Module, key: Key, fn: Callable) -> Callable:
        scoped = partial(self.run, fn)

        @wraps(fn)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if self.micro < 0 or not layer.training or torch.is_inference_mode_enabled():
                return fn(*args, **kwargs)
            if not self.live:
                return scoped(*args, **kwargs)
            if key not in self.plan:
                return _checkpoint(scoped, layer, args, kwargs)
            if key in self.resident:
                return scoped(*args, **kwargs)
            if torch._C._autograd._top_saved_tensors_default_hooks(False) is not None:
                raise RuntimeError("Submodule offload cannot replace an active saved-tensor hook")
            capture = _Capture(self.manager, None, min_elems=1)
            indices, views = {}, []
            micro = self.micro
            stream = torch.cuda.current_stream() if self.manager.device.type == "cuda" else None

            def unpack(saved):
                original = _unpack(saved)
                if not isinstance(saved, _Saved) or saved not in indices:
                    return original
                self._check_micro(micro)
                if stream is not None and stream != torch.cuda.current_stream():
                    raise RuntimeError("Offloaded activations must be unpacked on their original compute stream")
                if not views:
                    views.extend(self.read(key))
                return views[indices[saved]].as_strided(saved.shape, saved.stride)

            with _saved_hooks(capture.pack, unpack):
                result = scoped(*args, **kwargs)
            # Mixed-stream producers retain their native graph. Never replay their collectives twice.
            group = capture.group
            if stream is not None and any(sid != stream.stream_id for sid, _, _ in group.producers):
                return result
            tickets = [s for batch in group.candidates().values() for s in batch]
            if tickets:
                self.finish(key, False, tuple(t.source.as_strided((t.span,), (1,)) for t in tickets))
                for i, ticket in enumerate(tickets):
                    indices[ticket] = i
                    ticket.source.data = self.manager.empty.view(ticket.source.dtype)
            return result

        return wrapped

    def checkpoint(self, start: int, forward: Callable, inputs: tuple, native: Callable) -> Any:
        if start == 0:
            self.start_micro()
        group = start // self.width
        self.live = group in self.split
        try:
            result = self.run(forward, *inputs) if self.live else self.run(native)
        finally:
            self.live = False
        hidden = result[0] if isinstance(result, (tuple, list)) else result
        if self.plan and isinstance(hidden, torch.Tensor) and hidden.requires_grad:
            micro = self.micro

            def backward(grad: torch.Tensor) -> None:
                self._check_micro(micro)
                self.prefetch(group)

            hidden.register_hook(backward)
        return result

    def _check_micro(self, micro: int) -> None:
        if self.micro != micro:
            raise RuntimeError("PP1 offload requires backward before the next microbatch")

    def start_micro(self) -> None:
        # PP1 reuses the pinned arena only after every previous H2D, including unused prefetches.
        if self.manager.device.type == "cuda" and self.micro >= 0:
            if self.dma is None:
                self.manager.d2h.wait_stream(self.manager.h2d)
            elif self.dma["h2d"].tail is not None:
                self.dma["h2d"].tail.wait(self.manager.d2h)
        self.micro += 1
        self.cursor = self.inflight = self.ahead = 0
        self.pending, self.keys = deque(), defaultdict(list)
        self.spec, self.expert_shapes = {}, {}
        self.host, self.loaded = {}, {}

    def run(self, native: Callable, /, *args: Any, **kwargs: Any) -> Any:
        token = self.sorted_topk.set(True) if self.sorted_topk is not None else None
        meta = use_sm_metadata.set(self.dma is None)
        try:
            return native(*args, **kwargs)
        finally:
            use_sm_metadata.reset(meta)
            if token is not None:
                self.sorted_topk.reset(token)

    def hit(self, key: Key) -> bool:
        if key in self.plan and key not in self.spec and self.operator_keys[key].collective:
            raise RuntimeError(f"Missing collective replay {key}")
        return key in self.spec

    def finish(self, key: Key, replay: bool, tensors: tuple[torch.Tensor, ...]) -> None:
        if replay or key not in self.plan:
            return
        if key in self.spec:
            raise RuntimeError(f"Duplicate operator output {key}")
        tickets = self.spec[key] = tuple(_Saved(t) for t in tensors)
        if key in self.resident:
            return

        arena = self.manager.arena.pool
        hosts = []
        for saved in tickets:
            src = saved.source
            if not src.is_contiguous():
                raise ValueError(f"Direct D2H requires contiguous output {key}")
            pos = (self.cursor + 255) & ~255
            self.cursor = pos + src.nbytes
            if self.cursor > arena.nbytes:
                raise RuntimeError(f"Pinned budget exhausted at {key}, increase --checkpoint-offload-mib or recompute")
            host = arena[pos : self.cursor].view(src.dtype).view(src.shape)
            self._copy(host, src, "d2h")
            hosts.append(host)
            # record_stream protects the allocation. Keep just the autograd version counter.
            saved.source.data = src.new_empty(0)
        self.host[key] = tuple(hosts)
        self.keys[self.plan[key]].append(key)

    def _copy(self, dst: torch.Tensor, src: torch.Tensor, direction: str) -> None:
        self.manager.stats[direction + "_bytes"] += src.nbytes
        if self.manager.device.type != "cuda":
            dst.copy_(src)
            return
        writing = direction == "d2h"
        stream = self.manager.d2h if writing else self.manager.h2d
        current = torch.cuda.current_stream()
        if writing:
            # No forward staging buffer. Apply backpressure only when queued sources exceed the budget.
            while self.pending and self.inflight + src.nbytes > self.capacity:
                event, size = self.pending.popleft()
                if not event.query():
                    event.wait(current)
                self.inflight -= size
        if self.dma is not None:
            event = self.dma[direction].submit(dst, src.detach(), None if writing else self.dma["d2h"].tail)
        else:
            stream.wait_stream(current)
            if not writing:
                stream.wait_stream(self.manager.d2h)
            with torch.cuda.stream(stream):
                dst.copy_(src, non_blocking=True)
                (src if writing else dst).record_stream(stream)
                if writing:
                    event = stream.record_event()
        if writing:
            self.pending.append((event, src.nbytes))
            self.inflight += src.nbytes

    def _load(self, key: Key) -> None:
        hosts = self.host[key]
        tensors = tuple(torch.empty_like(h, device=self.manager.device) for h in hosts)
        for dst, host in zip(tensors, hosts, strict=True):
            self._copy(dst, host, "h2d")
            self.ahead += host.nbytes
        ready = None
        if self.manager.device.type == "cuda":
            ready = self.manager.h2d.record_event() if self.dma is None else self.dma["h2d"].tail
        self.loaded[key] = tensors, ready

    def prefetch(self, group: int) -> None:
        for g in (group, group - 1):
            for key in self.keys.get(g, ()):
                if key in self.loaded or key not in self.host:
                    continue
                if self.ahead + sum(t.nbytes for t in self.host[key]) > self.capacity:
                    return
                self._load(key)

    def read(self, key: Key) -> tuple[torch.Tensor, ...]:
        self.count["read", key[1]] += 1
        tickets = self.spec[key]
        if not tickets:
            raise RuntimeError(f"Duplicate replay {key}")
        self.spec[key] = ()  # Preserve hit() for dependent operators without retaining their storage.
        originals = tuple(t.unpack() for t in tickets)
        if key in self.resident:
            return originals
        if key not in self.loaded:
            self._load(key)
        tensors, ready = self.loaded.pop(key)
        del self.host[key]
        self.ahead -= sum(t.nbytes for t in tensors)
        if ready is not None:
            stream = torch.cuda.current_stream()
            ready.wait(stream)
            for t in tensors:
                t.record_stream(stream)
        return tensors
