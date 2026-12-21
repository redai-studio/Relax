# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Offload the tensors saved by a live checkpoint closure."""

from __future__ import annotations

import ctypes
import os
import threading
import weakref
from collections import Counter
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.autograd.graph import saved_tensors_hooks

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
_ALIGNMENT = 256
_MIN_ELEMENTS = 128 * 1024
_STRIDED = torch.strided
_PARAM = nn.Parameter


def _pinned_pool(size: int, device: torch.device) -> Tensor:
    """First-touch pinned pages on CPUs local to the visible CUDA device."""
    try:
        with Path("/proc/self/maps").open() as maps:
            runtime = next(row.split(maxsplit=5)[-1].strip() for row in maps if "/libcudart.so" in row)
        bus = ctypes.create_string_buffer(32)
        lookup = ctypes.CDLL(runtime).cudaDeviceGetPCIBusId
        lookup.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        if lookup(bus, len(bus), device.index) != 0:
            raise OSError("CUDA PCI bus lookup failed")
        domain, bus_id, slot = bus.value.decode("ascii").lower().split(":")
        pci = f"{int(domain, 16):04x}:{bus_id}:{slot}"
        node = int((Path("/sys/bus/pci/devices") / pci / "numa_node").read_text())
        local = set()
        for entry in Path(f"/sys/devices/system/node/node{node}/cpulist").read_text().strip().split(","):
            first, _, last = entry.partition("-")
            local.update(range(int(first), int(last or first) + 1))
        previous = os.sched_getaffinity(0)
        page_size = os.sysconf("SC_PAGE_SIZE")
        os.sched_setaffinity(0, previous & local)
    except (AttributeError, OSError, StopIteration, ValueError) as exc:
        logger.info("Using the default NUMA policy for pinned activations: %s", exc)
        return torch.empty(size, dtype=torch.uint8, pin_memory=True, device="cpu")
    try:
        pool = torch.empty(size, dtype=torch.uint8, pin_memory=True, device="cpu")
        address = pool.data_ptr()
        data = memoryview((ctypes.c_ubyte * size).from_address(address)).cast("B")
        data[0] = 0
        pages = data[(-address % page_size) :: page_size]
        pages[:] = bytes(len(pages))
        return pool
    finally:
        os.sched_setaffinity(0, previous)


class _Arena:
    """Reserve host storage until both autograd and asynchronous copies release
    it."""

    def __init__(self, size: int, device: torch.device) -> None:
        self.pool = _pinned_pool(size, device)
        self.free = [(0, size)]
        self.retired: list[tuple[int, int, list[torch.cuda.Event]]] = []
        self.lock = threading.Lock()

    def retire(self, start: int, size: int, events: list[torch.cuda.Event]) -> None:
        with self.lock:
            self.retired.append((start, size, events))

    def collect(self) -> None:
        with self.lock:
            pending = []
            available = []
            for start, size, events in self.retired:
                if all(event.query() for event in events):
                    available.append((start, size))
                else:
                    pending.append((start, size, events))
            self.retired = pending
            if available:
                merged = []
                for start, size in sorted(self.free + available):
                    if merged and sum(merged[-1]) == start:
                        offset, length = merged.pop()
                        merged.append((offset, length + size))
                    else:
                        merged.append((start, size))
                self.free = merged

    def acquire(self, count: int, dtype: torch.dtype) -> _Slab | None:
        size = ((count * dtype.itemsize + _ALIGNMENT - 1) // _ALIGNMENT) * _ALIGNMENT
        with self.lock:
            for i, (start, length) in enumerate(self.free):
                if length >= size:
                    host = self.pool.narrow(0, start, count * dtype.itemsize).view(dtype)
                    slab = _Slab(host)
                    weakref.finalize(slab, self.retire, start, size, slab.events)
                    self.free[i : i + 1] = [(start + size, length - size)] if length > size else []
                    return slab
        return None


class _Slab:
    __slots__ = ("__weakref__", "consumers", "events", "gpu", "host", "slot_offset")

    def __init__(self, host: Tensor) -> None:
        self.host = host
        self.gpu: Tensor | None = None
        self.events: list[torch.cuda.Event] = []
        self.consumers: set[tuple[int, int, int]] = set()


class _Saved:
    __slots__ = ("group", "offset", "shape", "slab", "source", "span", "stride", "version")

    def __init__(self, tensor: Tensor) -> None:
        self.source = tensor.detach()
        self.version = None if tensor.is_inference() else tensor._version
        self.shape = tensor.shape
        self.stride = tensor.stride() if tensor.layout is _STRIDED else ()
        self.span = 0
        self.offset = 0
        self.slab: _Slab | None = None
        self.group: _Group | None = None

    def unpack(self) -> Tensor:
        if self.version is not None and self.source._version != self.version:
            raise RuntimeError("A tensor saved for backward was modified in-place")
        slab = self.slab
        if slab is None:
            return self.source
        group = self.group
        if group.ready is None:
            group.reload()
        # Wait for and protect each reloaded slab once per consumer stream.
        key = torch._C._cuda_getCurrentStream(group.manager.device_index)
        gpu = slab.gpu
        if key not in slab.consumers:
            stream = torch.cuda.Stream(stream_id=key[0], device_index=key[1], device_type=key[2])
            if key not in group.consumers:
                end = group.probe.begin(group.sample, "wait", stream) if group.sample is not None else None
                stream.wait_event(group.ready)
                if end is not None:
                    end.record(stream)
                group.consumers.add(key)
            gpu.record_stream(stream)
            slab.consumers.add(key)
        return gpu.as_strided(self.shape, self.stride, gpu.storage_offset() + self.offset)


def _unpack(saved: Any) -> Tensor:
    if type(saved) is tuple:
        tensor, version = saved
        if tensor._version != version:
            raise RuntimeError("A tensor saved for backward was modified in-place")
        return tensor
    if type(saved) is _Saved:
        return saved.unpack()
    return saved


def _backend_owned(tensor: Tensor) -> bool:
    return getattr(tensor, "_TE_do_not_offload", False) or getattr(tensor, "_do_not_offload", False)


class _Group:
    def __init__(self, manager: CheckpointActivationOffload) -> None:
        self.manager = manager
        self.probe = getattr(manager, "probe", None)
        self.sample = self.probe.current if self.probe is not None and self.probe.active else None
        self.timing = None
        self.pending: dict[tuple, _Saved] = {}
        self.originals: list[tuple[int, weakref.ReferenceType[Tensor]]] = []
        self.excluded: set[int] = set()
        self.producers: set[tuple[int, int, int]] = set()
        self.consumers: set[tuple[int, int, int]] = set()
        self.slabs: list[weakref.ReferenceType[_Slab]] = []
        self.written: torch.cuda.Event | None = None
        self.ready: torch.cuda.Event | None = None
        self.reload_lock = threading.Lock()

    def _pack_candidate(self, tensor: Tensor, storage: int) -> Any:
        if tensor.is_inference():
            return tensor
        if tensor.is_conj() or tensor.is_neg() or tensor.is_quantized:
            return (tensor if tensor._grad_fn is None else tensor.detach()), tensor._version
        if _backend_owned(tensor) or self.manager.is_discarded(tensor):
            self.excluded.add(storage)
            return (tensor if tensor._grad_fn is None else tensor.detach()), tensor._version
        shape = tensor.shape
        stride = tensor.stride()
        if tensor.is_contiguous():
            span = tensor.numel()
        else:
            span = 1 + sum((n - 1) * s for n, s in zip(shape, stride, strict=True))
            if span * tensor.element_size() > max(2 * tensor.nbytes, 4096):
                return (tensor if tensor._grad_fn is None else tensor.detach()), tensor._version
        key = (storage, tensor.storage_offset(), tensor.dtype, shape, stride, tensor._version)
        self.originals.append((storage, weakref.ref(tensor)))
        base = tensor._base
        if base is not None:
            self.originals.append((storage, weakref.ref(base)))
        saved = self.pending.get(key)
        if saved is None:
            saved = _Saved(tensor)
            saved.span = span
            self.pending[key] = saved
        self.producers.add(torch._C._cuda_getCurrentStream(self.manager.device_index))
        return saved

    def flush(self, *, measure_only: bool = False) -> int | None:
        if not self.pending:
            return 0 if measure_only else None
        manager = self.manager
        if not measure_only:
            manager.arena.collect()
            compute = torch.cuda.current_stream(manager.device)
            cur_id = compute.stream_id
            for stream_id, device_index, device_type in self.producers:
                if stream_id != cur_id:
                    producer = torch.cuda.Stream(
                        stream_id=stream_id, device_index=device_index, device_type=device_type
                    )
                    compute.wait_stream(producer)
        for storage, ref in self.originals:
            original = ref()
            if original is not None and _backend_owned(original):
                self.excluded.add(storage)
        batches: dict[torch.dtype, list[_Saved]] = {}
        adaptive = measure_only or (hasattr(self, "slot") and getattr(manager, "s1", None) is not None)
        ranges = {}
        aliases = []
        for key, saved in self.pending.items():
            t = saved.source
            if (
                key[0] in self.excluded
                or t._version != saved.version
                or manager.is_discarded(t)
                or t.storage_offset() + saved.span > t.untyped_storage().nbytes() // t.element_size()
            ):
                continue
            if adaptive and t.is_contiguous():
                # Contiguous reshapes can share the snapshot, but each consumer keeps its own view and version.
                region = (key[0], key[1], t.dtype, saved.span, saved.version)
                owner = ranges.setdefault(region, saved)
                if owner is not saved:
                    aliases.append((saved, owner))
                    continue
            batches.setdefault(t.dtype, []).append(saved)
        self.originals.clear()
        self.pending.clear()
        self.producers.clear()
        if measure_only or hasattr(self, "slot"):
            upper = sum(t.span * t.source.element_size() + _ALIGNMENT for ts in batches.values() for t in ts)
            upper += len(batches) * _ALIGNMENT
            if measure_only:
                return upper
            if getattr(manager, "s1", None) is not None:
                if not batches or (not self.resident and not any(n >= upper for _, n in manager.arena.free)):
                    return
                if not self.slot.allocate(upper):
                    # The forward already ran. Preserve the original saves and demote next step.
                    return
            else:
                self.slot.allocate(upper)
            self.slot_used = 0
        submitted = []
        try:
            for dtype, tickets in batches.items():
                slab = self._offload(dtype, tickets, compute)
                if slab is not None:
                    submitted.append(slab)
        finally:
            if submitted:
                if self.timing is not None:
                    self.timing.record(manager.d2h)
                self.written = manager.d2h.record_event()
                for slab in submitted:
                    slab.events.append(self.written)

        for view, owner in aliases:
            if owner.slab is not None:
                view.offset, view.slab, view.group = owner.offset, owner.slab, self
                manager.stats["alias_bytes"] += view.span * view.source.element_size()
                view.source.data = manager.empty.view(view.source.dtype)

    def _offload(self, dtype: torch.dtype, tickets: list[_Saved], compute: torch.cuda.Stream) -> _Slab | None:
        # Pack a private snapshot. Preserve every source view's alignment and physical strides.
        manager = self.manager
        count = 0
        parts = []
        for saved in tickets:
            t = saved.source
            pad = (t.data_ptr() // t.element_size() - count) % (_ALIGNMENT // t.element_size())
            if pad:
                parts.append(manager.padding.view(dtype)[:pad])
            saved.offset = count + pad
            count = saved.offset + saved.span
            t.record_stream(compute)
            parts.append(t.as_strided((saved.span,), (1,)))
        resident = getattr(self, "resident", False)
        slab = _Slab(manager.empty.view(dtype)) if resident else manager.arena.acquire(count, dtype)
        if slab is None:
            if hasattr(self, "slot"):
                raise RuntimeError("QSA pinned pool exhausted")
            manager.stats["budget_kept_bytes"] += count * dtype.itemsize
            return None
        if hasattr(self, "slot"):
            slab.slot_offset = self.slot_used
            self.slot_used += ((count * dtype.itemsize + _ALIGNMENT - 1) // _ALIGNMENT) * _ALIGNMENT
            snapshot = self.slot.view(slab.slot_offset, count, dtype)
            torch.cat(parts, out=snapshot)
        else:
            snapshot = torch.cat(parts)
        if resident:
            slab.gpu = snapshot
        elif hasattr(self, "staged"):
            # Only the compact snapshot in the bounded lease survives until submission.
            self.staged.append((slab, snapshot))
        else:
            stream = manager.d2h
            stream.wait_stream(compute)
            with torch.cuda.stream(stream):
                try:
                    if self.sample is not None and self.timing is None and getattr(self.probe, "policy", None) is None:
                        self.timing = self.probe.begin(self.sample, "d2h", stream)
                    snapshot.record_stream(stream)
                    slab.host.copy_(snapshot, non_blocking=True)
                except BaseException:
                    slab.events.append(stream.record_event())
                    raise
            manager.stats["d2h_bytes"] += slab.host.nbytes
        self.slabs.append(weakref.ref(slab))
        for saved in tickets:
            saved.slab = slab
            saved.group = self
            # Keep the original version counter without retaining its CUDA storage.
            saved.source.data = manager.empty.view(dtype)
        return None if resident or hasattr(self, "staged") else slab

    def submit_staged(self) -> None:
        stream = self.manager.d2h
        stream.wait_event(self.packed)
        stream.wait_stream(torch.cuda.current_stream(self.manager.device))
        with torch.cuda.stream(stream):
            try:
                for slab, snapshot in self.staged:
                    snapshot.record_stream(stream)
                    slab.host.copy_(snapshot, non_blocking=True)
                    self.manager.stats["d2h_bytes"] += slab.host.nbytes
            finally:
                self.written = stream.record_event()
                for slab, _ in self.staged:
                    slab.events.append(self.written)
                self.slot.written(self.written)
                self.staged.clear()

    def reload(self) -> None:
        with self.reload_lock:
            if self.ready is not None or self.written is None:
                return
            stream = self.manager.h2d
            slabs = [slab for ref in self.slabs if (slab := ref()) is not None]
            with torch.cuda.stream(stream):
                if hasattr(self, "slot"):
                    self.slot.acquire(stream)
                    self.slot.busy = True
                stream.wait_event(self.written)
                end = None
                if self.sample is not None and getattr(self.probe, "policy", None) is None:
                    end = self.probe.begin(self.sample, "h2d", stream)
                try:
                    for slab in slabs:
                        if slab.gpu is None:
                            # This contiguous slab is entirely overwritten before any consumer can see it.
                            host = slab.host
                            if hasattr(self, "slot"):
                                dst = self.slot.view(slab.slot_offset, host.numel(), host.dtype)
                            else:
                                storage = torch.UntypedStorage(host.nbytes, device=self.manager.device)
                                dst = torch.empty(0, dtype=host.dtype, device=self.manager.device)
                                dst.set_(storage, 0, host.shape, host.stride())
                            slab.gpu = dst.copy_(host, non_blocking=True)
                            self.manager.stats["h2d_bytes"] += slab.host.nbytes
                finally:
                    # Protect every pinned lease even if only part of the group was submitted.
                    if end is not None:
                        end.record(stream)
                    done = stream.record_event()
                    for slab in slabs:
                        slab.events[:] = [done]
                self.ready = done
                if hasattr(self, "slot"):
                    weakref.finalize(self, self.slot.release, self.consumers, done)


class _Capture:
    def __init__(self, manager: CheckpointActivationOffload, previous: weakref.ReferenceType[_Group] | None) -> None:
        self.manager = manager
        self.group = _Group(manager)
        self.last = previous
        self._box = [self.group]
        # Bind hot-path globals as locals to keep the per-tensor saved-tensors hook minimal.
        box = self._box
        persistent = manager.persistent
        dev_idx = manager.device_index
        min_elems = _MIN_ELEMENTS
        tensor_cls = Tensor
        param_cls = _PARAM
        strided = _STRIDED
        get_attr = getattr

        def pack(tensor: Tensor) -> Any:
            tp = type(tensor)
            if tp is not tensor_cls:
                if tp is param_cls and not tensor.is_inference():
                    return tensor, tensor._version
                if tensor.is_inference():
                    return tensor
                return (tensor if tensor._grad_fn is None else tensor.detach()), tensor._version
            if tensor.numel() < min_elems:
                if (
                    get_attr(tensor, "_TE_do_not_offload", False) or get_attr(tensor, "_do_not_offload", False)
                ) and tensor.layout is strided:
                    box[0].excluded.add(tensor.untyped_storage()._cdata)
                if tensor.is_inference():
                    return tensor
                return (tensor if tensor._grad_fn is None else tensor.detach()), tensor._version
            if tensor.layout is not strided or not tensor.is_cuda or tensor.device.index != dev_idx:
                if tensor.is_inference():
                    return tensor
                return (tensor if tensor._grad_fn is None else tensor.detach()), tensor._version
            storage = tensor.untyped_storage()._cdata
            if storage in persistent:
                if tensor.is_inference():
                    return tensor
                return (tensor if tensor._grad_fn is None else tensor.detach()), tensor._version
            return box[0]._pack_candidate(tensor, storage)

        self.pack = pack

    def advance(self) -> None:
        self.group.flush()
        if self.group.written is not None:
            self.last = weakref.ref(self.group)
        self.group = _Group(self.manager)
        self._box[0] = self.group


class CheckpointActivationOffload:
    """Manage live saved tensors for independent BF16 checkpoint closures."""

    def __init__(self, model: nn.Module, *, capacity_bytes: int, layers: Iterable[nn.Module]) -> None:
        from megatron.core.tensor_parallel.random import is_checkpoint_without_output_tensor

        if capacity_bytes <= 0:
            raise ValueError("Pinned activation capacity must be positive")
        self.is_discarded = is_checkpoint_without_output_tensor
        self.stats: Counter[str] = Counter()
        self.device_index = torch.cuda.current_device()
        self.device = torch.device("cuda", self.device_index)
        self.arena = _Arena(capacity_bytes, self.device)
        self.h2d = torch.cuda.Stream(device=self.device)
        self.d2h = torch.cuda.Stream(device=self.device)
        self.padding = torch.zeros(_ALIGNMENT, device=self.device, dtype=torch.uint8)
        self.empty = self.padding[:0]
        self.capture: ContextVar[_Capture | None] = ContextVar("checkpoint_activation_capture", default=None)
        self.refresh(model)
        for layer in layers:
            layer.register_forward_pre_hook(self._enter_layer)
            layer.register_forward_hook(self._leave_layer)

    def refresh(self, model: nn.Module) -> None:
        self.persistent = {
            t.untyped_storage()._cdata
            for tensors in (model.named_parameters(), model.named_buffers())
            for _, t in tensors
            if t.device == self.device and t.layout == torch.strided
        }
        self.arena.collect()

    def _enter_layer(self, module: nn.Module, inputs: tuple) -> None:
        if (capture := self.capture.get()) is not None:
            capture.advance()
        elif (probe := getattr(self, "probe", None)) is not None and probe.active and torch.is_grad_enabled():
            probe.replay[id(module)] = probe.begin(probe.index[id(module)], "replay")

    def _leave_layer(self, module: nn.Module, inputs: tuple, output: Any) -> None:
        if (probe := getattr(self, "probe", None)) is not None and probe.active:
            replay_end = probe.replay.pop(id(module), None)
            if replay_end is not None:
                replay_end.record()
        if (capture := self.capture.get()) is not None:
            previous = capture.last
            group = capture.group
            capture.advance()
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            if isinstance(hidden, Tensor) and hidden.requires_grad:
                if group.written is not None:
                    hidden.register_hook(lambda grad: group.reload())
                self.prefetch_after(hidden, previous)

    def run(
        self, function: Callable, inputs: tuple, previous: weakref.ReferenceType[_Group] | None = None
    ) -> tuple[Any, weakref.ReferenceType[_Group] | None]:
        if self.capture.get() is not None or not torch.is_grad_enabled():
            raise RuntimeError("Activation offload requires a top-level differentiable checkpoint closure")
        if torch._C._autograd._top_saved_tensors_default_hooks(False) is not None:
            raise RuntimeError("Activation offload cannot replace an active saved-tensor hook")
        self.stats["executed_chunks"] += 1
        # Carry prefetch across checkpoint groups at the first layer's backward boundary.
        capture = _Capture(self, previous)
        token = self.capture.set(capture)
        try:
            with saved_tensors_hooks(capture.pack, _unpack):
                result = function(*inputs)
                capture.advance()
        finally:
            self.capture.reset(token)
        return result, capture.last

    @staticmethod
    def prefetch_after(hidden: Tensor, handle: weakref.ReferenceType[_Group] | None) -> None:
        if handle is not None and isinstance(hidden, Tensor) and hidden.requires_grad:

            def prefetch(grad: Tensor) -> None:
                if (group := handle()) is not None:
                    group.reload()

            hidden.register_hook(prefetch)
