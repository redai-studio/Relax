# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Offload the tensors saved by a live checkpoint closure."""

from __future__ import annotations

import ctypes
import os
import weakref
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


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


class _Saved:
    __slots__ = ("source", "version", "shape", "stride", "span")

    def __init__(self, tensor: Tensor) -> None:
        self.source = tensor.detach()
        self.version = None if tensor.is_inference() else tensor._version
        self.shape = tensor.shape
        self.stride = tensor.stride() if tensor.layout is torch.strided else ()
        self.span = 0

    def unpack(self) -> Tensor:
        if self.version is not None and self.source._version != self.version:
            raise RuntimeError("A tensor saved for backward was modified in-place")
        return self.source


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


class _Capture:
    """Collect unique, transferable autograd views for one submodule invocation."""

    def __init__(self, manager: CheckpointActivationOffload) -> None:
        self.manager = manager
        self.pending: dict[tuple, _Saved] = {}
        self.originals: list[tuple[int, weakref.ReferenceType[Tensor]]] = []
        self.excluded: set[int] = set()
        self.producers: set[tuple[int, int, int]] = set()

    def pack(self, tensor: Tensor) -> Any:
        if tensor.is_inference():
            return tensor
        if type(tensor) is not Tensor or tensor.layout != torch.strided or tensor.device != self.manager.device:
            return (tensor if tensor._grad_fn is None else tensor.detach()), tensor._version
        storage = tensor.untyped_storage()._cdata
        if _backend_owned(tensor) or self.manager.is_discarded(tensor):
            self.excluded.add(storage)
        if (
            not tensor.numel()
            or storage in self.manager.persistent
            or storage in self.excluded
            or tensor.is_conj()
            or tensor.is_neg()
            or tensor.is_quantized
        ):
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
        if tensor.is_cuda:
            self.producers.add(torch._C._cuda_getCurrentStream(self.manager.device_index))
        return saved

    def candidates(self) -> tuple[_Saved, ...]:
        # Modules can mark an alias as backend-owned after its first use.
        for storage, ref in self.originals:
            original = ref()
            if original is not None and _backend_owned(original):
                self.excluded.add(storage)
        return tuple(
            saved
            for key, saved in self.pending.items()
            if key[0] not in self.excluded
            and saved.source._version == saved.version
            and not self.manager.is_discarded(saved.source)
            and (saved.source.storage_offset() + saved.span) * saved.source.element_size()
            <= saved.source.untyped_storage().nbytes()
        )


class CheckpointActivationOffload:
    """Own the per-rank pinned buffer and copy streams shared by both offload paths."""

    def __init__(self, model: nn.Module, *, capacity_bytes: int) -> None:
        from megatron.core.tensor_parallel.random import is_checkpoint_without_output_tensor

        if capacity_bytes <= 0:
            raise ValueError("Pinned activation capacity must be positive")
        self.is_discarded = is_checkpoint_without_output_tensor
        self.stats: Counter[str] = Counter()
        self.device_index = torch.cuda.current_device()
        self.device = torch.device("cuda", self.device_index)
        self.pool = _pinned_pool(capacity_bytes, self.device)
        self.h2d = torch.cuda.Stream(device=self.device)
        self.d2h = torch.cuda.Stream(device=self.device)
        self.refresh(model)

    def refresh(self, model: nn.Module) -> None:
        self.persistent = {
            t.untyped_storage()._cdata
            for tensors in (model.named_parameters(), model.named_buffers())
            for _, t in tensors
            if t.device == self.device and t.layout == torch.strided
        }
