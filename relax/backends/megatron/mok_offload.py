# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Offload the BF16 MoK activations that are consumed only during backward."""

from dataclasses import replace
from functools import lru_cache
from typing import Any

import torch


BF16_ACTIVATIONS = (
    "x_routed",
    "gate_shared",
    "gate_routed",
    "up_shared",
    "up_routed",
    "hidden_shared",
    "hidden_routed",
)


@lru_cache(maxsize=None)
def transfer_streams(device: int) -> tuple[torch.cuda.Stream, torch.cuda.Stream]:
    # CUDA allocations are cached by stream. Keep the H2D cache reusable across steps.
    return torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)


class MoKPrefetchSlot:
    def __init__(self):
        self.buffers: list[torch.Tensor] = []
        self.consumed = torch.cuda.Event()
        self.in_use = False

    def copy_in(self, sources: dict[int, torch.Tensor], stream: torch.cuda.Stream) -> dict[int, torch.Tensor]:
        if self.in_use:
            raise RuntimeError("MoK prefetch reused a slot before its backward")
        self.in_use = True
        stream.wait_event(self.consumed)
        restored = {}
        for index, (key, host) in enumerate(sources.items()):
            nbytes = host.numel()
            if index == len(self.buffers):
                self.buffers.append(torch.empty(nbytes, dtype=torch.uint8, device=stream.device))
            elif self.buffers[index].numel() < nbytes:
                self.buffers[index] = torch.empty(nbytes, dtype=torch.uint8, device=stream.device)
            target = self.buffers[index][:nbytes]
            target.copy_(host, non_blocking=True)
            restored[key] = target
        return restored

    def release(self) -> None:
        self.consumed.record()
        self.in_use = False


class OffloadedMoKContext:
    def __init__(self, context: Any, d2h: torch.cuda.Stream, h2d: torch.cuda.Stream, slot: MoKPrefetchSlot):
        self.h2d = h2d
        self.slot = slot
        self.metadata = {}
        self.host_buffers = {}
        self.device_buffers = {}
        self.copied = torch.cuda.Event()
        self.ready = None
        self.context = replace(context, **dict.fromkeys(BF16_ACTIVATIONS))
        d2h.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(d2h), torch.profiler.record_function("MoK context D2H"):
            for name in BF16_ACTIVATIONS:
                tensor = getattr(context, name)
                if tensor is None:
                    continue
                storage = tensor.untyped_storage()
                key = storage.data_ptr()
                self.metadata[name] = (key, tensor.dtype, tensor.storage_offset(), tensor.shape, tensor.stride())
                if key in self.host_buffers:
                    continue
                count = storage.nbytes()
                # Copy a storage once and preserve any offsets/strides expected by the MoK kernel.
                source = torch.empty(0, device=tensor.device, dtype=torch.uint8).set_(storage, 0, (count,), (1,))
                host = torch.empty(count, dtype=torch.uint8, device="cpu", pin_memory=True)
                host.copy_(source, non_blocking=True)
                source.record_stream(d2h)
                self.host_buffers[key] = host
            self.copied.record(d2h)

    @property
    def nbytes(self) -> int:
        return sum(buf.numel() for buf in self.host_buffers.values())

    def prefetch(self) -> None:
        if self.ready is not None:
            return
        self.ready = torch.cuda.Event()
        self.h2d.wait_event(self.copied)
        with torch.cuda.stream(self.h2d), torch.profiler.record_function("MoK context H2D"):
            self.device_buffers = self.slot.copy_in(self.host_buffers, self.h2d)
            self.ready.record(self.h2d)

    def restore(self) -> Any:
        self.prefetch()
        stream = torch.cuda.current_stream()
        stream.wait_event(self.ready)
        for buffer in self.device_buffers.values():
            buffer.record_stream(stream)
        restored = {
            name: torch.empty(0, device=self.h2d.device, dtype=dtype).set_(
                self.device_buffers[key].untyped_storage(), offset, shape, stride
            )
            for name, (key, dtype, offset, shape, stride) in self.metadata.items()
        }
        return replace(self.context, **restored)
