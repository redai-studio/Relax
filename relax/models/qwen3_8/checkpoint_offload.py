# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Offload checkpoint boundary tensors without extending their graph
lifetime."""

import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from threading import RLock

import torch


class _PackedBoundary:
    def __init__(self, tensor: torch.Tensor, chunks: list[torch.Tensor], done: torch.cuda.Event):
        self.device, self.shape, self.dtype = (
            tensor.device,
            tuple(tensor.shape),
            tensor.dtype,
        )
        self.previous: weakref.ReferenceType[_PackedBoundary] | None = None
        self.chunks, self.done = chunks, done
        self.restored: torch.Tensor | None = None
        self.ready: torch.cuda.Event | None = None


class CheckpointPrefetchState:
    """Keep one speculative restore; saved autograd objects own all
    payloads."""

    def __init__(self):
        self.pending: list[weakref.ReferenceType[_PackedBoundary]] = []
        self.prefetched: weakref.ReferenceType[_PackedBoundary] | None = None
        self.lock = RLock()

    def prune(self) -> None:
        self.pending[:] = [entry for entry in self.pending if entry() is not None]
        if self.prefetched is not None and self.prefetched() is None:
            self.prefetched = None


@contextmanager
def checkpoint_input_offload(
    boundary: torch.Tensor,
    copy_stream: torch.cuda.Stream | None = None,
    prefetch_state: CheckpointPrefetchState | None = None,
    *,
    chunk_bytes: int,
) -> Iterator[None]:
    """Transfer only this boundary; retain unrelated saved tensors normally."""
    if boundary.device.type != "cuda" or not boundary.is_contiguous():
        raise ValueError("Checkpoint offload requires a contiguous CUDA boundary")
    if chunk_bytes <= 0 or chunk_bytes % boundary.element_size():
        raise ValueError("Chunk bytes must be a positive multiple of element size")
    if prefetch_state is not None and copy_stream is None:
        raise ValueError("Checkpoint prefetch requires a dedicated copy stream")
    boundary_ref = weakref.ref(boundary)
    lock = prefetch_state.lock if prefetch_state is not None else RLock()

    def pack(tensor: torch.Tensor) -> torch.Tensor | _PackedBoundary:
        if tensor is not boundary_ref():
            return tensor
        producer = torch.cuda.current_stream(tensor.device)
        stream = copy_stream if copy_stream is not None else producer
        if copy_stream is not None:
            stream.wait_stream(producer)
            tensor.record_stream(stream)
        chunks = []
        flat = tensor.detach().view(-1)
        elements = chunk_bytes // tensor.element_size()
        with torch.cuda.stream(stream):
            for start in range(0, flat.numel(), elements):
                segment = flat[start : start + elements]
                host = torch.empty(segment.numel(), dtype=tensor.dtype, pin_memory=True)
                host.copy_(segment, non_blocking=True)
                chunks.append(host)
            done = torch.cuda.Event()
            done.record(stream)
        packed = _PackedBoundary(tensor, chunks, done)
        if prefetch_state is not None:
            with lock:
                prefetch_state.prune()
                if prefetch_state.pending:
                    packed.previous = prefetch_state.pending[-1]
                prefetch_state.pending.append(weakref.ref(packed))
        return packed

    def restore(entry: _PackedBoundary, stream: torch.cuda.Stream) -> None:
        if entry.restored is not None:
            return
        with torch.cuda.stream(stream):
            stream.wait_event(entry.done)
            tensor = torch.empty(entry.shape, device=entry.device, dtype=entry.dtype)
            flat = tensor.view(-1)
            offset = 0
            for host in entry.chunks:
                flat[offset : offset + host.numel()].copy_(host, non_blocking=True)
                offset += host.numel()
            ready = torch.cuda.Event()
            ready.record(stream)
        entry.restored, entry.ready = tensor, ready

    def unpack(packed: torch.Tensor | _PackedBoundary) -> torch.Tensor:
        if isinstance(packed, torch.Tensor):
            return packed
        consumer = torch.cuda.current_stream(packed.device)
        stream = consumer if copy_stream is None else copy_stream
        # Autograd workers can release the GIL while enqueueing CUDA copies.
        with lock:
            restore(packed, stream)
            output, ready = packed.restored, packed.ready
            consumer.wait_event(ready)
            output.record_stream(consumer)
            packed.restored = packed.ready = None
            if prefetch_state is not None:
                prefetch_state.prune()
                prefetch_state.pending[:] = [
                    entry for entry in prefetch_state.pending if entry() is not None and entry() is not packed
                ]
                if prefetch_state.prefetched is not None and prefetch_state.prefetched() is packed:
                    prefetch_state.prefetched = None
                if packed.previous is not None and prefetch_state.prefetched is None:
                    following = packed.previous()
                    if following is not None:
                        restore(following, stream)
                        prefetch_state.prefetched = weakref.ref(following)
            return output

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        yield


@contextmanager
def checkpoint_offload_context(
    block: torch.nn.Module,
    hidden_states: torch.Tensor,
    prefetch_state: CheckpointPrefetchState,
    *,
    has_visual_inputs: bool = False,
) -> Iterator[None]:
    """Wrap native Core/Bridge checkpoint calls; one state belongs to one
    forward."""
    from megatron.core.transformer.cuda_graphs import is_graph_capturing, is_graph_warmup

    from relax.utils.env import Envs

    if not Envs.RELAX_QWEN38_CHECKPOINT_CPU_OFFLOAD or is_graph_warmup() or is_graph_capturing():
        yield
        return
    config = block.config
    if (
        not config.bf16
        or config.fp8
        or config.fp4
        or config.distribute_saved_activations
        or has_visual_inputs
        or config.recompute_method != "uniform"
        or config.recompute_num_layers not in (1, 2)
    ):
        raise ValueError(
            "Checkpoint offload requires text-only BF16 uniform1 or uniform2 without distributed saved activations"
        )
    copy_stream = None
    if Envs.RELAX_QWEN38_CHECKPOINT_ASYNC_D2H:
        if not hasattr(block, "_checkpoint_offload_stream"):
            block._checkpoint_offload_stream = torch.cuda.Stream(device=hidden_states.device)
        copy_stream = block._checkpoint_offload_stream
    with checkpoint_input_offload(
        hidden_states,
        copy_stream,
        prefetch_state if Envs.RELAX_QWEN38_CHECKPOINT_H2D_PREFETCH else None,
        chunk_bytes=Envs.RELAX_QWEN38_CHECKPOINT_CHUNK_BYTES,
    ):
        yield
