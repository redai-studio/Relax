# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Offload saved tensors at selected Megatron decoder checkpoint boundaries."""

from __future__ import annotations

import weakref
from contextvars import ContextVar
from functools import partial, wraps
from pathlib import Path
from threading import RLock
from typing import Any, Iterator

import torch

from relax.utils.activation_transfer import Transfer, TransferQueue


_COPY_BYTES = 16 << 20
_PREFETCH_BYTES = 4 << 30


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


class _PinnedBlock:
    """Reserve capacity on the producer, allocate pages only on the D2H
    worker."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer: torch.Tensor | None = None

    def allocate(self, size: int, dtype: torch.dtype) -> torch.Tensor:
        if self.buffer is None:
            self.buffer = torch.empty(self.capacity, dtype=torch.uint8, device="cpu", pin_memory=True)
        return self.buffer[:size].view(dtype)


class _Pool:
    """A bounded set of pinned buffers.

    Reuse is gated by the last transfer on each buffer.
    """

    def __init__(self, limit: int):
        self.limit = limit
        self.reserved = 0
        self.free: dict[int, list[tuple[_PinnedBlock, Transfer]]] = {}
        self.lock = RLock()

    def take(self, size: int) -> _PinnedBlock | None:
        with self.lock:
            # Match pinned allocator size classes. Small saves must not strand a GiB slab.
            capacity = 1 << (size - 1).bit_length()
            slots = self.free.get(capacity, [])
            for i in range(len(slots) - 1, -1, -1):
                if slots[i][1].host_reusable():
                    return slots.pop(i)[0]
            if self.reserved + capacity > self.limit:
                return None
            self.reserved += capacity
            return _PinnedBlock(capacity)

    def put(self, buf: _PinnedBlock, transfer: Transfer) -> None:
        with self.lock:
            self.free.setdefault(buf.capacity, []).append((buf, transfer))


def _version_witness(value: torch.Tensor) -> torch.Tensor:
    # Only rebind our private detached alias. It shares the original version counter but
    # must not own the old GPU storage after D2H. set_() would bump that counter itself.
    witness = value.detach()
    witness.data = value.new_empty(0)
    return witness


def _resident(t: torch.Tensor) -> tuple[torch.Tensor, int | None]:
    return t.detach(), None if t.is_inference() else t._version


class _Runtime:
    def __init__(self, device: torch.device, local_ranks: int):
        self.device = device
        self.downloads = TransferQueue.for_device(device, "d2h")
        self.uploads = TransferQueue.for_device(device, "h2d")
        self.pool = _Pool(_host_budget(local_ranks))
        # Sample the CUDA driver once. Layer decisions only read CPU-side allocator counters.
        free, total = torch.cuda.mem_get_info(device)
        self.limit = max(0, free + torch.cuda.memory_reserved(device) - total // 5)


class _Save:
    """One saved tensor.

    The download queue owns the source until its last chunk.
    """

    def __init__(self, value: torch.Tensor, buf: _PinnedBlock, rt: _Runtime, label: str):
        self.origin = weakref.ref(value)
        self.version = value._version
        self.witness = _version_witness(value)
        self.shape, self.stride = value.shape, value.stride()
        self.device, self.dtype, self.size = value.device, value.dtype, value.nbytes
        self.value: torch.Tensor | None = None
        self.host: _PinnedBlock | None = buf
        self.ready: Transfer | None = None
        self.lock = RLock()
        producer = torch.cuda.current_stream(value.device).record_event()
        source = value.detach().as_strided((value.numel(),), (1,))
        allocate = partial(buf.allocate, self.size, self.dtype)
        self.done = rt.downloads.submit(allocate, source, _COPY_BYTES, (producer,), label)
        # Autograd may discard a save without ever requesting it back.
        self.lease = weakref.finalize(self, rt.pool.put, buf, self.done)

    def _destination(self) -> torch.Tensor:
        # The worker allocates only when the first H2D chunk can actually issue.
        self.value = torch.empty_strided(self.shape, self.stride, dtype=self.dtype, device=self.device)
        return self.value.as_strided((self.value.numel(),), (1,))

    def restore(self, rt: _Runtime, label: str) -> Transfer:
        with self.lock:
            if self.ready is None:
                assert self.host is not None
                # Once a restore is requested, writing a still-live source
                # out and immediately back cannot release any useful memory.
                source = rt.downloads.reclaim_source(self.done)
                if source is not None:
                    self.value = source.as_strided(self.shape, self.stride)
                    self.ready = self.done
                else:
                    # The worker has published the final D2H event and the
                    # pinned buffer. Completion is checked by the H2D worker.
                    self.done.result(timeout=0)
                    assert self.host.buffer is not None
                    host = self.host.buffer[: self.size].view(self.dtype)
                    self.ready = rt.uploads.submit(self._destination, host, _COPY_BYTES, (self.done,), label)
                # Reuse only after the last transfer in either direction.
                _, put, (buf, _), _ = self.lease.detach()
                put(buf, self.ready)
                self.host = None
            return self.ready

    def unpack(self, rt: _Runtime, label: str) -> torch.Tensor:
        if self.witness._version != self.version:
            raise RuntimeError("A saved activation was modified in-place")
        ready = self.restore(rt, label)
        if ready is not self.done and not ready.done():
            rt.uploads.promote(ready)
        consumer = torch.cuda.current_stream(self.device)
        consumer.wait_event(ready.result())
        assert self.value is not None
        self.value.record_stream(consumer)
        return self.value


class _LayerSaves:
    """Autograd owns the save handles.

    Prefetch never keeps a released graph alive.
    """

    def __init__(self, rt: _Runtime, module: torch.nn.Module, number: int, kind: str = "activation"):
        self.rt = rt
        self.module = module
        self.number = number
        self.kind = kind
        self.label = f"{kind}/D2H/L{number}"
        self.saves: weakref.WeakValueDictionary[int, _Save] = weakref.WeakValueDictionary()
        self.handles: list[weakref.ReferenceType[_Save]] = []

    @torch.compiler.disable
    def pack(self, t: torch.Tensor) -> tuple[torch.Tensor, int | None] | _Save:
        if (
            type(t) is not torch.Tensor
            or t.device.type != "cuda"
            or t.device != self.rt.device
            or t.layout != torch.strided
            or not t.nbytes
            or t.is_inference()
            or t.is_neg()
            or t.is_conj()
            or t.storage_offset() != 0
            or t.untyped_storage().nbytes() != t.nbytes
            or not torch.ops.aten.is_non_overlapping_and_dense.default(t)
        ):
            return _resident(t)
        # FSDP can publish a new weight view inside a submodule pre-hook.
        ptr = t.untyped_storage().data_ptr()
        for tensors in (self.module.parameters(), self.module.buffers()):
            if any(p.device == t.device and p.untyped_storage().data_ptr() == ptr for p in tensors):
                return _resident(t)
        key = id(t)
        saved = self.saves.get(key)
        if saved is not None and saved.origin() is t and saved.version == t._version:
            return saved
        buf = self.rt.pool.take(t.nbytes)
        if buf is None:
            return _resident(t)
        saved = _Save(t, buf, self.rt, self.label)
        self.saves[key] = saved
        self.handles.append(weakref.ref(saved))
        return saved

    def prefetch(self, _grad: torch.Tensor | None) -> None:
        # A competing decoder must not spend the same device headroom. A
        # missed speculative window always has the ordinary unpack path.
        if not self.handles or not self.rt.uploads.prefetch_lock.acquire(blocking=False):
            return
        try:
            # Count queued returns first, so a concurrent allocation can only
            # make the estimate more conservative.
            deferred = self.rt.uploads.deferred_bytes()
            room = self.rt.limit - deferred - torch.cuda.memory_allocated(self.rt.device)
            prefetched = self.rt.uploads.prefetched
            room = min(room, _PREFETCH_BYTES - sum(prefetched.values()))
            label = f"{self.kind}/H2D-prefetch/L{self.number}"
            for ref in reversed(self.handles):
                saved = ref()
                if saved is not None and saved.ready is None and saved.size <= room:
                    if saved.restore(self.rt, label) is not saved.done:
                        prefetched[saved] = saved.size
                        room -= saved.size
        finally:
            self.rt.uploads.prefetch_lock.release()

    @torch.compiler.disable
    def unpack(self, packed: tuple[torch.Tensor, int | None] | _Save) -> torch.Tensor:
        if isinstance(packed, _Save):
            return packed.unpack(self.rt, f"{self.kind}/H2D-on-demand/L{self.number}")
        value, version = packed
        if version is not None and value._version != version:
            raise RuntimeError("A saved activation was modified in-place")
        return value


def _on_gradient(output: Any, saves: _LayerSaves) -> None:
    hidden = output[0] if isinstance(output, tuple) else output
    if isinstance(hidden, torch.Tensor) and hidden.requires_grad:
        hidden.register_hook(saves.prefetch)


def checkpoint_ranges(layers: torch.nn.ModuleList, start: int, end: int) -> Iterator[tuple[int, int, bool]]:
    """Keep contiguous unselected stretches inside their original checkpoint
    group."""
    pending = start
    for index in range(start, end):
        if getattr(layers[index], "_relax_qsa_attention_retained", False):
            if pending < index:
                yield pending, index, True
            yield index, index + 1, False
            pending = index + 1
    if pending < end:
        yield pending, end, True


def _checkpoint_attention_input(layer: torch.nn.Module, batches: ContextVar[list[_LayerSaves] | None]) -> None:
    """Keep the pre-attention residual mix out of the retained attention graph.

    Splitting a uniform checkpoint also exposes its wide residual
    intermediates. The mix returns a tuple including the residual and optional
    None entries. Use non-reentrant checkpointing so these keep their original
    gradient edges.
    """
    mix = getattr(layer, "self_attention_hyper_connection", None)
    if mix is None:
        return
    from torch.utils.checkpoint import checkpoint

    original = mix.forward

    @wraps(original)
    def forward(*args: Any, **kwargs: Any) -> Any:
        if batches.get() is None or not torch.is_grad_enabled() or kwargs.get("mhc_recompute_manager") is not None:
            return original(*args, **kwargs)
        return checkpoint(original, *args, use_reentrant=False, **kwargs)

    mix.forward = forward


def install(
    model: torch.nn.Module,
    local_ranks: int,
    *,
    modules: tuple[str, ...] | list[str],
) -> None:
    """Retain selected layers or their attention on this pipeline stage.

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
        or cfg.recompute_granularity != "full"
        or cfg.recompute_method != "uniform"
    ):
        raise ValueError("Activation offload requires BF16 with full uniform checkpoints, without VPP or CUDA graphs")
    if getattr(cfg, "cpu_offloading", False) or getattr(cfg, "fine_grained_activation_offloading", False):
        raise ValueError("Do not combine selective activation offload with native activation offloading")
    aliases = {"qsa": "QwenSparseSelfAttention", "gdn": "GatedDeltaNet", "attention": "self_attention"}
    selectors = {aliases.get(name, name) for name in modules}

    def matches(module: torch.nn.Module, boundary: str) -> set[str]:
        names = {t.__name__ for t in type(module).__mro__ if t not in (object, torch.nn.Module)}
        return selectors.intersection(names | {boundary})

    matched = set()
    targets = []
    for layer in decoder.layers:
        attention = getattr(layer, "self_attention", None)
        whole = matches(layer, "layer")
        selected = matches(attention, "self_attention") if isinstance(attention, torch.nn.Module) else set()
        matched.update(whole | selected)
        if whole or selected:
            if not whole and not callable(getattr(layer, "_relax_native_forward_mlp", None)):
                raise ValueError(f"Layer {layer.layer_number} lacks the attention/MLP checkpoint boundary")
            target = layer if whole else attention
            name = type(target).__name__
            label = next((alias.upper() for alias, cls in aliases.items() if cls == name), name)
            targets.append((layer, target, label))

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

    from megatron.core import recompute

    native = getattr(decoder, "_relax_native_checkpointed_forward", recompute.checkpointed_forward)
    if not getattr(native, "supports_activation_checkpoint_ranges", False):
        raise ValueError("Selective activation offload requires the matching Relax Megatron checkpoint patch")

    decoder._relax_activation_checkpoint_ranges = partial(checkpoint_ranges, decoder.layers)
    batches: ContextVar[list[_LayerSaves] | None] = ContextVar("decoder_activation_saves", default=None)
    runtime: _Runtime | None = None

    def wrap_module(target: torch.nn.Module, number: int, kind: str) -> None:
        original = target.forward

        @wraps(original)
        def forward(*args: Any, **kwargs: Any) -> Any:
            nonlocal runtime
            batch = batches.get()
            if batch is None:
                return original(*args, **kwargs)
            if not torch.is_grad_enabled():
                raise RuntimeError(f"{kind} L{number} is still enclosed by a reentrant checkpoint")
            if runtime is None:
                runtime = _Runtime(torch.device("cuda", torch.cuda.current_device()), local_ranks)
            saves = _LayerSaves(runtime, target, number, kind)
            with torch.autograd.graph.saved_tensors_hooks(saves.pack, saves.unpack):
                result = original(*args, **kwargs)
            if batch:
                _on_gradient(result, batch[-1])
            batch.append(saves)
            return result

        target.forward = forward

    for layer, target, kind in targets:
        layer._relax_qsa_attention_retained = True  # Native Megatron retained-layer checkpoint hook.
        if target is layer:
            layer._relax_qsa_full_layer_retained = True
        else:
            _checkpoint_attention_input(layer, batches)
        wrap_module(target, layer.layer_number, kind)

    original = decoder.forward

    @wraps(original)
    def forward(*args: Any, **kwargs: Any) -> Any:
        if not decoder.training or not torch.is_grad_enabled():
            return original(*args, **kwargs)
        batch: list[_LayerSaves] = []
        token = batches.set(batch)
        try:
            result = original(*args, **kwargs)
            if batch:
                # The final selected module has no later gradient hook to start its return.
                batch[-1].prefetch(None)
            return result
        finally:
            batches.reset(token)

    decoder.forward = forward
