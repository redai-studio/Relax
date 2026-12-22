# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Offload saved tensors at selected Megatron decoder checkpoint boundaries."""

from __future__ import annotations

import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial, wraps
from pathlib import Path
from threading import RLock
from time import perf_counter_ns, sleep
from typing import Any, Callable, Iterator

import torch

from relax.utils.activation_transfer import Transfer, TransferQueue


_MIN_BYTES = 1 << 20
_MAX_BYTES = 32 << 20
_MAX_REPLAY_BYTES = 64 << 20
_PROBE_NS = 2_500_000
_PREFETCH_BYTES = 4 << 30


def _host_budget(local_ranks: int) -> int:
    """Split half the available host or container RAM across local ranks."""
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


@dataclass
class _PinnedBlock:
    """Reserve capacity now and pin pages on the worker."""

    capacity: int
    buffer: torch.Tensor | None = None

    def allocate(self, size: int, dtype: torch.dtype) -> torch.Tensor:
        if self.buffer is None:
            self.buffer = torch.empty(self.capacity, dtype=torch.uint8, device="cpu", pin_memory=True)
        return self.buffer[:size].view(dtype)


class _Pool:
    """Gate pinned buffer reuse on the last DMA in either direction."""

    def __init__(self, limit: int):
        self.limit = limit
        self.reserved = 0
        self.free: dict[int, list[tuple[_PinnedBlock, Transfer]]] = {}
        self.lock = RLock()

    def take(self, size: int) -> _PinnedBlock | None:
        with self.lock:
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


class _RowSlice:
    """Save narrow row slices without retaining the full projection."""

    def __init__(self, t: torch.Tensor) -> None:
        self.version = t._version
        self.witness = _version_witness(t)
        self.stride, self.offset = t.stride(), t.storage_offset()
        self.rows = t.detach().contiguous()

    def unpack(self) -> torch.Tensor:
        if self.witness._version != self.version:
            raise RuntimeError("A saved activation was modified in-place")
        # Compiled backward kernels can specialize on the original row pitch.
        backing = self.rows.new_empty((self.rows.size(0), self.stride[0]))
        return backing.as_strided(self.rows.shape, self.stride, self.offset).copy_(self.rows)


class _Runtime:
    def __init__(self, device: torch.device, local_ranks: int):
        self.device = device
        self.downloads = TransferQueue.for_device(device, "d2h")
        self.uploads = TransferQueue.for_device(device, "h2d")
        self.pool = _Pool(_host_budget(local_ranks))
        self.probes = ThreadPoolExecutor(max_workers=1, thread_name_prefix="activation-probe")
        free, total = torch.cuda.mem_get_info(device)
        self.limit = max(0, free + torch.cuda.memory_reserved(device) - total // 5)


class _Window:
    """Sample whether the main stream was still busy after the copy budget."""

    def __init__(self) -> None:
        self.sample: Future[bool] | None = None
        self.available = False

    @staticmethod
    def _probe(tail: torch.cuda.Event, deadline: int) -> bool:
        # Only the probe thread sleeps. A late wakeup may reject a usable window.
        sleep(max(0, deadline - perf_counter_ns()) / 1e9)
        return not tail.query()

    def observe(self, rt: _Runtime) -> torch.cuda.Event:
        tail = torch.cuda.current_stream(rt.device).record_event()
        self.available = False
        if self.sample is None or self.sample.done():
            if self.sample is not None:
                self.available = self.sample.result()
            self.sample = rt.probes.submit(self._probe, tail, perf_counter_ns() + _PROBE_NS)
        return tail


class _Save:
    """One whole tensor selected for a round trip."""

    def __init__(self, value: torch.Tensor) -> None:
        self.version = value._version
        self.witness = _version_witness(value)
        self.shape, self.stride = value.shape, value.stride()
        self.device, self.dtype, self.nbytes = value.device, value.dtype, value.nbytes
        self.value: torch.Tensor | None = value.detach().as_strided((value.numel(),), (1,))
        self.host: _PinnedBlock | None = None
        self.ready: Transfer | None = None
        self.lock = RLock()

    def submit(
        self,
        buf: _PinnedBlock,
        rt: _Runtime,
        label: str,
        *,
        producer: torch.cuda.Event,
        window_open: Callable[[], bool],
    ) -> None:
        source, self.value = self.value, None
        assert source is not None
        self.host = buf
        allocate = partial(buf.allocate, self.nbytes, self.dtype)

        def admit() -> bool:
            if window_open():
                return True
            self.value = source.as_strided(self.shape, self.stride)
            return False

        self.done = rt.downloads.submit(allocate, source, producer, label, admit=admit)
        # Autograd may discard a save without ever requesting it back.
        self.lease = weakref.finalize(self, rt.pool.put, buf, self.done)

    def _destination(self) -> torch.Tensor:
        self.value = torch.empty_strided(self.shape, self.stride, dtype=self.dtype, device=self.device)
        return self.value.as_strided((self.value.numel(),), (1,))

    def restore(self, rt: _Runtime, label: str) -> Transfer:
        with self.lock:
            if self.ready is not None:
                return self.ready
            assert self.host is not None
            source = rt.downloads.reclaim_source(self.done)
            if source is not None:
                self.value = source.as_strided(self.shape, self.stride)
            if self.value is not None:
                self.ready = self.done  # Withdrawn or expired before D2H.
            else:
                after = self.done.result(timeout=0)
                assert self.host.buffer is not None
                host = self.host.buffer[: self.nbytes].view(self.dtype)
                self.ready = rt.uploads.submit(self._destination, host, after, label)
            self.lease.detach()
            rt.pool.put(self.host, self.ready)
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


@dataclass(eq=False)
class _Candidate:
    slot: int
    origin: weakref.ReferenceType[torch.Tensor]
    version: int
    value: torch.Tensor | _Save
    prepared: Future[_Save] | None = None


@dataclass(eq=False)
class _LayerSaves:
    """Track live autograd saves without extending their lifetime."""

    rt: _Runtime
    module: torch.nn.Module
    number: int
    used: set[int]
    kind: str = "activation"
    producer: torch.cuda.Event | None = None
    saved: weakref.ReferenceType[_Save] | None = None
    choice: weakref.ReferenceType[_Candidate] | None = None
    candidates: weakref.WeakValueDictionary[int, _Candidate] = field(default_factory=weakref.WeakValueDictionary)
    next_slot: int = 0
    max_bytes: int = _MAX_BYTES

    @property
    def pending(self) -> bool:
        return self.choice is not None and self.saved is None

    @torch.compiler.disable
    def pack(self, t: torch.Tensor) -> tuple[torch.Tensor, int | None] | _Candidate | _RowSlice:
        if (
            type(t) is not torch.Tensor
            or t.device.type != "cuda"
            or t.device != self.rt.device
            or t.layout != torch.strided
            or t.nbytes < _MIN_BYTES
            or t.is_inference()
            or t.is_neg()
            or t.is_conj()
        ):
            return _resident(t)
        storage = t.untyped_storage()
        compact = (
            storage.nbytes() >= max(4 * t.nbytes, t.nbytes + _MAX_BYTES)
            and t.ndim >= 2
            and t.size(0) > 1
            and t.stride(0) * t.size(0) * t.element_size() == storage.nbytes()
            and t.select(0, 0).is_contiguous()
        )
        if not compact and (
            t.nbytes > self.max_bytes
            or t.storage_offset() != 0
            or storage.nbytes() != t.nbytes
            or not torch.ops.aten.is_non_overlapping_and_dense.default(t)
        ):
            return _resident(t)
        previous = self.candidates.get(id(t))
        if previous is not None and previous.origin() is t and previous.version == t._version:
            return previous
        # FSDP can publish a new weight view inside a submodule pre-hook.
        ptr = storage.data_ptr()
        for tensors in (self.module.parameters(), self.module.buffers()):
            if any(p.device == t.device and p.untyped_storage().data_ptr() == ptr for p in tensors):
                return _resident(t)
        if compact:
            return _RowSlice(t)
        candidate = _Candidate(self.next_slot, weakref.ref(t), t._version, t.detach())
        self.next_slot += 1
        self.candidates[id(t)] = candidate
        return candidate

    def prepare(self) -> None:
        if not self.used:
            return
        live = (entry for entry in self.candidates.values() if entry.slot in self.used)
        candidate = max(live, key=lambda entry: entry.value.nbytes, default=None)
        if candidate is None or isinstance(candidate.value, _Save):
            return
        self.producer = torch.cuda.current_stream(self.rt.device).record_event()
        # Only the autograd slot owns the prepared views. Dropping the graph
        # must release them even when no subsequent layer offers a window.
        self.choice = weakref.ref(candidate)
        candidate.prepared = self.rt.probes.submit(_Save, candidate.value)

    def schedule(self, hidden: torch.Tensor, forward: _Window, backward: _Window) -> None:
        # Even an early save is prefetched at the next selected module.
        def restore(_grad: torch.Tensor) -> None:
            backward.observe(self.rt)
            self.prefetch()

        hidden.register_hook(restore)
        _offer_window(self, forward, backward)

    def offload(self, window_open: Callable[[], bool]) -> None:
        candidate = self.choice() if self.choice is not None else None
        if candidate is None or candidate.prepared is None or not candidate.prepared.done():
            return
        saved = candidate.prepared.result()
        if saved.witness._version != candidate.version or not window_open():
            return
        buf = self.rt.pool.take(saved.nbytes)
        if buf is None:
            return
        assert self.producer is not None
        saved.submit(buf, self.rt, f"{self.kind}/D2H/L{self.number}", producer=self.producer, window_open=window_open)
        candidate.prepared = None
        candidate.value = saved
        self.saved = weakref.ref(saved)

    def prefetch(self) -> None:
        saved = self.saved() if self.saved is not None else None
        uploads = self.rt.uploads
        if saved is None or saved.ready is not None or not uploads.prefetch_lock.acquire(blocking=False):
            return
        try:
            # Queued uploads do not have a CUDA allocation yet. Charge their bytes
            # before looking at live allocations across decoders on this device.
            room = self.rt.limit - uploads.deferred_bytes() - torch.cuda.memory_allocated(self.rt.device)
            if saved.nbytes <= min(room, _PREFETCH_BYTES - sum(uploads.prefetched.values())):
                if saved.restore(self.rt, f"{self.kind}/H2D-prefetch/L{self.number}") is not saved.done:
                    uploads.prefetched[saved] = saved.nbytes
        finally:
            uploads.prefetch_lock.release()

    @torch.compiler.disable
    def unpack(self, packed: tuple[torch.Tensor, int | None] | _Candidate | _RowSlice) -> torch.Tensor:
        if isinstance(packed, _RowSlice):
            return packed.unpack()
        if isinstance(packed, _Candidate):
            self.used.add(packed.slot)
            value, version = packed.value, packed.version
            if isinstance(value, _Save):
                return value.unpack(self.rt, f"{self.kind}/H2D-on-demand/L{self.number}")
        else:
            value, version = packed
        if version is not None and value._version != version:
            raise RuntimeError("A saved activation was modified in-place")
        return value


class _CheckpointOutputs:
    """Save operator outputs for one checkpoint invocation."""

    def __init__(
        self,
        rt: _Runtime,
        module: torch.nn.Module,
        number: int,
        kind: str,
        previous: _CheckpointOutputs | None,
        forward: _Window,
        backward: _Window,
        last: bool,
    ) -> None:
        self.rt, self.module, self.number, self.kind = rt, module, number, kind
        self.previous = weakref.ref(previous) if previous is not None else None
        self.forward, self.backward, self.last = forward, backward, last
        self.entries: list[tuple[_LayerSaves, _Candidate | _RowSlice | tuple[torch.Tensor, int | None]]] = []

    @property
    def recorded(self) -> bool:
        return bool(self.entries)

    @property
    def pending(self) -> bool:
        return any(slot.pending for slot, _ in self.entries)

    def offload(self, window_open: Callable[[], bool]) -> None:
        # One independent admission per whole tensor, even for a multi-output op.
        for slot, _ in self.entries:
            if slot.pending:
                slot.offload(window_open)
                break

    def save(self, *values: torch.Tensor) -> None:
        for value in values:
            slot = _LayerSaves(self.rt, self.module, self.number, {0}, self.kind, max_bytes=_MAX_REPLAY_BYTES)
            self.entries.append((slot, slot.pack(value)))
            if not self.last:
                slot.prepare()
        previous = self.previous() if self.previous else None
        if previous is not None:
            _offer_window(previous, self.forward, self.backward)

    def load(self) -> tuple[torch.Tensor, ...]:
        # A new autograd Function will own these views. Keep the tape detached
        # so repeated backward cannot retain the graph of a previous replay.
        values = tuple(slot.unpack(value).detach() for slot, value in self.entries)
        previous = self.previous() if self.previous else None
        if previous is not None:
            self.backward.observe(self.rt)
            for slot, _ in previous.entries:
                slot.prefetch()
        return values


_Saves = _LayerSaves | _CheckpointOutputs


def _offer_window(saves: _Saves, forward: _Window, backward: _Window) -> None:
    issued = perf_counter_ns()
    tail = forward.observe(saves.rt)
    if forward.available and backward.available:
        deadline = issued + _PROBE_NS // 2
        saves.offload(lambda: perf_counter_ns() < deadline and not tail.query())


def _offer_intermediate_window(
    layer: torch.nn.Module, batches: ContextVar[list[_Saves] | None], backward: _Window
) -> None:
    """Offer D2H only after the pre-MLP compute has been submitted."""
    boundary = getattr(layer, "mlp_hyper_connection", None)
    if not isinstance(boundary, torch.nn.Module):
        boundary = getattr(layer, "pre_mlp_layernorm", None)
    if not isinstance(boundary, torch.nn.Module):
        return

    def offer(_module: torch.nn.Module, _args: tuple, _output: Any) -> None:
        batch = batches.get()
        if not batch or not backward.available:
            return
        saves = batch[-1]
        if not saves.pending:
            return
        # A layer's elapsed time includes gaps between launches. Use the tail
        # of work actually queued on this stream, including on the worker's
        # final admission check after any higher-priority transfers.
        tail = torch.cuda.current_stream(saves.rt.device).record_event()
        deadline = perf_counter_ns() + _PROBE_NS // 2
        saves.offload(lambda: perf_counter_ns() < deadline and not tail.query())

    # The decoder context excludes backward replay even for no-grad checkpoints.
    boundary.register_forward_hook(offer)


def checkpoint_ranges(layers: torch.nn.ModuleList, start: int, end: int) -> Iterator[tuple[int, int, bool]]:
    """Preserve the original groups between retained layers."""
    pending = start
    for index in range(start, end):
        if getattr(layers[index], "_relax_qsa_attention_retained", False):
            if pending < index:
                yield pending, index, True
            yield index, index + 1, False
            pending = index + 1
    if pending < end:
        yield pending, end, True


def _checkpoint_attention_input(layer: torch.nn.Module, batches: ContextVar[list[_Saves] | None]) -> None:
    """Replay wide residuals while preserving tuple and optional outputs."""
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
    """Retain selected decoder modules without changing MTP checkpoints."""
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
    between = []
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
            targets.append((layer, target, label, between))
            between = []
        elif targets:
            between.append(layer)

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
    batches: ContextVar[list[_Saves] | None] = ContextVar("decoder_activation_saves", default=None)
    runtime: _Runtime | None = None

    def get_runtime() -> _Runtime:
        nonlocal runtime
        if runtime is None:
            runtime = _Runtime(torch.device("cuda", torch.cuda.current_device()), local_ranks)
        return runtime

    replay = False
    if getattr(native, "supports_activation_replay", False) and all(kind == "QSA" for _, _, kind, _ in targets):
        from relax.models.qwen3_8.qsa_fused import enable_output_replay

        replay = enable_output_replay(decoder, [target for _, target, _, _ in targets])

    def wrap_module(target: torch.nn.Module, number: int, kind: str, preceding: list[torch.nn.Module]) -> None:
        original = target.forward
        fwd_window, bwd_window = _Window(), _Window()
        for layer in preceding:
            _offer_intermediate_window(layer, batches, bwd_window)
        used: set[int] = set()
        last = target is targets[-1][1]

        if replay:

            def new_outputs() -> _CheckpointOutputs | None:
                batch = batches.get()
                if batch is None:
                    return None
                previous = batch.pop() if batch else None
                outputs = _CheckpointOutputs(
                    get_runtime(), target.core_attention, number, kind, previous, fwd_window, bwd_window, last
                )
                if not last:
                    batch.append(outputs)
                return outputs

            target.core_attention._relax_activation_outputs = new_outputs
            return

        @wraps(original)
        def forward(*args: Any, **kwargs: Any) -> Any:
            batch = batches.get()
            if batch is None:
                return original(*args, **kwargs)
            if not torch.is_grad_enabled():
                raise RuntimeError(f"{kind} L{number} is still enclosed by a reentrant checkpoint")
            previous = batch.pop() if batch else None
            saves = _LayerSaves(get_runtime(), target, number, used, kind)
            with torch.autograd.graph.saved_tensors_hooks(saves.pack, saves.unpack):
                result = original(*args, **kwargs)
            if not last and saves.candidates:
                saves.prepare()
                batch.append(saves)
            if previous is not None:
                hidden = args[0] if args else kwargs.get("hidden_states")
                if isinstance(hidden, torch.Tensor) and hidden.requires_grad:
                    previous.schedule(hidden, fwd_window, bwd_window)
            return result

        target.forward = forward

    for layer, target, kind, preceding in targets:
        wrap_module(target, layer.layer_number, kind, preceding)
        if replay:
            continue
        layer._relax_qsa_attention_retained = True  # Native Megatron retained-layer checkpoint hook.
        if target is layer:
            layer._relax_qsa_full_layer_retained = True
        else:
            _checkpoint_attention_input(layer, batches)

    original = decoder.forward

    @wraps(original)
    def forward(*args: Any, **kwargs: Any) -> Any:
        if not decoder.training or not torch.is_grad_enabled():
            return original(*args, **kwargs)
        token = batches.set([])
        try:
            return original(*args, **kwargs)
        finally:
            batches.reset(token)

    decoder.forward = forward
