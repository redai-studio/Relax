# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Offload saved tensors at selected Megatron decoder checkpoint boundaries."""

from __future__ import annotations

import sys
import weakref
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial, wraps
from pathlib import Path
from threading import RLock
from typing import Any, Callable, Iterator

import torch

from relax.utils.activation_transfer import Transfer, TransferQueue, TransferRequest, priority_scalar
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
_MIB = 1 << 20
_MIN_BYTES = 32 * _MIB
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


class _Pool:
    """A bounded set of pinned buffers.

    Reuse is gated by the last DMA on each buffer.
    """

    def __init__(self, limit: int):
        self.limit = limit
        self.reserved = 0
        self.free: list[tuple[torch.Tensor, torch.cuda.Event | Transfer]] = []
        self.lock = RLock()

    def take(self, size: int) -> torch.Tensor | None:
        with self.lock:
            for i, (buf, event) in enumerate(self.free):
                if buf.numel() >= size and event.query():
                    return self.free.pop(i)[0]
            capacity = (size + _MIN_BYTES - 1) // _MIN_BYTES * _MIN_BYTES
            if self.reserved + capacity > self.limit:
                return None
            buf = torch.empty(capacity, dtype=torch.uint8, device="cpu", pin_memory=True)
            self.reserved += capacity
            return buf

    def put(self, buf: torch.Tensor, event: torch.cuda.Event | Transfer) -> None:
        with self.lock:
            self.free.append((buf, event))


def _version_witness(value: torch.Tensor) -> torch.Tensor:
    # Only rebind our private detached alias. It shares the original version counter but
    # must not own the old GPU storage after D2H. set_() would bump that counter itself.
    witness = value.detach()
    witness.data = value.new_empty(0)
    return witness


def _resident(t: torch.Tensor) -> tuple[torch.Tensor, int | None]:
    return t.detach(), None if t.is_inference() else t._version


class _Save:
    def __init__(self, value: torch.Tensor):
        self.value: torch.Tensor | None = value.detach()
        self.origin = weakref.ref(value)
        self.version = value._version
        self.witness: torch.Tensor | None = None
        self.producer = torch.cuda.current_stream(value.device)
        self.size, self.shape, self.stride, self.dtype = value.nbytes, value.shape, value.stride(), value.dtype
        self.host: torch.Tensor | None = None
        self.done: Transfer | None = None
        self.ready: Transfer | None = None
        self.lease: weakref.finalize | None = None
        self.lock = RLock()

    def spill(
        self, rt: _Runtime, stream: torch.cuda.Stream, gate: torch.cuda.Event, label: str, batch: list[TransferRequest]
    ) -> bool:
        with self.lock:
            source = self.value
            assert source is not None
            buf = rt.pool.take(self.size)
            if buf is None:
                return False
            self.witness = _version_witness(source)
            host = buf[: self.size].view(self.dtype)
            request = TransferRequest(
                host,
                source.as_strided((source.numel(),), (1,)),
                _COPY_BYTES,
                (gate,) if self.producer == stream else (gate, self.producer.record_event()),
                label,
            )
            batch.append(request)
            self.done = request.ticket
            self.host, self.value = host, None
            self.lease = weakref.finalize(self, rt.pool.put, buf, self.done)
            return True

    def restore(self, rt: _Runtime, label: str, batch: list[TransferRequest] | None = None) -> None:
        with self.lock:
            if self.host is None:
                return
            assert self.done is not None and self.lease is not None
            with torch.cuda.stream(rt.h2d):
                value = torch.empty_strided(self.shape, self.stride, dtype=self.dtype, device=rt.device)
                request = TransferRequest(
                    value.as_strided((value.numel(),), (1,)),
                    self.host,
                    _COPY_BYTES,
                    (self.done,),
                    label,
                )
            if batch is None:
                rt.uploads.submit_many([request])
            else:
                batch.append(request)
            self.ready = request.ticket
            # If autograd discards an unused save instead, the finalizer returns the buffer after D2H.
            _, put, (buf, _), _ = self.lease.detach()
            put(buf, self.ready)
            self.value, self.host = value, None

    def unpack(self, rt: _Runtime, label: str) -> torch.Tensor:
        witness = self.witness if self.witness is not None else self.value
        if witness is not None and witness._version != self.version:
            raise RuntimeError("A saved activation was modified in-place")
        self.restore(rt, label)
        assert self.value is not None
        if self.ready is not None:
            consumer = torch.cuda.current_stream(rt.device)
            rt.downloads.promote(self.done)
            rt.uploads.promote(self.ready)
            consumer.wait_event(self.ready.result())
            self.value.record_stream(consumer)
        return self.value


class _Runtime:
    def __init__(self, device: torch.device, local_ranks: int):
        self.device = device
        self.d2h = torch.cuda.Stream(device=device)
        self.h2d = torch.cuda.Stream(device=device)
        self.downloads = TransferQueue(self.d2h, "d2h")
        self.uploads = TransferQueue(self.h2d, "h2d")
        self.pool = _Pool(_host_budget(local_ranks))
        # Sample the CUDA driver once. Layer decisions only read CPU-side allocator counters.
        free, total = torch.cuda.mem_get_info(device)
        self.limit = max(0, free + torch.cuda.memory_reserved(device) - total // 5)


class _LayerSaves:
    """Autograd owns the save handles.

    Prefetch never keeps a released graph alive.
    """

    def __init__(self, rt: _Runtime, module: torch.nn.Module, number: int, kind: str = "activation"):
        self.rt = rt
        self.module = module
        self.number = number
        self.kind = kind
        self.saves: dict[int, weakref.ReferenceType[_Save]] = {}
        self.handles: list[weakref.ReferenceType[_Save]] = []
        self.spilled = 0
        self.budget_resident = 0

    @torch.compiler.disable
    def pack(self, t: torch.Tensor) -> tuple[torch.Tensor, int | None] | _Save:
        if (
            type(t) is not torch.Tensor
            or t.device != self.rt.device
            or t.layout != torch.strided
            or t.nbytes < _MIN_BYTES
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
        ref = self.saves.get(key)
        saved = ref() if ref is not None else None
        if saved is not None and saved.origin() is t and saved.version == t._version:
            return saved
        saved = _Save(t)
        ref = weakref.ref(saved)
        self.saves[key] = ref
        self.handles.append(ref)
        return saved

    def spill(self) -> None:
        label = f"{self.kind}/D2H/L{self.number}"
        stream = torch.cuda.current_stream(self.rt.device)
        gate = stream.record_event()
        with torch.profiler.record_function(label), self.rt.downloads.batch() as batch:
            for ref in self.handles:
                saved = ref()
                if saved is not None:
                    if saved.spill(self.rt, stream, gate, label, batch):
                        self.spilled += saved.size
                    else:
                        self.budget_resident += saved.size
        self.saves.clear()

    def prefetch(self, _grad: torch.Tensor) -> None:
        if not self.spilled:
            return
        room = max(0, self.rt.limit - torch.cuda.memory_allocated(self.rt.device))
        label = f"{self.kind}/H2D-prefetch/L{self.number}"
        with torch.profiler.record_function(label), self.rt.uploads.batch() as batch:
            for ref in reversed(self.handles):
                saved = ref()
                if saved is not None and saved.host is not None and saved.size <= room:
                    saved.restore(self.rt, label, batch)
                    room -= saved.size

    @torch.compiler.disable
    def unpack(self, packed: tuple[torch.Tensor, int | None] | _Save) -> torch.Tensor:
        if isinstance(packed, _Save):
            label = f"{self.kind}/H2D-on-demand/L{self.number}"
            if packed.host is not None:
                with torch.profiler.record_function(label):
                    return packed.unpack(self.rt, label)
            return packed.unpack(self.rt, label)
        value, version = packed
        if version is not None and value._version != version:
            raise RuntimeError("A saved activation was modified in-place")
        return value


def _on_gradient(output: Any, saves: _LayerSaves) -> None:
    hidden = output[0] if isinstance(output, tuple) else output
    if isinstance(hidden, torch.Tensor) and hidden.requires_grad:
        hidden.register_hook(saves.prefetch)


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


@dataclass
class _Batch:
    saves: list[_LayerSaves] = field(default_factory=list)
    last_output: Any = None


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
            label = {"QwenSparseSelfAttention": "QSA", "GatedDeltaNet": "GDN"}.get(
                type(target).__name__, type(target).__name__
            )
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
    batches: ContextVar[_Batch | None] = ContextVar("decoder_activation_saves", default=None)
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
            if target is targets[-1][1]:
                # The last layer output can also be the decoder output. Register
                # its predecessor after the immediately needed prefetch in that case.
                batch.last_output = result
            elif batch.saves:
                _on_gradient(result, batch.saves[-1])
            batch.saves.append(saves)
            return result

        target.forward = forward

    def after_layer(layer: torch.nn.Module, _inputs: tuple, _output: Any) -> None:
        batch = batches.get()
        if batch is None or not batch.saves or batch.saves[-1].number != layer.layer_number:
            return
        saves = batch.saves[-1]
        # Gate D2H on the completed layer output, including its MLP.
        if saves.handles:
            saves.spill()

    for layer, target, kind in targets:
        layer._relax_qsa_attention_retained = True  # Native Megatron retained-layer checkpoint hook.
        if target is layer:
            layer._relax_qsa_full_layer_retained = True
        wrap_module(target, layer.layer_number, kind)
        layer.register_forward_hook(after_layer)

    _prioritize_metadata(model, lambda: runtime)

    original = decoder.forward

    @wraps(original)
    def forward(*args: Any, **kwargs: Any) -> Any:
        if not decoder.training or not torch.is_grad_enabled():
            return original(*args, **kwargs)
        batch = _Batch()
        token = batches.set(batch)
        try:
            result = original(*args, **kwargs)
            if batch.saves:
                _on_gradient(result, batch.saves[-1])
                if len(batch.saves) > 1 and batch.last_output is not None:
                    _on_gradient(batch.last_output, batch.saves[-2])
                if (
                    not torch.distributed.is_initialized()
                    or torch.distributed.get_rank(torch.distributed.group.WORLD) == 0
                ):
                    stats = [(s.number, s.spilled, s.budget_resident) for s in batch.saves]
                    logger.info(
                        "Activation bytes (layer, D2H, resident due to host cap): %s",
                        stats,
                    )
            return result
        finally:
            batches.reset(token)

    decoder.forward = forward
