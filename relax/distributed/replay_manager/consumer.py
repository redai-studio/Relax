# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Consumer tasks, replay sources, reader leases and bounded
materialization."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass
from threading import RLock
from typing import TYPE_CHECKING, Any, Callable, Sequence

from ._prefetch import _ConsumerReadAhead
from .ref_data import FIELDS, REFERENCE_FIELD, ReplayRef, validate_sample


if TYPE_CHECKING:
    import numpy as np
    import torch
    from numpy.typing import NDArray

    from .core import ConsumerChannel, ReplayManager, ReplayRegion


def materialize_debug_routes(sample: dict[str, Any]) -> dict[str, Any]:
    """Snapshot live MoE references before their run-local bodies are
    retired."""
    refs = sample.get("rollout_replay_refs") or {}
    if "moe" not in refs:
        return sample
    result = dict(sample)
    if result.get("rollout_routed_experts") is None:
        result["rollout_routed_experts"] = read_debug_routes(sample["tokens"], refs["moe"])
    result["rollout_replay_refs"] = {kind: value for kind, value in refs.items() if kind != "moe"}
    return result


def read_debug_routes(tokens: list[int], manifest: dict[str, Any]) -> "NDArray":
    import numpy as np

    from relax.distributed.replay_manager import replay_data_manager

    from .ref_data import selection_route_spans

    spans = selection_route_spans(manifest, "moe")
    rows = len(tokens) - 1
    if spans[-1].stop != rows:
        raise ValueError("Debug dump MoE replay rows differ from training tokens")
    bodies = list(dict.fromkeys(span.ref for span in spans))
    body_indices = {ref: index for index, ref in enumerate(bodies)}
    values = np.empty((rows, bodies[0].layers, bodies[0].topk), dtype=np.int32)
    with replay_data_manager.store().reader(bodies) as reader:
        for span in spans:
            source = np.arange(span.source_start, span.ref.rows, dtype=np.int64)
            destination = np.arange(span.start, span.stop, dtype=np.int64)
            for layer in range(span.ref.layers):
                reader.read_into(body_indices[span.ref], layer, source, values[:, layer, :], destination)
    return values


@dataclass(frozen=True)
class ConsumerRecord:
    """Bind one layer/microbatch to a tensor, (tensor, mask), or lazy reader.

    The payload keeps its existing storage; this record adds no tensor copy.
    """

    kind: str
    microbatch_id: int
    payload: Any


class ConsumerSource(ABC):
    """A readable lease bound to one layer/microbatch's final layout.

    read must remain repeatable through forward and recomputation. release
    drops this consumer's lease, never unilaterally deletes shared data. It
    must be idempotent so a failed release can be retried safely. A reference
    implementation must provide both operations; the manager does not guess how
    a locator is resolved or when other ranks finish.
    """

    @abstractmethod
    def read(self) -> Any: ...

    @abstractmethod
    def release(self) -> None: ...


@dataclass(frozen=True)
class ConsumerSampleRowMap:
    """Map one sample's captured rows to this rank's microbatch rows."""

    sample_index: int
    output_rows: "NDArray[np.int64]"
    source_rows: "NDArray[np.int64]"


@dataclass(frozen=True)
class ConsumerBatchLayout:
    """Selected microbatch's final row positions, shared by all local layers.

    This describes existing packing/padding and rank slices, not TQ sampling.
    """

    size: int
    samples: tuple[ConsumerSampleRowMap, ...]
    valid: "NDArray[np.bool_]"
    padding_offsets: "NDArray[np.int64]"

    def __len__(self) -> int:
        return self.size

    @classmethod
    def from_coordinates(cls, coordinates: "NDArray[np.int64]") -> "ConsumerBatchLayout":
        import numpy as np

        if coordinates.ndim != 2 or coordinates.shape[1] != 2 or np.any(coordinates[:, 0] < -1):
            raise ValueError("Replay coordinates must be [sample index, source row], with -1 for padding")
        sample_ids, source_rows = coordinates[:, 0], coordinates[:, 1]
        valid = sample_ids >= 0
        samples = []
        for sample_index in np.unique(sample_ids[valid]):
            positions = np.flatnonzero(sample_ids == sample_index)
            samples.append(ConsumerSampleRowMap(int(sample_index), positions, source_rows[positions]))
        return cls(len(coordinates), tuple(samples), valid, source_rows[~valid, None])


@dataclass(frozen=True)
class ConsumerLayerBinding:
    """Map a local model channel to its captured layer; no body reads occur
    here."""

    capture_layer: int
    channel: ConsumerChannel


@dataclass(frozen=True)
class ConsumerModelLayout:
    """Captured shape and local model-layer destinations for one replay
    kind."""

    kind: str
    topk: int
    capture_layers: int
    bindings: tuple[ConsumerLayerBinding, ...]


@dataclass(frozen=True)
class Consumer:
    """Adapt an already selected TQ batch and bind lazy model-side readers.

    Full payloads retain their existing path. References stay lightweight until
    the model consumes a laid-out layer; TrainActor never opens body storage.
    """

    manager: "ReplayManager"
    kinds: frozenset[str]

    def fields(self, fields: Sequence[str]) -> list[str]:
        self.manager._ensure_open()
        return self.manager.config.fields(fields, kinds=self.kinds)

    def allows_per_rank_fetch(self, fields: Sequence[str]) -> bool:
        return not set(FIELDS.values()).intersection(self.fields(fields))

    def accept_batch(self, batch: dict[str, Any] | None, *, data_fields: Sequence[str], region: ReplayRegion) -> None:
        """Validate a postprocessed batch; queue selection stays with the
        caller.

        Reference decoding happens at the existing CPU postprocess boundary.
        This check neither reads tensor bodies nor acquires reader holds.
        """
        self.manager._ensure_open()
        if region.manager is not self.manager:
            raise ValueError("Replay region belongs to another manager")
        fields = self.fields(data_fields)
        if batch is not None and REFERENCE_FIELD in fields and REFERENCE_FIELD not in batch:
            raise ValueError("TQ response is missing requested replay references")
        region.validate(batch)

    def receive_references(self, batch: dict[str, Any]) -> None:
        self.manager._ensure_open()
        if REFERENCE_FIELD not in batch:
            return
        refs = self.manager.receive(REFERENCE_FIELD, batch[REFERENCE_FIELD], device="cpu")
        for ref, tokens in zip(refs, batch["tokens"], strict=True):
            # Called before the existing token H2D boundary, never on GPU.
            if hasattr(tokens, "device") and tokens.device.type != "cpu":
                raise ValueError("Replay identity validation requires CPU tokens")
            validate_sample(ref, tokens.tolist() if hasattr(tokens, "tolist") else list(tokens))
        batch[REFERENCE_FIELD] = refs

    def receive_tensors(self, batch: dict[str, Any], *, device: Any) -> None:
        self.manager._ensure_open()
        for kind in ("moe", "indexer"):
            field = FIELDS[kind]
            if field in batch and (kind == "moe" or kind in self.kinds):
                batch[field] = self.manager.receive(field, batch[field], device=device)


class ConsumerReadSession:
    """One microbatch/rank's reader holds, shared by its layer sources.

    The builder owns the first reference. Each bound source retains one; only
    the final release updates the store. A local lock excludes close during
    reads. Storage still authorizes every participating reference and lease.
    """

    def __init__(self, store: Any, refs: list[ReplayRef], *, partition: str | None = None) -> None:
        self.store = store
        self.refs = tuple(refs)
        self._leases = store.acquire_many(refs, partition=partition)
        self._users = 1
        self._closing = False
        self._lock = RLock()

    @property
    def read_scratch_bytes(self) -> int:
        """Conservative body plus row-selection scratch, including a large
        chunk.

        Storage uses its read byte limit for explicit-key read batches. One
        indivisible chunk can exceed that limit.
        """
        largest_chunk = max(min(ref.rows, ref.chunk_rows) * ref.topk * 4 for ref in self.refs)
        return 2 * max(self.store.read_batch_bytes, largest_chunk)

    def retain(self) -> None:
        with self._lock:
            if self._closing:
                raise RuntimeError("Replay reader is closing or released")
            self._users += 1

    def read_into(self, sample: int, layer: int, rows: Any, output: Any, destinations: Any) -> None:
        with self._lock:
            if self._closing:
                raise RuntimeError("Replay reader is closing or released")
            self.store._read_into(self.refs[sample], layer, rows, output, destinations, self._leases[sample])

    def _read_layer_into(self, samples: tuple[ConsumerSampleRowMap, ...], layer: int, output: Any) -> None:
        with self._lock:
            if self._closing:
                raise RuntimeError("Replay reader is closing or released")
            if len(samples) == 1:
                rows = samples[0]
                self.read_into(rows.sample_index, layer, rows.source_rows, output, rows.output_rows)
            elif samples:
                self.store._read_many_into(
                    [
                        (
                            self.refs[rows.sample_index],
                            rows.source_rows,
                            rows.output_rows,
                            self._leases[rows.sample_index],
                        )
                        for rows in samples
                    ],
                    layer,
                    output,
                )

    def _read_layers_into(
        self,
        samples: tuple[ConsumerSampleRowMap, ...],
        outputs: list[tuple[int, Any]],
        *,
        on_layer: Callable[[int], None] | None = None,
    ) -> None:
        with self._lock:
            if self._closing:
                raise RuntimeError("Replay reader is closing or released")
            requests = [
                (self.refs[row.sample_index], row.source_rows, row.output_rows, self._leases[row.sample_index])
                for row in samples
            ]
            layers = [(requests, layer, output) for layer, output in outputs]
            if on_layer is None:
                self.store._read_layers_into(layers)
            else:
                self.store._read_layers_into(layers, on_layer=on_layer)

    def release(self) -> None:
        with self._lock:
            if self._users == 0:
                return
            if self._users > 1:
                self._users -= 1
                return
            # Collection may partially succeed before raising. Forbid reads
            # from then on, but retain the final hold locally for a retry.
            self._closing = True
            self.store.release_many(list(self.refs), self._leases)
            self._users = 0


class ConsumerTensorCache:
    """Bounded CPU materializations and compressed GPU bodies for one batch.

    Shared by kinds, layers and microbatches; eviction never drops reader
    leases. R3 materializations retain their bounded host-memory policy.
    """

    def __init__(self, capacity_bytes: int) -> None:
        if capacity_bytes < 0:
            raise ValueError("Materialization budget must be nonnegative")
        self.capacity_bytes = capacity_bytes
        self.entries = OrderedDict()
        self.bytes = self.peak_bytes = self.hits = self.evictions = 0
        self._source_bytes: dict[Any, int] = {}
        self._working_set_bytes = 0
        self.gpu_bytes = self.gpu_peak_bytes = 0
        self.gpu_capacity_bytes = capacity_bytes
        self._read_ahead = _ConsumerReadAhead(self)
        self._pinned_arena = None
        self._arena_views: dict[Any, Any] = {}
        self._arena_used: set[Any] = set()
        self.pinned_arena_bytes = self.pinned_arena_peak_bytes = 0

    def prepare_pinned_arena(self) -> None:
        """Register one immutable host arena for a fully bound CUDA MoE batch.

        Charge the backing allocation once, including unused slices. Keep
        scratch headroom and fall back to ordinary bounded staging otherwise.
        """
        import torch

        sources = tuple(self._read_ahead._sources.values())
        if (
            self._pinned_arena is not None
            or self.entries
            or not sources
            or self._working_set_bytes > self.capacity_bytes
        ):
            return
        if any(source.kind != "moe" or torch.device(source.device).type != "cuda" for source in sources):
            return
        plans = []
        size = 0
        for source in sources:
            dtype = source._staging_dtype()
            element_size = torch.empty((), dtype=dtype).element_size()
            size = (size + 7) // 8 * 8
            count = len(source.batch_layout) * source.reader.refs[0].topk
            plans.append((source, size, count, dtype))
            size += count * element_size
        scratch = max(source.reader.read_scratch_bytes for source in sources)
        if not size or size + scratch > self.capacity_bytes:
            return
        arena = torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=True)
        views = {}
        for source, offset, count, dtype in plans:
            element_size = torch.empty((), dtype=dtype).element_size()
            views[source._cache_key] = (
                arena[offset : offset + count * element_size]
                .view(dtype)
                .view(len(source.batch_layout), source.reader.refs[0].topk)
            )
        self._pinned_arena = arena
        self._arena_views = views
        self.pinned_arena_bytes = size
        self.pinned_arena_peak_bytes = max(self.pinned_arena_peak_bytes, size)
        self.bytes += size
        self.peak_bytes = max(self.peak_bytes, self.bytes)

    def _staging_reservation(self, source: ConsumerLayerReader) -> int:
        key = source._cache_key
        if key in self._arena_views and key not in self._arena_used:
            if self._arena_views[key].dtype == source._staging_dtype():
                return 0
        return 2 * self._source_bytes[key]

    def _take_arena_view(self, source: ConsumerLayerReader) -> Any:
        key = source._cache_key
        view = self._arena_views.get(key)
        if view is None or key in self._arena_used or view.dtype != source._staging_dtype():
            return None
        # A retry must never overwrite a slice whose H2D may still be in flight.
        self._arena_used.add(key)
        return view

    @property
    def prefetch_bytes(self) -> int:
        return self._read_ahead.reserved_bytes

    @property
    def prefetch_peak_bytes(self) -> int:
        return self._read_ahead.peak_managed_bytes

    def _register_source(self, source: ConsumerLayerReader, size: int) -> None:
        self._source_bytes[source._cache_key] = size
        self._working_set_bytes += size
        self._read_ahead.register(source)

    def _unregister(self, key: Any) -> None:
        self._working_set_bytes -= self._source_bytes.pop(key, 0)
        self._read_ahead.unregister(key)
        if not self._source_bytes:
            for remaining in tuple(self.entries):
                self.discard(remaining)
            self.bytes -= self.pinned_arena_bytes
            self.pinned_arena_bytes = 0
            self._arena_views.clear()
            self._arena_used.clear()
            self._pinned_arena = None

    def get(self, key: Any) -> Any:
        value = self.entries.get(key)
        if value is None:
            return None
        self.hits += 1
        self.entries.move_to_end(key)
        return value[0]

    def discard(self, key: Any) -> None:
        value = self.entries.pop(key, None)
        if value is not None:
            self.bytes -= value[1]
            if any(t.is_cuda for t in value[0] if t is not None):
                self.gpu_bytes -= value[1]

    def put(self, key: Any, value: tuple[torch.Tensor, torch.Tensor | None]) -> None:
        size = sum(t.numel() * t.element_size() for t in value if t is not None)
        on_gpu = any(t.is_cuda for t in value if t is not None)
        if value[0] is self._arena_views.get(key) and value[1] is None:
            size = 0
        if size > self.capacity_bytes - self.pinned_arena_bytes or (on_gpu and size > self.gpu_capacity_bytes):
            return
        while self.entries and (
            self.bytes + size > self.capacity_bytes or (on_gpu and self.gpu_bytes + size > self.gpu_capacity_bytes)
        ):
            victim = next((key for key, entry in self.entries.items() if entry[1]), None)
            if victim is None:
                return
            self.discard(victim)
            self.evictions += 1
        self.entries[key] = (value, size)
        self.bytes += size
        if on_gpu:
            self.gpu_bytes += size
            self.gpu_peak_bytes = max(self.gpu_peak_bytes, self.gpu_bytes)
        self.peak_bytes = max(self.peak_bytes, self.bytes)


class ConsumerLayerReader(ConsumerSource):
    """Resolve one layer's final microbatch layout at the model's consumption
    boundary."""

    def __init__(
        self,
        reader: "ConsumerReadSession",
        batch_layout: ConsumerBatchLayout,
        *,
        layer: int,
        kind: str,
        device: Any,
        num_experts: int = 0,
        cache: ConsumerTensorCache | None = None,
    ) -> None:
        refs = reader.refs
        allowed_codecs = {"int32", "uint8"} if kind == "moe" else {"int32"}
        if kind not in {"moe", "indexer"} or any(ref.codec not in allowed_codecs for ref in refs):
            raise ValueError("The built-in layer consumer requires raw integer selections")
        if not refs or any(m.kind != kind or m.topk != refs[0].topk or not 0 <= layer < m.layers for m in refs):
            raise ValueError("Incompatible replay manifests for a layer")
        if any(rows.sample_index >= len(refs) for rows in batch_layout.samples):
            raise ValueError("Replay row plan refers to a missing sample")
        if kind == "moe" and num_experts <= 0:
            raise ValueError("MoE replay requires a positive expert count")
        self.reader = reader
        self.batch_layout = batch_layout
        self.layer = layer
        self.kind = kind
        self.device = device
        self.num_experts = num_experts
        self.released = False
        self.cache = cache
        self._unsigned_staging = num_experts <= 256 and all(ref.codec == "uint8" for ref in refs)
        self._cache_key = object()
        self._cache_group = (id(reader), id(batch_layout))
        reader.retain()
        if cache is not None:
            # Layouts are bound before model consumption. Estimate the original
            # host working set without fetching bodies or allocating tensors.
            row_bytes = refs[0].topk * (1 if self._unsigned_staging else 8)
            cache._register_source(self, len(batch_layout) * row_bytes)

    def read(self) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        with self.cache._read_ahead.consumer_lock if self.cache is not None else nullcontext():
            return self._read()

    def _read(self) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        import torch

        if self.released:
            raise RuntimeError("Replay source has been released")
        cached = self.cache._read_ahead.read(self) if self.cache is not None else self._materialize()
        staging, mask = cached
        device = torch.device(self.device)
        # Callers own their returned tensors, while cached CPU storage stays
        # immutable. CUDA gets an independent allocation on the current stream.
        dtype = torch.long if self.kind == "moe" else torch.int32
        if staging.dtype == dtype:
            values = staging.clone() if device.type == "cpu" else staging.to(device, non_blocking=True)
        else:
            values = staging.to(device=device, dtype=dtype, non_blocking=True, copy=True)
        if mask is None:
            return values
        return values, mask.clone() if device.type == "cpu" else mask.to(device, non_blocking=True)

    def _materialize(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        staging = self._allocate_staging()
        self.reader._read_layer_into(self.batch_layout.samples, self.layer, staging.numpy())
        return self._finish_materialize(staging)

    def _staging_dtype(self) -> Any:
        import torch

        # Narrow only under cache pressure. Small working sets keep their
        # original representation to avoid an unnecessary per-read CUDA cast.
        compact_cache = self.cache is not None and 0 < self.cache.capacity_bytes < self.cache._working_set_bytes
        staging_dtype = torch.int32
        if self._unsigned_staging:
            staging_dtype = torch.uint8
        elif self.kind == "moe" and (not compact_cache or self.num_experts > 2**31):
            staging_dtype = torch.long
        return staging_dtype

    def _allocate_staging(self) -> torch.Tensor:
        import torch

        first = self.reader.refs[0]
        device = torch.device(self.device)
        staging = self.cache._take_arena_view(self) if self.cache is not None else None
        if staging is None:
            if self.cache is not None and self.cache.pinned_arena_bytes:
                required = self.cache._staging_reservation(self) + self.reader.read_scratch_bytes
                if self.cache.bytes + self.cache.prefetch_bytes + required > self.cache.capacity_bytes:
                    raise RuntimeError("Replay retry exceeds pinned arena budget; rebuild the batch consumer cache")
            staging = torch.empty(
                (len(self.batch_layout), first.topk),
                dtype=self._staging_dtype(),
                device="cpu",
                pin_memory=device.type == "cuda" and self.kind == "moe",
            )
        output = staging.numpy()
        output.fill(0 if self._unsigned_staging else -1)
        return staging

    def _finish_materialize(self, staging: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        import numpy as np
        import torch

        first = self.reader.refs[0]
        device = torch.device(self.device)
        compact_cache = self.cache is not None and 0 < self.cache.capacity_bytes < self.cache._working_set_bytes
        output = staging.numpy()
        if self.kind == "moe":
            output[~self.batch_layout.valid] = (
                (self.batch_layout.padding_offsets * first.layers + self.layer) * first.topk + np.arange(first.topk)
            ) % self.num_experts
            # Keep the bounded host cache compact when every index is exactly
            # representable. Consumers still receive int64 routing indices.
            if (
                compact_cache
                and staging.dtype != torch.uint8
                and 0 < output.size <= self.cache.capacity_bytes
                and output.min() >= 0
                and output.max() <= 255
            ):
                compact = torch.empty(staging.shape, dtype=torch.uint8, device="cpu", pin_memory=device.type == "cuda")
                compact.numpy()[:] = output
                staging = compact
            return staging, None
        return staging, torch.from_numpy(self.batch_layout.valid.copy())

    def release(self) -> None:
        with self.cache._read_ahead.consumer_lock if self.cache is not None else nullcontext():
            self._release()

    def _release(self) -> None:
        if not self.released:
            if self.cache is not None:
                self.cache._read_ahead.drain()
                self.cache.discard(self._cache_key)
            self.reader.release()
            if self.cache is not None:
                self.cache._unregister(self._cache_key)
            self.released = True


@dataclass(frozen=True)
class ConsumerRequest:
    """A layer request after the engine has selected samples and arranged rows.

    refs identify recordings; rows describe this rank's selection. payload is
    the already arranged full-mode value or a previously bound lazy source.
    """

    kind: str
    layer: int
    refs: tuple[ReplayRef, ...] = ()
    rows: ConsumerBatchLayout | None = None
    device: Any = "cpu"
    num_experts: int = 0
    microbatch_id: int = 0
    payload: Any = None

    def __post_init__(self) -> None:
        if bool(self.refs) == (self.payload is not None):
            raise ValueError("Consumer request requires exactly one of references or a full payload")
        if self.refs and (self.rows is None or any(ref.kind != self.kind for ref in self.refs)):
            raise ValueError("Reference consumer request requires a matching kind and row layout")


class ConsumerExecutor:
    """Resolve requests with a shared session; bound reads remain lazy and
    repeatable."""

    @staticmethod
    def bind(
        request: ConsumerRequest,
        *,
        reader: ConsumerReadSession | None = None,
        cache: ConsumerTensorCache | None = None,
    ) -> Any:
        if request.payload is not None:
            return request.payload
        if reader is None or tuple(reader.refs) != request.refs:
            raise ValueError("Consumer request does not match its acquired reader session")
        return ConsumerLayerReader(
            reader,
            request.rows,
            layer=request.layer,
            kind=request.kind,
            device=request.device,
            num_experts=request.num_experts,
            cache=cache,
        )

    @staticmethod
    def execute(request: ConsumerRequest) -> Any:
        if request.payload is None:
            raise ValueError("Bind a reference request before executing it")
        return request.payload.read() if isinstance(request.payload, ConsumerSource) else request.payload


@dataclass(frozen=True)
class ConsumerReadTask:
    """Framework adapter supplies the final row plan and local layer
    destinations."""

    model: ConsumerModelLayout
    rows: ConsumerBatchLayout
    microbatch: int
    device: Any
    num_experts: int = 0


def bind_read_task(
    task: ConsumerReadTask, reader: ConsumerReadSession, cache: ConsumerTensorCache | None = None
) -> None:
    for binding in task.model.bindings:
        request = ConsumerRequest(
            kind=task.model.kind,
            layer=binding.capture_layer,
            refs=tuple(reader.refs),
            rows=task.rows,
            device=task.device,
            num_experts=task.num_experts,
            microbatch_id=task.microbatch,
        )
        source = ConsumerExecutor.bind(request, reader=reader, cache=cache)
        try:
            binding.channel.bind(ConsumerRecord(task.model.kind, task.microbatch, source))
        except BaseException as primary:
            try:
                source.release()
            except Exception as cleanup:
                primary.add_note(f"Replay source release failed: {cleanup!r}")
            raise
