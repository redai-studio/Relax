# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Bounded QSA bitmap transport; decode document-local complete-block IDs."""

from threading import RLock
from time import perf_counter
from typing import Any

import numpy as np
import torch

from ._staging import EncodedBatch
from .codecs import QSA_BITMAP
from .consumer import ConsumerBatchLayout, ConsumerSource, ConsumerTensorCache


class QSABitmapReadState:
    def __init__(self) -> None:
        self.cache = ConsumerTensorCache(4 << 30)
        self.cache.gpu_capacity_bytes = 256 << 20
        self.sources = []
        self.pipeline = None
        self.lock = RLock()
        self.keys = set()
        self.read_bytes = self.cache_hits = 0
        self.stats = dict(fetch_seconds=0.0, transport_read_bytes=0, h2d_bytes=0, cache_hits=0)

    def start(self) -> None:
        from ._consumer_pipeline import CudaConsumerPipeline

        if self.sources and self.sources[0].device.type == "cuda":
            self.pipeline = CudaConsumerPipeline(
                self.sources,
                lambda source: source._materialize(),
                device=self.sources[0].device,
                size_of=lambda source: len(source.layout) * (512 * 4 + 1),
                capacity_bytes=256 << 20,
            )

    def close(self) -> None:
        if self.pipeline is not None:
            try:
                self.pipeline.close()
            finally:
                self.stats.update(getattr(self.pipeline, "stats", {}))


class QSABitmapSource(ConsumerSource):
    def __init__(
        self,
        reader: Any,
        layout: ConsumerBatchLayout,
        layer: int,
        device: torch.device | str,
        state: QSABitmapReadState,
    ) -> None:
        if not reader.refs or any(
            ref.codec != QSA_BITMAP.name or ref.topk != 512 or not 0 <= layer < ref.layers for ref in reader.refs
        ):
            raise ValueError("QSA source requires compatible R4 bitmap manifests")
        self.reader, self.layout, self.layer = reader, layout, layer
        self.device, self.state = torch.device(device), state
        self.released = False
        self.selections = []
        for sample in layout.samples:
            if not 0 <= sample.sample_index < len(reader.refs):
                raise ValueError("QSA row plan refers to a missing sample")
            ref = reader.refs[sample.sample_index]
            rows, destinations = sample.source_rows, sample.output_rows
            if (
                rows.ndim != 1
                or destinations.shape != rows.shape
                or np.any(rows < 0)
                or np.any(rows >= ref.rows)
                or np.any(destinations < 0)
                or np.any(destinations >= len(layout))
            ):
                raise ValueError("Invalid QSA row plan")
            chunks = rows // ref.chunk_rows
            for chunk in np.unique(chunks):
                count = min(ref.chunk_rows, ref.rows - int(chunk) * ref.chunk_rows)
                stop = min((int(chunk) + 1) * ref.chunk_rows, ref.rows)
                width = 1 if stop // 4 <= 512 else 1 + (stop // 4 + 31) // 32
                chosen = chunks == chunk
                self.selections.append(
                    (
                        f"{ref.record}:{int(chunk)}:{layer}",
                        count,
                        rows[chosen] % ref.chunk_rows,
                        destinations[chosen],
                        width,
                    )
                )
        reader.retain()
        state.sources.append(self)

    def read(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.released:
            raise RuntimeError("QSA source has been released")
        values, mask = self.state.pipeline.take(self) if self.state.pipeline is not None else self._materialize()
        values._relax_indexer_missing_rows = tuple(int(row) for row in np.flatnonzero(~self.layout.valid))
        return values, mask

    def _materialize(self) -> tuple[torch.Tensor, torch.Tensor]:
        from ._bitmap import decode_contiguous_into, decode_into

        with self.state.lock:
            with self.reader._lock:
                if self.reader._closing:
                    raise RuntimeError("QSA reader is closing")
                if not getattr(self.reader, "_qsa_authorized", False):
                    self.reader.store.invoke("authorize_reads", list(self.reader.refs), list(self.reader._leases))
                    self.reader._qsa_authorized = True
            output = torch.full((len(self.layout), 512), -1, dtype=torch.int32, device=self.device)
            limit = self.reader.store.encoded_batch_limit(device=self.device)
            cursor = 0
            while cursor < len(self.selections):
                group, reserved = [], 0
                while cursor < len(self.selections):
                    selection = self.selections[cursor]
                    size = selection[1] * selection[4] * 4
                    if group and (reserved + size > limit or len(group) >= 128):
                        break
                    if size > limit:
                        raise BufferError("QSA body exceeds transport batch budget")
                    group.append(selection)
                    reserved += size
                    cursor += 1
                bodies = {}
                missing = []
                for key, *_ in group:
                    cached = self.state.cache.get(("qsa-host", key))
                    if cached is None:
                        missing.append(key)
                    else:
                        self.state.cache_hits += 1
                        bodies[key] = cached[0].numpy()
                started = perf_counter()
                fetched = self.reader.store.read_encoded(missing, device=self.device) if missing else []
                self.state.stats["fetch_seconds"] += perf_counter() - started
                if len(fetched) != len(missing):
                    raise RuntimeError("QSA storage returned a missing body")
                bodies.update(zip(missing, fetched, strict=True))
                blocks = []
                for key, count, _, _, width in group:
                    block = bodies[key]
                    if isinstance(block, np.ndarray) and block.dtype == np.uint8:
                        block = block.view(np.int32)
                    if (
                        not isinstance(block, np.ndarray)
                        or block.dtype != np.int32
                        or block.ndim != 2
                        or block.shape[0] != count
                        or not 1 <= block.shape[1] <= width
                    ):
                        raise ValueError("QSA CPU transport returned an invalid encoded body")
                    if key in missing:
                        self.state.read_bytes += block.nbytes
                        if self.state.cache.bytes + block.nbytes <= self.state.cache.capacity_bytes:
                            owned = torch.from_numpy(block.copy())
                            cache_key = ("qsa-host", key)
                            self.state.cache.put(cache_key, (owned, None))
                            self.state.keys.add(cache_key)
                            block = owned.numpy()
                    blocks.append(block)
                batch = EncodedBatch(blocks, self.device)
                self.state.stats.update(
                    transport_read_bytes=self.state.read_bytes,
                    cache_hits=self.state.cache_hits,
                    body_cache_peak_bytes=self.state.cache.peak_bytes,
                )
                self.state.stats["h2d_bytes"] += batch.slab.nbytes
                for selection, block, offset in zip(group, blocks, batch.element_offsets, strict=True):
                    _, _, rows, destinations, _ = selection
                    data = batch.slab[offset : offset + block.size].view(block.shape)
                    if np.all(np.diff(rows) == 1) and np.all(np.diff(destinations) == 1):
                        decode_contiguous_into(data, int(rows[0]), int(destinations[0]), len(rows), output)
                    else:
                        coordinates = torch.empty((2, len(rows)), dtype=torch.long, pin_memory=True)
                        coordinates[0].numpy()[:] = rows
                        coordinates[1].numpy()[:] = destinations
                        source_rows, output_rows = coordinates.to(self.device, non_blocking=True).unbind()
                        decode_into(data, source_rows, output_rows, output)
            mask = torch.empty(self.layout.valid.shape, dtype=torch.bool, pin_memory=self.device.type == "cuda")
            mask.numpy()[:] = self.layout.valid
            return output, mask.to(self.device, non_blocking=True)

    def release(self) -> None:
        if self.released:
            return
        error = None
        try:
            self.state.close()
        except Exception as exc:
            error = exc
        with self.state.lock:
            self.reader.release()
            self.state.sources.remove(self)
            if not self.state.sources:
                for key in self.state.keys:
                    self.state.cache.discard(key)
            self.released = True
        if error is not None:
            raise error
