# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Streaming Dataset Implementation.

This module provides a memory-efficient streaming dataset implementation
that loads data on-demand instead of loading everything into memory at once.

Key features:
- Lazy loading: Data is loaded only when needed
- Buffer caching: Recently accessed samples are cached
- Shuffle support: Global shuffle with epoch-based seeding
- Filter support: Length filtering is done at access time

Usage:
    from relax.utils.data.streaming_dataset import StreamingDataset

    dataset = StreamingDataset(
        path="data.jsonl",
        tokenizer=tokenizer,
        processor=processor,
        max_length=2048,
        buffer_size=10000,
    )

    # Get a batch of samples
    samples, crossed_epoch = dataset.get_batch(32)
"""

import json
import os
import threading
import time
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import Any, BinaryIO
from weakref import ref

import numpy as np


try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None

from relax.utils.data.data_utils import (
    BaseDataset,
    check_sample_length,
    parse_generalized_path,
    resolve_path_plan,
)
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger
from relax.utils.multimodal.config import MultimodalConfig
from relax.utils.types import Sample


logger = get_logger(__name__)

# Keep one open JSONL file per worker thread, even with many input shards.
_JSONL_READ_CACHE = threading.local()
_PARQUET_READ_CACHE = threading.local()

__all__ = [
    "StreamingDataset",
    "StreamingReader",
    "CompositeStreamingReader",
    "SampleBuffer",
    "IndexManager",
    "PrefetchBuffer",
]


class _JSONLReadEntry:
    """Own the open file until the reader switches or the worker exits."""

    def __init__(self, reader: object, pid: int, handle: BinaryIO) -> None:
        self.handle = handle
        self.reader = ref(reader)
        self.pid = pid

    def __del__(self) -> None:
        self.handle.close()


def read_jsonl_at(owner: object, path: str, offset: int) -> dict:
    """Read an indexed row, reusing one file handle per worker."""
    # Each thread needs its own seek position. The PID check also reopens
    # a handle inherited through fork instead of sharing its seek position.
    cached = getattr(_JSONL_READ_CACHE, "entry", None)
    pid = os.getpid()
    if (
        cached is None
        or cached.reader() is not owner
        or cached.pid != pid
        or cached.handle.closed
        or cached.handle.name != path
    ):
        if cached is not None:
            cached.handle.close()
        cached = _JSONLReadEntry(owner, pid, open(path, "rb"))
        _JSONL_READ_CACHE.entry = cached
    handle = cached.handle
    handle.seek(offset)
    line = handle.readline().decode("utf-8").strip()
    return json.loads(line)


class StreamingReader:
    """Streaming file reader with random access support.

    Builds an index of line offsets on first access to enable efficient random
    access to any line in the file.
    """

    def __init__(
        self,
        path: str,
        *,
        pre_make_index: bool = False,
        line_offsets_cache: dict | None = None,
        with_source: bool = False,
    ):
        """Initialize the streaming reader.

        Args:
            path: Path to the data file (JSONL or Parquet)
            pre_make_index: Whether to rebuild JSONL line offsets and cache them when Ray is initialized
            line_offsets_cache: Mapping from dataset paths to Ray object references for JSONL line offsets
            with_source: Whether to wrap each row in a ``SourceRow`` with its file path and original row ID
        """
        self.path, self.row_slice = parse_generalized_path(path)
        self._pre_make_index = pre_make_index
        self._line_offsets_cache = {} if line_offsets_cache is None else line_offsets_cache
        self._cache_key = path
        self.with_source = with_source
        self._source_row_ids: list[int] = []

        if not os.path.exists(self.path):
            raise FileNotFoundError(f"Dataset path '{self.path}' does not exist.")

        self._line_offsets: list[int] | None = None
        self._total_lines: int | None = None
        self._is_parquet = self.path.endswith(".parquet")
        self._parquet_data: list | None = None  # For parquet, we cache in memory
        self._parquet_row_start = 0
        self._parquet_group_ends: list[int] | None = None

        # Validate file format
        if not self.path.endswith((".jsonl", ".parquet")):
            raise ValueError(f"Unsupported file format: {self.path}. Supported formats are .jsonl and .parquet.")

        if not self.with_source and not pre_make_index and not self._is_parquet and path in self._line_offsets_cache:
            import ray

            self._line_offsets = ray.get(self._line_offsets_cache[path])
            self._total_lines = len(self._line_offsets)
            logger.info(f"Reused data reading index for {self.path}: {self._total_lines} lines")

    def _build_index(self) -> None:
        """Build line offset index for JSONL files.

        This scans the file once to record the byte offset of each line,
        enabling efficient random access later.
        """
        if self._line_offsets is not None:
            return

        if self._is_parquet:
            self._load_parquet()
            return

        logger.info(f"Building index for {self.path}...")
        self._line_offsets = []

        # Multimodal JSONL rows can contain large inline images. Read in larger
        # blocks and avoid copying each entire row just to detect blank lines.
        with open(self.path, "rb", buffering=1024 * 1024) as f:
            offset = 0
            for row_id, line in enumerate(f):
                if not line.isspace():  # Skip empty lines
                    self._line_offsets.append(offset)
                    if self.with_source:
                        self._source_row_ids.append(row_id)
                offset += len(line)

        # Apply row slice if specified
        if self.row_slice is not None:
            self._line_offsets = self._line_offsets[self.row_slice]
            self._source_row_ids = self._source_row_ids[self.row_slice]

        self._total_lines = len(self._line_offsets)
        logger.info(f"Index built: {self._total_lines} lines")
        if self._pre_make_index:
            import ray

            if ray.is_initialized():
                self._line_offsets_cache[self._cache_key] = ray.put(self._line_offsets)

    def _index_parquet(self) -> None:
        """Index Parquet row groups without decoding samples."""
        metadata = pq.read_metadata(self.path)
        ends = []
        total = 0
        for i in range(metadata.num_row_groups):
            total += metadata.row_group(i).num_rows
            ends.append(total)

        self._parquet_group_ends = ends
        # Mirror _load_parquet's contiguous per-file slice. Any outer slice
        # (including a stride) belongs to CompositeStreamingReader.
        rows = range(total)
        if self.row_slice is not None:
            rows = rows[self.row_slice]
        self._parquet_row_start = rows.start
        self._total_lines = len(rows)

    def _parquet_row(self, idx: int) -> dict:
        ends = self._parquet_group_ends
        if ends is None:
            return self._parquet_data[idx]

        # Batch reads must respect the same slice bounds as the eager list.
        row = self._parquet_row_start + range(len(self))[idx]
        group = bisect_right(ends, row)
        offset = ends[group - 1] if group else 0
        # Limit retained Arrow data to one row group across all shards per
        # worker thread. Do not share file handles across threads or forks.
        cached = getattr(_PARQUET_READ_CACHE, "entry", None)
        pid = os.getpid()
        if cached is None or cached[0]() is not self or cached[1] != pid or cached[2] != group:
            with pq.ParquetFile(self.path) as pf:
                table = pf.read_row_group(group)
            _PARQUET_READ_CACHE.entry = (ref(self), pid, group, table)
        else:
            table = cached[3]
        return table.slice(row - offset, 1).to_pylist()[0]

    def _load_parquet(self) -> None:
        """Load parquet file into memory."""
        if pq is None:
            raise ImportError("pyarrow is required for parquet support")

        if Envs.RELAX_PARQUET_LAZY_READ:
            self._index_parquet()
            return

        logger.info(f"Loading parquet file {self.path}...")
        pf = pq.ParquetFile(self.path)
        self._parquet_data = []

        # Read row groups individually instead of using iter_batches().
        # iter_batches() creates chunked arrays for multi-row-group files,
        # which fails with ArrowNotImplementedError on nested types
        # (e.g. list<struct<...>>, struct<...>).
        for i in range(pf.metadata.num_row_groups):
            self._parquet_data.extend(pf.read_row_group(i).to_pylist())

        # Apply row slice if specified
        if self.row_slice is not None:
            self._parquet_row_start = self.row_slice.indices(len(self._parquet_data))[0]
            self._parquet_data = self._parquet_data[self.row_slice]

        self._total_lines = len(self._parquet_data)
        logger.info(f"Parquet loaded: {self._total_lines} rows")

    def __len__(self) -> int:
        """Return total number of lines/rows."""
        if self._total_lines is None:
            self._build_index()
        return self._total_lines

    def jsonl_location(self, idx: int) -> tuple[str, int] | None:
        """Resolve an indexed row without copying the offset table to each process."""
        if self.with_source or self._line_offsets is None:
            return None
        return self.path, self._line_offsets[idx]

    def __getitem__(self, idx: int) -> dict:
        """Read a single line/row by index.

        Args:
            idx: Line index (0-based)

        Returns:
            Parsed JSON object or parquet row
        """
        if self._total_lines is None:
            self._build_index()

        if idx < 0 or idx >= self._total_lines:
            raise IndexError(f"Index {idx} out of range [0, {self._total_lines})")

        if self._is_parquet:
            return self._with_source(self._parquet_row(idx), idx)

        return self._with_source(read_jsonl_at(self, self.path, self._line_offsets[idx]), idx)

    def _with_source(self, data: dict, idx: int) -> dict:
        if not self.with_source:
            return data
        from relax.utils.agentic_obs.source import SourceRow

        if self._is_parquet:
            row_id = self._parquet_row_start + idx
        else:
            row_id = self._source_row_ids[idx]
        return SourceRow(data, self.path, row_id)

    def iter_batch(self, indices: list[int]) -> Iterator[dict]:
        """Iterate over multiple indices efficiently.

        For JSONL, this sorts indices to minimize seeking.
        For Parquet, this is a simple iteration.

        Args:
            indices: List of indices to read

        Yields:
            (index, data) tuples
        """
        if self._total_lines is None:
            self._build_index()

        if self._is_parquet:
            for idx in indices:
                yield idx, self._with_source(self._parquet_row(idx), idx)
            return

        # Sort indices for sequential reading (more efficient for HDD)
        sorted_pairs = sorted(enumerate(indices), key=lambda x: self._line_offsets[x[1]])
        results = [None] * len(indices)

        with open(self.path, "rb") as f:
            for original_pos, idx in sorted_pairs:
                offset = self._line_offsets[idx]
                f.seek(offset)
                line = f.readline().decode("utf-8").strip()
                results[original_pos] = (idx, self._with_source(json.loads(line), idx))

        yield from results


class CompositeStreamingReader:
    """Compose multiple single-file StreamingReader instances into one logical
    reader with optional slicing over the concatenated sample stream."""

    def __init__(self, paths: list[str], row_slice: slice | None = None, **reader_kwargs: Any):
        if not paths:
            raise ValueError("paths must not be empty")

        self.paths = paths
        self.row_slice = row_slice
        self.readers = [StreamingReader(path, **reader_kwargs) for path in paths]
        self._cumulative_lengths: list[int] = []

        # JSONL indexing only retains offsets and can overlap shared-filesystem
        # I/O. Keep Parquet serial for readers using the eager path.
        jsonl_readers = [reader for reader in self.readers if not reader._is_parquet and reader._line_offsets is None]
        if len(jsonl_readers) > 1:
            num_workers = Envs.RELAX_JSONL_INDEX_WORKERS
            if num_workers <= 0:
                raise ValueError("RELAX_JSONL_INDEX_WORKERS must be a positive integer")
            num_workers = min(num_workers, len(jsonl_readers))
            started = time.monotonic()
            logger.info(f"Building indices for {len(jsonl_readers)} JSONL files with {num_workers} workers...")
            with ThreadPoolExecutor(max_workers=num_workers, thread_name_prefix="jsonl-index") as executor:
                # Consume results to propagate errors before exposing the reader.
                for _ in executor.map(len, jsonl_readers):
                    pass
            logger.info(f"JSONL indices built in {time.monotonic() - started:.2f}s")

        total = 0
        for reader in self.readers:
            total += len(reader)
            self._cumulative_lengths.append(total)

        self._base_total_lines = total
        self._slice_spec = None if row_slice is None else row_slice.indices(total)
        if self._slice_spec is None:
            self._total_lines = total
        else:
            start, stop, step = self._slice_spec
            self._total_lines = len(range(start, stop, step))

    def __len__(self) -> int:
        return self._total_lines

    def _external_to_global_index(self, idx: int) -> int:
        if idx < 0 or idx >= self._total_lines:
            raise IndexError(f"Index {idx} out of range [0, {self._total_lines})")

        if self._slice_spec is None:
            return idx

        start, _, step = self._slice_spec
        return start + idx * step

    def _locate_reader(self, global_idx: int) -> tuple[int, int]:
        reader_idx = bisect_right(self._cumulative_lengths, global_idx)
        prev_total = 0 if reader_idx == 0 else self._cumulative_lengths[reader_idx - 1]
        return reader_idx, global_idx - prev_total

    def jsonl_location(self, idx: int) -> tuple[str, int] | None:
        reader_idx, local_idx = self._locate_reader(self._external_to_global_index(idx))
        return self.readers[reader_idx].jsonl_location(local_idx)

    def __getitem__(self, idx: int) -> dict:
        global_idx = self._external_to_global_index(idx)
        reader_idx, local_idx = self._locate_reader(global_idx)
        return self.readers[reader_idx][local_idx]

    def iter_batch(self, indices: list[int]) -> Iterator[tuple[int, dict]]:
        groups: dict[int, list[tuple[int, int, int]]] = {}
        for original_pos, idx in enumerate(indices):
            global_idx = self._external_to_global_index(idx)
            reader_idx, local_idx = self._locate_reader(global_idx)
            groups.setdefault(reader_idx, []).append((original_pos, idx, local_idx))

        results: list[tuple[int, dict] | None] = [None] * len(indices)
        for reader_idx, entries in groups.items():
            local_indices = [local_idx for _, _, local_idx in entries]
            fetched = list(self.readers[reader_idx].iter_batch(local_indices))
            for (original_pos, external_idx, _), (_, data) in zip(entries, fetched, strict=True):
                results[original_pos] = (external_idx, data)

        yield from results


class SampleBuffer:
    """LRU cache for processed samples.

    Caches recently accessed samples to avoid re-processing them. Uses
    OrderedDict for O(1) access and LRU eviction.
    """

    def __init__(self, max_size: int = 10000):
        """Initialize the buffer.

        Args:
            max_size: Maximum number of samples to cache
        """
        self.cache: OrderedDict[int, Sample] = OrderedDict()
        self.max_size = max_size
        self._hits = 0
        self._misses = 0

    def get(self, idx: int) -> Sample | None:
        """Get a cached sample.

        Args:
            idx: Sample index

        Returns:
            Cached sample or None if not in cache
        """
        if idx in self.cache:
            # Move to end (most recently used)
            self.cache.move_to_end(idx)
            self._hits += 1
            return self.cache[idx]
        self._misses += 1
        return None

    def put(self, idx: int, sample: Sample) -> None:
        """Cache a sample.

        Args:
            idx: Sample index
            sample: Sample to cache
        """
        if idx in self.cache:
            self.cache.move_to_end(idx)
            self.cache[idx] = sample
            return

        # Evict oldest if at capacity
        while len(self.cache) >= self.max_size:
            self.cache.popitem(last=False)

        self.cache[idx] = sample

    def clear(self) -> None:
        """Clear the cache."""
        self.cache.clear()
        self._hits = 0
        self._misses = 0

    @property
    def hit_rate(self) -> float:
        """Return cache hit rate."""
        total = self._hits + self._misses
        return self._hits / total if total > 0 else 0.0

    def __len__(self) -> int:
        return len(self.cache)


class IndexManager:
    """Manages shuffle indices and epoch transitions.

    Generates a two-stage sample order: a persistent dataset shuffle followed
    by the epoch's sampler permutation. Tracks current position within the
    epoch.
    """

    def __init__(
        self,
        total_size: int,
        seed: int = 42,
        index_pool: Iterable[int] | None = None,
        dataset_seed_offset: int = 0,
        shuffle: bool = True,
    ):
        """Initialize the index manager.

        Args:
            total_size: Total number of samples
            seed: Random seed for reproducible shuffling
            index_pool: Optional physical row IDs to shuffle instead of
                ``range(total_size)``.
            dataset_seed_offset: Number of dataset RNG seeds consumed before
                the persistent dataset shuffle.
            shuffle: Whether to shuffle each epoch. If False, every epoch
                follows the order of ``index_pool``.
        """
        self.total_size = total_size
        self.seed = seed
        self.dataset_seed_offset = dataset_seed_offset
        self.shuffle_enabled = shuffle
        self.index_pool = tuple(range(total_size)) if index_pool is None else tuple(index_pool)
        if len(self.index_pool) != total_size:
            raise ValueError(f"index_pool length {len(self.index_pool)} does not match total_size {total_size}")
        self.current_epoch = -1
        self.indices: list[int] | None = None
        self.position = 0

    def shuffle(self, epoch_id: int) -> None:
        """Generate shuffle permutation for a new epoch.

        Args:
            epoch_id: Epoch identifier (used with seed for reproducibility)
        """
        if epoch_id == self.current_epoch:
            return

        if not self.shuffle_enabled:
            self.indices = list(self.index_pool)
            self.current_epoch = epoch_id
            self.position = 0
            return

        # Stage 1: a dataset shuffle whose seed is drawn from RandomState(seed),
        # stable across epochs. Stage 2: a per-epoch ``torch.randperm(epoch)``
        # sampler permutation. Both run over positions ``[0, total_size)`` and are
        # then mapped through ``index_pool``, so a subsetted pool (physical row
        # IDs) is reordered by the same order rather than assuming the identity
        # pool ``range(total_size)``.
        random_state = np.random.RandomState(self.seed)
        dataset_seeds = random_state.randint(0, np.iinfo(np.int32).max, size=self.dataset_seed_offset + 1)
        dataset_seed = int(dataset_seeds[-1])
        dataset_indices = np.random.default_rng(dataset_seed).permutation(self.total_size)
        import torch

        generator = torch.Generator().manual_seed(epoch_id)
        sampler_indices = torch.randperm(self.total_size, generator=generator).numpy()
        pool = np.asarray(self.index_pool)
        self.indices = pool[dataset_indices[sampler_indices]].tolist()
        self.current_epoch = epoch_id
        self.position = 0

        logger.info(f"Shuffled dataset for epoch {epoch_id}")

    def get_next_indices(self, n: int) -> tuple[list[int], bool]:
        """Get next n indices from the current epoch.

        If we reach the end of the epoch and still need more samples, lazily
        advances to the next epoch (re-shuffles).  Exhausting the current epoch
        exactly (n == remaining) does NOT count as crossing — the boundary is
        only crossed when at least one returned sample comes from the next
        epoch's permutation.

        Args:
            n: Number of indices to get

        Returns:
            (indices, crossed_epoch): List of indices and whether at least one
            sample was drawn from the next epoch.
        """
        if self.indices is None:
            self.shuffle(0)

        indices = []
        crossed_epoch = False

        remaining = n
        while remaining > 0:
            if self.position >= self.total_size:
                new_epoch = self.current_epoch + 1
                self.shuffle(new_epoch)
                crossed_epoch = True

            available = self.total_size - self.position
            take = min(remaining, available)

            indices.extend(self.indices[self.position : self.position + take])
            self.position += take
            remaining -= take

        return indices, crossed_epoch

    def reset(self, position: int = 0, epoch_id: int = 0) -> None:
        """Reset to a specific position and epoch.

        Args:
            position: Position within the epoch
            epoch_id: Epoch to set
        """
        self.shuffle(epoch_id)
        self.position = position

    def get_state(self) -> dict:
        """Get current state for checkpointing."""
        state = {
            "epoch_id": self.current_epoch,
            "position": self.position,
        }
        if not self.shuffle_enabled:
            state["shuffle"] = False
        return state

    def load_state(self, state: dict) -> None:
        """Load state from checkpoint."""
        # States saved before this entry existed were always in shuffled order.
        shuffle = state.get("shuffle", True)
        if shuffle != self.shuffle_enabled:
            self.shuffle_enabled = shuffle
            self.current_epoch = -1
        # A state saved before the first sample has epoch -1. Reading starts with epoch 0.
        epoch_id = max(state.get("epoch_id", 0), 0)
        position = state.get("position", 0)
        self.reset(position=position, epoch_id=epoch_id)


class PrefetchBuffer:
    """Background prefetch buffer for multimodal data loading.

    Run a background thread that pre-loads and pre-processes samples
    (including heavy video/image I/O) **in the exact order** they will be consumed.

    Key design:
    - ``set_index_order(indices)`` is called once (at ``shuffle`` time) with
      the **entire** upcoming index sequence.  The background thread starts
      fetching immediately, well before ``get_batch`` is called.
    - ``get(idx)`` pops from the cache (near-zero latency on hit) or falls
      back to a synchronous single-sample fetch on miss.
    - ``get_cached(idx)`` lets async producers avoid that fallback and wait
      for the background worker instead.
    - The cache is bounded by ``max_cached``; when full the prefetch thread
      pauses until consumers free space via ``get()`` calls.
    - A bounded rolling window keeps ``ThreadPoolExecutor`` workers busy.
      Each result is published immediately; consumption still follows the
      supplied index order, independently of completion order.

    Lifecycle::

        buf = PrefetchBuffer(process_fn, chunk_size=16, max_cached=256, num_workers=4)
        buf.set_index_order([3, 7, 1, 5, ...])  # triggers background loading
        sample = buf.get(3)  # instant cache hit
    """

    _PROCESS_TIMEOUT_SECONDS = 120.0

    def __init__(
        self,
        process_fn,
        chunk_size: int = 32,
        max_cached: int = 256,
        num_workers: int = 4,
        *,
        process_batch_fn: Callable[[list[int]], list[Any]] | None = None,
    ):
        """Initialize the prefetch buffer.

        Args:
            process_fn: ``fn(idx: int) -> Optional[Sample]`` — load and
                process a single sample by index.
            chunk_size: Maximum number of outstanding samples.
            max_cached: Maximum number of samples to keep in the cache
                before the prefetch thread pauses.
            num_workers: Number of parallel workers in the internal
                ``ThreadPoolExecutor`` for I/O-bound decoding.
            process_batch_fn: Optional processor that returns one result per
                requested index, in the same order.
        """
        self._process_fn = process_fn
        self._chunk_size = max(1, min(chunk_size, max_cached)) if max_cached > 0 else max(1, chunk_size)
        self._max_cached = max_cached
        self._num_workers = num_workers
        self._process_batch_fn = process_batch_fn
        self._work_size = max(1, self._chunk_size // max(1, num_workers)) if process_batch_fn else 1

        # Thread-safe cache: idx -> Optional[Sample]
        self._cache: dict[int, Sample | None] = {}
        self._fallback_fetched_indices: set[int] = set()
        self._lock = threading.Lock()
        self._cache_updated = threading.Condition(self._lock)

        # Ordered index sequence set by set_index_order
        self._indices: list[int] = []
        self._pos: int = 0

        # Flow control: cleared when cache is full, set when space is freed
        self._space_available = threading.Event()
        self._space_available.set()

        # Stats
        self._prefetch_hits = 0
        self._prefetch_misses = 0
        self._prefetch_stale_drops = 0

        # Thread lifecycle
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._finished = True

        logger.info(
            f"PrefetchBuffer created: max_cached={max_cached}, chunk_size={chunk_size}, "
            f"effective_chunk_size={self._chunk_size}, num_workers={num_workers}, "
            f"samples_per_task={self._work_size}"
        )

    # -- Public API --------------------------------------------------------

    def set_index_order(self, indices: list[int]) -> None:
        """Reset the cache and start prefetching in *indices* order.

        Called at the beginning of each epoch (from
        ``StreamingDataset.shuffle``) with the full upcoming index sequence.
        The prefetch thread starts loading immediately so that later ``get()``
        calls hit the cache.
        """
        # Stop any running prefetch thread
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=10)
            if self._thread.is_alive():
                logger.warning("Previous prefetch thread did not stop within 10s; it will exit on its own stop-event")

        with self._cache_updated:
            self._cache.clear()
            self._fallback_fetched_indices.clear()
            self._indices = list(indices)
            self._pos = 0
            self._finished = False
            self._cache_updated.notify_all()

        # Create a fresh stop-event for the new thread so the old thread
        # (if still draining) keeps seeing its own set() signal and exits.
        self._stop = threading.Event()
        self._space_available.set()
        stop_event = self._stop
        self._thread = threading.Thread(target=self._run, args=(stop_event,), daemon=True, name="prefetch-worker")
        self._thread.start()
        logger.debug(f"PrefetchBuffer: started prefetching {len(indices)} samples")

    def get(self, idx: int) -> Sample | None:
        """Return the sample for *idx*.

        Pops from the prefetch cache on hit.  On miss, performs a blocking
        single-index fetch via ``process_fn``.
        """
        with self._lock:
            if idx in self._cache:
                sample = self._cache.pop(idx)
                self._prefetch_hits += 1
                # Signal prefetch thread that space is available
                self._space_available.set()
                return sample
            self._prefetch_misses += 1
            self._fallback_fetched_indices.add(idx)

        # Cache miss — synchronous fallback
        try:
            return self._process_fn(idx)
        except Exception:
            logger.exception(f"Prefetch fallback failed for index {idx}")
            return None

    def get_cached(self, idx: int, *, record_miss: bool = True) -> tuple[bool, Sample | None]:
        """Pop a prefetched sample without synchronous fallback.

        Returns ``(available, sample)`` so callers can distinguish a missing
        cache entry from a cached ``None`` sample that should be skipped.
        """
        with self._lock:
            if idx in self._cache:
                sample = self._cache.pop(idx)
                self._prefetch_hits += 1
                self._space_available.set()
                return True, sample
            if record_miss:
                self._prefetch_misses += 1
            return False, None

    def wait_for(self, idx: int, timeout: float | None = None) -> bool:
        """Wait until *idx* is present in the cache, or timeout/stop occurs."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cache_updated:
            generation = self._stop
            while idx not in self._cache and generation is self._stop and not generation.is_set():
                if self._finished:
                    break
                if deadline is None:
                    self._cache_updated.wait()
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cache_updated.wait(timeout=remaining)
            return generation is self._stop and idx in self._cache

    @property
    def is_alive(self) -> bool:
        """Return whether the current prefetch thread is alive."""
        thread = self._thread
        return bool(thread is not None and thread.is_alive())

    def stop(self) -> None:
        """Signal the prefetch thread to stop."""
        self._stop.set()
        # Unblock if waiting on space
        self._space_available.set()
        with self._cache_updated:
            self._cache_updated.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=15)
            if self._thread.is_alive():
                logger.warning("Prefetch thread did not terminate within 15s")

    def clear(self) -> None:
        """Clear the cache and reset position (without stopping the thread)."""
        with self._cache_updated:
            self._cache.clear()
            self._cache_updated.notify_all()
        self._space_available.set()

    @property
    def hit_rate(self) -> float:
        """Return prefetch cache hit rate."""
        total = self._prefetch_hits + self._prefetch_misses
        return self._prefetch_hits / total if total > 0 else 0.0

    @property
    def cache_size(self) -> int:
        """Return current cache size."""
        with self._lock:
            return len(self._cache)

    # -- Background thread -------------------------------------------------

    def _run(self, stop_event: threading.Event) -> None:
        """Publish completed samples and refill a bounded processing window."""
        pending: dict[Future, tuple[int, ...]] = {}
        started_at: dict[tuple[int, ...], float] = {}
        expired: set[Future] = set()
        consecutive_failures = 0
        pool: ThreadPoolExecutor | None = None
        retry_pool: ThreadPoolExecutor | None = None

        def process(indices: tuple[int, ...]) -> list[Sample | None]:
            with self._lock:
                if stop_event is not self._stop or stop_event.is_set():
                    return [None] * len(indices)
                started_at[indices] = time.monotonic()
            if self._process_batch_fn is not None and len(indices) > 1:
                return self._process_batch_fn(list(indices))
            return [self._process_fn(indices[0])]

        def publish(idx: int, sample: Sample | None) -> None:
            # Called under the generation lock, including for skipped samples.
            if idx in self._fallback_fetched_indices:
                self._fallback_fetched_indices.discard(idx)
                self._prefetch_stale_drops += 1
            else:
                self._cache[idx] = sample
            self._cache_updated.notify_all()

        try:
            pool = ThreadPoolExecutor(max_workers=self._num_workers, thread_name_prefix="pf")
            while not stop_event.is_set():
                with self._cache_updated:
                    if stop_event is not self._stop or stop_event.is_set():
                        return
                    # Timed-out tasks keep their slot until they really finish.
                    # A cached timeout sentinel shares its task's logical slot.
                    in_flight = {idx for indices in pending.values() for idx in indices}
                    occupied = set(self._cache) | in_flight
                    while (
                        self._pos < len(self._indices)
                        and len(in_flight) < self._chunk_size
                        and len(occupied) < self._max_cached
                    ):
                        limit = min(
                            self._work_size, self._chunk_size - len(in_flight), self._max_cached - len(occupied)
                        )
                        indices = []
                        skipped = set()
                        pos = self._pos
                        while pos < len(self._indices) and len(indices) < limit:
                            idx = self._indices[pos]
                            pos += 1
                            if idx in occupied:
                                continue
                            if idx in self._fallback_fetched_indices and idx not in skipped:
                                skipped.add(idx)
                            else:
                                indices.append(idx)
                                occupied.add(idx)
                        if indices:
                            work = tuple(indices)
                            try:
                                future = pool.submit(process, work)
                            except Exception:
                                consecutive_failures += 1
                                logger.exception("Prefetch task submission failed for indices %s", indices)
                                if consecutive_failures >= 3:
                                    return
                                break
                            pending[future] = work
                            in_flight.update(indices)
                            consecutive_failures = 0
                        self._fallback_fetched_indices.difference_update(skipped)
                        self._prefetch_stale_drops += len(skipped)
                        self._pos = pos
                    if not pending and self._pos >= len(self._indices):
                        return
                    self._space_available.clear()

                if not pending:
                    self._space_available.wait(timeout=0.1)
                    continue

                done, _ = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                with self._cache_updated:
                    if stop_event is not self._stop or stop_event.is_set():
                        return
                    retries: list[tuple[int, bool]] = []
                    for future in done:
                        indices = pending.pop(future)
                        started_at.pop(indices, None)
                        if future in expired:
                            expired.remove(future)
                            continue
                        try:
                            samples = future.result()
                            if len(samples) != len(indices):
                                raise ValueError("Prefetch processor returned the wrong number of samples")
                        except Exception:
                            logger.warning("Prefetch failed for indices %s", indices, exc_info=True)
                            if len(indices) > 1:
                                retries.extend((idx, False) for idx in indices)
                                continue
                            samples = [None]
                        for idx, sample in zip(indices, samples, strict=True):
                            publish(idx, sample)
                    now = time.monotonic()
                    for future, indices in pending.items():
                        start = started_at.get(indices)
                        if (
                            future not in expired
                            and not future.done()
                            and start is not None
                            and now - start >= self._PROCESS_TIMEOUT_SECONDS
                        ):
                            logger.warning("Prefetch processing timed out for indices %s", indices)
                            expired.add(future)
                            if len(indices) > 1:
                                retries.extend((idx, True) for idx in indices)
                            else:
                                publish(indices[0], None)
                    # Keep retry work in the original sample slots, but let it
                    # run even when expired batches still occupy every worker.
                    for idx, timed_out in retries:
                        if idx in self._fallback_fetched_indices:
                            self._fallback_fetched_indices.discard(idx)
                            self._prefetch_stale_drops += 1
                            continue
                        work = (idx,)
                        try:
                            executor = pool
                            if timed_out:
                                if retry_pool is None:
                                    retry_pool = ThreadPoolExecutor(
                                        max_workers=min(self._num_workers, self._work_size),
                                        thread_name_prefix="pf-retry",
                                    )
                                executor = retry_pool
                            pending[executor.submit(process, work)] = work
                        except Exception:
                            logger.exception("Prefetch retry submission failed for index %s", idx)
                            return
        finally:
            # Running calls cannot be killed; they never publish into a new epoch.
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
            if retry_pool is not None:
                retry_pool.shutdown(wait=False, cancel_futures=True)
            with self._cache_updated:
                if stop_event is self._stop:
                    self._finished = True
                    self._cache_updated.notify_all()
            logger.info("Prefetch thread finished. Hit rate: %.1f%%", self.hit_rate * 100)


_FILTERED_BY_LENGTH = Sample()  # Private sentinel; None denotes a read or processing failure.


class StreamingDataset(BaseDataset):
    """Memory-efficient streaming dataset with on-demand loading.

    Inherits from BaseDataset and implements lazy loading with LRU caching.

    Features:
    - Lazy loading: Only loads data when accessed
    - LRU caching: Caches recently accessed samples
    - Background prefetching: Pre-loads multimodal data in background thread
    - Shuffle support: Epoch-based reproducible shuffling
    - Filter support: Length filtering done at access time

    Example:
        dataset = StreamingDataset(
            path="data.jsonl",
            tokenizer=tokenizer,
            processor=processor,
            max_length=2048,
        )

        samples, crossed = dataset.get_batch(32)
    """

    def __init__(
        self,
        path: str,
        tokenizer: Any,
        processor: Any,
        max_length: int | None,
        *,
        prompt_key: str = "text",
        multimodal_keys: dict | None = None,
        label_key: str | None = None,
        tool_key: str | None = None,
        metadata_key: str = "metadata",
        system_prompt: str | None = None,
        seed: int = 42,
        apply_chat_template: bool = False,
        apply_chat_template_kwargs: dict | None = None,
        use_audio_in_video: bool = False,
        buffer_size: int = 10000,
        prefetch_chunk_size: int = 32,
        prefetch_max_cached: int = 256,
        prefetch_num_workers: int = 1,
        multimodal_config: MultimodalConfig = None,
        custom_prompt_func=None,
        teacher_prompt_key: str | None = None,
        teacher_multimodal_keys: dict | None = None,
        record_source: bool = False,
        source_split: str = "train",
        shuffle: bool = True,
    ):
        """Initialize the streaming dataset.

        Args:
            path: Path to data file (JSONL or Parquet)
            tokenizer: Tokenizer for length checking and chat template
            processor: Processor for multimodal inputs
            max_length: Maximum prompt length (samples exceeding this are filtered)
            prompt_key: Key for prompt in data
            multimodal_keys: Mapping of multimodal types to data keys
            label_key: Key for labels in data
            tool_key: Key for tools in data
            metadata_key: Key for metadata in data
            system_prompt: System prompt key
            seed: Random seed for shuffling
            apply_chat_template: Whether to apply chat template
            apply_chat_template_kwargs: Additional kwargs for chat template
            use_audio_in_video: Whether to extract audio from video files for multimodal processing
            buffer_size: Maximum samples to cache in LRU buffer
            prefetch_chunk_size: Number of samples dispatched to the thread-pool
                in each prefetch round
            prefetch_max_cached: Maximum number of pre-loaded samples in the
                prefetch cache. Set to 0 to disable prefetching.
            prefetch_num_workers: Number of parallel worker threads inside the
                prefetch buffer for I/O-bound media decoding.  Set to 1 to
                serialise decoding (avoids FFmpeg thread-safety issues).
            multimodal_config: MultimodalConfig for multimodal processing
            custom_prompt_func: Optional ``(prompt, data) -> prompt`` hook applied before formatting messages
            teacher_prompt_key: Field containing the teacher's prompt
            teacher_multimodal_keys: Mapping of multimodal types to data fields for the teacher
            record_source: Whether to record the source file and original row ID for each sample
            source_split: Default split for recorded samples whose row metadata omits ``split``
            shuffle: Whether to shuffle each epoch. If False, every epoch follows the file order
        """
        # Initialize base class
        super().__init__(
            tokenizer=tokenizer,
            processor=processor,
            max_length=max_length,
            prompt_key=prompt_key,
            multimodal_keys=multimodal_keys,
            label_key=label_key,
            tool_key=tool_key,
            metadata_key=metadata_key,
            system_prompt=system_prompt,
            seed=seed,
            apply_chat_template=apply_chat_template,
            apply_chat_template_kwargs=apply_chat_template_kwargs,
            use_audio_in_video=use_audio_in_video,
            multimodal_config=multimodal_config,
            custom_prompt_func=custom_prompt_func,
            teacher_prompt_key=teacher_prompt_key,
            teacher_multimodal_keys=teacher_multimodal_keys,
        )

        # Streaming-specific components
        self.source_split = source_split
        self.record_source = record_source
        paths, row_slice = resolve_path_plan(path)
        if len(paths) == 1 and row_slice is None:
            self.reader = StreamingReader(paths[0], with_source=record_source)
        else:
            self.reader = CompositeStreamingReader(paths, row_slice, with_source=record_source)
        self.buffer = SampleBuffer(max_size=buffer_size)
        self.index_manager = IndexManager(len(self.reader), seed=seed, shuffle=shuffle)

        self._filter_count = 0
        self._total_processed = 0

        # Prefetch buffer for overlapping multimodal I/O with compute.
        # Only enabled when multimodal_keys are set and prefetch_max_cached > 0.
        self._prefetch_buffer: PrefetchBuffer | None = None
        if multimodal_keys and prefetch_max_cached > 0:
            self._prefetch_buffer = PrefetchBuffer(
                process_fn=lambda idx: self._prepare_sample(self.reader[idx]),
                chunk_size=prefetch_chunk_size,
                max_cached=prefetch_max_cached,
                num_workers=prefetch_num_workers,
            )
            logger.info(
                f"StreamingDataset: prefetch enabled with "
                f"chunk_size={prefetch_chunk_size}, max_cached={prefetch_max_cached}, "
                f"num_workers={prefetch_num_workers}"
            )
        self._prefetch_hits_log_counter = 0

    def __len__(self) -> int:
        """Return total number of samples in the dataset."""
        return len(self.reader)

    def shuffle(self, epoch_id: int) -> None:
        """Shuffle the dataset for a new epoch.

        When prefetch is enabled, passes the **remaining** shuffled index
        sequence (from the current position onward) to the
        ``PrefetchBuffer`` so the background thread starts loading
        immediately — well before ``get_batch`` is called.

        Args:
            epoch_id: Epoch identifier
        """
        self.index_manager.shuffle(epoch_id)
        self.epoch_id = epoch_id
        self._reset_prefetch_window()

    def _reset_prefetch_window(self) -> None:
        if self._prefetch_buffer is not None and self.index_manager.indices is not None:
            remaining = self.index_manager.indices[self.index_manager.position :]
            self._prefetch_buffer.set_index_order(remaining)
            logger.info(
                f"Prefetch window: epoch={self.index_manager.current_epoch}, "
                f"position={self.index_manager.position}, remaining={len(remaining)}"
            )

    def _record_consumed(self, sample: Sample | None) -> Sample | None:
        self._total_processed += 1
        if sample is _FILTERED_BY_LENGTH:
            self._filter_count += 1
            return None
        return sample

    def _prepare_sample(self, data: dict) -> Sample | None:
        try:
            sample = self._process_data(data)

            # Filter by length if max_length is set
            if self.max_length is not None:
                if not check_sample_length(
                    sample,
                    self.tokenizer,
                    self.processor,
                    self.max_length,
                    apply_chat_template_kwargs=self.apply_chat_template_kwargs,
                ):
                    return _FILTERED_BY_LENGTH

            return sample

        except Exception as e:
            logger.warning(f"Error processing data: {e}")
            return None

    def get_batch(self, n: int) -> tuple[list[Sample], bool]:
        """Get a batch of n valid samples.

        Automatically skips filtered samples and handles epoch boundaries.

        When prefetch is enabled, indices are consumed **one at a time** so
        that ``IndexManager.position`` stays exactly in sync with the index
        sequence given to ``PrefetchBuffer.set_index_order()``.

        Without prefetch, indices are fetched in small batches bounded by
        the remaining sample count, so every fetched index is processed.
        Filtered samples are replaced in subsequent iterations.

        Args:
            n: Number of samples to get

        Returns:
            (samples, crossed_epoch): List of samples and whether an epoch boundary was crossed
        """
        if self._prefetch_buffer is not None:
            return self._get_batch_prefetch(n)
        return self._get_batch_no_prefetch(n)

    def _get_batch_prefetch(self, n: int) -> tuple[list[Sample], bool]:
        """Prefetch-aware path: consume indices one-by-one to stay aligned."""
        samples: list[Sample] = []
        crossed_epoch = False
        max_attempts = n * 10

        for _ in range(max_attempts):
            if len(samples) >= n:
                break

            indices, epoch_crossed = self.index_manager.get_next_indices(1)
            if epoch_crossed and not crossed_epoch:
                crossed_epoch = True
                # IndexManager has shuffled the new epoch, but prefetch still follows the old order.
                self._reset_prefetch_window()
            idx = indices[0]

            sample = self._record_consumed(self._prefetch_buffer.get(idx))

            if sample is None:
                # Prefetch returned None — either the sample was filtered
                # out during prefetch or prefetch failed; skip it.
                continue

            samples.append(sample)

        if len(samples) < n:
            logger.warning(
                f"Could only get {len(samples)}/{n} samples after {max_attempts} attempts. "
                f"Filter rate: {self._filter_count}/{self._total_processed}"
            )

        if self._prefetch_hits_log_counter % 10 == 0:
            logger.info(
                f"Prefetch stats: hit_rate={self._prefetch_buffer.hit_rate:.1%}, "
                f"cache_size={self._prefetch_buffer.cache_size}"
            )
        self._prefetch_hits_log_counter += 1

        return samples, crossed_epoch

    def _get_batch_no_prefetch(self, n: int) -> tuple[list[Sample], bool]:
        """Non-prefetch path: fetch indices in small batches for efficiency."""
        samples: list[Sample] = []
        crossed_epoch = False
        max_attempts = n * 10
        attempts = 0

        while len(samples) < n and attempts < max_attempts:
            need = n - len(samples)
            # Every fetched index advances the cursor, so do not over-fetch.
            fetch_size = min(need, 100)

            indices, epoch_crossed = self.index_manager.get_next_indices(fetch_size)
            crossed_epoch = crossed_epoch or epoch_crossed

            attempts += len(indices)
            for idx in indices:
                sample = self[idx]
                if sample is not None:
                    samples.append(sample)

        if len(samples) < n:
            logger.warning(
                f"Could only get {len(samples)}/{n} samples after {attempts} attempts. "
                f"Filter rate: {self._filter_count}/{self._total_processed}"
            )

        return samples, crossed_epoch

    def __getitem__(self, idx: int) -> Sample | None:
        """Get a single sample by index.

        Args:
            idx: Sample index

        Returns:
            Sample or None if filtered
        """
        sample = self.buffer.get(idx)
        if sample is not None:
            return sample

        raw_data = self.reader[idx]
        sample = self._record_consumed(self._prepare_sample(raw_data))

        if sample is not None:
            self.buffer.put(idx, sample)

        return sample

    @property
    def samples(self) -> "StreamingDatasetSamplesProxy":
        """Provide a proxy for samples access.

        This allows code that uses `dataset.samples[start:end]` to work, though
        it's less efficient than using get_batch().
        """
        return StreamingDatasetSamplesProxy(self)

    def get_state(self) -> dict:
        """Get current state for checkpointing."""
        return {
            **self.index_manager.get_state(),
            "filter_count": self._filter_count,
            "total_processed": self._total_processed,
        }

    def load_state(self, state: dict) -> None:
        """Load state from checkpoint."""
        self.index_manager.load_state(state)
        self._filter_count = state.get("filter_count", 0)
        self._total_processed = state.get("total_processed", 0)
        self._reset_prefetch_window()

    def get_stats(self) -> dict:
        """Get dataset statistics."""
        return {
            "total_size": len(self),
            "buffer_size": len(self.buffer),
            "buffer_hit_rate": self.buffer.hit_rate,
            "filter_count": self._filter_count,
            "total_processed": self._total_processed,
            "current_epoch": self.index_manager.current_epoch,
            "current_position": self.index_manager.position,
        }


class StreamingDatasetSamplesProxy:
    """Proxy class to support `dataset.samples[start:end]` access pattern.

    This provides compatibility with code that expects the original Dataset
    interface, but with streaming behavior.
    """

    def __init__(self, dataset: StreamingDataset):
        self.dataset = dataset

    def __getitem__(self, key):
        if isinstance(key, slice):
            indices = range(len(self.dataset))[key]
            samples = []

            for idx in indices:
                sample = self.dataset[idx]
                if sample is not None:
                    samples.append(sample)

            return samples
        else:
            return self.dataset[key]

    def __len__(self):
        return len(self.dataset)
