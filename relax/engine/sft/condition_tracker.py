# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from __future__ import annotations

import math
import os
import resource
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch


def _read_cpu_memory_bytes() -> tuple[int, int]:
    statm_fields = Path("/proc/self/statm").read_text(encoding="utf-8").split()
    rss_pages = int(statm_fields[1])
    page_size = int(os.sysconf("SC_PAGE_SIZE"))
    current_rss_bytes = rss_pages * page_size
    peak_rss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    return current_rss_bytes, peak_rss_bytes


def _payload_tensor_bytes(payload: Any) -> int:
    if payload is None:
        return 0
    if isinstance(payload, torch.Tensor):
        return int(payload.numel() * payload.element_size())
    if isinstance(payload, (list, tuple)):
        return sum(_payload_tensor_bytes(item) for item in payload)
    if isinstance(payload, Mapping):
        return sum(_payload_tensor_bytes(value) for value in payload.values())
    raise TypeError(f"Unsupported transfer payload type: {type(payload)!r}")


def compute_past_key_values_bytes(past_key_values: Any) -> int:
    """Return the distinct storage bytes held by ``past_key_values``."""
    storages: dict[tuple[torch.device, int], int] = {}

    def visit(item: Any) -> None:
        if item is None:
            return
        if isinstance(item, torch.Tensor):
            storage = item.untyped_storage()
            nbytes = int(storage.nbytes())
            if nbytes > 0:
                storages[(item.device, int(storage.data_ptr()))] = nbytes
            return
        if hasattr(item, "layers"):
            for layer in item.layers:
                visit(getattr(layer, "keys", None))
                visit(getattr(layer, "values", None))
            return
        if hasattr(item, "key_cache") and hasattr(item, "value_cache"):
            visit(item.key_cache)
            visit(item.value_cache)
            return
        if isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
            return
        if isinstance(item, Mapping):
            for child in item.values():
                visit(child)
            return
        raise TypeError(f"Unsupported past_key_values type: {type(item)!r}")

    visit(past_key_values)
    return sum(storages.values())


class ConditionTracker:
    """Collect in-memory stage timings, transfer volumes, and memory peaks.

    The tracker records host and GPU stage durations, condition encoder call
    counts, host-to-device transfer bytes, per-sample feature tensor byte
    peaks, and GPU/CPU memory watermarks on one training rank without writing
    per-sample files to disk.
    """

    def __init__(self, *, rank: int = 0, world_size: int = 1) -> None:
        if type(rank) is bool or rank < 0 or type(world_size) is bool or world_size <= 0:
            raise ValueError("Invalid ConditionTracker rank or world_size")
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.total_steps = 0
        self.max_allocated = 0
        self.max_reserved = 0
        self.max_cpu_rss_bytes = 0

        self._cuda_available = torch.cuda.is_available()
        self._use_cuda_events = False
        self._micro_event_pool: dict[tuple[int, str], list[tuple[Any, Any]]] = {}
        self._step_event_pool: dict[str, list[tuple[Any, Any]]] = {}

        self.stage_timings_total_ms: dict[str, float] = {}
        self.encode_calls: dict[str, int] = {}
        self.encode_items: dict[str, int] = {}
        self.condition_encode_calls = 0
        self.transfer_calls: dict[str, int] = {}
        self.transfer_bytes: dict[str, int] = {}
        self.condition_transfer_bytes = 0
        self.feature_bytes_max: dict[str, int] = {}
        self.last_step_metrics: dict[str, Any] = {}

        self._current_step: int | None = None
        self._current_device = torch.device("cpu")
        self._current_micro: int | None = None
        self._recorded_micro_events: dict[tuple[int, str], int] = {}
        self._recorded_step_events: dict[str, int] = {}
        self._step_stage_timings_ms: dict[str, float] = {}
        self._step_encode_calls: dict[str, int] = {}
        self._step_encode_items: dict[str, int] = {}
        self._step_condition_encode_calls = 0
        self._step_transfer_calls: dict[str, int] = {}
        self._step_transfer_bytes: dict[str, int] = {}
        self._step_condition_transfer_bytes = 0
        self._step_feature_bytes: dict[str, int] = {}
        self._micro_feature_bytes: dict[tuple[int, str], int] = {}
        self._step_peak_allocated: int | None = None
        self._step_peak_reserved: int | None = None
        self._step_cpu_rss_bytes = 0

    def begin_step(self, step: int, device: torch.device) -> None:
        """Start ``step`` on ``device`` and reset per-step counters."""
        if type(step) is bool or step < 0:
            raise ValueError("Step must be a nonnegative integer")
        self._current_step = int(step)
        self._current_device = torch.device(device)
        self._current_micro = None
        self._use_cuda_events = self._current_device.type == "cuda" and (
            self._cuda_available or torch.cuda.is_available()
        )
        if self._use_cuda_events:
            self.max_allocated = max(self.max_allocated, int(torch.cuda.max_memory_allocated(self._current_device)))
            self.max_reserved = max(self.max_reserved, int(torch.cuda.max_memory_reserved(self._current_device)))
            torch.cuda.reset_peak_memory_stats(self._current_device)
        self._recorded_micro_events.clear()
        self._recorded_step_events.clear()
        self._step_stage_timings_ms.clear()
        self._step_encode_calls.clear()
        self._step_encode_items.clear()
        self._step_condition_encode_calls = 0
        self._step_transfer_calls.clear()
        self._step_transfer_bytes.clear()
        self._step_condition_transfer_bytes = 0
        self._step_feature_bytes.clear()
        self._micro_feature_bytes.clear()
        self._step_peak_allocated = None
        self._step_peak_reserved = None
        self._step_cpu_rss_bytes = 0

    def begin_micro(self, micro: int) -> None:
        """Set the active micro-batch index within the current step."""
        if type(micro) is bool or micro < 0:
            raise ValueError("Micro-batch index must be a nonnegative integer")
        self._current_micro = int(micro)

    def end_micro(self) -> None:
        """Clear the active micro-batch index before step-level stages."""
        self._current_micro = None

    def add_host_time(self, stage: str, ms: float) -> None:
        """Add pre-measured host elapsed milliseconds to ``stage``."""
        value = float(ms)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"Invalid host timing for {stage}: {ms}")
        self._step_stage_timings_ms[stage] = self._step_stage_timings_ms.get(stage, 0.0) + value

    @contextmanager
    def host_stage(self, name: str) -> Iterator[None]:
        """Measure host wall-clock time for ``name`` in milliseconds."""
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self._step_stage_timings_ms[name] = self._step_stage_timings_ms.get(name, 0.0) + elapsed_ms

    @contextmanager
    def gpu_stage(self, name: str) -> Iterator[None]:
        """Measure GPU stage time with CUDA events, or wall time on CPU."""
        if self._use_cuda_events:
            if self._current_micro is None:
                call_idx = self._recorded_step_events.get(name, 0)
                pool = self._step_event_pool.setdefault(name, [])
                while len(pool) <= call_idx:
                    pool.append((torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)))
                start_ev, end_ev = pool[call_idx]
                start_ev.record()
                try:
                    yield
                finally:
                    end_ev.record()
                    self._recorded_step_events[name] = call_idx + 1
            else:
                key = (self._current_micro, name)
                call_idx = self._recorded_micro_events.get(key, 0)
                pool = self._micro_event_pool.setdefault(key, [])
                while len(pool) <= call_idx:
                    pool.append((torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)))
                start_ev, end_ev = pool[call_idx]
                start_ev.record()
                try:
                    yield
                finally:
                    end_ev.record()
                    self._recorded_micro_events[key] = call_idx + 1
        else:
            started = time.perf_counter()
            try:
                yield
            finally:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                self._step_stage_timings_ms[name] = self._step_stage_timings_ms.get(name, 0.0) + elapsed_ms

    def record_transfer(self, kind: str, payload: Any, *, eligible: bool = True) -> None:
        """Record a host-to-device transfer count and logical tensor bytes."""
        if type(eligible) is not bool:
            raise TypeError("eligible must be a boolean")
        nbytes = _payload_tensor_bytes(payload)
        self._step_transfer_calls[kind] = self._step_transfer_calls.get(kind, 0) + 1
        self._step_transfer_bytes[kind] = self._step_transfer_bytes.get(kind, 0) + nbytes
        self.transfer_calls[kind] = self.transfer_calls.get(kind, 0) + 1
        self.transfer_bytes[kind] = self.transfer_bytes.get(kind, 0) + nbytes
        if eligible:
            self._step_condition_transfer_bytes += nbytes
            self.condition_transfer_bytes += nbytes

    def record_encode(
        self,
        kind: str,
        items: int = 1,
        feature_bytes: Mapping[str, int] | None = None,
        *,
        eligible: bool = True,
    ) -> None:
        """Record one encoder invocation and its emitted feature byte sizes."""
        if type(items) is bool or int(items) < 0:
            raise ValueError("Encode item count must be a nonnegative integer")
        if type(eligible) is not bool:
            raise TypeError("eligible must be a boolean")
        count = int(items)
        self._step_encode_calls[kind] = self._step_encode_calls.get(kind, 0) + 1
        self._step_encode_items[kind] = self._step_encode_items.get(kind, 0) + count
        self.encode_calls[kind] = self.encode_calls.get(kind, 0) + 1
        self.encode_items[kind] = self.encode_items.get(kind, 0) + count
        if eligible:
            self._step_condition_encode_calls += 1
            self.condition_encode_calls += 1
        if feature_bytes is None:
            return
        for field, raw_bytes in feature_bytes.items():
            if type(raw_bytes) is bool or int(raw_bytes) < 0:
                raise ValueError(f"Feature byte count for {field} must be a nonnegative integer")
            nbytes = int(raw_bytes)
            self._step_feature_bytes[field] = self._step_feature_bytes.get(field, 0) + nbytes
            if self._current_micro is not None:
                micro_key = (self._current_micro, field)
                sample_bytes = self._micro_feature_bytes.get(micro_key, 0) + nbytes
                self._micro_feature_bytes[micro_key] = sample_bytes
                candidate = sample_bytes
            else:
                candidate = nbytes
            if candidate > self.feature_bytes_max.get(field, 0):
                self.feature_bytes_max[field] = candidate

    @staticmethod
    def compute_kv_bytes(past_key_values: Any) -> int:
        """Return the distinct storage bytes held by ``past_key_values``."""
        return compute_past_key_values_bytes(past_key_values)

    def consume_step_memory(self, device: torch.device) -> tuple[int, int]:
        """Update step and lifetime GPU/CPU memory peaks for ``device``."""
        target = torch.device(device)
        if target.type == "cuda" and (self._cuda_available or torch.cuda.is_available()):
            step_alloc = int(torch.cuda.max_memory_allocated(target))
            step_reserved = int(torch.cuda.max_memory_reserved(target))
        else:
            step_alloc = 0
            step_reserved = 0
        self._step_peak_allocated = step_alloc
        self._step_peak_reserved = step_reserved
        self.max_allocated = max(self.max_allocated, step_alloc)
        self.max_reserved = max(self.max_reserved, step_reserved)
        current_rss, peak_rss = _read_cpu_memory_bytes()
        self._step_cpu_rss_bytes = current_rss
        self.max_cpu_rss_bytes = max(self.max_cpu_rss_bytes, current_rss, peak_rss)
        return self.max_allocated, self.max_reserved

    def end_step(self, step: int, data_wait_seconds: float, train_seconds: float) -> dict[str, Any]:
        """Finalize ``step``, resolve CUDA events, and return step metrics."""
        if self._current_step is None or int(step) != self._current_step:
            raise ValueError(f"Expected active step {self._current_step}, received {step}")
        if self._step_peak_allocated is None or self._step_peak_reserved is None:
            self.consume_step_memory(self._current_device)
        if self._use_cuda_events and (self._recorded_micro_events or self._recorded_step_events):
            torch.cuda.synchronize(self._current_device)
            for (micro, stage), count in self._recorded_micro_events.items():
                elapsed = sum(
                    float(start_ev.elapsed_time(end_ev))
                    for start_ev, end_ev in self._micro_event_pool[(micro, stage)][:count]
                )
                self._step_stage_timings_ms[stage] = self._step_stage_timings_ms.get(stage, 0.0) + elapsed
            for stage, count in self._recorded_step_events.items():
                elapsed = sum(
                    float(start_ev.elapsed_time(end_ev)) for start_ev, end_ev in self._step_event_pool[stage][:count]
                )
                self._step_stage_timings_ms[stage] = self._step_stage_timings_ms.get(stage, 0.0) + elapsed

        stage_timings = dict(self._step_stage_timings_ms)
        stage_timings["data_wait_ms"] = float(data_wait_seconds) * 1000.0
        stage_timings["train_ms"] = float(train_seconds) * 1000.0

        self.total_steps += 1
        for stage, ms in stage_timings.items():
            self.stage_timings_total_ms[stage] = self.stage_timings_total_ms.get(stage, 0.0) + ms

        snapshot = {
            "step": int(step),
            "stage_timings_ms": stage_timings,
            "encode_calls": dict(self._step_encode_calls),
            "encode_items": dict(self._step_encode_items),
            "condition_encode_calls": self._step_condition_encode_calls,
            "transfer_calls": dict(self._step_transfer_calls),
            "transfer_bytes": dict(self._step_transfer_bytes),
            "condition_transfer_bytes": self._step_condition_transfer_bytes,
            "feature_bytes": dict(self._step_feature_bytes),
            "step_peak_allocated_bytes": int(self._step_peak_allocated or 0),
            "step_peak_reserved_bytes": int(self._step_peak_reserved or 0),
            "lifetime_peak_allocated_bytes": self.max_allocated,
            "lifetime_peak_reserved_bytes": self.max_reserved,
            "cpu_rss_bytes": self._step_cpu_rss_bytes,
            "cpu_peak_rss_bytes": self.max_cpu_rss_bytes,
        }
        self.last_step_metrics = snapshot
        self._current_step = None
        self._current_micro = None
        return snapshot

    def stats(self) -> dict[str, Any]:
        """Return lifetime rank summary statistics across completed steps."""
        denom = max(self.total_steps, 1)
        return {
            "steps": self.total_steps,
            "stage_timings_mean_ms": {stage: total / denom for stage, total in self.stage_timings_total_ms.items()},
            "stage_timings_total_ms": dict(self.stage_timings_total_ms),
            "encode_calls": dict(self.encode_calls),
            "encode_items": dict(self.encode_items),
            "condition_encode_calls": self.condition_encode_calls,
            "transfer_calls": dict(self.transfer_calls),
            "transfer_bytes": dict(self.transfer_bytes),
            "condition_transfer_bytes": self.condition_transfer_bytes,
            "feature_bytes_max": dict(self.feature_bytes_max),
            "peak_allocated_bytes": self.max_allocated,
            "peak_reserved_bytes": self.max_reserved,
            "cpu_peak_rss_bytes": self.max_cpu_rss_bytes,
        }
