# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Disk-backed offline capture attempts, registered before SGLang submission.

Each attempt has a fresh rid. Chunk files contain token intervals, not complete
samples; only the driver publishes a training .ckpt after full validation.
Repeated/overlapping intervals fail the attempt (including scheduler replay),
so a retry must use a new rid and can never mix different forward attempts.
"""

import json
import os
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from relax.utils.logging_utils import get_logger


RID_PREFIX = "cap-chunk-"
FEATURE_KEYS = ("hidden_states", "target_last_hidden_states")
logger = get_logger(__name__)


@dataclass
class CaptureStats:
    chunk_bytes: int = 0
    chunk_wait_s: float = 0.0
    chunk_read_s: float = 0.0
    feature_write_s: float = 0.0
    prefill_s: float = 0.0


def attempt_path(root: str, rid: str) -> Path:
    if not re.fullmatch(r"cap-chunk-[a-zA-Z0-9_-]+", rid):
        raise ValueError("invalid offline capture attempt id")
    return Path(root) / f"{rid}.chunks"


def _normalize_keep_ranges(length: int, keep_ranges: Optional[Sequence[Tuple[int, int]]]) -> list:
    if keep_ranges is None:
        return [[0, length]]
    normalized = []
    for item in keep_ranges:
        if len(item) != 2:
            raise ValueError("capture keep ranges must be [start, end) pairs")
        start, end = int(item[0]), int(item[1])
        if not 0 <= start < end <= length:
            raise ValueError(f"invalid capture keep range [{start}, {end}) for length {length}")
        if normalized and start < normalized[-1][1]:
            raise ValueError("capture keep ranges must be sorted and non-overlapping")
        if normalized and start == normalized[-1][1]:
            normalized[-1][1] = end
        else:
            normalized.append([start, end])
    if not normalized:
        raise ValueError("capture keep ranges must not be empty")
    return normalized


def register(
    root: str,
    length: int,
    keep_ranges: Optional[Sequence[Tuple[int, int]]] = None,
    *,
    sliding_window: Optional[int] = None,
    aux_layer_ids: Optional[Sequence[int]] = None,
    model_type: Optional[str] = None,
) -> str:
    """Create an isolated attempt for a full request and retained source
    ranges.

    SGLang still executes all ``length`` source tokens. Chunk files use a
    compact output coordinate over the concatenated ``keep_ranges`` so the
    collector never allocates or writes the discarded gaps.
    """
    if length < 1:
        raise ValueError("capture length must be positive")
    if sliding_window is not None and sliding_window < 1:
        raise ValueError("capture sliding_window must be positive")
    ranges = _normalize_keep_ranges(length, keep_ranges)
    rid = RID_PREFIX + uuid.uuid4().hex
    directory = attempt_path(root, rid)
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {
        "capture_plan_version": 1,
        "rid": rid,
        "attempt_id": rid,
        "original_length": length,
        "capture_ranges": ranges,
        "compact_length": sum(end - start for start, end in ranges),
        "sliding_window": sliding_window,
    }
    if aux_layer_ids is not None:
        manifest["aux_layer_ids"] = list(aux_layer_ids)
    if model_type is not None:
        manifest["model_type"] = model_type
    (directory / "request.json").write_text(json.dumps(manifest))
    return rid


def validate_capture_identity(root: str, rid: str, layer_ids: Optional[list], model_type: str) -> None:
    manifest = _manifest(attempt_path(root, rid), rid)
    if "aux_layer_ids" in manifest and manifest["aux_layer_ids"] != layer_ids:
        raise RuntimeError("capture server layer IDs differ from the requested draft configuration")
    if "model_type" in manifest and manifest["model_type"] != model_type:
        raise RuntimeError("capture server model type differs from the requested target")


def _manifest(directory: Path, rid: str) -> Dict[str, Any]:
    manifest = json.loads((directory / "request.json").read_text())
    if manifest.get("rid") != rid or manifest.get("attempt_id") != rid:
        raise RuntimeError("capture attempt identity mismatch")
    if manifest.get("capture_plan_version") != 1:
        raise RuntimeError("unsupported compact capture plan version")
    original_length = manifest.get("original_length")
    if type(original_length) is not int or original_length < 1:
        raise RuntimeError("invalid compact capture original length")
    try:
        ranges = _normalize_keep_ranges(original_length, manifest.get("capture_ranges"))
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"invalid compact capture ranges: {error}") from error
    if ranges != manifest["capture_ranges"]:
        raise RuntimeError("compact capture ranges are not canonical")
    if manifest.get("compact_length") != sum(end - start for start, end in ranges):
        raise RuntimeError("compact capture length does not match its ranges")
    sliding_window = manifest.get("sliding_window")
    if sliding_window is not None and (type(sliding_window) is not int or sliding_window < 1):
        raise RuntimeError("invalid compact capture sliding window")
    return manifest


def _intervals(directory: Path) -> list:
    intervals = []
    for path in directory.glob("*.pt"):
        start, end = map(int, path.stem.split("-"))
        intervals.append((start, end, path))
    return sorted(intervals)


def mark_error(root: str, rid: str, error: str) -> None:
    directory = attempt_path(root, rid)
    try:
        # Never recreate a cancelled attempt from a late scheduler callback.
        if (directory / "request.json").exists():
            (directory / "error.txt").write_text(error)
    except FileNotFoundError:
        pass


def retained_slices(root: str, rid: str, source_start: int, source_length: int) -> list:
    """Map one full-request chunk to retained local slices.

    Returns ``(chunk_local_start, chunk_local_end, source_start)`` tuples. The
    caller slices accelerator tensors before copying them to the CPU.
    """
    directory = attempt_path(root, rid)
    manifest = _manifest(directory, rid)
    source_end = source_start + source_length
    if not 0 <= source_start <= source_end <= manifest["original_length"]:
        raise RuntimeError(f"invalid source capture interval [{source_start}, {source_end})")

    retained = []
    for keep_start, keep_end in manifest["capture_ranges"]:
        overlap_start = max(source_start, keep_start)
        overlap_end = min(source_end, keep_end)
        if overlap_start < overlap_end:
            retained.append(
                (
                    overlap_start - source_start,
                    overlap_end - source_start,
                    overlap_start,
                )
            )
    return retained


def validate_original_length(root: str, rid: str, original_length: int) -> None:
    manifest = _manifest(attempt_path(root, rid), rid)
    if original_length != manifest["original_length"]:
        raise RuntimeError(
            f"SGLang original length {original_length} != registered request length {manifest['original_length']}"
        )


def _compact_interval(manifest: Dict[str, Any], source_start: int, source_end: int) -> Tuple[int, int]:
    compact_cursor = 0
    for keep_start, keep_end in manifest["capture_ranges"]:
        if keep_start <= source_start < source_end <= keep_end:
            compact_start = compact_cursor + source_start - keep_start
            return compact_start, compact_start + source_end - source_start
        compact_cursor += keep_end - keep_start
    raise RuntimeError(f"capture interval [{source_start}, {source_end}) is outside retained source ranges")


def _source_interval(manifest: Dict[str, Any], compact_start: int, compact_end: int) -> Tuple[int, int]:
    compact_cursor = 0
    for keep_start, keep_end in manifest["capture_ranges"]:
        range_length = keep_end - keep_start
        if compact_cursor <= compact_start < compact_end <= compact_cursor + range_length:
            source_start = keep_start + compact_start - compact_cursor
            return source_start, source_start + compact_end - compact_start
        compact_cursor += range_length
    raise RuntimeError(f"compact interval [{compact_start}, {compact_end}) crosses a retained-range boundary")


def write_chunk(root: str, rid: str, source_start: int, payload: Dict[str, Any]) -> None:
    """Publish one retained source interval from TP rank zero."""
    import torch

    directory = attempt_path(root, rid)
    try:
        manifest = _manifest(directory, rid)
    except FileNotFoundError:
        return  # registration was removed by timeout/cancellation cleanup
    if (directory / "error.txt").exists():
        return
    length = payload[FEATURE_KEYS[0]].shape[1]
    source_end = source_start + length
    try:
        compact_start, compact_end = _compact_interval(manifest, source_start, source_end)
        for key in FEATURE_KEYS:
            tensor = payload[key]
            if tensor.ndim != 3 or tensor.shape[:2] != (1, length):
                raise RuntimeError(f"invalid chunk shape for {key}")
        for old_start, old_end, _ in _intervals(directory):
            if compact_start < old_end and old_start < compact_end:
                raise RuntimeError("overlapping/replayed capture chunk; retry with a fresh request id")
        record = dict(
            manifest,
            token_start=compact_start,
            token_end=compact_end,
            source_token_start=source_start,
            source_token_end=source_end,
            **payload,
        )
        path = directory / f"{compact_start}-{compact_end}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(record, tmp)
        os.replace(tmp, path)
    except Exception as error:
        mark_error(root, rid, str(error))
        raise


def _complete_paths(directory: Path, expected: int) -> Optional[list]:
    intervals = _intervals(directory)
    cursor = 0
    gap = False
    for start, end, _ in intervals:
        if start < cursor or not 0 <= start < end <= expected:
            raise RuntimeError("overlapping or out-of-range capture chunks")
        gap |= start != cursor
        cursor = end
    return intervals if intervals and not gap and cursor == expected else None


def collect(root: str, rid: str, timeout_s: float, stats: CaptureStats) -> Dict[str, Any]:
    """Assemble one sample with one output allocation plus one chunk in
    memory."""
    import torch

    directory = attempt_path(root, rid)
    manifest = _manifest(directory, rid)
    expected = manifest["compact_length"]
    started = time.monotonic()
    deadline = started + timeout_s
    while True:
        if any((Path(root) / f"{rid}{suffix}").exists() for suffix in (".pt", ".skipped")):
            raise RuntimeError("legacy capture protocol received; restart the job with the matching capture hook")
        error = directory / "error.txt"
        if error.exists():
            raise RuntimeError(f"capture {rid} failed: {error.read_text()}")
        intervals = _complete_paths(directory, expected)
        if intervals is not None:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"capture {rid}: incomplete chunks for {expected} tokens; retry with a fresh request id"
            )
        time.sleep(0.05)

    stats.chunk_wait_s += time.monotonic() - started
    assembled: Dict[str, Any] = {}
    for start, end, path in intervals:
        started = time.monotonic()
        with path.open("rb") as stream:
            stats.chunk_bytes += os.fstat(stream.fileno()).st_size
            chunk = torch.load(stream, map_location="cpu", weights_only=True)
        stats.chunk_read_s += time.monotonic() - started
        source_start, source_end = _source_interval(manifest, start, end)
        expected_metadata = dict(
            manifest,
            token_start=start,
            token_end=end,
            source_token_start=source_start,
            source_token_end=source_end,
        )
        for key, value in expected_metadata.items():
            if chunk.get(key) != value:
                raise RuntimeError(f"capture chunk metadata mismatch: {key}")
        for key in FEATURE_KEYS:
            tensor = chunk[key]
            if tensor.ndim != 3 or tensor.shape[:2] != (1, end - start):
                raise RuntimeError(f"capture chunk shape mismatch: {key}")
            if key not in assembled:
                assembled[key] = torch.empty((1, expected, tensor.shape[2]), dtype=tensor.dtype)
            target = assembled[key]
            if tensor.dtype != target.dtype or tensor.shape[2] != target.shape[2]:
                raise RuntimeError(f"capture chunk dtype/width mismatch: {key}")
            target[:, start:end].copy_(tensor)
        del chunk, tensor
    return assembled


def cleanup(root: str, rid: str) -> None:
    directory = attempt_path(root, rid)
    try:
        (directory / "request.json").unlink(missing_ok=True)
        shutil.rmtree(directory)
    except FileNotFoundError:
        pass
    except OSError as error:
        logger.warning(f"could not clean capture attempt {rid}: {error}")
    # Also remove output from an incompatible old server, if encountered.
    for suffix in (".pt", ".skipped", ".pt.tmp", ".skipped.tmp"):
        try:
            (Path(root) / f"{rid}{suffix}").unlink(missing_ok=True)
        except OSError as error:
            logger.warning(f"could not clean legacy capture {rid}: {error}")
