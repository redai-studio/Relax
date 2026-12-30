# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""SFT-side multimodal feature extraction wrapper.

Bridges CanonicalSample.{images,videos,audios} -> processor-ready tensors via
the existing `relax.utils.multimodal` and `relax.utils.data.processor_pool`
infrastructure (no duplication).
"""

import asyncio
import threading
import time
from collections.abc import Callable
from typing import Any, TypeVar

from relax.engine.sft.dataset.sample import CanonicalSample


_T = TypeVar("_T")

# Measure synchronous pool calls at the producer, including queueing and IPC.
_PREPROCESS_STATS = {"calls": 0, "pool_s": 0.0}
_PREPROCESS_STATS_LOCK = threading.Lock()


def run_in_processor_pool(pool, fn: Callable[..., _T], *args: Any) -> _T:
    started = time.perf_counter()
    result = pool.executor.submit(fn, *args).result()
    elapsed = time.perf_counter() - started
    with _PREPROCESS_STATS_LOCK:
        _PREPROCESS_STATS["calls"] += 1
        _PREPROCESS_STATS["pool_s"] += elapsed
    return result


def take_preprocess_stats() -> dict[str, float]:
    """Read and reset the accumulated preprocessing split."""
    with _PREPROCESS_STATS_LOCK:
        stats = dict(_PREPROCESS_STATS)
        _PREPROCESS_STATS.update(calls=0, pool_s=0.0)
    return stats


class SFTMultimodalMediaLoadError(RuntimeError):
    """A sample media source could not be loaded or decoded."""


def has_multimodal_content(sample: CanonicalSample) -> bool:
    return bool(sample.images or sample.videos or sample.audios)


def sample_media_paths(sample: CanonicalSample) -> dict[str, list[Any]]:
    """Ordered media sources per kind, as the worker loaders expect them.

    Only references travel to the worker; it decodes them there. Shipping
    decoded media through the pool cost an ~86 MiB pickle per 20-image sample
    in the producer's main process, which capped the pool's throughput.
    """
    return {
        "image": list(sample.images or []),
        "video": list(sample.videos or []),
        "audio": list(sample.audios or []),
    }


def _media_load_failure(sample: CanonicalSample, exc: BaseException) -> SFTMultimodalMediaLoadError:
    """Re-raise a worker-side load failure under the dataset's skip policy."""
    return SFTMultimodalMediaLoadError(f"{exc} (sample row_index={sample.metadata.get('row_index')})")


def preprocess_multimodal(
    sample: CanonicalSample,
    *,
    processor_pool,
    in_worker: bool = False,
    rendered_text: str = "",
    processor_kwargs: dict[str, Any] | None = None,
) -> tuple[Any | None, dict[str, Any] | None]:
    """Run the HF processor on a multimodal sample.

    Returns ``(prompt_ids, mm_train_inputs)``:

    - ``prompt_ids`` is the processor-expanded ``input_ids`` (each
      ``<|image_pad|>`` / ``<|video_pad|>`` / ``<|audio_pad|>`` placeholder is
      replaced with N copies based on the corresponding ``image_grid_thw`` /
      ``video_grid_thw`` / audio length). The model expects this expanded
      form when scattering visual / audio embeddings.
    - ``mm_train_inputs`` are the processor's pixel/grid/audio tensors.

    Both are ``None`` for text-only samples.

    Args:
        sample: CanonicalSample.
        processor_pool: Pool for media preprocessing outside a worker.
        in_worker: Process inline when the entire row already runs in a pool worker.
        rendered_text: The full chat-template-rendered text (the processor
            needs the text alongside the media to expand placeholders).
        processor_kwargs: Extra kwargs for the underlying HF processor.
    """
    if not has_multimodal_content(sample):
        return None, None
    if processor_pool is None and not in_worker:
        raise ValueError(
            "preprocess_multimodal: sample has multimodal content but "
            "processor_pool is None. Pass an instance of "
            "`relax.utils.data.processor_pool.ProcessorPool`."
        )
    from relax.utils.data.processor_pool import MediaLoadError, process_sample_from_paths_in_worker

    args = (rendered_text, sample_media_paths(sample), processor_kwargs or {})
    try:
        if in_worker:
            return process_sample_from_paths_in_worker(*args, share_memory=False)
        return run_in_processor_pool(processor_pool, process_sample_from_paths_in_worker, *args)
    except MediaLoadError as exc:
        raise _media_load_failure(sample, exc) from exc


async def preprocess_multimodal_async(
    sample: CanonicalSample,
    *,
    processor_pool,
    rendered_text: str = "",
    processor_kwargs: dict[str, Any] | None = None,
) -> tuple[Any | None, dict[str, Any] | None]:
    """Async variant of `preprocess_multimodal`: dispatches the HF processor
    call to `processor_pool.executor` via `loop.run_in_executor` so the calling
    coroutine yields control while the work runs in another process.

    Returns the same ``(prompt_ids, mm_train_inputs)`` tuple as the sync
    variant; both are ``None`` for text-only samples.
    """
    if not has_multimodal_content(sample):
        return None, None
    if processor_pool is None:
        raise ValueError(
            "preprocess_multimodal_async: sample has multimodal content but "
            "processor_pool is None. Pass an instance of "
            "`relax.utils.data.processor_pool.ProcessorPool`."
        )
    from relax.utils.data.processor_pool import MediaLoadError, process_sample_from_paths_in_worker

    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(
            processor_pool.executor,
            process_sample_from_paths_in_worker,
            rendered_text,
            sample_media_paths(sample),
            processor_kwargs or {},
        )
    except MediaLoadError as exc:
        raise _media_load_failure(sample, exc) from exc
