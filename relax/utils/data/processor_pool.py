# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Process pool for HuggingFace processor execution without GIL contention.

Problem: HuggingFace ProcessorMixin.__call__() involves significant Python-level CPU work
(image resize/normalize loops, padding/stacking, multimodal feature assembly) that holds the
GIL. Running these in a ThreadPoolExecutor causes GIL contention under high concurrency.

Solution: Run processor calls in separate processes via ProcessPoolExecutor. Use
torch.multiprocessing shared memory for zero-copy tensor transfer on the return path:
  - Worker calls tensor.share_memory_() on output tensors → backed by /dev/shm
  - Return through mp Queue uses fd-based passing (no data copy)
  - Main process receives tensors backed by same shm segment → true zero-copy
  - GC-based lifecycle: shm is freed when all references are dropped

Input path optimization:
  - PIL Images → numpy arrays (faster pickle than PIL serialization)
  - Video torch.Tensors → share_memory_() for zero-copy transfer
  - Audio numpy arrays → pass as-is (small, pickle is acceptable)
"""

import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import torch
import torch.multiprocessing as mp
from PIL import Image

from relax.utils.data.image_refs import SFT_HF_IMAGE_REBUILD_SUPPORTED
from relax.utils.data.kimi_k3 import KIMI_K3_SFT_REQUEST, process_kimi_k3_sft_images
from relax.utils.data.processing_utils import (
    adapt_processor_kwargs,
    expand_kimi_k25_placeholders,
    load_processor,
    remap_mm_train_inputs,
)
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger
from relax.utils.multimodal.config import MultimodalConfig
from relax.utils.multimodal.image_utils import fetch_image, resize_qwen_vl_extreme_aspect_ratio


logger = get_logger(__name__)

# fp32 mm tensors that are safe to downcast to bf16 for the shared-memory IPC + TQ
# transfer: each is a large encoder input that gets re-cast to its encoder's weight
# dtype downstream, so the bf16 here is lossless. Do NOT add small fp32 metadata
# tensors (e.g. video_second_per_grid) — those are consumed at full precision.
_BF16_DOWNCAST_KEYS = frozenset({"pixel_values", "pixel_values_videos", "input_features"})

# Worker-local processor instance, initialized once per worker via pool initializer.
_worker_processor = None
_worker_multimodal_config: MultimodalConfig | None = None


def _init_worker(
    model_path: str,
    trust_remote_code: bool,
    multimodal_config: MultimodalConfig | None,
) -> None:
    """Initialize the HuggingFace processor in each worker process (called
    once)."""
    global _worker_multimodal_config, _worker_processor
    # Cap intra-op threads: a pool runs one worker per in-flight sample next to
    # the training ranks (plus, on vision ranks, the rank-side rebuild pool), so
    # torch's per-core default plus the job's OMP_NUM_THREADS oversubscribes the
    # node — a 32-worker pool measured ~700 threads and its batch time stopped
    # scaling with the pool.
    try:
        torch.set_num_threads(1)
    except RuntimeError as exc:
        logger.debug(f"Could not cap torch intra-op threads in pool worker: {exc}")
    _worker_processor = load_processor(model_path, trust_remote_code=trust_remote_code)
    _worker_multimodal_config = multimodal_config
    logger.info(f"ProcessorPool worker initialized (pid={os.getpid()})")


def _is_qwen_vl_processor(processor: object) -> bool:
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None:
        return False
    for cls in type(image_processor).__mro__:
        if cls.__module__.startswith(
            ("transformers.models.qwen2_vl.", "transformers.models.qwen3_vl.")
        ) and cls.__name__.startswith(("Qwen2VLImageProcessor", "Qwen3VLImageProcessor")):
            return True
    return False


def _resize_images_for_processor(
    processor: Any,
    images: list[Image.Image],
    multimodal_config: MultimodalConfig | None,
) -> list[Image.Image]:
    """Apply Relax image-token limits with the processor's actual patch
    size."""
    if multimodal_config is None:
        return images
    image_processor = getattr(processor, "image_processor", None)
    patch_size = getattr(image_processor, "patch_size", 14)
    if not isinstance(patch_size, int) or patch_size <= 0:
        patch_size = 14
    return [fetch_image({"image": image}, image_patch_size=patch_size, config=multimodal_config) for image in images]


def get_worker_processor() -> Any:
    """Return the processor initialized in this pool worker."""
    if _worker_processor is None:
        raise RuntimeError("Processor not initialized in worker process")
    return _worker_processor


def prepare_worker_images(images: list[np.ndarray]) -> list[Image.Image]:
    """Restore IPC images and apply the shared producer/rebuild resize
    rules."""
    processor = get_worker_processor()
    restored_images = [Image.fromarray(arr) for arr in images]
    if getattr(processor, "relax_uses_native_image_size", False) is True:
        return restored_images
    if _is_qwen_vl_processor(processor):
        resized_images = []
        for image in restored_images:
            resized = resize_qwen_vl_extreme_aspect_ratio(image)
            if resized is not image:
                logger.warning(
                    f"Qwen-VL image aspect ratio exceeded 200; resized from {image.size} to {resized.size}."
                )
            resized_images.append(resized)
        restored_images = resized_images
    return _resize_images_for_processor(processor, restored_images, _worker_multimodal_config)


class MediaLoadError(RuntimeError):
    """A sample's media file could not be read in a pool worker."""


def _load_media_for_worker(
    media_paths: dict[str, list[Any]], *, use_audio_in_video: bool = False
) -> dict[str, list[Any]]:
    """Load image/video/audio sources inside the worker.

    The producer used to decode media in the parent and pickle it into the
    pool: a 20-image sample is an ~86 MiB IPC payload and ~90 ms of parent-side
    GIL pickling, which capped the pool at ~5 samples/s no matter how many
    workers it had. Sending file paths (~3 KB) lets every worker read in
    parallel — the same path-fed pipeline the rank-side rebuild already proved
    bitwise identical to the decoded-array one.
    """
    if use_audio_in_video and media_paths.get("video"):
        raise ValueError(
            "SFT ProcessorPool does not support extracting audio from video. "
            "Set use_audio_in_video=False and supply audio as a separate input."
        )
    loaded: dict[str, list[Any]] = {}
    for kind in ("image", "video", "audio"):
        sources = media_paths.get(kind) or []
        if not sources:
            continue
        if kind == "image":
            from relax.utils.multimodal.image_utils import load_image

            loader = load_image
        elif kind == "video":
            from relax.utils.multimodal.video_utils import fetch_video

            loader = fetch_video
        else:
            from relax.utils.multimodal.audio_utils import load_audio

            loader = load_audio
        items: list[Any] = []
        for position, source in enumerate(sources):
            try:
                if kind == "video":
                    image_processor = getattr(_worker_processor, "image_processor", None)
                    frames, metadata, _, _ = loader(
                        {"video": source},
                        image_patch_size=getattr(image_processor, "patch_size", 14),
                        use_audio_in_video=use_audio_in_video,
                        config=_worker_multimodal_config,
                    )
                    items.append(frames)
                    loaded.setdefault("video_metadata", []).append(
                        {
                            "fps": metadata["fps"],
                            "total_num_frames": metadata["total_num_frames"],
                            "frames_indices": metadata["frames_indices"].tolist(),
                        }
                    )
                else:
                    items.append(loader(source))
            except Exception as exc:  # noqa: BLE001 - re-raised with position context
                raise MediaLoadError(f"failed to load {kind} position={position}: {source!r}") from exc
        loaded["audio" if kind == "audio" else f"{kind}s"] = items
    return loaded


def process_sample_from_paths_in_worker(
    text: str,
    media_paths: dict[str, list[Any]],
    processor_kwargs: dict[str, Any],
) -> tuple[list[int], dict[str, Any] | None]:
    """``process_sample_in_worker`` with the media read inside the worker.

    Sample and resize videos locally before processor execution. Normalize
    image types through the shared IPC conversion without moving worker-local
    video frames into shared memory.

    Raises:
        MediaLoadError: A referenced media file could not be read (the dataset
            maps this to its invalid-multimodal skip policy).
    """
    media = _load_media_for_worker(media_paths, use_audio_in_video=processor_kwargs.get("use_audio_in_video", False))
    if "images" in media:
        # Array IPC discards palettes and CMYK mode. Convert before dropping PIL metadata.
        image_mode = getattr(get_worker_processor(), "relax_image_mode_before_ipc", None)
        if isinstance(image_mode, str):
            media["images"] = [image.convert(image_mode) for image in media["images"]]
    # These frames stay inside this worker; only parent-to-worker transfers
    # need prepare_mm_inputs_for_ipc's shared video storage.
    videos = media.pop("videos", None)
    media = prepare_mm_inputs_for_ipc(media)
    if videos is not None:
        media["videos"] = videos
        # fetch_video already sampled and resized these frames. Preserve its
        # original timestamps and pixel limits without affecting image kwargs.
        processor_kwargs = {
            **processor_kwargs,
            "videos_kwargs": {
                **processor_kwargs.get("videos_kwargs", {}),
                "do_sample_frames": False,
                "do_resize": False,
            },
        }
    prompt_ids, train_inputs = process_sample_in_worker(text, media, processor_kwargs)
    if train_inputs is not None:
        processor = get_worker_processor()
        train_inputs[SFT_HF_IMAGE_REBUILD_SUPPORTED] = getattr(
            processor, "image_processor", None
        ) is not None and not hasattr(processor, "media_processor")
    return prompt_ids, train_inputs


def prepare_mm_inputs_for_ipc(multimodal_inputs: dict) -> dict:
    """Prepare multimodal inputs for efficient cross-process transfer.

    - PIL Images → numpy uint8 arrays (faster pickle than PIL serialization)
    - Video torch.Tensors → share_memory_() for zero-copy fd-based transfer
    - Audio numpy arrays → unchanged (small, standard pickle is fine)

    Note: share_memory_() on video tensors modifies storage in-place (moves to /dev/shm).
    The data content is preserved, so downstream reads (e.g. encoding for sglang server)
    remain valid.
    """
    result = {}
    for k, v in multimodal_inputs.items():
        if k == "images" and v:
            result[k] = [np.asarray(img) for img in v]
        elif k == "videos" and v:
            result[k] = [vid.contiguous().share_memory_() if isinstance(vid, torch.Tensor) else vid for vid in v]
        else:
            result[k] = v
    return result


def process_sample_in_worker(
    text: str,
    multimodal_inputs: dict,
    processor_kwargs: dict[str, Any],
) -> tuple[list[int], dict[str, torch.Tensor] | None]:
    """Run the HuggingFace processor in a worker process.

    Restores input types (numpy → PIL for images), runs the processor, then places
    output tensors in shared memory for zero-copy return to the main process.

    Args:
        text: The prompt text to process.
        multimodal_inputs: Dict prepared by prepare_mm_inputs_for_ipc().
        processor_kwargs: Extra kwargs forwarded to the processor (e.g. use_audio_in_video).

    Returns:
        (prompt_ids, mm_train_inputs) where mm_train_inputs tensors are in shared memory.

    Raises:
        RuntimeError: If processor execution fails, with original error details preserved.
    """
    global _worker_processor

    try:
        if _worker_processor is None:
            raise RuntimeError("Processor not initialized in worker process")

        restored = dict(multimodal_inputs)
        if images := restored.get("images"):
            restored["images"] = prepare_worker_images(images)
        # Videos arrive as shared-memory torch.Tensors — usable directly by the processor.
        # Audio arrives as numpy arrays — usable directly by the processor.

        # Translate to the processor's native call shape (no-op for Qwen-VL etc.;
        # rewrites images→medias and drops conflicting return_tensors for Kimi K2.x).
        kimi_request = processor_kwargs.get(KIMI_K3_SFT_REQUEST)
        if kimi_request is not None:
            processor_output = process_kimi_k3_sft_images(_worker_processor, restored, kimi_request)
        else:
            adapted = adapt_processor_kwargs(_worker_processor, restored, processor_kwargs)
            processor_output = _worker_processor(text=text, **adapted)

        prompt_ids = processor_output["input_ids"][0]
        # K2.x adapt_processor_kwargs forces return_tensors="pt", so
        # input_ids is a 1D Tensor; downstream sample.tokens contract is list[int].
        if isinstance(prompt_ids, torch.Tensor):
            prompt_ids = prompt_ids.tolist()

        mm_train_inputs = {}
        for k, v in processor_output.items():
            if k in ("input_ids", "attention_mask"):
                continue
            if isinstance(v, np.ndarray):
                v = torch.from_numpy(v)
            if isinstance(v, torch.Tensor):
                # Downcast the large fp32 encoder-input tensors to bf16 before the
                # shared-memory IPC + TQ transfer (halves a ~45 GiB/batch payload).
                # Only _BF16_DOWNCAST_KEYS are cast: each is re-cast to its encoder's
                # weight dtype downstream, so this is lossless. It must NOT be a
                # blanket "all fp32" downcast — small fp32 metadata is consumed at
                # full precision and would be silently corrupted (e.g. Qwen3-Omni's
                # `video_second_per_grid` drives mrope position IDs; bf16 rounding
                # there drifts them irrecoverably).
                if k in _BF16_DOWNCAST_KEYS and v.dtype == torch.float32:
                    v = v.to(torch.bfloat16)
                # Place in shared memory for zero-copy return via fd-based IPC.
                # contiguous() is required: share_memory_() does not support non-contiguous storage.
                mm_train_inputs[k] = v.contiguous().share_memory_()

        train_inputs = remap_mm_train_inputs(_worker_processor, mm_train_inputs or None)
        if kimi_request is None:
            prompt_ids = expand_kimi_k25_placeholders(_worker_processor, prompt_ids, train_inputs)
        return prompt_ids, train_inputs

    except Exception as e:
        import traceback

        error_msg = f"Processor execution failed: {type(e).__name__}: {e}\n{traceback.format_exc()}"
        if "No space left on device" in error_msg:
            logger.error(
                f"{error_msg}\n"
                "HINT: Shared memory (/dev/shm) is exhausted. "
                "Increase its size with: mount -o remount,size=64G /dev/shm"
            )
        else:
            logger.error(error_msg)
        raise RuntimeError(error_msg) from None


class ProcessorPool:
    """Process pool for running HuggingFace processors with true parallelism.

    Bypasses GIL by running processor calls in separate processes spawned via
    torch.multiprocessing (spawn context). Each worker loads the processor once
    at initialization and reuses it for all subsequent calls.

    Output tensors are placed in shared memory (torch.Tensor.share_memory_()) and
    transferred via fd-based IPC — no data copy on the return path. Shared memory
    is automatically freed when all tensor references are garbage collected.

    Usage with asyncio::

        pool = ProcessorPool(model_path)
        loop = asyncio.get_running_loop()
        prompt_ids, mm_inputs = await loop.run_in_executor(
            pool.executor,
            process_sample_in_worker,
            text,
            prepared_inputs,
            kwargs,
        )
    """

    def __init__(
        self,
        model_path: str,
        pool_size: int | None = None,
        trust_remote_code: bool = True,
        multimodal_config: MultimodalConfig | None = None,
    ) -> None:
        if pool_size is None:
            pool_size = Envs.RELAX_PROCESSOR_POOL_SIZE
        if pool_size is None:
            pool_size = min(16, os.cpu_count() or 8)

        ctx = mp.get_context("spawn")
        self._pool = ProcessPoolExecutor(
            max_workers=pool_size,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(model_path, trust_remote_code, multimodal_config),
        )
        self._pool_size = pool_size
        logger.info(f"ProcessorPool created with {pool_size} workers (spawn context)")

    @property
    def executor(self) -> ProcessPoolExecutor:
        """The underlying ProcessPoolExecutor, for use with
        loop.run_in_executor()."""
        return self._pool

    def shutdown(self, wait: bool = True) -> None:
        """Shut down the pool, optionally waiting for pending tasks."""
        self._pool.shutdown(wait=wait)
        logger.info("ProcessorPool shut down")
