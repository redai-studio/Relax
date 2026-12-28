# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Temporary SGLang v1.0.0 multimodal processor overrides for Muse-Glimmer 1.5.

Delete together with ``relax/models/muse_glimmer/sglang/`` once upstream SGLang
includes native Muse-Glimmer 1.5 support (see package docstring).
"""

from __future__ import annotations

import json
import math
import os
from typing import Optional

import numpy as np
import sglang.srt.configs.muse_glimmer  # noqa: F401
import torch
from PIL import Image as PILImage
from sglang.srt.configs.muse_glimmer_processing import (
    PROCESSOR_CONFIG_NAME,
    _load_image_processor_kwargs,
    get_aspect_ratio_preserving_size,
)
from sglang.srt.configs.muse_glimmer_processing import (
    MuseGlimmerImageProcessor as _UpstreamMuseGlimmerImageProcessor,
)
from sglang.srt.configs.muse_glimmer_processing import (
    MuseGlimmerProcessor as _UpstreamMuseGlimmerProcessor,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.multimodal.customized_mm_processor_utils import _CUSTOMIZED_MM_PROCESSOR
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import MultimodalSpecialTokens
from sglang.srt.multimodal.processors.muse_glimmer import (
    MuseGlimmerMultimodalProcessor as _UpstreamMuseGlimmerMultimodalProcessor,
)
from transformers import AutoTokenizer
from transformers.processing_utils import VideosKwargs
from transformers.utils.constants import IMAGENET_STANDARD_MEAN, IMAGENET_STANDARD_STD
from transformers.utils.hub import cached_file

from relax.models.muse_glimmer.sglang.model import MuseGlimmerForConditionalGeneration


class MuseGlimmerImageProcessor(_UpstreamMuseGlimmerImageProcessor):
    """Contiguous-safe image processor subclass for SGLang v1.0.0."""

    def rescale_and_normalize(self, *args, **kwargs):
        return super().rescale_and_normalize(*args, **kwargs).contiguous()


class MuseGlimmerVideoProcessorKwargs(VideosKwargs, total=False):
    patch_size: int
    temporal_patch_size: int
    merge_size: int
    max_video_frame_tokens: int
    video_compression_ratio: int
    num_frames: int
    fps: float


def _meta_get(metadata, key: str, default=None):
    if metadata is None:
        return default
    if isinstance(metadata, dict):
        return metadata.get(key, default)
    return getattr(metadata, key, default)


def _positive_fps(value) -> float | None:
    """Return a finite positive float FPS, or ``None`` if absent/invalid."""
    if value is None or isinstance(value, bool):
        return None
    try:
        fps = float(value)
    except (TypeError, ValueError):
        return None
    return fps if math.isfinite(fps) and fps > 0 else None


def _flatten_video_metadata(video_metadata, expected_count: int) -> list:
    """Flatten nested video_metadata lists to match ``make_batched_videos`` output."""
    if video_metadata is None:
        return [None] * expected_count

    flat: list = []

    def _collect(item) -> None:
        if isinstance(item, (list, tuple)):
            for elem in item:
                _collect(elem)
        else:
            flat.append(item)

    _collect(video_metadata)
    if len(flat) != expected_count:
        raise ValueError(
            f"Expected {expected_count} video_metadata entry(ies) matching flattened videos, got {len(flat)}."
        )
    return flat


class MuseGlimmerVideoProcessor:
    """Video preprocessor matching Muse Glimmer 1.0 (vcr=1) and 1.5 (vcr=4/16)."""

    valid_kwargs = MuseGlimmerVideoProcessorKwargs

    def __init__(
        self,
        patch_size: int = 14,
        temporal_patch_size: int = 2,
        merge_size: int = 2,
        video_compression_ratio: int = 1,
        max_video_frame_tokens: int = 144,
        num_frames: int = 96,
        fps: float = 2.0,
        do_sample_frames: bool = True,
        do_resize: bool = True,
        do_rescale: bool = True,
        rescale_factor: float = 1 / 255,
        do_normalize: bool = True,
        image_mean=None,
        image_std=None,
        **kwargs,
    ):
        pool_factor = math.isqrt(video_compression_ratio) if video_compression_ratio >= 1 else 0
        if video_compression_ratio < 1 or pool_factor * pool_factor != video_compression_ratio:
            raise ValueError(
                "`video_compression_ratio` must be a positive perfect square "
                f"(e.g. 1, 4, 16), got {video_compression_ratio}."
            )
        self.patch_size = int(patch_size)
        self.temporal_patch_size = int(temporal_patch_size)
        self.merge_size = int(merge_size)
        self.video_compression_ratio = int(video_compression_ratio)
        self.pool_factor = pool_factor
        self.max_video_frame_tokens = int(max_video_frame_tokens)
        self.num_frames = int(num_frames)
        self.fps = float(fps)
        self.do_sample_frames = bool(do_sample_frames)
        self.do_resize = bool(do_resize)
        self.do_rescale = bool(do_rescale)
        self.rescale_factor = float(rescale_factor)
        self.do_normalize = bool(do_normalize)
        self.image_mean = list(image_mean) if image_mean is not None else list(IMAGENET_STANDARD_MEAN)
        self.image_std = list(image_std) if image_std is not None else list(IMAGENET_STANDARD_STD)

    def sample_frame_indices(
        self,
        total_frames: int,
        avg_fps: float,
        num_frames: Optional[int] = None,
        fps: Optional[float] = None,
    ) -> tuple[list[int], list[float]]:
        """Uniformly sample an even multiple of ``temporal_patch_size`` frames."""
        sampling_fps = float(fps if fps is not None else self.fps)
        max_frames = int(num_frames if num_frames is not None else self.num_frames)
        pt = self.temporal_patch_size
        src_fps = _positive_fps(avg_fps) or 24.0
        n = int(total_frames * sampling_fps / src_fps)
        n = min(max(pt, n), max_frames, total_frames)
        n = max(pt, (n // pt) * pt)
        indices = torch.linspace(0, total_frames - 1, n, dtype=torch.float64).long().tolist()
        timestamps = [float(i) / src_fps for i in indices]
        return indices, timestamps

    def preprocess_video(
        self,
        video,
        num_frames: Optional[int] = None,
        fps: Optional[float] = None,
        max_video_frame_tokens: Optional[int] = None,
        video_compression_ratio: Optional[int] = None,
        video_metadata=None,
        do_sample_frames: Optional[bool] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
        """Decode (if wrapper/path), resize, normalize, and temporally patchify one video.

        Returns ``(pixel_values_videos, video_grid_thw, group_timestamps)``.
        """
        vcr = self.video_compression_ratio if video_compression_ratio is None else int(video_compression_ratio)
        pool_factor = math.isqrt(vcr) if vcr >= 1 else 0
        if vcr < 1 or pool_factor * pool_factor != vcr:
            raise ValueError(f"`video_compression_ratio` must be a positive perfect square, got {vcr}.")
        pt = self.temporal_patch_size
        max_tokens = self.max_video_frame_tokens if max_video_frame_tokens is None else int(max_video_frame_tokens)
        sampling_fps = float(fps if fps is not None else self.fps)

        already_sampled = False
        loaded_meta = None
        sampled_path_indices: list[int] | None = None
        if isinstance(video, (str, os.PathLike)):
            from transformers.video_utils import load_video

            should_sample_path = self.do_sample_frames if do_sample_frames is None else bool(do_sample_frames)
            if should_sample_path:

                def _sample_indices_fn(metadata, **_kwargs):
                    nonlocal sampled_path_indices
                    total = int(_meta_get(metadata, "total_num_frames") or 0)
                    avg_fps = _positive_fps(_meta_get(video_metadata, "fps")) or _positive_fps(
                        _meta_get(metadata, "fps")
                    )
                    indices, _ = self.sample_frame_indices(
                        total_frames=total,
                        avg_fps=avg_fps,
                        num_frames=num_frames,
                        fps=sampling_fps,
                    )
                    sampled_path_indices = [int(i) for i in indices]
                    return np.asarray(indices, dtype=np.int64)

                loaded_video, loaded_meta = load_video(str(video), sample_indices_fn=_sample_indices_fn)
            else:
                loaded_video, loaded_meta = load_video(str(video))
            already_sampled = True
            video = loaded_video

        already_resized = False
        if hasattr(video, "get_frames_at") and hasattr(video, "avg_fps"):
            total_frames = len(video)
            indices, frame_timestamps = self.sample_frame_indices(
                total_frames=total_frames,
                avg_fps=video.avg_fps,
                num_frames=num_frames,
                fps=sampling_fps,
            )
            src_h, src_w = getattr(video, "frame_shape", (0, 0))
            if src_h > 0 and src_w > 0:
                frame_bytes = src_h * src_w * 3
                chunk_frames = max(1, (256 << 20) // frame_bytes)
                if self.do_resize:
                    resized_h, resized_w = get_aspect_ratio_preserving_size(
                        height=src_h,
                        width=src_w,
                        patch_size=self.patch_size * self.merge_size,
                        max_tokens=max_tokens,
                    )
                    already_resized = True
                else:
                    resized_h, resized_w = src_h, src_w
            else:
                chunk_frames = 32
                resized_h = resized_w = 0

            pil_frames = []
            for start_idx in range(0, len(indices), chunk_frames):
                chunk = video.get_frames_at(indices[start_idx : start_idx + chunk_frames])
                if isinstance(chunk, torch.Tensor):
                    chunk = chunk.cpu().numpy()
                for f in chunk:
                    img = PILImage.fromarray(f.astype(np.uint8, copy=False)).convert("RGB")
                    if already_resized:
                        img = img.resize((resized_w, resized_h), PILImage.Resampling.LANCZOS)
                    pil_frames.append(img)
        else:
            if isinstance(video, (np.ndarray, torch.Tensor)):
                arr = video.cpu().numpy() if isinstance(video, torch.Tensor) else video
                if arr.ndim == 4 and arr.shape[1] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
                    arr = np.transpose(arr, (0, 2, 3, 1))
                pil_frames = [PILImage.fromarray(f.astype(np.uint8, copy=False)).convert("RGB") for f in arr]
            else:
                pil_frames = [
                    f.convert("RGB")
                    if isinstance(f, PILImage.Image)
                    else PILImage.fromarray(np.asarray(f, dtype=np.uint8)).convert("RGB")
                    for f in video
                ]
            if not pil_frames:
                raise ValueError("Video must contain at least one frame.")

            meta_fps = _positive_fps(_meta_get(video_metadata, "fps"))
            if meta_fps is None:
                meta_fps = _positive_fps(_meta_get(loaded_meta, "fps"))
            src_fps = meta_fps or 24.0
            raw_indices = _meta_get(video_metadata, "frames_indices")
            loaded_indices = (
                sampled_path_indices if sampled_path_indices is not None else _meta_get(loaded_meta, "frames_indices")
            )
            if already_sampled and loaded_indices is not None and len(loaded_indices) == len(pil_frames):
                loaded_pos = [int(i) for i in loaded_indices]
                if raw_indices is not None and len(raw_indices) == len(pil_frames):
                    frame_indices = [int(i) for i in raw_indices]
                elif raw_indices is not None and all(0 <= pos < len(raw_indices) for pos in loaded_pos):
                    frame_indices = [int(raw_indices[pos]) for pos in loaded_pos]
                else:
                    frame_indices = loaded_pos
            elif raw_indices is not None and len(raw_indices) == len(pil_frames):
                frame_indices = [int(i) for i in raw_indices]
            else:
                frame_indices = list(range(len(pil_frames)))

            should_sample = (
                False
                if already_sampled
                else (
                    bool(do_sample_frames)
                    if do_sample_frames is not None
                    else (num_frames is not None or (fps is not None and meta_fps is not None))
                )
            )
            if should_sample:
                sampled_pos, _ = self.sample_frame_indices(
                    total_frames=len(pil_frames),
                    avg_fps=src_fps,
                    num_frames=num_frames,
                    fps=sampling_fps,
                )
                pil_frames = [pil_frames[pos] for pos in sampled_pos]
                frame_indices = [frame_indices[pos] for pos in sampled_pos]

            frame_timestamps = [float(idx) / src_fps for idx in frame_indices]

        if not pil_frames:
            raise ValueError("Video must contain at least one frame.")

        rem = len(pil_frames) % pt
        if rem != 0:
            pad = pt - rem
            pil_frames.extend([pil_frames[-1]] * pad)
            frame_timestamps.extend([frame_timestamps[-1]] * pad)

        width, height = pil_frames[0].size
        if self.do_resize and not already_resized:
            resized_h, resized_w = get_aspect_ratio_preserving_size(
                height=height,
                width=width,
                patch_size=self.patch_size * self.merge_size,
                max_tokens=max_tokens,
            )
            pil_frames = [f.resize((resized_w, resized_h), PILImage.Resampling.LANCZOS) for f in pil_frames]
        else:
            resized_h, resized_w = height, width

        frames_np = np.stack([np.asarray(f, dtype=np.uint8) for f in pil_frames], axis=0)
        tensor = torch.from_numpy(frames_np).permute(0, 3, 1, 2).to(torch.float32)
        if self.do_rescale:
            if math.isclose(self.rescale_factor, 1.0 / 255.0, rel_tol=1e-7):
                tensor = tensor / 255.0
            else:
                tensor = tensor * self.rescale_factor
        if self.do_normalize:
            mean = torch.tensor(self.image_mean, dtype=torch.float32).view(1, 3, 1, 1)
            std = torch.tensor(self.image_std, dtype=torch.float32).view(1, 3, 1, 1)
            tensor = (tensor - mean) / std
        tensor = tensor.to(torch.bfloat16)

        grid_t = tensor.shape[0] // pt
        grid_h = resized_h // self.patch_size
        grid_w = resized_w // self.patch_size
        p = self.patch_size
        patches = tensor.reshape(grid_t, pt, 3, grid_h, p, grid_w, p)
        patches = patches.permute(0, 3, 5, 1, 2, 4, 6).contiguous()
        pixel_values_videos = patches.reshape(grid_t * grid_h * grid_w, pt * 3 * p * p)
        video_grid_thw = torch.tensor([[grid_t, grid_h, grid_w]], dtype=torch.long)
        group_timestamps = [frame_timestamps[g * pt] for g in range(grid_t)]
        return pixel_values_videos, video_grid_thw, group_timestamps


def _load_video_processor_kwargs(model_path: str, revision: Optional[str]) -> dict:
    """Read ``video_processor`` from ``processor_config.json`` with ``config.json`` vcr fallback."""
    local = os.path.join(model_path, PROCESSOR_CONFIG_NAME)
    config_file = local if os.path.isfile(local) else cached_file(model_path, PROCESSOR_CONFIG_NAME, revision=revision)
    with open(config_file) as f:
        config = json.load(f)
    video_processor_config = {
        key: value for key, value in config.get("video_processor", {}).items() if key != "video_processor_type"
    }
    if "video_compression_ratio" not in video_processor_config:
        try:
            local_cfg = os.path.join(model_path, "config.json")
            cfg_file = (
                local_cfg if os.path.isfile(local_cfg) else cached_file(model_path, "config.json", revision=revision)
            )
            with open(cfg_file) as f:
                model_cfg = json.load(f)
            vcr = model_cfg.get("vision_config", {}).get("video_compression_ratio")
            if vcr is not None:
                video_processor_config["video_compression_ratio"] = vcr
        except Exception:
            pass
    return video_processor_config


class MuseGlimmerProcessor(_UpstreamMuseGlimmerProcessor):
    """Muse-Glimmer 1.5 HF processor with wrapper tokens and video support."""

    attributes = ["image_processor", "tokenizer"]

    def __init__(self, image_processor=None, tokenizer=None, chat_template=None, **kwargs):
        video_processor = kwargs.pop("video_processor", None)
        self.image_start_token = "<|image_start|>"
        self.image_end_token = "<|image_end|>"
        self.image_start_token_id = tokenizer.convert_tokens_to_ids(self.image_start_token)
        self.image_end_token_id = tokenizer.convert_tokens_to_ids(self.image_end_token)
        self.video_token = "<|video|>"
        self.video_token_id = tokenizer.convert_tokens_to_ids(self.video_token)
        self.vid_start_token_id = tokenizer.convert_tokens_to_ids("<|vid_start|>")
        self.vid_end_token_id = tokenizer.convert_tokens_to_ids("<|vid_end|>")
        self.vid_frame_separator_token_id = tokenizer.convert_tokens_to_ids("<|vid_frame_separator|>")
        self.video_processor = video_processor or MuseGlimmerVideoProcessor()
        super().__init__(image_processor=image_processor, tokenizer=tokenizer, chat_template=chat_template)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        trust_remote_code = kwargs.pop("trust_remote_code", False)
        revision = kwargs.pop("revision", None)
        use_fast = kwargs.pop("use_fast", True)
        image_processor_overrides = dict(kwargs.pop("image_processor_kwargs", None) or {})
        video_processor_overrides = dict(kwargs.pop("video_processor_kwargs", None) or {})
        for key in ("patch_size", "temporal_patch_size", "merge_size", "max_image_tokens"):
            if key in kwargs:
                image_processor_overrides[key] = kwargs.pop(key)
        for key in ("num_frames", "fps", "max_video_frame_tokens", "video_compression_ratio"):
            if key in kwargs:
                video_processor_overrides[key] = kwargs.pop(key)

        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path,
            trust_remote_code=trust_remote_code,
            revision=revision,
            use_fast=use_fast,
        )
        image_processor_kwargs = _load_image_processor_kwargs(pretrained_model_name_or_path, revision)
        image_processor_kwargs.update(image_processor_overrides)
        image_processor = MuseGlimmerImageProcessor(**image_processor_kwargs)
        video_processor_kwargs = _load_video_processor_kwargs(pretrained_model_name_or_path, revision)
        video_processor_kwargs.update(video_processor_overrides)
        video_processor = MuseGlimmerVideoProcessor(**video_processor_kwargs)
        return cls(
            image_processor=image_processor,
            tokenizer=tokenizer,
            chat_template=tokenizer.chat_template,
            video_processor=video_processor,
        )

    def _process_videos(self, videos, **kwargs):
        from transformers.video_utils import make_batched_videos

        video_metadata = kwargs.pop("video_metadata", None)
        do_sample_frames = kwargs.pop("do_sample_frames", None)
        for key in ("return_metadata", "resample", "do_convert_rgb", "return_tensors"):
            kwargs.pop(key, None)
        max_tokens = kwargs.pop("max_video_frame_tokens", None)
        num_frames = kwargs.pop("num_frames", None)
        fps = kwargs.pop("fps", None)
        vcr = kwargs.pop("video_compression_ratio", None)

        if videos is None or (isinstance(videos, (list, tuple)) and not videos):
            return {}, []
        batched = make_batched_videos(videos)
        if not batched:
            return {}, []

        metadata_list = _flatten_video_metadata(video_metadata, len(batched))

        vid_start_str, vid_end_str, vid_sep_str = self.tokenizer.convert_ids_to_tokens(
            [self.vid_start_token_id, self.vid_end_token_id, self.vid_frame_separator_token_id]
        )
        pixels_list, grids_list, replacements = [], [], []
        merge_length = self.video_processor.merge_size**2
        for idx, video in enumerate(batched):
            meta = metadata_list[idx] if idx < len(metadata_list) else None
            pv, grid, group_ts = self.video_processor.preprocess_video(
                video,
                num_frames=num_frames,
                fps=fps,
                max_video_frame_tokens=max_tokens,
                video_compression_ratio=vcr,
                video_metadata=meta,
                do_sample_frames=do_sample_frames,
            )
            pixels_list.append(pv)
            grids_list.append(grid)
            num_groups = int(grid[0, 0].item())
            tokens_per_group = int(grid[0, 1:].prod().item()) // merge_length
            parts = [vid_start_str]
            for g in range(num_groups):
                parts.append(f"Time: {float(group_ts[g]):.1f}s")
                parts.append(self.video_token * tokens_per_group)
                parts.append(vid_sep_str if g < num_groups - 1 else vid_end_str)
            replacements.append("".join(parts))

        processed = {
            "pixel_values_videos": torch.cat(pixels_list, dim=0),
            "video_grid_thw": torch.cat(grids_list, dim=0),
        }
        return processed, replacements

    @property
    def model_input_names(self) -> list:
        return [*super().model_input_names, "pixel_values_videos", "video_grid_thw"]

    def replace_image_token(self, image_inputs: dict, image_idx: int, **kwargs) -> str:
        merge_length = self.image_processor.merge_size**2
        num_image_tokens = image_inputs["image_grid_thw"][image_idx].prod() // merge_length
        return self.image_start_token + self.image_token * num_image_tokens + self.image_end_token


# Upstream sglang.srt.configs.muse_glimmer is imported above so its
# @register_customized_processor runs first and cannot later clobber our override.
_CUSTOMIZED_MM_PROCESSOR["muse_glimmer"] = MuseGlimmerProcessor


class MuseGlimmerMultimodalProcessor(_UpstreamMuseGlimmerMultimodalProcessor):
    """SGLang multimodal processor override for Muse-Glimmer 1.5 images and videos."""

    models = [MuseGlimmerForConditionalGeneration]

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)

        self.image_token_id = _processor.image_token_id
        self.image_start_token_id = getattr(_processor, "image_start_token_id", None)
        self.image_end_token_id = getattr(_processor, "image_end_token_id", None)
        self.video_token_id = getattr(_processor, "video_token_id", None)
        self.vid_start_token_id = getattr(_processor, "vid_start_token_id", None)
        self.vid_end_token_id = getattr(_processor, "vid_end_token_id", None)
        self.vid_frame_separator_token_id = getattr(_processor, "vid_frame_separator_token_id", None)
        vision_cfg = getattr(hf_config, "vision_config", None)
        self.merge_size = int(getattr(vision_cfg, "merge_size", 2))
        self.video_compression_ratio = int(getattr(vision_cfg, "video_compression_ratio", 1))

        self.mm_tokens = MultimodalSpecialTokens(
            image_token=_processor.image_token,
            image_token_id=self.image_token_id,
            video_token=getattr(_processor, "video_token", "<|video|>"),
            video_token_id=self.video_token_id,
        ).build(_processor)

    def _expand_input_ids(
        self,
        original_ids: list[int],
        counts: list[int],
        placeholder_token_id: Optional[int],
    ) -> list[int]:
        if placeholder_token_id is None:
            raise ValueError("placeholder_token_id is not set for Muse Glimmer")
        num_placeholders = sum(1 for tid in original_ids if tid == placeholder_token_id)
        if num_placeholders != len(counts):
            raise ValueError(f"Muse prompt has {num_placeholders} image placeholder tokens but {len(counts)} images")
        rebuilt: list[int] = []
        image_idx = 0
        start_id = self.image_start_token_id
        end_id = self.image_end_token_id
        total_len = len(original_ids)
        for idx, token_id in enumerate(original_ids):
            if token_id != placeholder_token_id:
                rebuilt.append(token_id)
                continue
            has_start = start_id is not None and idx > 0 and original_ids[idx - 1] == start_id
            has_end = end_id is not None and idx + 1 < total_len and original_ids[idx + 1] == end_id
            if start_id is not None and not has_start:
                rebuilt.append(start_id)
            rebuilt.extend([placeholder_token_id] * counts[image_idx])
            if end_id is not None and not has_end:
                rebuilt.append(end_id)
            image_idx += 1
        return rebuilt

    def _preprocess_video_and_build_output(self, base_output, processor=None):
        proc = processor or self._processor
        tokenizer = proc.tokenizer
        video_processor = getattr(proc, "video_processor", None) or MuseGlimmerVideoProcessor(
            video_compression_ratio=self.video_compression_ratio
        )
        image_processor = proc.image_processor

        image_items: list[MultimodalDataItem] = []
        image_token_counts: list[int] = []
        merge_length = self.merge_size**2
        if base_output.images:
            img_out = image_processor(images=base_output.images, return_tensors="pt")
            pixel_values = img_out["pixel_values"].cpu()
            image_grid_thw = img_out["image_grid_thw"]
            offset = 0
            for idx in range(image_grid_thw.shape[0]):
                grid = image_grid_thw[idx : idx + 1]
                n_patches = int(grid.prod().item())
                image_items.append(
                    MultimodalDataItem(
                        modality=Modality.IMAGE,
                        feature=pixel_values[offset : offset + n_patches],
                        model_specific_data={"image_grid_thw": grid},
                    )
                )
                image_token_counts.append(n_patches // merge_length)
                offset += n_patches

        video_items: list[MultimodalDataItem] = []
        video_meta: list[tuple[int, int, list[float]]] = []
        for video in base_output.videos:
            pixel_values_videos, video_grid_thw, group_timestamps = video_processor.preprocess_video(
                video,
                video_compression_ratio=self.video_compression_ratio,
            )
            num_groups = int(video_grid_thw[0, 0].item())
            tokens_per_group = int(video_grid_thw[0, 1:].prod().item()) // merge_length
            video_items.append(
                MultimodalDataItem(
                    modality=Modality.VIDEO,
                    feature=pixel_values_videos,
                    model_specific_data={"video_grid_thw": video_grid_thw},
                )
            )
            video_meta.append((num_groups, tokens_per_group, group_timestamps))

        prompt_ids = base_output.input_ids
        if prompt_ids is None:
            bos = getattr(tokenizer, "bos_token", None)
            add_specials = bool(bos and not base_output.input_text.startswith(bos))
            prompt_ids = tokenizer.encode(base_output.input_text, add_special_tokens=add_specials)
        elif isinstance(prompt_ids, torch.Tensor):
            prompt_ids = prompt_ids.tolist()

        num_img_placeholders = sum(1 for tok in prompt_ids if tok == self.image_token_id)
        num_vid_placeholders = sum(1 for tok in prompt_ids if tok == self.video_token_id)
        if num_img_placeholders != len(image_items) or num_vid_placeholders != len(video_items):
            raise ValueError(
                "MuseGlimmer prompt media placeholders do not match provided media: "
                f"images {num_img_placeholders}/{len(image_items)}, "
                f"videos {num_vid_placeholders}/{len(video_items)}."
            )

        input_ids: list[int] = []
        mm_items: list[MultimodalDataItem] = []
        img_idx = 0
        vid_idx = 0
        for pos, tok in enumerate(prompt_ids):
            if tok == self.image_token_id:
                n_toks = image_token_counts[img_idx]
                prev_tok = prompt_ids[pos - 1] if pos > 0 else None
                next_tok = prompt_ids[pos + 1] if pos + 1 < len(prompt_ids) else None
                if self.image_start_token_id is not None and prev_tok != self.image_start_token_id:
                    input_ids.append(self.image_start_token_id)
                start = len(input_ids)
                input_ids.extend([self.image_token_id] * n_toks)
                if self.image_end_token_id is not None and next_tok != self.image_end_token_id:
                    input_ids.append(self.image_end_token_id)
                item = image_items[img_idx]
                item.offsets = [(start, start + n_toks - 1)]
                mm_items.append(item)
                img_idx += 1
            elif tok == self.video_token_id:
                num_groups, tokens_per_group, group_ts = video_meta[vid_idx]
                prev_tok = prompt_ids[pos - 1] if pos > 0 else None
                next_tok = prompt_ids[pos + 1] if pos + 1 < len(prompt_ids) else None
                group_offsets: list[tuple[int, int]] = []
                if self.vid_start_token_id is not None and prev_tok != self.vid_start_token_id:
                    input_ids.append(self.vid_start_token_id)
                for g in range(num_groups):
                    ts_text = f"Time: {float(group_ts[g]):.1f}s"
                    input_ids.extend(tokenizer.encode(ts_text, add_special_tokens=False))
                    start = len(input_ids)
                    input_ids.extend([self.video_token_id] * tokens_per_group)
                    group_offsets.append((start, start + tokens_per_group - 1))
                    if g < num_groups - 1:
                        input_ids.append(self.vid_frame_separator_token_id)
                    elif self.vid_end_token_id is not None and next_tok != self.vid_end_token_id:
                        input_ids.append(self.vid_end_token_id)
                item = video_items[vid_idx]
                item.offsets = group_offsets
                mm_items.append(item)
                vid_idx += 1
            else:
                input_ids.append(tok)

        return MultimodalProcessorOutput(
            input_ids=input_ids,
            mm_items=mm_items,
            im_token_id=self.image_token_id,
            video_token_id=self.video_token_id,
        )

    async def process_mm_data_async(
        self,
        image_data: list[str | bytes | dict],
        input_text,
        request_obj,
        *args,
        **kwargs,
    ):
        video_data = getattr(request_obj, "video_data", None)
        if video_data is not None and not isinstance(video_data, list):
            video_data = [video_data]

        if not video_data:
            base_output = await self.load_mm_data(
                prompt=input_text,
                image_data=image_data,
                multimodal_tokens=self.mm_tokens,
            )
            mm_items, input_ids, _ = await self.process_and_combine_mm_data_async(base_output, self.mm_tokens)
            return MultimodalProcessorOutput(
                input_ids=input_ids.tolist(),
                mm_items=mm_items,
                im_token_id=self.image_token_id,
            )

        base_output = await self.load_mm_data(
            prompt=input_text,
            image_data=image_data,
            video_data=video_data,
            multimodal_tokens=self.mm_tokens,
        )
        if self.mm_processor_executor is None:
            return self._preprocess_video_and_build_output(base_output)
        return await self.mm_processor_executor.run(self._preprocess_video_and_build_output, base_output)
