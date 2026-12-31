# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""HY4 image SFT.

Geometry stays on the host, pixels are consumed only by PP0.
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from PIL import Image


MAX_ASPECT_RATIO = 200


def image_token_count(h: int, w: int) -> int:
    """Merged vision tokens for a patch grid, including one newline per row."""
    return h // 2 * (w // 2 + 1)


def smart_resize(height: int, width: int, factor: int = 32, min_pixels: int = 4096, max_pixels: int = 4194304):
    if min(height, width, factor, min_pixels) <= 0 or max_pixels < min_pixels:
        raise ValueError("Image dimensions and pixel limits must be positive and ordered")
    if max(height, width) / min(height, width) > MAX_ASPECT_RATIO:
        raise ValueError(f"Image aspect ratio must not exceed {MAX_ASPECT_RATIO}")
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > max_pixels:
        scale = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / scale / factor) * factor)
        w = max(factor, math.floor(width / scale / factor) * factor)
    elif h * w < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * scale / factor) * factor
        w = math.ceil(width * scale / factor) * factor
    h, w = max(h, factor), max(w, factor)
    if h * w > max_pixels:
        raise ValueError("Image aspect ratio and patch rounding exceed max_pixels")
    return h, w


def load_tokenizer(name_or_path: str, config: dict, **kwargs: Any) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name_or_path, **kwargs)


def load_processor(name_or_path: str, config: dict, **kwargs: Any) -> Any:
    root = Path(name_or_path)
    if not (root / "preprocessor_config.json").is_file():
        return None
    spec = json.loads((root / "preprocessor_config.json").read_text())
    return ImageProcessor(load_tokenizer(name_or_path, config, **kwargs), spec, config["image_token_id"])


class ImageProcessor:
    def __init__(self, tokenizer: Any, spec: dict, image_token_id: int):
        self.tokenizer = tokenizer
        self.image_processor = SimpleNamespace(**spec)
        self.image_token_id = image_token_id
        if spec["patch_size"] != 16 or spec["merge_size"] != 2 or spec["temporal_patch_size"] != 1:
            raise ValueError("Unsupported HY4 patch or merge size")

    def _patches(self, image: Image.Image) -> tuple[torch.Tensor, int, int]:
        spec = self.image_processor
        p = spec.patch_size
        w, h = image.size
        height, width = smart_resize(h, w, p * spec.merge_size, spec.min_pixels, spec.max_pixels)
        rgb = image.convert("RGB").resize((width, height), resample=spec.resample)
        x = torch.from_numpy(np.array(rgb)).float().div_(255)
        x = (x - torch.tensor(spec.image_mean)) / torch.tensor(spec.image_std)
        gh, gw = height // p, width // p
        patches = x.reshape(gh, p, gw, p, 3).permute(0, 2, 4, 1, 3).reshape(gh * gw, -1)
        return patches, gh, gw

    def __call__(self, text: str, images: list[Image.Image] | None = None, **kwargs: Any) -> dict:
        if kwargs.get("videos") or kwargs.get("audio"):
            raise ValueError("HY4 SFT supports images only")
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        images = images or []
        if ids.count(self.image_token_id) != len(images):
            raise ValueError("HY4 placeholder and image counts differ")
        expanded, grids, spans, pixels = [], [], [], []
        for token in ids:
            if token != self.image_token_id:
                expanded.append(token)
                continue
            patches, h, w = self._patches(images[len(grids)])
            size = image_token_count(h, w)
            spans.append((len(expanded), size))
            grids.append((h, w))
            pixels.append(patches)
            expanded.extend([token] * size)
        result = {"input_ids": [expanded]}
        if pixels:
            result.update(
                pixel_values=torch.cat(pixels), image_grid_hws=torch.tensor(grids), image_spans=torch.tensor(spans)
            )
        return result


def pack_images(samples, lengths, *, qkv_format: str, is_pipeline_first_stage: bool) -> dict:
    pixels, layout = [], []
    for item, length in zip(samples, lengths, strict=True):
        spans = []
        if item:
            if qkv_format != "thd":
                raise ValueError("HY4 image SFT requires THD")
            grid, bounds = item["image_grid_hws"], item["image_spans"]
            if grid.device.type != "cpu" or bounds.device.type != "cpu":
                raise ValueError("HY4 image geometry must remain on CPU")
            last = patches = 0
            for (h, w), (start, size) in zip(grid.tolist(), bounds.tolist(), strict=True):
                if (
                    min(h, w) < 2
                    or h % 2
                    or w % 2
                    or size != image_token_count(h, w)
                    or start < last
                    or start + size > length
                ):
                    raise ValueError("HY4 image crosses document boundary or disagrees with grid")
                spans.append((start, h, w))
                patches += h * w
                last = start + size
            if is_pipeline_first_stage:
                if item["pixel_values"].shape != (patches, 768):
                    raise ValueError("HY4 patch count mismatch")
                pixels.append(item["pixel_values"])
        layout.append(tuple(spans))
    if not any(layout):
        return {}
    result = {"image_layout": tuple(layout)}
    if pixels:
        result["pixel_values"] = torch.cat(pixels)
    return result


def image_positions(lengths: tuple[int, ...], layout: tuple, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row includes a newline.

    Text following an image resumes after its maximum coordinate.
    """
    parts, indices = [], []
    base = 0
    if len(layout) > len(lengths):
        raise ValueError("HY4 image layout exceeds packed documents")
    for length, spans in zip(lengths, layout + ((),) * (len(lengths) - len(layout)), strict=True):
        last = position = 0
        for start, h, w in spans:
            rows, cols = h // 2, w // 2 + 1
            if start < last or start + rows * cols > length:
                raise ValueError("HY4 image span outside document")
            parts.append(torch.arange(position, position + start - last, device=device)[:, None].expand(-1, 3))
            position += start - last
            r, c = torch.meshgrid(torch.arange(rows, device=device), torch.arange(cols, device=device), indexing="ij")
            parts.append(torch.stack((torch.zeros_like(r), r, c), -1).reshape(-1, 3) + position)
            position += max(rows, cols)
            last = start + rows * cols
            indices.append(torch.arange(base + start, base + last, device=device))
        parts.append(torch.arange(position, position + length - last, device=device)[:, None].expand(-1, 3))
        base += length
    return torch.cat(parts), torch.cat(indices) if indices else torch.empty(0, device=device, dtype=torch.long)
