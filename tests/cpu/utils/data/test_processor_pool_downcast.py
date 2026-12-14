# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Check the dtype contract for encoder inputs and metadata in transport."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch
from PIL import Image
from transformers import AutoProcessor, ProcessorMixin

from relax.utils.data import processor_pool
from relax.utils.data.processing_utils import load_processor
from relax.utils.multimodal.config import MultimodalConfig


@pytest.mark.parametrize(
    ("attributes", "pixel_dtype"),
    [
        ({"image_token": "<|image_pad|>"}, torch.bfloat16),
        ({"IMAGE_TOKEN": "]<]image[>["}, torch.float32),
        ({"image_token": "]<]image[>["}, torch.float32),
    ],
)
def test_processor_worker_preserves_image_and_metadata_precision(
    monkeypatch, attributes: dict[str, str], pixel_dtype: torch.dtype
) -> None:
    values = torch.tensor([0.123456], dtype=torch.float32)
    processor = Mock(spec=ProcessorMixin, **attributes)
    processor.return_value = {
        "input_ids": [[1]],
        "pixel_values": values.clone(),
        "pixel_values_videos": values.clone(),
        "input_features": values.clone(),
        "video_second_per_grid": values.clone(),
    }
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda _: processor)
    monkeypatch.setattr(processor_pool, "_worker_processor", load_processor("test-checkpoint"))
    _, inputs = processor_pool.process_sample_in_worker("prompt", {}, {})
    torch.testing.assert_close(inputs["pixel_values"], values.to(pixel_dtype), rtol=0, atol=0)
    torch.testing.assert_close(inputs["video_second_per_grid"], values, rtol=0, atol=0)
    for key in ("input_features", "pixel_values_videos"):
        torch.testing.assert_close(inputs[key], values.bfloat16(), rtol=0, atol=0)


def test_processor_pool_applies_image_token_limit_with_processor_patch_size() -> None:
    processor = type("Processor", (), {"image_processor": type("ImageProcessor", (), {"patch_size": 16})()})()
    image = Image.new("RGB", (1080, 1440))

    resized = processor_pool._resize_images_for_processor(
        processor,
        [image],
        MultimodalConfig(image_max_token_num=1024),
    )[0]

    assert resized.size == (864, 1152)
    assert resized.width * resized.height <= 1024 * (16 * 2) ** 2
