# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Check the dtype contract for encoder inputs and metadata in transport."""

from __future__ import annotations

import pytest
import torch
from PIL import Image

from relax.utils.data import processor_pool
from relax.utils.data.minimax import IMAGE_TOKEN
from relax.utils.multimodal.config import MultimodalConfig


@pytest.mark.parametrize("image_token", [None, IMAGE_TOKEN])
def test_processor_worker_preserves_image_and_metadata_precision(monkeypatch, image_token: str | None) -> None:
    values = torch.tensor([0.123456], dtype=torch.float32)

    def processor(**kwargs):
        return {
            "input_ids": [[1]],
            "pixel_values": values.clone(),
            "pixel_values_videos": values.clone(),
            "input_features": values.clone(),
            "video_second_per_grid": values.clone(),
        }

    processor.image_token = image_token
    monkeypatch.setattr(processor_pool, "_worker_processor", processor)
    _, inputs = processor_pool.process_sample_in_worker("prompt", {}, {})
    expected_pixels = values if image_token else values.bfloat16()
    torch.testing.assert_close(inputs["pixel_values"], expected_pixels, rtol=0, atol=0)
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
