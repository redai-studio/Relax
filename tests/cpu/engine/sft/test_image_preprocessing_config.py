# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest
import torch

from relax.engine.sft.dataset.image_transport import ImageReferenceTransport
from relax.engine.sft.image_preprocessing_config import configure_image_preprocessing
from relax.utils.data.image_refs import (
    HF_PROCESSOR_IMAGE_DESCRIPTOR_KIND,
    SFT_HF_IMAGE_REBUILD_SUPPORTED,
    SFT_IMAGE_REF_DESCRIPTOR_VERSION,
)


def _rendered_sample() -> SimpleNamespace:
    return SimpleNamespace(
        idx=0,
        image_fallback=False,
        image_refs=["/data/a.jpg"],
        processor_kwargs=None,
        rendered_text="rendered",
    )


@pytest.mark.parametrize(
    "overrides,is_sft,expected",
    [
        ({}, True, True),
        ({"sft_train_data_prefetch": False}, True, False),
        ({"per_rank_fetch": False}, True, False),
        ({"multimodal_keys": None}, True, False),
        ({"multimodal_keys": {"video": "videos"}}, True, False),
        ({"sft_async_prepack": True}, True, False),
        ({"max_staleness": 0}, True, False),
        ({}, False, False),
    ],
)
def test_image_preprocessing_is_derived_without_changing_other_options(overrides, is_sft, expected):
    values = dict(
        sft_train_data_prefetch=True,
        per_rank_fetch=True,
        multimodal_keys={"image": "images"},
        sft_async_prepack=False,
        max_staleness=1,
    )
    values.update(overrides)
    args = SimpleNamespace(**values)
    configure_image_preprocessing(args, is_sft)
    assert args.sft_image_preprocess_on_rank is expected
    assert vars(args) == {**values, "sft_image_preprocess_on_rank": expected}


@pytest.mark.parametrize(
    "inputs",
    [
        {"pixel_values": torch.zeros(4, 3), SFT_HF_IMAGE_REBUILD_SUPPORTED: True},
        {"pixel_values_videos": torch.zeros(4, 3), SFT_HF_IMAGE_REBUILD_SUPPORTED: True},
        {"pixel_values": None, "image_grid_thw": torch.tensor([[1, 2, 4]]), SFT_HF_IMAGE_REBUILD_SUPPORTED: True},
        {"pixel_values": torch.zeros(4, 3), "image_grid_thw": None, SFT_HF_IMAGE_REBUILD_SUPPORTED: True},
        {"pixel_values": torch.zeros(4, 3), "image_grid_thw": torch.tensor([[1, 2, 4]])},
    ],
    ids=[
        "missing_grid",
        "video_payload",
        "none_pixel_values",
        "none_image_grid_thw",
        "missing_rebuild_marker",
    ],
)
def test_unsupported_image_payload_keeps_original_pixels(inputs):
    transport = ImageReferenceTransport(True)
    mm_inputs = dict(inputs)
    expected = {k: v for k, v in inputs.items() if k != SFT_HF_IMAGE_REBUILD_SUPPORTED}
    retained, descriptor = transport.split(mm_inputs, _rendered_sample(), "test")
    assert retained is mm_inputs
    assert SFT_HF_IMAGE_REBUILD_SUPPORTED not in retained
    assert retained.keys() == expected.keys()
    for key, value in expected.items():
        assert retained[key] is value
    assert descriptor is None


def test_complete_image_payload_with_rebuild_marker_builds_descriptor():
    transport = ImageReferenceTransport(True)
    pixels = torch.zeros(4, 3)
    grid = torch.tensor([[1, 2, 4]])
    mm_inputs = {
        "pixel_values": pixels,
        "image_grid_thw": grid,
        SFT_HF_IMAGE_REBUILD_SUPPORTED: True,
    }
    retained, descriptor = transport.split(mm_inputs, _rendered_sample(), "test")
    assert "pixel_values" not in retained
    assert SFT_HF_IMAGE_REBUILD_SUPPORTED not in retained
    assert torch.equal(retained["image_grid_thw"], grid)
    assert descriptor == {
        "version": SFT_IMAGE_REF_DESCRIPTOR_VERSION,
        "kind": HF_PROCESSOR_IMAGE_DESCRIPTOR_KIND,
        "image_refs": ["/data/a.jpg"],
        "pixel_shape": [4, 3],
        "image_grid_thw": [[1, 2, 4]],
    }
