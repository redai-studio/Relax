# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU-only regressions for processor dispatch and prefetch timing
ownership."""

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from relax.engine.sft.dataset.image_transport import ImageReferenceTransport
from relax.engine.sft.image_prefetch import SFTImagePrefetch
from relax.utils.data import processor_pool
from relax.utils.data.image_refs import (
    HF_PROCESSOR_IMAGE_DESCRIPTOR_KIND,
    SFT_HF_IMAGE_REBUILD_SUPPORTED,
    SFT_IMAGE_REFS_FIELD,
)
from relax.utils.timer import Timer


@pytest.mark.parametrize(
    "processor,supported",
    [
        (SimpleNamespace(media_processor=object()), False),
        (SimpleNamespace(image_processor=lambda **kwargs: {}), True),
        (SimpleNamespace(image_processor=SimpleNamespace(patch_size=16)), False),
        (SimpleNamespace(image_processor=lambda **kwargs: {}, media_processor=object()), False),
        (SimpleNamespace(), False),
    ],
)
def test_worker_capability_controls_hf_reference_transport(monkeypatch, processor, supported):
    pixels = torch.zeros(4, 3)
    grid = torch.tensor([[1, 2, 2]])
    monkeypatch.setattr(processor_pool, "_load_media_for_worker", lambda *args, **kwargs: {})
    monkeypatch.setattr(processor_pool, "get_worker_processor", lambda: processor)
    monkeypatch.setattr(
        processor_pool,
        "process_sample_in_worker",
        lambda *args, **kwargs: ([1], {"pixel_values": pixels, "image_grid_thw": grid}),
    )
    _, inputs = processor_pool.process_sample_from_paths_in_worker("prompt", {"image": ["/shared/a.jpg"]}, {})
    assert inputs[SFT_HF_IMAGE_REBUILD_SUPPORTED] is supported
    transport = ImageReferenceTransport(image_preprocess_on_rank=True)
    rendered = SimpleNamespace(
        image_fallback=False, image_refs=["/shared/a.jpg"], processor_kwargs=None, rendered_text="prompt", idx=0
    )
    retained, descriptor = transport.split(inputs, rendered, "test")
    assert SFT_HF_IMAGE_REBUILD_SUPPORTED not in retained
    assert torch.equal(retained["image_grid_thw"], grid)
    if supported:
        assert "pixel_values" not in retained
        assert descriptor["kind"] == HF_PROCESSOR_IMAGE_DESCRIPTOR_KIND
        assert descriptor["image_refs"] == rendered.image_refs
    else:
        assert retained["pixel_values"] is pixels
        assert descriptor is None


def test_background_rebuild_defers_timer_writes_until_foreground_resolve(monkeypatch):
    main_thread = threading.get_ident()
    writes = []

    def add(self, name, elapsed):
        assert threading.get_ident() == main_thread
        writes.append((name, elapsed))

    monkeypatch.setattr(Timer, "add", add)
    features = {"pixel_values": torch.zeros(2, 3)}
    pending = []

    def submit(*args):
        pending.append(args)
        future = Future()
        future.set_result((features, {"read_s": 0.25, "process_s": 0.5}))
        return future

    pool = SimpleNamespace(executor=SimpleNamespace(submit=submit))
    raw_batch = {SFT_IMAGE_REFS_FIELD: [{}, None, {}]}
    helper = SFTImagePrefetch(SimpleNamespace(), lambda **kw: ([raw_batch, None], 0.1))
    helper.owns_vision = lambda model: True
    helper._ensure_pool = lambda: pool
    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(
            helper.fetch,
            3,
            model=None,
            data_fields=[],
            batch_size=3,
            partition_id="sft_3",
            task_name="train",
            sampling_config={},
        ).result()
    assert len(pending) == 2
    assert writes == []
    batch = {SFT_IMAGE_REFS_FIELD: [{}, None, {}], "multimodal_train_inputs": [{}, None, {}]}
    helper.resolve(batch, 3, model=None)
    assert writes == [("sft_rank_image_read", 0.5), ("sft_rank_image_process", 1.0)]
    assert helper.features == {}
    assert batch["multimodal_train_inputs"][0]["pixel_values"] is features["pixel_values"]
    helper.resolve(batch, 3, model=None)
    assert len(writes) == 2
    # Synchronous eval/fallback records the returned timings on this same thread.
    helper.resolve({SFT_IMAGE_REFS_FIELD: [{}], "multimodal_train_inputs": [{}]}, 4, model=None)
    assert writes[-2:] == [("sft_rank_image_read", 0.25), ("sft_rank_image_process", 0.5)]
