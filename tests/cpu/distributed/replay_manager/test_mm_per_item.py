# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Run the installed SGLang per-image scheduler with CPU vision outputs.

The native per-request and batched paths, cache, slicing and publication are
real. Only the vision encoder, scheduler process and response transport are
isolated.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from relax.distributed.replay_manager.backend import mm_sglang, sglang
from relax.distributed.replay_manager.mm_embedding import read_mm_embedding, release_media_entries
from tests.cpu.distributed.replay_manager.test_mm_sglang import capture, finish  # noqa: F401


@pytest.mark.parametrize(
    "case,batched",
    [("cold-tensor", False), ("cold-list", False), ("cache-hit", False), ("eviction", False), ("eviction", True)],
)
def test_per_item_capture_publishes_complete_embeddings_before_chunking(monkeypatch, capture, case, batched):  # noqa: F811
    schedule = pytest.importorskip("sglang.srt.managers.mm_schedule")
    context = pytest.importorskip("sglang.srt.runtime_context")
    runtime, store, _ = capture
    # Restore every native function that install_capture_patch replaces.
    for name in (
        "_slice_item_chunk",
        "_get_precomputed_embedding",
        "_get_chunked_embedding_full",
        "get_embedding_chunk",
    ):
        monkeypatch.setattr(schedule, name, getattr(schedule, name))
    monkeypatch.setattr(schedule, "_is_hip", not batched)
    monkeypatch.setattr(schedule, "embedding_cache", schedule.MultiModalStaticCache(max_size=4 * 2560 * 2))
    if case.startswith("cold"):
        schedule.embedding_cache.max_size = 0
    monkeypatch.setattr(context, "get_parallel", lambda: SimpleNamespace(attn_tp_rank=0, tp_size=1))

    from sglang.srt.managers.req_types import Modality, MultimodalDataItem

    images = []
    expected = {}
    for index in range(2 if case == "eviction" else 1):
        image = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(4 * index, 4 * index + 3)],
            feature=torch.zeros(1),
            model_specific_data={"image_grid_thw": torch.tensor([[1, 4, 4]])},
        )
        # Identical first eight bytes give both images the same legacy hash.
        image.set_identity((12 + index).to_bytes(32, "big"))
        images.append(image)
        expected[image.cache_key] = (torch.arange(4 * 2560).reshape(4, 2560) + index * 20000).bfloat16()
    if case in {"cache-hit", "eviction"}:
        schedule.embedding_cache.set(
            images[0].cache_key, schedule.EmbeddingResult(embedding=expected[images[0].cache_key])
        )

    encoded = []

    class Qwen3_5MoeForConditionalGeneration:
        def get_image_feature(self, items):
            encoded.extend(image.cache_key for image in items)
            values = [expected[image.cache_key] for image in items]
            return values if case == "cold-list" else torch.cat(values)

    encoder = Qwen3_5MoeForConditionalGeneration()
    original_move = schedule._move_items_to_device

    def move(items, device, embedding_func):
        # Wrapping capture must preserve the encoder's native H2D policy.
        assert schedule._can_skip_pre_embed_feature_move(embedding_func)
        return original_move(items, device, embedding_func)

    monkeypatch.setattr(schedule, "_move_items_to_device", move)
    offsets = [image.offsets[0] for image in images]
    prefix, length = (2, 4) if case == "eviction" else (1, 2)
    utilities = ModuleType("sglang.srt.managers.mm_utils")

    def general(input_ids, forward_batch):
        return schedule._get_chunked_prefill_embedding(
            encoder.get_image_feature, images, [0, len(images)], [prefix], [length], [offsets], input_ids
        )

    utilities.general_mm_embed_routine = general
    scheduler_module = ModuleType("sglang.srt.managers.scheduler")
    scheduler_module.Scheduler = type(
        "Scheduler",
        (),
        {
            "run_batch": lambda *_: None,
            "flush_cache": lambda *_: True,
            "get_output_streamer_class": lambda *_: type("Streamer", (), {}),
        },
    )
    requests = ModuleType("sglang.srt.managers.schedule_batch")
    requests.Req = type("Req", (), {"set_finish_with_abort": lambda *_: None})
    for module in (utilities, scheduler_module, requests):
        monkeypatch.setitem(sys.modules, module.__name__, module)
        monkeypatch.setattr(
            sys.modules["sglang.srt.managers"], module.__name__.rsplit(".", 1)[1], module, raising=False
        )
    monkeypatch.setattr(sglang, "_install_response_patch", lambda *_: None)
    monkeypatch.setattr(sglang, "_install_abort_patch", lambda: None)
    monkeypatch.setattr(mm_sglang, "model_hidden_size", lambda: 2560)
    monkeypatch.setattr(mm_sglang, "MMCapture", lambda *a, **kw: runtime)
    monkeypatch.setenv("RELAX_REPLAY_ENGINE_PUBLISHER", '[0, "engine"]')
    mm_sglang.install_capture_patch(SimpleNamespace(store=lambda: store))

    rid = mm_sglang.REQUEST_PREFIX + case
    chunk, _ = utilities.general_mm_embed_routine(
        torch.zeros(length, dtype=torch.int64),
        SimpleNamespace(rids=[rid], mm_inputs=[SimpleNamespace(mm_items=images)]),
    )
    entries = finish(runtime, rid)
    try:
        torch.testing.assert_close(chunk, torch.cat(list(expected.values()))[prefix : prefix + length])
        assert len(entries) == len(images)
        for image, entry in zip(images, entries, strict=True):
            restored = read_mm_embedding(store, entry)
            torch.testing.assert_close(restored.view(torch.uint8), expected[image.cache_key].view(torch.uint8))
        assert encoded == ([] if case == "cache-hit" else [images[-1].cache_key])
        assert mm_sglang._CAPTURE.get() is None
    finally:
        release_media_entries(store, entries)
