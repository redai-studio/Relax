# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Unit tests for multimodal preprocessing wrapper."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest
import torch

from relax.engine.sft.dataset.multimodal import (
    SFTMultimodalMediaLoadError,
    has_multimodal_content,
    preprocess_multimodal,
    preprocess_multimodal_async,
    sample_media_paths,
)
from relax.engine.sft.dataset.sample import (
    CanonicalMessage,
    CanonicalSample,
)
from relax.utils.data.processor_pool import MediaLoadError, _load_media_for_worker


@pytest.fixture(autouse=True)
def stub_processor_pool_module(monkeypatch):
    processor_pool = ModuleType("relax.utils.data.processor_pool")
    processor_pool.MediaLoadError = MediaLoadError
    processor_pool.process_sample_from_paths_in_worker = MagicMock()
    monkeypatch.setitem(sys.modules, "relax.utils.data.processor_pool", processor_pool)

    import relax.utils.data as data_package

    monkeypatch.setattr(data_package, "processor_pool", processor_pool, raising=False)


def _text_sample():
    return CanonicalSample(
        messages=[
            CanonicalMessage(role="user", content="hi", learn=False),
            CanonicalMessage(role="assistant", content="ok", learn=True),
        ],
        metadata={"source_dataset": "x", "row_index": 0},
    )


def _image_sample():
    return CanonicalSample(
        messages=[
            CanonicalMessage(role="user", content="<|vision_start|><|image_pad|><|vision_end|>describe", learn=False),
            CanonicalMessage(role="assistant", content="cat", learn=True),
        ],
        metadata={"source_dataset": "x", "row_index": 0},
        images=["/tmp/cat.png"],
    )


def test_has_multimodal_content_text_only():
    assert has_multimodal_content(_text_sample()) is False


def test_has_multimodal_content_image():
    assert has_multimodal_content(_image_sample()) is True


def test_deepseek_v41_adjacent_images_preserve_assistant_supervision(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    from relax.utils.data.processing_utils import load_tokenizer

    vocab = {"<unk>": 0, "<image>": 1, "answer": 2}
    PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>"))).save_pretrained(tmp_path)
    config = {"model_type": "deepseek_v41", "vision_config": {"patch_size": 2}, "image_token_id": vocab["<image>"]}
    (tmp_path / "config.json").write_text(json.dumps(config))
    tokenizer = load_tokenizer(str(tmp_path), trust_remote_code=True)
    compact = torch.tensor(tokenizer.convert_tokens_to_ids(["<image>", "<image>", "answer"]))
    expanded = torch.repeat_interleave(compact, torch.tensor([2, 3, 1]))
    mm_inputs = {"image_spans": torch.tensor([[0, 2], [2, 3]])}
    expand = tokenizer.relax_sft_adapter.expand_loss_mask
    mask = expand(compact, torch.tensor([0, 0, 1]), expanded, mm_inputs)
    assert expanded[mask.bool()].tolist() == [vocab["answer"]]
    with pytest.raises(ValueError, match="assistant supervision"):
        expand(compact, torch.tensor([0, 1, 1]), expanded, mm_inputs)


def test_preprocess_text_only_returns_none():
    prompt_ids, mm_inputs = preprocess_multimodal(_text_sample(), processor_pool=None)
    assert prompt_ids is None
    assert mm_inputs is None


def test_preprocess_image_calls_processor_pool():
    """When sample has images, we must dispatch to processor_pool.executor and
    return the (expanded prompt_ids, mm_train_inputs) pair the worker produces.

    — `prompt_ids` is what the model actually consumes after image-pad
    expansion.
    """
    fake_pool = MagicMock()
    fake_executor = MagicMock()
    fake_pool.executor = fake_executor
    fake_future = MagicMock()
    fake_future.result.return_value = (
        [1, 2, 3],
        {"pixel_values": torch.zeros(1, 3, 224, 224), "image_grid_thw": torch.tensor([[1, 16, 16]])},
    )
    fake_executor.submit.return_value = fake_future
    prompt_ids, mm_inputs = preprocess_multimodal(_image_sample(), processor_pool=fake_pool)
    assert prompt_ids == [1, 2, 3]
    assert "pixel_values" in mm_inputs
    assert "image_grid_thw" in mm_inputs
    fake_executor.submit.assert_called_once()


def test_preprocess_without_pool_when_multimodal_raises():
    with pytest.raises(ValueError, match="processor_pool"):
        preprocess_multimodal(_image_sample(), processor_pool=None)


def _patch_loaders(monkeypatch, load_image):
    for kind in ("image", "video", "audio"):
        module_name = f"relax.utils.multimodal.{kind}_utils"
        loader_module = ModuleType(module_name)
        setattr(loader_module, f"load_{kind}", load_image if kind == "image" else MagicMock())
        monkeypatch.setitem(sys.modules, module_name, loader_module)


def test_worker_media_loader_loads_images_without_video_or_audio_dependencies(monkeypatch):
    image_utils = ModuleType("relax.utils.multimodal.image_utils")
    image_utils.load_image = MagicMock(return_value="decoded image")
    monkeypatch.setitem(sys.modules, image_utils.__name__, image_utils)
    monkeypatch.setitem(sys.modules, "relax.utils.multimodal.video_utils", None)
    monkeypatch.setitem(sys.modules, "relax.utils.multimodal.audio_utils", None)

    assert _load_media_for_worker({"image": ["cat.png"], "video": [], "audio": []}) == {"images": ["decoded image"]}
    image_utils.load_image.assert_called_once_with("cat.png")


def test_worker_media_loader_reports_position(monkeypatch):
    load_image = MagicMock(side_effect=AssertionError("missing"))
    _patch_loaders(monkeypatch, load_image)

    with pytest.raises(MediaLoadError, match="image position=0") as exc_info:
        _load_media_for_worker({"image": ["/tmp/cat.png"], "video": [], "audio": []})
    load_image.assert_called_once_with("/tmp/cat.png")
    assert isinstance(exc_info.value.__cause__, AssertionError)


def test_preprocess_wraps_worker_media_load_error():
    pool = MagicMock()
    pool.executor.submit.return_value.result.side_effect = MediaLoadError(
        "failed to load image position=0: '/data/missing.jpg'"
    )
    with pytest.raises(SFTMultimodalMediaLoadError, match=r"image position=0.*row_index=0") as exc_info:
        preprocess_multimodal(_image_sample(), processor_pool=pool)
    assert isinstance(exc_info.value.__cause__, MediaLoadError)


def test_sample_media_paths_keeps_kind_and_order():
    paths = sample_media_paths(_image_sample())
    assert paths["image"] == ["/tmp/cat.png"]
    assert paths["video"] == [] and paths["audio"] == []


@pytest.mark.asyncio
async def test_preprocess_multimodal_async_dispatches_to_executor():
    """``preprocess_multimodal_async`` must hand the work to
    ``processor_pool.executor`` via ``run_in_executor`` and return the
    ``(prompt_ids, mm_train_inputs)`` tuple the worker produces."""
    expected_inputs = {"pixel_values": torch.zeros(1, 3, 4, 4), "image_grid_thw": torch.tensor([[1, 2, 2]])}
    expected_prompt_ids = [10, 20, 30]

    class _FakePool:
        def __init__(self) -> None:
            self.executor = ThreadPoolExecutor(max_workers=1)
            self.calls = 0

    pool = _FakePool()

    def _fake_worker(text, mm_inputs_ipc, kwargs):  # noqa: ARG001
        pool.calls += 1
        return expected_prompt_ids, expected_inputs

    with patch("relax.utils.data.processor_pool.process_sample_from_paths_in_worker", side_effect=_fake_worker):
        prompt_ids, mm_inputs = await preprocess_multimodal_async(_image_sample(), processor_pool=pool)

    pool.executor.shutdown(wait=True)
    assert prompt_ids == expected_prompt_ids
    assert mm_inputs is expected_inputs
    assert pool.calls == 1


@pytest.mark.asyncio
async def test_preprocess_multimodal_async_text_only_returns_none():
    prompt_ids, mm_inputs = await preprocess_multimodal_async(_text_sample(), processor_pool=None)
    assert prompt_ids is None
    assert mm_inputs is None


@pytest.mark.asyncio
async def test_preprocess_multimodal_async_without_pool_raises():
    with pytest.raises(ValueError, match="processor_pool"):
        await preprocess_multimodal_async(_image_sample(), processor_pool=None)
