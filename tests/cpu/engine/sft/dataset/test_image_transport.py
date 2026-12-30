# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Image-reference transport and flattened tool-call contracts."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from relax.engine.sft.dataset.streaming import (
    ProcessedSample,
    SFTStreamingDataset,
    pack_samples_for_tq,
)
from relax.utils.utils import dict_to_tensordict
from tests.cpu.engine.sft.dataset.test_streaming import _FakeTokenizer, _write_jsonl


def test_pack_samples_for_tq_ships_image_refs_only_when_present():
    from relax.utils.data.image_refs import SFT_IMAGE_REFS_FIELD

    descriptor = {
        "version": 1,
        "kind": "kimi_k3_sft_image_v1",
        "image_refs": ["/data/a.jpg"],
        "pixel_shape": [4, 3],
        "image_grid_thw": [[1, 2, 4]],
    }
    text_sample = ProcessedSample(
        tokens=torch.tensor([1, 2]),
        loss_mask=torch.tensor([0, 1]),
        total_length=2,
        multimodal_train_inputs=None,
        source_idx=0,
    )
    image_sample = ProcessedSample(
        tokens=torch.tensor([1, 2, 3]),
        loss_mask=torch.tensor([0, 1, 1]),
        total_length=3,
        multimodal_train_inputs={"image_grid_thw": torch.tensor([[1, 2, 4]])},
        source_idx=1,
        image_refs_descriptor=descriptor,
    )

    text_batch = pack_samples_for_tq([text_sample])
    assert SFT_IMAGE_REFS_FIELD not in text_batch

    batch = pack_samples_for_tq([text_sample, image_sample])
    # Text-only rows stay None; the image row lost its pixels but keeps the grid.
    assert batch[SFT_IMAGE_REFS_FIELD] == [None, descriptor]
    assert batch["multimodal_train_inputs"][0] is None
    assert list(batch["multimodal_train_inputs"][1]) == ["image_grid_thw"]

    payload = dict_to_tensordict(batch, batch_size=2)
    assert SFT_IMAGE_REFS_FIELD in payload.keys()


def _write_image_rows(path: Path) -> None:
    _write_jsonl(
        path,
        [
            {
                "messages": [
                    {"role": "user", "content": "<image>\nPath-based image."},
                    {"role": "assistant", "content": "A"},
                ],
                "images": ["/data/from-disk.jpg"],
            },
            {
                "messages": [
                    {"role": "user", "content": "<image>\nInline payload image."},
                    {"role": "assistant", "content": "B"},
                ],
                "images": [{"base64": "aGVsbG8="}],
            },
        ],
    )


def _make_image_ref_dataset(path: Path, *, invalid_multimodal_strategy: str = "error") -> SFTStreamingDataset:
    return SFTStreamingDataset(
        path=str(path),
        tokenizer=_FakeTokenizer(),
        processor_pool=MagicMock(),
        capacity=None,
        prompt_key="messages",
        label_key=None,
        multimodal_keys={"image": "images"},
        seed=42,
        prefetch_max_cached=0,
        image_preprocess_on_rank=True,
        invalid_multimodal_strategy=invalid_multimodal_strategy,
    )


def test_image_refs_automatically_keep_pixel_payload_for_inline_rows(tmp_path: Path):
    path = tmp_path / "rows.jsonl"
    _write_image_rows(path)
    ds = _make_image_ref_dataset(path)
    from relax.utils.data.image_refs import SFT_IMAGE_REFS_FIELD

    short = (torch.tensor([1, 2, 3]), torch.tensor([0, 0, 1]))
    mm_inputs = {"pixel_values": torch.zeros(4, 3), "image_grid_thw": torch.tensor([[1, 2, 4]])}
    with (
        # Force the K3 encoding branch so row 0 is eligible for the descriptor.
        patch("relax.engine.sft.dataset.streaming.is_kimi_k3_tokenizer", return_value=True),
        patch("relax.engine.sft.dataset.streaming.render_for_training", return_value=(*short, None)),
        patch(
            "relax.engine.sft.dataset.streaming.preprocess_multimodal",
            side_effect=[([1, 2, 3], dict(mm_inputs)), ([1, 2, 3], dict(mm_inputs))],
        ),
    ):
        samples = ds.get_batch_in_order(0, 2)
    batch = pack_samples_for_tq(samples)

    # Row 0 (file path) is reference-mode; row 1 (inline payload) fell back.
    descriptor = batch[SFT_IMAGE_REFS_FIELD][0]
    assert descriptor["image_refs"] == ["/data/from-disk.jpg"]
    assert batch[SFT_IMAGE_REFS_FIELD][1] is None
    assert "pixel_values" not in samples[0].multimodal_train_inputs
    assert "pixel_values" in samples[1].multimodal_train_inputs
    # Tokens/masks/grid are untouched for both rows.
    assert samples[0].multimodal_train_inputs["image_grid_thw"].tolist() == [[1, 2, 4]]
    assert samples[1].tokens.tolist() == [1, 2, 3]
    inline_only_batch = pack_samples_for_tq([samples[1]], force_image_refs_field=True)
    assert inline_only_batch[SFT_IMAGE_REFS_FIELD] == [None]
    assert "pixel_values" in inline_only_batch["multimodal_train_inputs"][0]
    ds.stop()


def test_image_refs_stamps_hf_kind_for_generic_processor_path(tmp_path: Path):
    """Generic HF processor samples (non-K3) rebuild through the hf kind."""
    from relax.utils.data.image_refs import (
        HF_PROCESSOR_IMAGE_DESCRIPTOR_KIND,
        SFT_HF_IMAGE_REBUILD_SUPPORTED,
        SFT_IMAGE_REFS_FIELD,
    )

    path = tmp_path / "rows.jsonl"
    _write_jsonl(
        path,
        [
            {
                "messages": [
                    {"role": "user", "content": "<image>\nPath image."},
                    {"role": "assistant", "content": "A"},
                ],
                "images": ["/data/from-disk.jpg"],
            }
        ],
    )
    ds = _make_image_ref_dataset(path)

    short = (torch.tensor([1, 2, 3]), torch.tensor([0, 0, 1]))
    with (
        patch("relax.engine.sft.dataset.streaming.render_for_training", return_value=(*short, None)),
        patch("relax.engine.sft.dataset.streaming.render_to_text", return_value="rendered"),
        patch(
            "relax.engine.sft.dataset.streaming.preprocess_multimodal",
            return_value=(
                [1, 2, 3],
                {
                    "pixel_values": torch.zeros(4, 3),
                    "image_grid_thw": torch.tensor([[1, 2, 4]]),
                    SFT_HF_IMAGE_REBUILD_SUPPORTED: True,
                },
            ),
        ),
    ):
        samples = ds.get_batch_in_order(0, 1)
    batch = pack_samples_for_tq(samples)

    descriptor = batch[SFT_IMAGE_REFS_FIELD][0]
    assert descriptor["kind"] == HF_PROCESSOR_IMAGE_DESCRIPTOR_KIND
    assert descriptor["image_refs"] == ["/data/from-disk.jpg"]
    assert "pixel_values" not in samples[0].multimodal_train_inputs
    ds.stop()


@pytest.mark.parametrize("hf_rebuild_supported", [True, False])
def test_image_refs_for_native_input_ids(tmp_path: Path, hf_rebuild_supported: bool):
    from relax.utils.data.image_refs import HF_PROCESSOR_IMAGE_DESCRIPTOR_KIND, SFT_HF_IMAGE_REBUILD_SUPPORTED

    path = tmp_path / "rows.jsonl"
    _write_image_rows(path)
    ds = _make_image_ref_dataset(path)
    short = (torch.tensor([1, 2, 3]), torch.tensor([0, 0, 1]))
    pixels = torch.zeros(4, 3)
    grid = torch.tensor([[1, 2, 4]])
    with (
        patch("relax.engine.sft.dataset.streaming.render_for_training", return_value=(*short, None)),
        patch("relax.engine.sft.dataset.streaming.qwen4_chat_encoder", return_value=MagicMock()),
        patch("relax.engine.sft.dataset.streaming.render_to_text") as render_text,
        patch(
            "relax.engine.sft.dataset.streaming.preprocess_multimodal",
            side_effect=lambda *args, **kwargs: (
                [1, 2, 3],
                {
                    "pixel_values": pixels,
                    "image_grid_thw": grid,
                    SFT_HF_IMAGE_REBUILD_SUPPORTED: hf_rebuild_supported,
                },
            ),
        ) as preprocess,
    ):
        samples = ds.get_batch_in_order(0, 2)
    render_text.assert_not_called()
    for call in preprocess.call_args_list:
        assert call.kwargs["processor_kwargs"]["input_ids"] == [1, 2, 3]
    for index, sample in enumerate(samples):
        assert sample.tokens.tolist() == [1, 2, 3]
        assert sample.loss_mask.tolist() == [0, 0, 1]
        assert torch.equal(sample.multimodal_train_inputs["image_grid_thw"], grid)
        assert SFT_HF_IMAGE_REBUILD_SUPPORTED not in sample.multimodal_train_inputs
        if hf_rebuild_supported and index == 0:
            assert "pixel_values" not in sample.multimodal_train_inputs
            descriptor = sample.image_refs_descriptor
            assert descriptor["kind"] == HF_PROCESSOR_IMAGE_DESCRIPTOR_KIND
            assert descriptor["image_refs"] == ["/data/from-disk.jpg"]
            assert descriptor["pixel_shape"] == [4, 3]
        else:
            assert sample.image_refs_descriptor is None
            assert torch.equal(sample.multimodal_train_inputs["pixel_values"], pixels)
    ds.stop()


# Two 279-byte URIs tie 93 rows of three bfloat16 values. Only strictly smaller references win.
@pytest.mark.parametrize("pixel_rows, use_refs", [(4, False), (93, False), (94, True)])
def test_native_inline_image_transport_uses_smaller_payload(pixel_rows: int, use_refs: bool):
    from types import SimpleNamespace

    from relax.engine.sft.dataset.image_transport import ImageReferenceTransport
    from relax.utils.data.image_refs import SFT_HF_IMAGE_REBUILD_SUPPORTED

    transport = ImageReferenceTransport(True)
    uri = "data:image/jpeg;base64," + "AQID" * 64
    refs, fallback = transport.capture(["first.jpg", {"path": uri}, uri], 2, "test")
    assert not fallback
    assert refs == ["first.jpg", uri, uri]
    rendered = SimpleNamespace(
        idx=2, processor_kwargs={"input_ids": [1]}, rendered_text=None, image_refs=refs, image_fallback=fallback
    )
    grid = torch.tensor([[1, 1, 1], [1, 1, 1], [1, 1, pixel_rows - 2]])
    pixels = torch.zeros(pixel_rows, 3, dtype=torch.bfloat16)
    inputs = {"pixel_values": pixels, "image_grid_thw": grid, SFT_HF_IMAGE_REBUILD_SUPPORTED: True}
    result, descriptor = transport.split(inputs, rendered, "test")
    assert result["image_grid_thw"] is grid
    if use_refs:
        assert descriptor["image_refs"] == ["first.jpg", uri, uri]
        assert "pixel_values" not in result
    else:
        assert descriptor is None
        assert result["pixel_values"] is pixels


def test_kimi_k3_keeps_pixels_even_when_inline_image_is_smaller():
    from types import SimpleNamespace

    from relax.engine.sft.dataset.image_transport import ImageReferenceTransport
    from relax.utils.data.kimi_k3 import KIMI_K3_SFT_REQUEST

    transport = ImageReferenceTransport(True)
    uri = "data:image/png;base64," + (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"
    )
    refs, fallback = transport.capture([uri], 0, "test")
    assert refs == [uri] and not fallback
    rendered = SimpleNamespace(
        idx=0, processor_kwargs={KIMI_K3_SFT_REQUEST: {}}, image_refs=refs, image_fallback=fallback
    )
    pixels = torch.zeros(64, 3, dtype=torch.bfloat16)
    assert len(uri) < pixels.nbytes
    inputs = {"pixel_values": pixels, "image_grid_thw": torch.tensor([[1, 8, 8]])}
    result, descriptor = transport.split(inputs, rendered, "test")
    assert descriptor is None
    assert result["pixel_values"] is pixels


def test_bundle_image_transport_defers_reads_and_preserves_rank_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from concurrent.futures import ThreadPoolExecutor
    from io import BytesIO
    from types import SimpleNamespace

    from PIL import Image
    from transformers import Qwen2VLImageProcessor

    from relax.utils.data import image_rebuild, processor_pool
    from relax.utils.multimodal.config import MultimodalConfig
    from scripts.data.pack_wdm_images import pack_dataset

    shape_only = []

    class Processor:
        image_processor = Qwen2VLImageProcessor(patch_size=14, merge_size=2)

        def __call__(self, text, images):
            shape_only.append(all(isinstance(image, torch.Tensor) and image.is_meta for image in images))
            # Mirror _FakeTokenizer's one token per character for these nonempty turns.
            ids = list(range(1, len(text) + 1))
            return {"input_ids": [ids], **self.image_processor(images=images, return_tensors="pt")}

    def image(size, color):
        import base64

        data = BytesIO()
        Image.new("RGB", size, color).save(data, "PNG")
        return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()

    source = tmp_path / "rows.jsonl"
    _write_jsonl(
        source,
        [
            {
                "messages": [
                    {"role": "user", "content": "<image><image>Describe."},
                    {"role": "assistant", "content": "A"},
                ],
                "images": [{"path": image((97, 49), "green"), "id": 42}, image((64, 169), "blue")],
            }
        ],
    )
    view = pack_dataset(source, tmp_path, "demo")
    monkeypatch.setenv("WDM_MEDIA_BUNDLE_ROOTS", str(tmp_path))
    monkeypatch.setattr(processor_pool, "_worker_processor", Processor())
    monkeypatch.setattr(processor_pool, "_worker_multimodal_config", MultimodalConfig(image_max_token_num=8))
    monkeypatch.setattr(image_rebuild, "_worker_threads_limited", True)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pool = SimpleNamespace(executor=executor)
        ds = _make_image_ref_dataset(view / source.name)
        skip = _make_image_ref_dataset(view / source.name, invalid_multimodal_strategy="skip")
        ds.processor_pool = skip.processor_pool = pool
        validated = skip.get_batch_in_order(0, 1)[0]
        assert shape_only == [True]
        refs = validated.image_refs_descriptor["image_refs"]
        _, eager = processor_pool.process_sample_from_paths_in_worker("Describe.A", {"image": refs}, {})

        # Only the rank can read the shards. Skip must still detect missing images.
        monkeypatch.setenv("WDM_MEDIA_BUNDLE_ROOTS", str(tmp_path / "unmounted"))
        deferred = ds.get_batch_in_order(0, 1)[0]
        assert skip.get_batch_in_order(0, 1) == []
        assert shape_only == [True, False, True]
        ds.stop()
        skip.stop()

    monkeypatch.setenv("WDM_MEDIA_BUNDLE_ROOTS", str(tmp_path))
    assert deferred.image_refs_descriptor is not None
    assert deferred.image_refs_descriptor == validated.image_refs_descriptor
    assert torch.equal(deferred.tokens, validated.tokens)
    assert torch.equal(deferred.loss_mask, validated.loss_mask)
    assert deferred.loss_mask.tolist() == [0] * len("Describe.") + [1]
    assert set(deferred.multimodal_train_inputs) == {"image_grid_thw"}
    rebuilt, _ = image_rebuild.build_image_features_in_worker(deferred.image_refs_descriptor)
    assert torch.equal(rebuilt["image_grid_thw"], deferred.multimodal_train_inputs["image_grid_thw"])
    assert torch.equal(rebuilt["pixel_values"], eager["pixel_values"])


def test_bundle_skip_rejects_readable_images_with_invalid_pixels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import hashlib
    from io import BytesIO

    from PIL import Image

    from relax.utils.data.image_refs import SFT_BUNDLE_IMAGE_STRATEGY
    from relax.utils.data.processor_pool import MediaLoadError, process_sample_from_paths_in_worker

    # The header and digest are valid, but an ASCII PPM needs integer pixel values.
    data = b"P3\n97 49\n255\nbad!"
    with Image.open(BytesIO(data)) as image:
        assert image.size == (97, 49)
        with pytest.raises(ValueError):
            image.load()

    shards = tmp_path / "demo" / "shards"
    shards.mkdir(parents=True)
    (shards / "part.tar").write_bytes(data)
    ref = (
        f"wdm-bundle://demo/part.tar?offset=0&length={len(data)}&mime=image/x-portable-pixmap"
        f"&sha256={hashlib.sha256(data).hexdigest()}&w=97&h=49"
    )
    monkeypatch.setenv("WDM_MEDIA_BUNDLE_ROOTS", str(tmp_path))
    with pytest.raises(MediaLoadError, match="failed to load image") as error:
        process_sample_from_paths_in_worker("Q", {"image": [ref]}, {SFT_BUNDLE_IMAGE_STRATEGY: "skip"})
    assert isinstance(error.value.__cause__, ValueError)
