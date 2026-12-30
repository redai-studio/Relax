# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import base64
import hashlib
import json
import tarfile
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from PIL import Image

from relax.utils.multimodal.media_bundle import read_bundle_image_bytes
from scripts.data.pack_wdm_images import pack_dataset


def test_pack_wdm_images_preserves_bytes_order_and_message_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def png(color: str) -> bytes:
        buffer = BytesIO()
        Image.new("RGB", (17, 9), color).save(buffer, "PNG")
        return buffer.getvalue()

    first, second = png("red"), png("blue")
    url = "data:image/png;base64," + base64.b64encode(second).decode()
    row = {
        "images": [{"base64": base64.b64encode(first).decode()}, "local.png"],
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url, "detail": "low"}}]}],
    }
    source = tmp_path / "examples.jsonl"
    source.write_text(json.dumps(row) + '\n{"text":"unchanged"}\n')
    root = tmp_path / "bundles"
    view = pack_dataset(source, root, "demo")
    converted, text = map(json.loads, (view / source.name).read_text().splitlines())
    assert text == {"text": "unchanged"}
    assert converted["images"][1] == "local.png"
    image_url = converted["messages"][0]["content"][0]["image_url"]
    assert image_url["detail"] == "low"
    monkeypatch.setenv("WDM_MEDIA_BUNDLE_ROOTS", str(root))
    with tarfile.open(next((root / "demo" / "shards").glob("*.tar"))) as archive:
        refs = (converted["images"][0], image_url["url"])
        for member, ref, data in zip(archive, refs, (first, second), strict=True):
            query = parse_qs(urlsplit(ref).query)
            assert int(query["offset"][0]) == member.offset_data
            assert query["sha256"] == [hashlib.sha256(data).hexdigest()]
            assert (query["w"], query["h"]) == (["17"], ["9"])
            assert read_bundle_image_bytes(ref) == data

    with pytest.raises(FileExistsError):
        pack_dataset(source, root, "demo")


def test_pack_wdm_images_does_not_publish_invalid_shards(tmp_path: Path):
    source = tmp_path / "broken.jsonl"
    source.write_text('{"images":["data:image/png;base64,YWJj"]}\n')
    with pytest.raises(ValueError, match="broken.jsonl line 1"):
        pack_dataset(source, tmp_path, "bad")
    assert not (tmp_path / "bad").exists()
