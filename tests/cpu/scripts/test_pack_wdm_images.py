# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import base64
import hashlib
import json
import subprocess
import sys
import tarfile
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from PIL import Image

from relax.utils.multimodal.media_bundle import read_bundle_image_bytes
from scripts.data.pack_wdm_images import pack_dataset


def _png(color: str) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (17, 9), color).save(buffer, "PNG")
    return buffer.getvalue()


def test_pack_wdm_images_preserves_bytes_order_and_message_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    first, second = _png("red"), _png("blue")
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


def test_pack_wdm_images_parallel_shards_match_serial_and_fail_atomically(tmp_path: Path):
    source = tmp_path / "input"
    source.mkdir()
    for name, color in (("z", "blue"), ("a", "red")):
        image = base64.b64encode(_png(color)).decode()
        (source / f"{name}.jsonl").write_text(json.dumps({"photos": [{"base64": image}]}) + "\n")

    serial = pack_dataset(source, tmp_path / "serial", "demo", workers=1, image_key="photos").parent
    root = tmp_path / "parallel"
    command = [sys.executable, "-m", "scripts.data.pack_wdm_images", str(source), str(root)]
    options = ["--workers", "2", "--image-key", "photos"]
    subprocess.run([*command, "demo", *options], check=True, timeout=30)
    for path in serial.glob("*/*"):
        assert (root / "demo" / path.relative_to(serial)).read_bytes() == path.read_bytes()

    (source / "z.jsonl").write_text('{"photos":["data:image/png;base64,YWJj"]}\n')
    failed = subprocess.run([*command, "bad", *options], capture_output=True, text=True, timeout=30)
    assert failed.returncode != 0
    assert "z.jsonl line 1" in failed.stderr
    assert list(root.iterdir()) == [root / "demo"]
