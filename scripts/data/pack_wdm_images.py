# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Move inline JSONL images into seekable WDM tar shards without re-encoding."""

import argparse
import base64
import hashlib
import io
import json
import tarfile
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image

from relax.utils.logging_utils import get_logger
from relax.utils.multimodal.image_utils import decode_data_uri
from relax.utils.multimodal.media_bundle import parse_bundle_image, validate_bundle_id


logger = get_logger(__name__)


def _inline_bytes(value: Any) -> bytes | None:
    if isinstance(value, dict):
        for key in ("bytes", "base64"):
            if isinstance(value.get(key), str):
                return base64.b64decode(value[key])
        value = value.get("path")
    if isinstance(value, str) and value.startswith("data:"):
        return decode_data_uri(value)
    return None


def _pack_row(row: dict[str, Any], image_key: str, prompt_key: str, pack: Callable[[Any], Any]) -> None:
    images = row.get(image_key)
    if images is not None:
        row[image_key] = [pack(item) for item in images] if isinstance(images, list) else pack(images)
    messages = row.get(prompt_key)
    if not isinstance(messages, list):
        return
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            key = part.get("type")
            if key not in ("image", "image_url") or key not in part:
                continue
            if key == "image_url" and isinstance(part[key], dict) and "url" in part[key]:
                part[key]["url"] = pack(part[key]["url"])
            else:
                part[key] = pack(part[key])


def _pack_shard(source: Path, directory: Path, bundle_id: str, index: int, image_key: str, prompt_key: str) -> int:
    name = f"part-{index:05d}.tar"
    count = 0

    def pack(value: Any) -> Any:
        nonlocal count
        data = _inline_bytes(value)
        if data is None:
            return value
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            width, height = image.size
            mime = Image.MIME[image.format]
        # Short ASCII member names and USTAR guarantee exactly one header block.
        member = tarfile.TarInfo(str(count))
        member.size = len(data)
        uri = (
            f"wdm-bundle://{bundle_id}/{name}?offset={archive.offset + tarfile.BLOCKSIZE}"
            f"&length={member.size}&mime={mime}&sha256={hashlib.sha256(data).hexdigest()}&w={width}&h={height}"
        )
        parse_bundle_image(uri)
        archive.addfile(member, io.BytesIO(data))
        count += 1
        if isinstance(value, dict):
            metadata = {k: v for k, v in value.items() if k not in ("bytes", "base64", "path")}
            if metadata:
                return {**metadata, "path": uri}
        return uri

    with (
        source.open(encoding="utf-8") as rows,
        (directory / "data" / source.name).open("w", encoding="utf-8") as output,
        tarfile.open(directory / "shards" / name, "w", format=tarfile.USTAR_FORMAT) as archive,
    ):
        for line_number, line in enumerate(rows, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                _pack_row(row, image_key, prompt_key, pack)
                output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            except Exception as exc:
                raise ValueError(f"Failed to pack {source} line {line_number}") from exc
    return count


def pack_dataset(
    source: Path, root: Path, bundle_id: str, *, image_key: str = "images", prompt_key: str = "messages"
) -> Path:
    """Publish the JSONL view and shards together after all rows succeed."""
    validate_bundle_id(bundle_id)
    target = root / bundle_id
    if target.exists():
        raise FileExistsError(target)
    sources = sorted(source.glob("*.jsonl")) if source.is_dir() else [source]
    if not sources or any(not path.is_file() or path.suffix != ".jsonl" for path in sources):
        raise ValueError(f"Expected a JSONL file or a directory of JSONL shards: {source}")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        directory = Path(tmp) / bundle_id
        (directory / "shards").mkdir(parents=True)
        (directory / "data").mkdir()
        count = sum(
            _pack_shard(path, directory, bundle_id, index, image_key, prompt_key) for index, path in enumerate(sources)
        )
        directory.rename(target)
    logger.info("Packed %d images from %d JSONL files into %s", count, len(sources), target)
    return target / "data"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="JSONL file or flat directory of JSONL shards")
    parser.add_argument("root", type=Path, help="Shared WDM_MEDIA_BUNDLE_ROOTS directory")
    parser.add_argument("bundle_id", help="New immutable bundle name")
    parser.add_argument("--image-key", default="images")
    parser.add_argument("--prompt-key", default="messages")
    args = parser.parse_args()
    pack_dataset(args.source, args.root, args.bundle_id, image_key=args.image_key, prompt_key=args.prompt_key)
