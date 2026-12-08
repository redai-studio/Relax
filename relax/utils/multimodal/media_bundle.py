# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import os
import re
from hashlib import sha256
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlsplit

from relax.utils.env import Envs


_BUNDLE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_IMAGE_MIME = re.compile(r"image/[A-Za-z0-9!#$&^_.+-]+")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_UNSIGNED_INT = re.compile(r"[0-9]+")
_REQUIRED_FIELDS = {"offset", "length", "mime", "sha256"}
_OPTIONAL_FIELDS = {"w", "h"}
_MAX_IMAGE_BYTES = 64 * 1024 * 1024


def _read_uint(query: dict[str, str], key: str, label: str) -> int:
    value = query[key]
    if not _UNSIGNED_INT.fullmatch(value):
        raise ValueError(f"{label}: {key} must be a non-negative integer")
    return int(value)


def read_bundle_image_bytes(uri: str) -> bytes:
    """Read one image from a mounted, uncompressed WDM tar shard."""
    parsed = urlsplit(uri)
    bundle_id = parsed.netloc
    shard = unquote(parsed.path.removeprefix("/"))
    if parsed.scheme != "wdm-bundle" or parsed.fragment:
        raise ValueError("Expected a wdm-bundle URI without a fragment")
    if not _BUNDLE_ID.fullmatch(bundle_id) or ".." in bundle_id:
        raise ValueError(f"Invalid WDM bundle ID {bundle_id!r}")
    if not shard.endswith(".tar") or any(part in shard for part in ("/", "\\", "..", "\0")):
        raise ValueError(f"Invalid WDM shard name {shard!r} in bundle {bundle_id!r}")

    label = f"WDM bundle {bundle_id!r} shard {shard!r}"
    try:
        items = parse_qsl(parsed.query, keep_blank_values=True, strict_parsing=True, max_num_fields=6)
    except ValueError as exc:
        raise ValueError(f"{label}: malformed URI query") from exc
    query = dict(items)
    fields = query.keys()
    if len(query) != len(items) or not _REQUIRED_FIELDS <= fields <= (_REQUIRED_FIELDS | _OPTIONAL_FIELDS):
        raise ValueError(f"{label}: expected one each of offset, length, mime, sha256 and optional w and h")
    offset = _read_uint(query, "offset", label)
    length = _read_uint(query, "length", label)
    if not 1 <= length <= _MAX_IMAGE_BYTES:
        raise ValueError(f"{label}: length must be between 1 and {_MAX_IMAGE_BYTES} bytes")
    if not _IMAGE_MIME.fullmatch(query["mime"]) or not _SHA256.fullmatch(query["sha256"]):
        raise ValueError(f"{label}: invalid image MIME type or SHA-256")
    dimensions = fields & _OPTIONAL_FIELDS
    if dimensions and (
        dimensions != _OPTIONAL_FIELDS or any(_read_uint(query, key, label) == 0 for key in dimensions)
    ):
        raise ValueError(f"{label}: w and h must both be positive when provided")

    root = Envs.WDM_MEDIA_BUNDLE_ROOTS
    if not root:
        raise ValueError(f"{label}: set WDM_MEDIA_BUNDLE_ROOTS to the mounted bundle root")
    path = Path(root) / bundle_id / "shards" / shard
    with path.open("rb") as stream:
        fd = stream.fileno()
        shard_size = os.fstat(fd).st_size
        if offset + length > shard_size:
            raise ValueError(f"{label}: range offset={offset}, length={length} exceeds shard size {shard_size}")
        raw = os.pread(fd, length, offset)
    if len(raw) != length:
        raise OSError(f"{label}: short read at offset {offset}: expected {length} bytes, got {len(raw)}")
    if sha256(raw).hexdigest() != query["sha256"]:
        raise ValueError(f"{label}: SHA-256 mismatch at offset {offset}, length={length}")
    return raw
