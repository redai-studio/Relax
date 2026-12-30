# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import errno
import os
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qsl, unquote, urlsplit

from relax.utils.env import Envs


_BUNDLE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_IMAGE_MIME = re.compile(r"image/[A-Za-z0-9!#$&^_.+-]+")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_UNSIGNED_INT = re.compile(r"[0-9]+")
_REQUIRED_FIELDS = {"offset", "length", "mime", "sha256"}
_OPTIONAL_FIELDS = {"w", "h"}
_MAX_IMAGE_BYTES = 64 * 1024 * 1024


_ShardKey = tuple[tuple[Path, ...], Path]


@dataclass
class _Shard:
    fd: int
    size: int
    readers: int = 0


def _open_shard(key: _ShardKey) -> _Shard:
    roots, relative_path = key
    for root in roots:
        try:
            fd = os.open(root / relative_path, os.O_RDONLY)
            try:
                return _Shard(fd, os.fstat(fd).st_size)
            except BaseException:
                os.close(fd)
                raise
        except (FileNotFoundError, NotADirectoryError):
            continue
    raise FileNotFoundError(f"WDM shard {str(relative_path)!r} missing from all configured bundle roots")


class _ShardCache:
    """Cache shard resolution and keep descriptors open while in use."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.entries: OrderedDict[_ShardKey, _Shard] = OrderedDict()
        self.open_fds: set[int] = set()
        os.register_at_fork(
            before=self.lock.acquire,
            after_in_parent=self.lock.release,
            after_in_child=self._reset_after_fork,
        )

    def _reset_after_fork(self) -> None:
        try:
            for fd in self.open_fds:
                os.close(fd)
            self.open_fds.clear()
            self.entries.clear()
        finally:
            self.lock.release()

    def _close(self, fd: int) -> None:
        self.open_fds.remove(fd)
        os.close(fd)

    def acquire(self, key: _ShardKey) -> _Shard:
        cache_size = Envs.WDM_MEDIA_BUNDLE_SHARD_CACHE_SIZE
        if cache_size < 1:
            raise ValueError("WDM_MEDIA_BUNDLE_SHARD_CACHE_SIZE must be a positive integer")
        with self.lock:
            shard = self.entries.get(key)
            if shard is not None:
                self.entries.move_to_end(key)
            else:
                shard = _open_shard(key)
                self.open_fds.add(shard.fd)
                while len(self.entries) >= cache_size:
                    _, old_shard = self.entries.popitem(last=False)
                    if not old_shard.readers:
                        self._close(old_shard.fd)
                self.entries[key] = shard
            shard.readers += 1
            return shard

    def release(self, key: _ShardKey, shard: _Shard, *, stale: bool) -> None:
        with self.lock:
            shard.readers -= 1
            if stale and self.entries.get(key) is shard:
                del self.entries[key]
            if not shard.readers and self.entries.get(key) is not shard:
                self._close(shard.fd)


_SHARDS = _ShardCache()


def _pread_exact(fd: int, offset: int, length: int, label: str) -> bytes:
    data = os.pread(fd, length, offset)
    if len(data) == length:
        return data

    chunks = bytearray()
    while data:
        chunks.extend(data)
        remaining = length - len(chunks)
        if not remaining:
            return bytes(chunks)
        data = os.pread(fd, remaining, offset + len(chunks))
    raise OSError(f"{label}: unexpected EOF at offset {offset + len(chunks)}, expected {length} bytes")


def _read_uint(query: dict[str, str], key: str, label: str) -> int:
    value = query[key]
    if not _UNSIGNED_INT.fullmatch(value):
        raise ValueError(f"{label}: {key} must be a non-negative integer")
    return int(value)


@dataclass(frozen=True)
class BundleImage:
    bundle_id: str
    shard: str
    offset: int
    length: int
    size: tuple[int, int] | None
    label: str


def validate_bundle_id(bundle_id: str) -> None:
    if not _BUNDLE_ID.fullmatch(bundle_id) or ".." in bundle_id:
        raise ValueError(f"Invalid WDM bundle ID {bundle_id!r}")


def parse_bundle_image(uri: str) -> BundleImage:
    """Validate the reference without opening a shard. Optional size is (width, height)."""
    parsed = urlsplit(uri)
    bundle_id = parsed.netloc
    shard = unquote(parsed.path.removeprefix("/"))
    if parsed.scheme != "wdm-bundle" or parsed.fragment:
        raise ValueError("Expected a wdm-bundle URI without a fragment")
    validate_bundle_id(bundle_id)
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
    size = None
    if fields & _OPTIONAL_FIELDS:
        if _OPTIONAL_FIELDS <= fields:
            size = (_read_uint(query, "w", label), _read_uint(query, "h", label))
        if size is None or min(size) == 0:
            raise ValueError(f"{label}: w and h must both be positive when provided")
    return BundleImage(bundle_id, shard, offset, length, size, label)


def read_bundle_image_bytes(uri: str) -> bytes:
    """Read one image from a mounted, uncompressed WDM tar shard."""
    image = parse_bundle_image(uri)
    offset, length, label = image.offset, image.length, image.label
    roots = tuple(Path(root).absolute() for root in (Envs.WDM_MEDIA_BUNDLE_ROOTS or "").split(os.pathsep) if root)
    if not roots:
        raise ValueError(f"{label}: set WDM_MEDIA_BUNDLE_ROOTS to the mounted bundle roots")
    key = (roots, Path(image.bundle_id) / "shards" / image.shard)
    opened = _SHARDS.acquire(key)

    stale = False
    try:
        if offset + length > opened.size:
            raise ValueError(f"{label}: range offset={offset}, length={length} exceeds shard size {opened.size}")
        return _pread_exact(opened.fd, offset, length, label)
    except OSError as exc:
        stale = exc.errno == errno.ESTALE
        raise
    finally:
        _SHARDS.release(key, opened, stale=stale)
