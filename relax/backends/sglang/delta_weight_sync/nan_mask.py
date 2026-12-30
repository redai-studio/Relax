# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Adapted from verl, Copyright 2025 Bytedance Ltd. and/or its affiliates, Apache-2.0.

"""Apply dense and int32-sparse delta flushes inside the SGLang scheduler."""

from __future__ import annotations

import math
from contextlib import contextmanager
from itertools import chain
from typing import TYPE_CHECKING

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from relax.distributed.delta_weight_sync.codec import NAN_CHUNK_BYTES as CHUNK_BYTES
from relax.distributed.delta_weight_sync.codec import checksum as _checksum
from relax.distributed.delta_weight_sync.codec import unpack_bitmap


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


def apply_flush(
    model: torch.nn.Module,
    spec: dict,
    positions: torch.Tensor,
    values: torch.Tensor,
    *,
    decode_workspace: torch.Tensor | None = None,
    reassembly: dict[str, tuple[torch.Tensor, int]] | None = None,
) -> None:
    """Validate checksum and apply one dense or sparse flush onto ``model``."""
    got = _checksum(positions, values)
    if got != int(spec["checksum"]):
        raise RuntimeError(
            f"Delta checksum mismatch in SGLang loader: got {got}, expected {spec['checksum']}; "
            "indicates corruption between sender encode and receiver apply"
        )

    load_weights = model.load_weights
    encoding = spec["encoding"]
    if encoding == "dense":
        _apply_dense(
            load_weights,
            spec["params"],
            values,
            atomic=bool(spec.get("atomic", False)),
            reassembly=reassembly,
        )
        return

    with _masked_copy(model):
        chunk: list[tuple[str, torch.Tensor]] = []
        chunk_bytes = 0
        for p in spec["params"]:
            nbytes = math.prod(p["shape"]) * getattr(torch, p["dtype"]).itemsize
            if chunk and chunk_bytes + nbytes > CHUNK_BYTES:
                load_weights(chunk)
                chunk, chunk_bytes = [], 0
            if decode_workspace is not None and nbytes > CHUNK_BYTES and nbytes <= decode_workspace.numel():
                # Native TP slicing and loader temporaries see an ordinary contiguous tensor.
                tensor = _decode_one(encoding, positions, values, p, workspace=decode_workspace)
                lease = StorageWeakRef(tensor.untyped_storage())
                load_weights([(p["name"], tensor)])
                if tensor.is_cuda:
                    torch.cuda.synchronize(tensor.device)
                del tensor
                if not lease.expired():
                    raise RuntimeError(f"Native loader retained leased decode storage for {p['name']}")
            else:
                chunk.append((p["name"], _decode_one(encoding, positions, values, p)))
                chunk_bytes += nbytes
        if chunk:
            load_weights(chunk)


def _reassemble_dense_slice(
    p: dict,
    raw_vals: torch.Tensor,
    dtype: torch.dtype,
    reassembly: dict[str, tuple[torch.Tensor, int]] | None,
    *,
    atomic: bool,
) -> tuple[str, torch.Tensor] | None:
    name = str(p["name"])
    if atomic:
        raise RuntimeError(f"Chunked dense slice not permitted inside atomic flush for {name}")
    if reassembly is None:
        raise RuntimeError(f"Dense slice received for {name} without reassembly state")
    shape = tuple(int(x) for x in p["shape"])
    total, s_start, s_end = math.prod(shape), int(p["slice_start"]), int(p["slice_end"])
    if s_end - s_start != raw_vals.numel() or s_start < 0 or s_end > total:
        raise RuntimeError(f"Invalid slice range [{s_start}:{s_end}] for {name} (total={total})")
    if s_start == 0:
        if name in reassembly:
            raise RuntimeError(f"Duplicate chunked dense reassembly start for {name}")
        buf, received = torch.empty(shape, dtype=dtype, device="cpu"), 0
    else:
        if name not in reassembly:
            raise RuntimeError(f"Out-of-order dense slice for {name} starting at {s_start}")
        buf, received = reassembly[name]
        if tuple(buf.shape) != shape or buf.dtype != dtype or s_start != received:
            raise RuntimeError(f"Dense slice mismatch for {name}: expected offset {received}, got {s_start}")
    buf.view(-1)[s_start:s_end].copy_(raw_vals)
    if s_end < total:
        reassembly[name] = (buf, s_end)
        return None
    reassembly.pop(name, None)
    return name, buf


def _apply_dense(
    load_weights: Callable,
    params: list[dict],
    values: torch.Tensor,
    *,
    atomic: bool = False,
    reassembly: dict[str, tuple[torch.Tensor, int]] | None = None,
) -> None:
    """Apply a dense (full-coverage or chunked-reassembly) flush without NaN
    masking."""
    chunk: list[tuple[str, torch.Tensor]] = []
    chunk_bytes = 0
    for p in params:
        dtype = getattr(torch, p["dtype"])
        raw_vals = values[p["val_start"] : p["val_end"]].to(dtype)
        if "slice_start" in p:
            done = _reassemble_dense_slice(p, raw_vals, dtype, reassembly, atomic=atomic)
            if done is not None:
                if chunk:
                    load_weights(chunk)
                    chunk, chunk_bytes = [], 0
                load_weights([done])
                del done
            continue

        t = raw_vals.view(p["shape"])
        nbytes = t.numel() * t.element_size()
        if not atomic and chunk and chunk_bytes + nbytes > CHUNK_BYTES:
            load_weights(chunk)
            chunk, chunk_bytes = [], 0
        chunk.append((p["name"], t))
        chunk_bytes += nbytes
    if chunk:
        load_weights(chunk)


def _decode_one(
    encoding: str,
    positions: torch.Tensor,
    values: torch.Tensor,
    p: dict,
    *,
    workspace: torch.Tensor | None = None,
) -> torch.Tensor:
    """Densify one int32-sparse or bitmap-sparse parameter onto a NaN
    placeholder tensor."""
    if encoding not in ("indices", "bitmap"):
        raise ValueError(f"Unsupported delta encoding: {encoding!r}")
    numel = math.prod(p["shape"])
    dtype = getattr(torch, p["dtype"])
    if workspace is None:
        try:
            flat = torch.full((numel,), float("nan"), dtype=dtype, device=values.device)
        except torch.OutOfMemoryError as exc:
            raise torch.OutOfMemoryError(
                f"Expanding sparse slot {p['name']} with shape {p['shape']} and dtype {dtype}: {exc}"
            ) from exc
    else:
        start = workspace.storage_offset()
        storage = workspace.untyped_storage()[start : start + numel * dtype.itemsize]
        flat = workspace.new_empty(0, dtype=dtype).set_(storage).fill_(float("nan"))

    vals = values[p["val_start"] : p["val_end"]]
    if vals.numel() == 0:
        return flat.view(p["shape"])

    if encoding == "bitmap":
        mask = unpack_bitmap(positions[p["pos_start"] : p["pos_end"]], numel)
        flat.masked_scatter_(mask, vals.to(dtype))
        return flat.view(p["shape"])

    indices = positions[p["pos_start"] : p["pos_end"]].view(torch.int32)
    if flat.is_cuda:
        flat.scatter_(0, indices, vals.to(dtype))
    else:
        flat.index_copy_(0, indices.long(), vals.to(dtype))
    return flat.view(p["shape"])


@contextmanager
def _masked_copy(model: torch.nn.Module) -> Iterator[None]:
    """Preserve installed words at NaN positions during native sparse loads."""
    orig_copy = torch.Tensor.copy_
    orig_setitem = torch.Tensor.__setitem__
    installed = {t.untyped_storage() for t in chain(model.parameters(), model.buffers()) if t.layout == torch.strided}
    cuda_copy = None
    if torch.version.cuda is not None and any(storage.device.type == "cuda" for storage in installed):
        from torch.utils._triton import has_triton

        if has_triton():
            from relax.backends.sglang.delta_weight_sync.masked_copy_kernel import copy_present

            cuda_copy = copy_present

    def writes_weight(target: torch.Tensor, source: object) -> bool:
        return (
            isinstance(source, torch.Tensor)
            and source.is_floating_point()
            and target.layout == torch.strided
            and target.untyped_storage() in installed
        )

    def merge(destination: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        source = source.to(destination.device)
        return torch.where(torch.isnan(source), destination, source.to(destination.dtype))

    def masked_copy_(self: torch.Tensor, src: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if writes_weight(self, src):
            if cuda_copy is not None and not args and not kwargs and cuda_copy(self, src):
                return self
            src = merge(self, src)
        return orig_copy(self, src, *args, **kwargs)

    def masked_setitem(self: torch.Tensor, index, src) -> None:
        if writes_weight(self, src):
            src = merge(self[index], src)
        orig_setitem(self, index, src)

    torch.Tensor.copy_ = masked_copy_
    torch.Tensor.__setitem__ = masked_setitem
    try:
        yield
    finally:
        torch.Tensor.__setitem__ = orig_setitem
        torch.Tensor.copy_ = orig_copy
