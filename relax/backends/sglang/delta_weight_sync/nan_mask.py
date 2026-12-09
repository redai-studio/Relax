# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Apply verl delta_sharded flushes inside the SGLang scheduler."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from itertools import chain

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from relax.distributed.delta_weight_sync.codec import NAN_CHUNK_BYTES as CHUNK_BYTES


def apply_delta(model: torch.nn.Module, named_tensors: Iterable[tuple[str, torch.Tensor]]) -> None:
    """Decode one sparse delta flush and masked-apply it onto ``model`` in
    place."""
    tensors = dict(named_tensors)
    spec = json.loads(bytes(tensors["__delta_spec__"].cpu().numpy().tobytes()).decode())
    values = tensors["__values__"]
    positions = tensors.get("__positions__")
    if positions is None:  # values-only flush (the seed) carries no positions
        positions = torch.empty(0, dtype=torch.uint8, device=values.device)

    apply_flush(model, spec, positions, values)


def apply_flush(
    model: torch.nn.Module,
    spec: dict,
    positions: torch.Tensor,
    values: torch.Tensor,
) -> None:
    """Apply a parsed verl manifest over the proxy's two device-local IPC
    views."""
    from relax.distributed.delta_weight_sync.codec import checksum as _checksum

    validation = None
    if spec["encoding"] == "sparse":
        from relax.distributed.delta_weight_sync.bitmap_codec import checks

        validation = checks(spec["params"], positions)
    got = _checksum(positions, values) if validation is None else _checksum(positions, values, checks=validation)
    if got != int(spec["checksum"]):
        raise RuntimeError(
            f"delta checksum mismatch in sglang loader: got {got}, expected {spec['checksum']}; "
            "indicates corruption between sender encode and receiver apply"
        )

    load_weights = model.load_weights
    if spec["encoding"] == "dense":
        _apply_dense(load_weights, spec["params"], values, atomic=spec.get("atomic", False))
        return

    encoding = spec["encoding"]
    with _masked_copy(model):
        chunk: list[tuple[str, torch.Tensor]] = []
        chunk_bytes = 0
        workspace = spec.get("decode_workspace")
        for p in spec["params"]:
            nbytes = math.prod(p["shape"]) * getattr(torch, p["dtype"]).itemsize
            if chunk and chunk_bytes + nbytes > CHUNK_BYTES:
                load_weights(chunk)
                chunk, chunk_bytes = [], 0
            if workspace is not None and nbytes > CHUNK_BYTES:
                # Native TP slicing, tied weights and loader temporaries see an
                # ordinary, contiguous tensor with the complete checkpoint shape.
                tensor = _decode_one(encoding, positions, values, p, workspace=workspace)
                lease = StorageWeakRef(tensor.untyped_storage())
                load_weights([(p["name"], tensor)])
                # A native loader may have copied from this slab on a side stream.
                # Its next use overwrites the very same storage.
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


def _apply_dense(load_weights: Callable, params: list[dict], values: torch.Tensor, *, atomic: bool = False) -> None:
    """Apply a dense (full-coverage) flush: plain chunked load, no masking
    needed."""
    chunk: list[tuple[str, torch.Tensor]] = []
    chunk_bytes = 0
    for p in params:
        dtype = getattr(torch, p["dtype"])
        t = values[p["val_start"] : p["val_end"]].to(dtype).view(p["shape"])
        nbytes = t.numel() * t.element_size()
        if not atomic and chunk and chunk_bytes + nbytes > CHUNK_BYTES:
            load_weights(chunk)
            chunk, chunk_bytes = [], 0
        chunk.append((p["name"], t))
        chunk_bytes += nbytes
    if chunk:
        load_weights(chunk)


def _decode_one(
    encoding: str, positions: torch.Tensor, values: torch.Tensor, p: dict, *, workspace: torch.Tensor | None = None
) -> torch.Tensor:
    """Densify one parameter using positions relative to its own allocation."""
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
        # A distinct StorageImpl aliases this lease without allocating its bytes.
        # Its lifetime tracks any view retained by a native loader, independently
        # of the transport's other views on the arena.
        start = workspace.storage_offset()
        storage = workspace.untyped_storage()[start : start + numel * dtype.itemsize]
        flat = workspace.new_empty(0, dtype=dtype).set_(storage).fill_(float("nan"))
    vals = values[p["val_start"] : p["val_end"]]
    if vals.numel() == 0:
        return flat.view(p["shape"])

    pos_b = positions[p["pos_start"] : p["pos_end"]]
    if encoding == "sparse" and p["pos_width"] == 0:
        from relax.distributed.delta_weight_sync.bitmap_codec import unpack

        indices = unpack(pos_b, numel, p["val_end"] - p["val_start"])
    elif encoding in ("indices", "sparse"):
        indices = pos_b.view(torch.int32)
    else:
        raise ValueError(f"unsupported delta encoding: {encoding!r}")
    if flat.is_cuda and torch.version.cuda is not None:
        flat.scatter_(0, indices, vals.to(dtype))
    else:
        flat.index_copy_(0, indices.long(), vals.to(dtype))
    return flat.view(p["shape"])


@contextmanager
def _masked_copy(model: torch.nn.Module) -> Iterator[None]:
    """Preserve installed words at NaN positions during native sparse loads."""
    orig_copy = torch.Tensor.copy_
    orig_setitem = torch.Tensor.__setitem__
    # A loader may assemble its input in a temporary tensor before installing
    # it. Preserve placeholders in that tensor until a resident weight is written.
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

    def host_weight(target: torch.Tensor, source: torch.Tensor) -> bool:
        return target.device.type == "cpu" and source.is_cuda

    def merge(destination: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        # Keep the mask on-device. Native loaders can broadcast a source over a
        # destination slice, so use the original destination for every NaN.
        source = source.to(destination.device)
        return torch.where(torch.isnan(source), destination, source.to(destination.dtype))

    def masked_copy_(self: torch.Tensor, src: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if writes_weight(self, src):
            if host_weight(self, src):
                from relax.backends.sglang.delta_weight_sync.host_masked_copy import copy_present_to_host

                if args or kwargs:
                    # Let PyTorch validate the native optional non_blocking argument.
                    empty = self.new_empty(0)
                    orig_copy(empty, empty, *args, **kwargs)
                copy_present_to_host(self, src)
                return self
            if cuda_copy is not None and not args and not kwargs and cuda_copy(self, src):
                return self
            src = merge(self, src)
        return orig_copy(self, src, *args, **kwargs)

    def masked_setitem(self: torch.Tensor, index, src) -> None:
        # Native indexed assignment invokes the C++ setter directly, bypassing
        # the Python copy_ hook even for an ordinary contiguous slice.
        if writes_weight(self, src):
            if host_weight(self, src):
                from relax.backends.sglang.delta_weight_sync.host_masked_copy import copy_present_to_host

                copy_present_to_host(self, src, index=index)
                return
            src = merge(self[index], src)
        orig_setitem(self, index, src)

    torch.Tensor.copy_ = masked_copy_
    torch.Tensor.__setitem__ = masked_setitem
    try:
        yield
    finally:
        torch.Tensor.__setitem__ = orig_setitem
        torch.Tensor.copy_ = orig_copy
