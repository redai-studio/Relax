# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""One job-local, file-backed copy of the initial tensors, independent of TP/EP."""

from __future__ import annotations

import errno
import json
import math
import mmap
import os
import time
import weakref
from argparse import Namespace
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.overrides import TorchFunctionMode

from relax.backends.megatron.checkpoint_metadata import _collective_checkpoint_probe
from relax.hot_tune.megatron.parallel.state import snapshot_directory


class SkipHostWeightInit(TorchFunctionMode):
    """Only skip CPU parameter fills that the strict snapshot load overwrites."""

    def __torch_function__(self, func: Any, types: tuple, args: tuple = (), kwargs: dict | None = None) -> Any:
        if func is torch.nn.init.kaiming_uniform_ or func is torch.nn.init.normal_:
            tensor = args[0] if args else kwargs["tensor"]
            if isinstance(tensor, torch.nn.Parameter) and tensor.device.type == "cpu":
                return tensor
        return func(*args, **(kwargs or {}))


@contextmanager
def defer_frozen_tables() -> Iterator[None]:
    """Delay only MCore's immutable host table until its global shard key is known."""
    if os.environ.get("QWEN38_PLE_CPU_OFFLOAD") != "1":
        yield
        return
    from megatron.core.transformer.per_layer_embedding import PinnedVocabParallelEmbedding

    # A provider may have imported the class before this rebuild.
    original = PinnedVocabParallelEmbedding.__init__

    def deferred(table: torch.nn.Module, *args: Any, **kwargs: Any) -> None:
        with torch.device("meta"):
            original(table, *args, **kwargs)

    PinnedVocabParallelEmbedding.__init__ = deferred
    try:
        yield
    finally:
        PinnedVocabParallelEmbedding.__init__ = original


def _unregister_table(weight: torch.Tensor) -> None:
    torch.cuda.check_error(torch.cuda.cudart().cudaHostUnregister(weight.data_ptr()))


def _bind_frozen_table(
    module: torch.nn.Module, key: str, shard: Any, path: Path, index: dict, tables: FrozenTables | None
) -> None:
    from megatron.core.transformer.per_layer_embedding import PinnedVocabParallelEmbedding

    table = module.get_submodule(key.rpartition(".")[0])
    if not isinstance(table, PinnedVocabParallelEmbedding) or key.rpartition(".")[2] != "weight":
        raise ValueError(f"Unexpected unmaterialized snapshot tensor: {key}")
    offset, shape, dtype = index[shard.key]
    if tuple(shape) != shard.global_shape or dtype != str(table.weight.dtype):
        raise ValueError(f"Snapshot shape or dtype changed for {shard.key}")
    # All DP replicas use the same file pages. Register the local rows for the
    # existing GPU lookup kernel, without allocating a private pinned copy.
    rows = torch.empty(shape, device="meta", dtype=table.weight.dtype)[_coordinates(shard)]
    if not rows.is_contiguous() or rows.shape != table.weight.shape:
        raise ValueError(f"Expected contiguous frozen embedding rows for {shard.key}")
    # On a single node all TP rows are already resident. Register their union
    # once per CUDA context. Only the small row view belongs to this DDP.
    full = tables is not None and not tables.local_only
    if tables is not None:
        identity = tables.identity(shard)
        if identity in tables:
            weight = tables[identity]
            table.weight = weight[_coordinates(shard)] if full else weight.view_as(rows)
            return
    start = offset if full else offset + rows.storage_offset() * rows.element_size()
    size = math.prod(shape) * rows.element_size() if full else rows.nbytes
    skip = start % mmap.PAGESIZE
    with (path / "weights").open("r+b") as data:
        region = mmap.mmap(data.fileno(), skip + size, offset=start - skip)
    weight = torch.frombuffer(region, dtype=rows.dtype, offset=skip).view(shape if full else rows.shape)
    runtime = torch.cuda.cudart()
    torch.cuda.check_error(runtime.cudaHostRegister(weight.data_ptr(), weight.nbytes, 0))
    if tables is None:
        weakref.finalize(table, _unregister_table, weight).atexit = False
        table.weight = weight
    else:
        tables.register(identity, weight)
        table.weight = weight[_coordinates(shard)] if full else weight.view_as(rows)


def _coordinates(shard: Any) -> tuple:
    # Newer MCore removed global_slice(). Leading layer/expert coordinates
    # select single entries, not local tensor axes.
    leading = shard.prepend_axis_num
    return shard.global_offset[:leading] + tuple(
        slice(start, start + length)
        for start, length in zip(shard.global_offset[leading:], shard.local_shape, strict=True)
    )


def _shards(models: list, dp_group: Any) -> list[tuple[Any, dict]]:
    from megatron.core.utils import unwrap_model

    result = []
    for module in unwrap_model(models):
        state = module.sharded_state_dict(metadata={"dp_cp_group": dp_group})
        # TE's per-expert extra state has no BF16 weights and can change layout.
        tensors = {k: v for k, v in state.items() if not k.rsplit(".", 1)[-1].startswith("_extra_state")}
        local = {k for k in module.state_dict() if not k.rsplit(".", 1)[-1].startswith("_extra_state")}
        if local != tensors.keys():
            raise ValueError(f"Cannot map model state to Megatron shards: {sorted(local ^ tensors.keys())[:5]}")
        result.append((module, tensors))
    return result


def _metadata(states: list) -> list:
    from megatron.core.dist_checkpointing.dict_utils import nested_values
    from megatron.core.dist_checkpointing.mapping import ShardedTensorFactory

    result = []
    for _, tensors in states:
        for value in tensors.values():
            if isinstance(value, ShardedTensorFactory):
                result.extend(t.without_data() for t in nested_values(value.build()))
            else:
                result.append(value.without_data())
    return result


def _create(path: Path, metadata: list) -> None:
    from megatron.core.dist_checkpointing.validation import validate_sharding_integrity

    validate_sharding_integrity(metadata)
    index = {}
    offset = 0
    for rank in metadata:
        for shard in rank:
            if shard.key not in index:
                index[shard.key] = (offset, shard.global_shape, str(shard.dtype))
                size = math.prod(shard.global_shape) * shard.dtype.itemsize
                offset += math.ceil(size / mmap.PAGESIZE) * mmap.PAGESIZE
    with (path / "weights").open("xb") as data:
        try:
            os.posix_fallocate(data.fileno(), 0, offset)
        except OSError as exc:
            if exc.errno not in (errno.EOPNOTSUPP, errno.ENOSYS):
                raise
            data.truncate(offset)
    (path / "index.json").write_text(json.dumps(index))


def _copy_host(fd: int, offset: int, tensor: torch.Tensor, save: bool) -> None:
    # Read large pinned embedding shards directly into their final CPU storage.
    buf = memoryview(tensor.detach().view(torch.uint8).numpy()).cast("B")
    while buf:
        n = os.pwrite(fd, buf, offset) if save else os.preadv(fd, [buf], offset)
        if not n:
            raise OSError(f"Incomplete SFT snapshot transfer at offset {offset}")
        buf = buf[n:]
        offset += n


@torch.no_grad()
def _transfer(path: Path, states: list, *, save: bool, tables: FrozenTables | None = None) -> None:
    from megatron.core.dist_checkpointing.dict_utils import dict_list_map_outplace
    from megatron.core.dist_checkpointing.mapping import ShardedTensorFactory, is_main_replica

    index = json.loads((path / "index.json").read_text())
    if not save and tables is not None and tables.local_only:
        # After a TP or PP change, retire obsolete pages before pinning any new rows.
        tables.retain(
            {tables.identity(tensors[k]) for m, tensors in states for k, b in m.named_buffers() if b.is_meta}
        )
    access = mmap.ACCESS_WRITE if save else mmap.ACCESS_COPY
    with (
        (path / "weights").open("r+b" if save else "rb") as data,
        mmap.mmap(data.fileno(), 0, access=access) as region,
    ):
        stream = None

        def transfer(shard: Any) -> torch.Tensor:
            nonlocal stream
            tensor = shard.data
            if save and not is_main_replica(shard.replica_id):
                return tensor
            offset, shape, dtype = index[shard.key]
            if tuple(shape) != shard.global_shape or dtype != str(tensor.dtype):
                raise ValueError(f"Snapshot shape or dtype changed for {shard.key}")
            count = math.prod(shape)
            if not count:
                return tensor
            # One virtual mapping for the file. Fault in only this rank's slices.
            view = torch.frombuffer(region, dtype=tensor.dtype, count=count, offset=offset).view(shape)
            try:
                view = view[_coordinates(shard)]
                if tensor.numel() != view.numel():
                    raise ValueError(f"Incompatible local shard for {shard.key}")
                view = view.view(tensor.shape)
                if tensor.device.type == "cpu" and tensor.is_contiguous() and view.is_contiguous():
                    start = offset + view.storage_offset() * tensor.element_size()
                    _copy_host(data.fileno(), start, tensor, save)
                elif save:
                    view.copy_(tensor)
                else:
                    if tensor.is_cuda and stream is None:
                        stream = torch.cuda.current_stream()
                    tensor.copy_(view, non_blocking=tensor.is_cuda)
            finally:
                del view
            return tensor

        try:
            for module, tensors in states:
                local = module.state_dict()
                for key, value in tensors.items():
                    if not save and local[key].is_meta:
                        _bind_frozen_table(module, key, value, path, index, tables)
                        local[key] = module.get_buffer(key)
                    elif isinstance(value, ShardedTensorFactory):
                        parts = dict_list_map_outplace(transfer, value.build())
                        if not save:
                            local[key].copy_(value.merge_fn(parts))
                        del parts
                    else:
                        tensor = transfer(value)
                        if not save and tensor.data_ptr() != local[key].data_ptr():
                            local[key].copy_(tensor)
                if not save:
                    # Run native load hooks, including frozen host embedding readiness.
                    module.load_state_dict(local, strict=True)
        finally:
            if stream is not None:
                stream.synchronize()  # The file mapping must outlive all reads, including on failure.


class FrozenTables(dict):
    """Share immutable pages across successive models on a worker."""

    def __init__(self, *, local_only: bool = False) -> None:
        super().__init__()
        self.local_only = local_only
        self._cleanup = {}

    def identity(self, shard: Any) -> tuple:
        return (shard.key, shard.global_offset, shard.local_shape) if self.local_only else (shard.key,)

    def register(self, identity: tuple, weight: torch.Tensor) -> None:
        cleanup = weakref.finalize(self, _unregister_table, weight)
        cleanup.atexit = False
        self._cleanup[identity] = cleanup
        self[identity] = weight

    def retain(self, required: set[tuple]) -> None:
        for key in self.keys() - required:
            self._cleanup.pop(key)()
            del self[key]

    def bind(self, states: list, path: Path) -> None:
        from megatron.core.transformer.per_layer_embedding import PinnedVocabParallelEmbedding

        index = json.loads((path / "index.json").read_text())
        for module, tensors in states:
            for name, table in module.named_modules():
                if isinstance(table, PinnedVocabParallelEmbedding):
                    key = f"{name}.weight"
                    _bind_frozen_table(module, key, tensors[key], path, index, self)


class InitialWeights:
    """The first model supplies the job snapshot. Later models read it before Adam is built."""

    def __init__(self, args: Namespace) -> None:
        self.directory = snapshot_directory(args)
        self.restore = getattr(args, "_sft_join_revision", None) is not None
        self.tables = None
        if os.environ.get("QWEN38_PLE_CPU_OFFLOAD") == "1":
            self.tables = FrozenTables(local_only=args.actor_num_nodes > 1)

    @contextmanager
    def build(self) -> Iterator[None]:
        with defer_frozen_tables(), SkipHostWeightInit():
            yield

    def transfer(self, model: list, timings: dict) -> None:
        from relax.utils.distributed_utils import get_gloo_group

        started = time.monotonic()
        transfer_initial_weights(self.directory, model, get_gloo_group(), save=not self.restore, tables=self.tables)
        timings["snapshot_read" if self.restore else "snapshot_write"] = time.monotonic() - started
        self.restore = True


def transfer_initial_weights(
    directory: str, models: list, group: Any, *, save: bool, tables: FrozenTables | None = None
) -> None:
    from megatron.core import mpu

    path = Path(directory)
    states = []

    def collect() -> None:
        states.extend(_shards(models, mpu.get_data_parallel_group(with_context_parallel=True)))

    _collective_checkpoint_probe(collect)
    if save:
        local = []
        _collective_checkpoint_probe(lambda: local.extend(_metadata(states)))
        leader = dist.get_rank(group) == 0
        metadata = [None] * dist.get_world_size(group) if leader else None
        dist.gather_object(local, metadata, dst=0, group=group)
        _collective_checkpoint_probe(lambda: _create(path, metadata) if leader else None)
        del local, metadata
    _collective_checkpoint_probe(lambda: _transfer(path, states, save=save, tables=tables))
    if save and tables is not None:
        # The collective above has confirmed that every writer finished.
        _collective_checkpoint_probe(lambda: tables.bind(states, path))
        states.clear()
        torch._C._host_emptyCache()
