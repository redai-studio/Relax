# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Conservative CPU snapshots for Megatron torch_dist checkpoint saves."""

import io
import os
from argparse import Namespace
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
from queue import Queue
from threading import Event
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Sequence

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.planner import SavePlan, SavePlanner, WriteItem, WriteItemType

from relax.utils.distributed_utils import get_gloo_group
from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from nvidia_resiliency_ext.checkpointing.async_ckpt.core import AsyncRequest

logger = get_logger(__name__)

_GIB = 2**30
_PINNED_BLOCK_BYTES = _GIB

_WriteTensor = tuple[WriteItem, torch.Tensor]
_checkpoint_source: ContextVar["_SaveScope | None"] = ContextVar("checkpoint_source", default=None)
_installed = False


@dataclass
class _SaveScope:
    optimizer: Any
    snapshots: list["_SnapshotWrite"] = field(default_factory=list)
    prepared_group: dist.ProcessGroup | None = None
    scheduling: bool = False


def is_installed() -> bool:
    """Whether this process has installed the conservative checkpoint
    writer."""
    return _installed


def validate_checkpoint_model(model: Sequence[torch.nn.Module]) -> None:
    """Reject ModelOpt saves before staging or entering its collectives."""
    if not _installed:
        return
    error = None
    converted = False
    try:
        from megatron.training.checkpointing import has_nvidia_modelopt

        if has_nvidia_modelopt:
            from modelopt.torch.opt import ModeloptStateManager

            converted = any(ModeloptStateManager.is_converted(chunk) for chunk in model)
    except Exception as exc:
        error = exc
    if _any_rank(converted or error is not None, get_gloo_group()):
        if error is not None:
            raise error
        raise ValueError(
            "The async checkpoint optimization hook does not support ModelOpt-converted models. "
            "Remove the hook and use the image's supported native checkpoint path."
        )


@contextmanager
def checkpoint_source(optimizer: Any) -> Iterator[None]:
    """Expose optimizer storage eligibility while resolving a checkpoint
    plan."""
    scope = _SaveScope(optimizer)
    token = _checkpoint_source.set(scope)
    try:
        yield
    except BaseException as exc:
        try:
            if scope.prepared_group is not None and not scope.scheduling:
                scope.scheduling = True
                # Peers arrive here through the queue's pre-submit check.
                _any_rank(True, scope.prepared_group)
        finally:
            for snapshot in scope.snapshots:
                snapshot.cancel(exc)
        raise
    finally:
        _checkpoint_source.reset(token)


class _DeferredCopy:
    """Own CUDA sources until the checkpoint's asynchronous D2H completes."""

    def __init__(
        self,
        optimizer: Any,
        group: dist.ProcessGroup,
        stream: torch.cuda.Stream,
        *,
        include_bf16_masters: bool,
    ) -> None:
        from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

        self.group = group
        self._stream = stream
        self._source_ready: torch.cuda.Event | None = None
        self._finished = Event()
        self._error: str | None = None
        self._copies: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._state_storage: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for part in getattr(optimizer, "chained_optimizers", (optimizer,)):
            # Unrecognized nested wrappers must take the foreground path,
            # without accessing a multi-optimizer wrapper's .optimizer property.
            if hasattr(part, "chained_optimizers"):
                continue
            config = getattr(part, "config", None)
            unsupported_config = any(
                getattr(config, flag, False)
                for flag in (
                    "optimizer_cpu_offload",
                    "chunked_optimizer_state_offload",
                    "use_precision_aware_optimizer",
                )
            )
            inner = getattr(part, "optimizer", None)
            adam_type = type(inner)
            adam = adam_type in (torch.optim.Adam, torch.optim.AdamW) or (
                adam_type.__name__ == "FusedAdam" and adam_type.__module__.startswith(("transformer_engine.", "apex."))
            )
            if unsupported_config or not adam:
                continue
            for state in inner.state.values():
                for name in ("exp_avg", "exp_avg_sq"):
                    self._allow_source(state.get(name))
            if include_bf16_masters and isinstance(part, DistributedOptimizer):
                # Megatron creates separate FP32 master shards for its
                # BF16 weights. The FP32 model-param groups may alias the
                # live forward weights and are intentionally excluded.
                for weights, masters in zip(
                    part.model_float16_groups, part.shard_fp32_from_float16_groups, strict=True
                ):
                    for weight, master in zip(weights, masters, strict=True):
                        if (
                            type(weight) in (torch.Tensor, torch.nn.Parameter)
                            and weight.dtype == torch.bfloat16
                            and type(master) is torch.Tensor
                            and master.dtype == torch.float32
                            and master.untyped_storage().data_ptr() != weight.untyped_storage().data_ptr()
                        ):
                            self._allow_source(master)

    @staticmethod
    def _record_range(storage: dict[int, list[tuple[int, int]]], value: torch.Tensor) -> None:
        start = value.storage_offset() * value.element_size()
        storage[value.untyped_storage().data_ptr()].append((start, start + value.nbytes))

    def _allow_source(self, value: Any) -> None:
        if type(value) is torch.Tensor and value.is_cuda and value.is_contiguous():
            self._record_range(self._state_storage, value)

    def add(self, source: torch.Tensor, destination: torch.Tensor) -> bool:
        if type(source) is not torch.Tensor or not source.is_contiguous():
            return False
        storage = source.untyped_storage().data_ptr()
        start = source.storage_offset() * source.element_size()
        end = start + source.nbytes
        if any(lo <= start and end <= hi for lo, hi in self._state_storage.get(storage, ())):
            self._copies.append((source, destination))
            return True
        return False

    def arm(self) -> None:
        if self._copies:
            self._source_ready = torch.cuda.current_stream(self._stream.device).record_event()
        else:
            self._finished.set()

    def _enqueue(self) -> torch.cuda.Event:
        assert self._source_ready is not None, "Capture the checkpoint source event on the training thread"
        self._stream.wait_event(self._source_ready)
        with torch.cuda.stream(self._stream):
            for source, destination in self._copies:
                destination.copy_(source, non_blocking=True)
            return self._stream.record_event()

    def copy_from_writer(self) -> None:
        if not self._copies:
            return
        try:
            with torch.cuda.device(self._stream.device):
                ready = self._enqueue()
                logger.info(
                    "Queued %d bytes of checkpoint optimizer state for overlapping D2H",
                    sum(source.nbytes for source, _ in self._copies),
                )
                ready.synchronize()
        except BaseException as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            # A failed submission may still have issued an initial subset.
            # Drain before the writer releases the pinned destinations.
            self._stream.synchronize()
            raise
        finally:
            self._copies.clear()
            self._finished.set()

    def wait(self) -> None:
        self._finished.wait()
        if self._error is not None:
            raise RuntimeError(f"Checkpoint D2H failed: {self._error}")

    def cancel(self, error: BaseException) -> None:
        """Release sources when their writer could not be started."""
        self._error = f"{type(error).__name__}: {error}"
        self._copies.clear()
        self._finished.set()


def wait_for_checkpoint_copy(optimizer: Any) -> None:
    pending: _DeferredCopy | None = getattr(optimizer, "_relax_checkpoint_copy", None)
    if pending is None:
        return
    error = None
    try:
        pending.wait()
    except Exception as exc:
        error = exc
    if _any_rank(error is not None, pending.group):
        if error is not None:
            raise error
        raise RuntimeError("Deferred checkpoint copy failed on another rank")
    del optimizer._relax_checkpoint_copy


class _PinnedBufferPool:
    """Reserve reusable pinned storage for one checkpoint at a time."""

    def __init__(self, budget: int, warm_bytes: int, pack: bool) -> None:
        self._blocks: list[torch.Tensor] = []
        self._budget = budget
        self._reserved = 0
        self._pack = pack
        self._in_use = False
        self._sizes: tuple[tuple[int, int], ...] | None = None
        self._layout: list[tuple[int, int] | None] = []
        while warm_bytes:
            size = min(_PINNED_BLOCK_BYTES, 1 << (warm_bytes.bit_length() - 1))
            self._reserve(size)
            warm_bytes -= size

    def _reserve(self, size: int) -> None:
        self._blocks.append(torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=True))
        self._reserved += size

    def acquire(self) -> None:
        if self._in_use:
            raise RuntimeError("The previous checkpoint still owns the pinned buffer pool")
        self._in_use = True

    def _place(self, sizes: tuple[tuple[int, int], ...]) -> list[tuple[int, int] | None]:
        layout: list[tuple[int, int] | None] = [None] * len(sizes)
        offsets = [0] * len(self._blocks)
        order = range(len(sizes))
        indices = sorted(order, key=lambda index: sizes[index][0], reverse=True) if self._pack else order
        demand = sum(size + alignment - 1 for size, alignment in sizes)
        for index in indices:
            size, alignment = sizes[index]
            target_demand = demand
            demand -= size + alignment - 1
            if size == 0:
                continue
            for block, offset in enumerate(offsets):
                start = (offset + alignment - 1) // alignment * alignment
                if start + size <= self._blocks[block].numel():
                    layout[index] = (block, start)
                    offsets[block] = start + size
                    break
            if layout[index] is not None or not self._pack:
                continue
            minimum = 1 << (size - 1).bit_length()
            available = self._budget - self._reserved
            if minimum > available:
                continue
            # Prefer an existing block. For a new block, choose a power of
            # two near the remaining demand to avoid allocator rounding waste.
            target = min(_PINNED_BLOCK_BYTES, target_demand, available)
            new_size = max(minimum, 1 << (target.bit_length() - 1))
            try:
                self._reserve(new_size)
            except RuntimeError:
                logger.warning("Could not grow the pinned checkpoint pool by %d bytes", new_size)
                continue
            layout[index] = (len(offsets), 0)
            offsets.append(size)
        return layout

    def allocate(self, sources: list[torch.Tensor]) -> list[torch.Tensor | None]:
        if not self._in_use:
            raise RuntimeError("Acquire the checkpoint buffer pool before allocating from it")
        sizes = tuple((source.nbytes, source.element_size()) for source in sources)
        if sizes != self._sizes:
            self._layout = self._place(sizes)
            self._sizes = sizes
        result: list[torch.Tensor | None] = []
        for source, placement in zip(sources, self._layout, strict=True):
            if placement is None:
                result.append(None)
                continue
            block, start = placement
            view = self._blocks[block][start : start + source.nbytes]
            result.append(view.view(source.dtype).view(source.shape))
        logger.info(
            "Checkpoint pinned pool holds %d payload bytes in %d reserved bytes",
            sum(view.nbytes for view in result if view is not None),
            self._reserved,
        )
        return result

    def release(self) -> None:
        self._in_use = False


def _snapshot_tensors(
    tensors: list[_WriteTensor],
    device: torch.device,
    pool: _PinnedBufferPool | None = None,
    *,
    deferred: _DeferredCopy | None = None,
) -> list[_WriteTensor]:
    """Stage planned tensors or retain eligible CUDA sources until the mutation
    fence."""
    snapshot: list[_WriteTensor] = []
    host_items: list[int] = []
    cpu_bytes = 0
    cuda_copies = False
    try:
        for item, source in tensors:
            source = source.detach()
            if source.is_cuda:
                if source.device != device:
                    raise ValueError("Async checkpoint expects one CUDA device per training rank")
                if "dequantize" in type(source).__dict__:
                    # Dequantization may enqueue work before the snapshot allocation.
                    cuda_copies = True
                    source = source.dequantize()
                host_items.append(len(snapshot))
                snapshot.append((item, source))
            else:
                if source.device.type != "cpu":
                    raise ValueError(f"Unsupported checkpoint tensor device {source.device}")
                host = source.clone(memory_format=torch.contiguous_format)
                snapshot.append((item, host))
                cpu_bytes += host.nbytes
        pinned_hosts = pool.allocate([snapshot[index][1] for index in host_items]) if pool is not None else None
        for position, index in enumerate(host_items):
            item, source = snapshot[index]
            host = pinned_hosts[position] if pinned_hosts is not None else None
            if pinned_hosts is not None and host is None:
                # Exhaustion falls back to a complete copy into pageable memory.
                host = source.to("cpu", copy=True)
            else:
                if host is None:
                    host = torch.empty(source.shape, dtype=source.dtype, device="cpu", pin_memory=True)
                if deferred is None or not deferred.add(source, host):
                    cuda_copies = True
                    host.copy_(source, non_blocking=True)
            snapshot[index] = (item, host)
            cpu_bytes += host.nbytes
    finally:
        if cuda_copies:
            # Complete all copies, including those submitted before a failure.
            torch.cuda.synchronize(device)
    logger.info("Prepared checkpoint snapshot with %d CPU bytes", cpu_bytes)
    return snapshot


def _any_rank(flag: bool, group: dist.ProcessGroup) -> bool:
    status = torch.tensor(int(flag), device="cpu")
    dist.all_reduce(status, op=dist.ReduceOp.MAX, group=group)
    return bool(status)


class _ThreadCaller:
    """Run one NVRx write request off the training thread."""

    def __init__(self, group: dist.ProcessGroup) -> None:
        self._group = group
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="relax-async-checkpoint")
        self._future: Future[None] | None = None

    def schedule_async_call(self, request: "AsyncRequest") -> None:
        if self._future is not None or request.preload_fn is not None:
            raise RuntimeError("Async checkpoint requires a frozen snapshot and one in-flight request")
        if request.async_fn is not None:
            try:
                self._future = self._executor.submit(
                    request.async_fn, *request.async_fn_args, **(request.async_fn_kwargs or {})
                )
            except BaseException as exc:
                # submit() can enqueue work before starting its first thread.
                # Drain/cancel it before returning staging storage to the pool.
                self._executor.shutdown(wait=True, cancel_futures=True)
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="relax-async-checkpoint")
                if not isinstance(request.async_fn, _SnapshotWrite):
                    raise
                request.async_fn.cancel(exc)
                # Keep NVRx's request queue aligned across ranks. Its normal
                # finalizer propagates the queued error and rejects the save.
            else:
                if isinstance(request.async_fn, _SnapshotWrite):
                    request.async_fn.submitted = True

    def is_current_async_call_done(self, blocking: bool = False, no_dist: bool = False) -> bool:
        if blocking and self._future is not None:
            self._future.result()
        pending = self._future is not None and not self._future.done()
        if not no_dist:
            pending = _any_rank(pending, self._group)
        if not pending:
            self._future = None
        return not pending

    def close(self, abort: bool = False) -> None:
        self._executor.shutdown(wait=not abort, cancel_futures=abort)


def _write_cpu_snapshot(
    transforms: list[Any],
    buckets: list[Any],
    results: Queue,
) -> None:
    """Stream compact CPU views through the NVRx bucket writer."""
    from nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async import FileSystemWriterAsync

    def needs_compaction(item: _WriteTensor) -> bool:
        tensor = item[1]
        return tensor.untyped_storage().nbytes() != tensor.nbytes

    outputs = {}
    for index, (path, storage_key, (byte_items, tensor_items)) in enumerate(buckets):
        output = []
        with open(path, "wb") as stream:

            def write_items(
                bytes_to_write: Iterable[tuple[WriteItem, io.BytesIO]], tensors_to_write: Iterable[_WriteTensor]
            ) -> None:
                output.extend(
                    FileSystemWriterAsync._write_bucket_to_storage(
                        transforms,
                        lambda *_: nullcontext(stream),
                        (path, storage_key, (bytes_to_write, tensors_to_write)),
                        use_fsync=False,
                        use_msc=False,
                    )
                )

            if byte_items:
                write_items(byte_items, ())
            for compact, items in groupby(tensor_items, key=needs_compaction):
                if compact:
                    for item, tensor in items:
                        # torch.save serializes backing storage. Complete this
                        # write before cloning the next arena view.
                        write_items((), ((item, tensor.clone()),))
                else:
                    write_items((), items)
            stream.flush()
            os.fsync(stream.fileno())
        outputs[index] = output
    results.put(outputs)


def _write_snapshot(
    write: Callable[..., None],
    transforms: list[Any],
    buckets: list[Any],
    results: Queue,
    pool: _PinnedBufferPool | None = None,
    deferred: _DeferredCopy | None = None,
) -> None:
    try:
        if deferred is not None:
            deferred.copy_from_writer()
        # All tensors are on CPU and deferred D2H has completed. The base
        # writer does not need another staging window or a CUDA stream.
        write(transforms, buckets, results)
    except BaseException as exc:
        # NVRx collects per-rank write errors during distributed finalization.
        results.put(exc if isinstance(exc, Exception) else RuntimeError(f"Checkpoint writer aborted: {exc}"))
    finally:
        # The request and finalizer both hold the bucket list until commit.
        buckets.clear()
        if pool is not None:
            pool.release()


class _SnapshotWrite:
    """Own staging resources until submission transfers them to the writer."""

    def __init__(
        self,
        write: Callable[..., None],
        pool: _PinnedBufferPool | None,
        deferred: _DeferredCopy | None,
        buckets: list[Any],
        results: Queue,
    ) -> None:
        self.submitted = False
        self._cancelled = False
        self._write = write
        self._pool = pool
        self._deferred = deferred
        self._buckets = buckets
        self._results = results

    def __call__(self, *args: Any) -> None:
        _write_snapshot(self._write, *args, pool=self._pool, deferred=self._deferred)

    def cancel(self, error: BaseException) -> None:
        if self.submitted or self._cancelled:
            return
        self._cancelled = True
        if self._deferred is not None:
            self._deferred.cancel(error)
        self._results.put(error if isinstance(error, Exception) else RuntimeError(str(error)))
        self._buckets.clear()
        if self._pool is not None:
            self._pool.release()


def _create_pinned_pool(group: dist.ProcessGroup) -> _PinnedBufferPool | None:
    """Validate and reserve rank-local budgets with matching collectives."""
    error = None
    try:
        budget_gib = int(os.getenv("RELAX_CHECKPOINT_PINNED_POOL_GIB", "0"))
        warm_gib = int(os.getenv("RELAX_CHECKPOINT_PINNED_WARM_GIB", str(budget_gib)))
        pack_pinned = os.getenv("RELAX_CHECKPOINT_PINNED_PACK") == "1"
        if not 0 <= warm_gib <= budget_gib:
            raise ValueError("Pinned checkpoint memory requires 0 <= warm GiB <= pool GiB")
        if warm_gib != budget_gib and not pack_pinned:
            raise ValueError("Growing a checkpoint pool after prewarm requires pinned block packing")
    except ValueError as exc:
        error = exc
    if _any_rank(error is not None, group):
        if error is not None:
            raise error
        raise ValueError("Invalid pinned checkpoint configuration on another rank")

    pool = None
    failed = False
    if budget_gib:
        try:
            pool = _PinnedBufferPool(budget_gib * _GIB, warm_gib * _GIB, pack_pinned)
        except RuntimeError:
            failed = True
            logger.warning("Could not reserve %d GiB of pinned checkpoint memory", budget_gib)
    if _any_rank(failed, group):
        pool = None
        from relax.utils.memory_utils import clear_memory

        clear_memory(clear_host_memory=True)
        logger.warning("Using pageable checkpoint staging after pinned buffer reservation failed")
        return _PinnedBufferPool(0, 0, False)
    if pool is not None:
        logger.info("Prewarmed %d/%d GiB of pinned checkpoint memory", warm_gib, budget_gib)
    return pool


def validate_args(args: Namespace) -> None:
    """Check the optimization hook's static requirements before launching
    actors."""
    if not (
        getattr(args, "train_backend", "megatron") == "megatron"
        and args.ckpt_format == "torch_dist"
        and args.async_save
        and args.use_persistent_ckpt_worker
        and args.async_strategy == "nvrx"
        and not getattr(args, "async_ckpt_use_cpu_shm", False)
    ):
        raise ValueError(
            "The async checkpoint optimization hook requires --train-backend megatron, "
            "--ckpt-format torch_dist, --async-save, --use-persistent-ckpt-worker, "
            "and --async-strategy nvrx; --async-ckpt-use-cpu-shm must be disabled."
        )
    if getattr(args, "dist_ckpt_workers", 1) != 1:
        raise ValueError("The async checkpoint optimization hook requires --dist-ckpt-workers 1.")
    if getattr(args, "enable_msc", False):
        raise ValueError("The async checkpoint optimization hook is incompatible with --enable-msc.")


def install(args: Namespace) -> None:
    """Install with --custom-megatron-init-path on every training rank."""
    global _installed

    if getattr(args, "only_load_weight", False):
        return
    validate_args(args)
    defer_optimizer = not any(
        getattr(args, name, False)
        for name in (
            "offload_train",
            "optimizer_cpu_offload",
            "chunked_optimizer_state_offload",
            "custom_megatron_before_train_step_hook_path",
            "reset_optimizer_states",
        )
    )
    include_bf16_masters = (
        getattr(args, "bf16", False)
        and not getattr(args, "fp8", None)
        and not getattr(args, "fp8_param_gather", False)
        and not getattr(args, "nvfp4", None)
        and not getattr(args, "use_megatron_fsdp", False)
        and not getattr(args, "qk_clip", False)
    )
    if not defer_optimizer:
        logger.info("Reading all checkpoint tensors before training offload or custom optimizer hooks")

    from megatron.core.dist_checkpointing.strategies import torch as megatron_dcp
    from megatron.training import async_utils
    from nvidia_resiliency_ext.checkpointing.async_ckpt.core import AsyncCallsQueue
    from nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async import DEFAULT_SUFFIX, FileSystemWriterAsync

    if async_utils._async_calls_queue is not None:
        raise RuntimeError("Install async checkpoint before the Megatron save queue is initialized")
    original_strategy = getattr(megatron_dcp, "get_async_strategy", None)
    if original_strategy is None and not hasattr(megatron_dcp.TorchDistSaveShardedStrategy, "async_writer_class"):
        raise RuntimeError("The Megatron runtime lacks the async checkpoint writer hook")

    group = get_gloo_group()
    device = torch.device("cuda", torch.cuda.current_device())
    copy_stream = torch.cuda.Stream(device=device)
    pool = _create_pinned_pool(group)

    class SnapshotWriter(FileSystemWriterAsync):
        def prepare_write_data(self, plan: SavePlan, planner: SavePlanner) -> None:
            error = None
            self._pool_acquired = False
            self._deferred = None
            scope = _checkpoint_source.get()
            source = scope.optimizer if scope is not None else None
            try:
                if defer_optimizer and source is not None:
                    prior = getattr(source, "_relax_checkpoint_copy", None)
                    if prior is not None and not prior._finished.is_set():
                        raise RuntimeError("The previous checkpoint is still reading live CUDA tensors")
                    self._deferred = _DeferredCopy(
                        source, group, copy_stream, include_bf16_masters=include_bf16_masters
                    )
                self._prepare_snapshot(plan, planner)
                if self._deferred is not None:
                    # Ranks with an empty write plan also enter the optimizer
                    # fence, so mark their no-op copies complete here.
                    self._deferred.arm()
            except Exception as exc:
                error = exc
            if _any_rank(error is not None, group):
                # No deferred copies have been submitted yet: the writer
                # only runs after every rank has prepared its snapshot.
                self._deferred = None
                self._snapshot_buckets = []
                if self._pool_acquired and pool is not None:
                    pool.release()
                if error is not None:
                    raise error
                raise RuntimeError("Async checkpoint could not prepare a snapshot on another rank")
            if scope is not None:
                scope.prepared_group = group
                scope.scheduling = False
            if self._deferred is not None:
                source._relax_checkpoint_copy = self._deferred
            if self.has_data_to_write:
                self._snapshot_write = _SnapshotWrite(
                    _write_cpu_snapshot, pool, self._deferred, self._snapshot_buckets, self.results_queue
                )
                if scope is not None:
                    scope.snapshots.append(self._snapshot_write)

        def _prepare_snapshot(self, plan: SavePlan, planner: SavePlanner) -> None:
            if (
                self.use_msc
                or self.use_cpu_shm_for_gpu_tensors
                or self.separation_hint
                or self.thread_count != 1
                or self.is_multi_proc_io
            ):
                raise ValueError("Async checkpoint requires one standard filesystem writer per rank")
            self.has_data_to_write = bool(plan.items)
            if not self.has_data_to_write:
                return

            byte_items: list[tuple[WriteItem, io.BytesIO]] = []
            tensor_items: list[_WriteTensor] = []
            # Cached plans describe layout only. Destination data and source
            # references are freshly resolved for every checkpoint.
            for item in plan.items:
                data = planner.resolve_data(item)
                if item.type == WriteItemType.BYTE_IO:
                    assert isinstance(data, io.BytesIO)
                    byte_items.append((item, data))
                else:
                    assert isinstance(data, torch.Tensor)
                    tensor_items.append((item, data))
            storage_key = f"{plan.storage_data.prefix}0{DEFAULT_SUFFIX}"
            path = Path(self.checkpoint_dir) / storage_key
            if pool is not None:
                pool.acquire()
                self._pool_acquired = True
            snapshot = _snapshot_tensors(tensor_items, device, pool, deferred=self._deferred)
            self._snapshot_buckets = [(path, storage_key, (byte_items, snapshot))]
            self.results_queue = Queue()

        def get_save_function_and_args(self) -> tuple[Callable[..., None] | None, None, list[Any]]:
            if not self.has_data_to_write:
                return None, None, []
            transforms = [self.transforms] if hasattr(self, "transforms") else []
            return self._snapshot_write, None, [transforms, self._snapshot_buckets, self.results_queue]

    class SnapshotAsyncCallsQueue(AsyncCallsQueue):
        def schedule_async_request(self, request: "AsyncRequest") -> int:
            scope = _checkpoint_source.get()
            if scope is not None and scope.prepared_group is not None:
                scope.scheduling = True
                if _any_rank(False, group):
                    raise RuntimeError("Checkpoint preparation failed on another rank before writer submission")
            return super().schedule_async_request(request)

        def _get_async_caller(self) -> _ThreadCaller:
            if self.persistent_caller is None:
                self.persistent_caller = _ThreadCaller(group)
            return self.persistent_caller

    if original_strategy is None:
        # The new Core uses NVRx directly and owns the queue in async_utils.
        megatron_dcp.TorchDistSaveShardedStrategy.async_writer_class = SnapshotWriter
        async_utils._async_calls_queue = SnapshotAsyncCallsQueue(persistent=True)
    else:

        def get_async_strategy(async_strategy: str = "nvrx", module: str | None = None) -> tuple[str, Any]:
            strategy, modules = original_strategy(async_strategy)
            if strategy == "nvrx":
                modules = {
                    **modules,
                    "FileSystemWriterAsync": SnapshotWriter,
                    "AsyncCallsQueue": SnapshotAsyncCallsQueue,
                }
            return strategy, modules if not module else modules[module]

        megatron_dcp.get_async_strategy = get_async_strategy
        async_utils.get_async_strategy = get_async_strategy
    _installed = True
