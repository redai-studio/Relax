# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Iterable

import torch

from relax.utils import device as device_utils
from relax.utils.device import device_module


_SourceGetter = Callable[[], Iterable[tuple[str, torch.Tensor]]]

_NON_BLOCKING = device_utils.use_non_blocking_copy()
_PIN_MEMORY = device_utils.use_pinned_host_memory()
# Cap each packed host pinned slab to a power-of-2 size so PyTorch's
# CachingHostAllocator does not round a single multi-GiB buffer up to 2x.
_DEFAULT_HOST_PACK_SLAB_BYTES = 512 * 1024 * 1024


def _attach_tp_attrs(snapshot: torch.Tensor, param: torch.Tensor, backfill_defaults) -> None:
    """Preserve TP metadata, including Relax's parallel_mode, on snapshots."""
    from megatron.core.tensor_parallel import copy_tensor_model_parallel_attributes

    copy_tensor_model_parallel_attributes(snapshot, param)
    if hasattr(param, "parallel_mode"):
        snapshot.parallel_mode = param.parallel_mode
    # Unmarked parameters need Megatron's non-parallel defaults.
    backfill_defaults(snapshot)


def _yield_packed_host_slab(
    slab: list[tuple[str, torch.Tensor]], slab_elems: int, dtype: torch.dtype
) -> Iterable[tuple[str, torch.Tensor, torch.Tensor]]:
    storage = torch.empty(slab_elems, dtype=dtype, device="cpu", pin_memory=_PIN_MEMORY)
    offset = 0
    for name, tensor in slab:
        end = offset + tensor.numel()
        yield name, tensor, storage[offset:end].view(tensor.shape)
        offset = end


def _allocate_snapshots(
    tensors: list[tuple[str, torch.Tensor]],
    *,
    on_device: bool,
    pack_host_snapshots: bool = False,
    host_pack_slab_bytes: int = _DEFAULT_HOST_PACK_SLAB_BYTES,
) -> Iterable[tuple[str, torch.Tensor, torch.Tensor]]:
    """Allocate host snapshots or packed per-device storage without copying."""
    from torch.distributed.tensor import DTensor

    if not on_device:
        if not pack_host_snapshots:
            for name, tensor in tensors:
                yield name, tensor, torch.empty_like(tensor, device="cpu", pin_memory=_PIN_MEMORY)
            return
        by_dtype: dict[torch.dtype, list[tuple[str, torch.Tensor]]] = defaultdict(list)
        for name, tensor in tensors:
            if isinstance(tensor, DTensor) or tensor.numel() == 0:
                yield name, tensor, torch.empty_like(tensor, device="cpu", pin_memory=_PIN_MEMORY)
            else:
                by_dtype[tensor.dtype].append((name, tensor))
        for dtype, entries in by_dtype.items():
            # Pack into bounded power-of-2 pinned slabs to maximize D2H/H2D
            # PCIe throughput while capping allocator power-of-2 rounding waste.
            elem_size = max(1, torch.empty((), dtype=dtype).element_size())
            slab_max_elems = max(1, host_pack_slab_bytes // elem_size)
            slab: list[tuple[str, torch.Tensor]] = []
            slab_elems = 0
            for name, tensor in entries:
                numel = tensor.numel()
                if numel >= slab_max_elems:
                    yield name, tensor, torch.empty_like(tensor, device="cpu", pin_memory=_PIN_MEMORY)
                    continue
                if slab and slab_elems + numel > slab_max_elems:
                    yield from _yield_packed_host_slab(slab, slab_elems, dtype)
                    slab = []
                    slab_elems = 0
                slab.append((name, tensor))
                slab_elems += numel
            if slab:
                yield from _yield_packed_host_slab(slab, slab_elems, dtype)
        return

    by_device_dtype = defaultdict(list)
    for name, tensor in tensors:
        if isinstance(tensor, DTensor):
            # Keep the mesh and local shard shape instead of a plain global tensor.
            yield name, tensor, torch.empty_like(tensor, device=tensor.device)
        else:
            by_device_dtype[(tensor.device, tensor.dtype)].append((name, tensor))

    for (device, dtype), entries in by_device_dtype.items():
        # One allocation per device/dtype avoids per-parameter fragmentation.
        storage = torch.empty(sum(tensor.numel() for _, tensor in entries), dtype=dtype, device=device)
        offset = 0
        for name, tensor in entries:
            end = offset + tensor.numel()
            yield name, tensor, storage[offset:end].view(tensor.shape)
            offset = end


class TensorBackuper(ABC):
    @staticmethod
    def create(
        source_getter,
        single_tag,
        *,
        shared_cpu_buffers: Iterable[torch.Tensor] = (),
        pack_host_tags: Iterable[str] = (),
    ):
        if single_tag is None:
            return _TensorBackuperNormal(
                source_getter=source_getter,
                shared_cpu_buffers=shared_cpu_buffers,
                pack_host_tags=pack_host_tags,
            )
        return _TensorBackuperNoop(source_getter=source_getter, single_tag=single_tag)

    def __init__(self, source_getter: _SourceGetter):
        self._source_getter = source_getter

    @property
    @abstractmethod
    def backup_tags(self):
        raise NotImplementedError

    @abstractmethod
    def get(self, tag: str):
        raise NotImplementedError

    @abstractmethod
    def backup(self, tag: str, *, on_device: bool = False):
        raise NotImplementedError

    def copy(self, *, src_tag: str, dst_tag: str):
        raise NotImplementedError

    def materialize_shared_cpu_buffers(self) -> None:
        """Detach shared snapshots before overwriting source weights, if
        any."""

    @abstractmethod
    def restore(self, tag: str):
        raise NotImplementedError


class _TensorBackuperNormal(TensorBackuper):
    def __init__(
        self,
        source_getter,
        *,
        shared_cpu_buffers: Iterable[torch.Tensor] = (),
        pack_host_tags: Iterable[str] = (),
    ):
        super().__init__(source_getter=source_getter)
        # These host buffers are immutable until materialize_shared_cpu_buffers().
        self._shared_cpu_buffer_ids = {id(tensor) for tensor in shared_cpu_buffers}
        self._pack_host_tags = frozenset(pack_host_tags)
        self._backups: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
        self._backup_on_device: dict[str, bool] = {}
        self._actor_backup_pending = False

    @property
    def backup_tags(self):
        return list(self._backups)

    def get(self, tag: str):
        if tag == "actor" and self._actor_backup_pending:
            raise RuntimeError("Actor CPU backup is awaiting completion of weight sync")
        return self._backups[tag]

    def mark_actor_backup_pending(self) -> None:
        """Block reads of the old CPU backup until the new backup is ready."""
        if self._backups.keys() != {"actor"}:
            raise RuntimeError("Reusing the CPU backup requires a single actor snapshot")
        self._actor_backup_pending = True

    def reuse_actor_cpu_backup(self, tensors: dict[str, torch.Tensor]) -> None:
        """Use completed offloader CPU tensors as the Actor backup without
        copying.

        The caller must wait for the CPU copy to finish before passing tensors.
        """
        current = self._backups.get("actor")
        if len(self._backups) != 1 or current is None or tensors.keys() != current.keys():
            raise RuntimeError("CPU backup must contain every weight from the current Actor snapshot")
        for name, tensor in tensors.items():
            previous = current[name]
            if tensor.device.type != "cpu":
                raise ValueError("Actor weight backup must be on CPU")
            if tensor.shape != previous.shape or tensor.dtype != previous.dtype:
                raise ValueError("Actor CPU backup shape/dtype changed")
        self._backups["actor"] = tensors
        self._actor_backup_pending = False

    @torch.no_grad()
    def backup(self, tag: str, *, on_device: bool = False) -> None:
        """Snapshot to host memory, or to each source device with
        on_device=True."""
        from megatron.core.tensor_parallel import set_defaults_if_not_set_tensor_model_parallel_attributes

        backup_dict = self._backups[tag]
        self._backup_on_device.setdefault(tag, on_device)
        missing = []
        for name, param in self._source_getter():
            if name in backup_dict:
                continue
            if id(param) in self._shared_cpu_buffer_ids:
                snapshot = param.detach()
                _attach_tp_attrs(snapshot, param, set_defaults_if_not_set_tensor_model_parallel_attributes)
                backup_dict[name] = snapshot
            else:
                missing.append((name, param))
        for name, param, snapshot in _allocate_snapshots(
            missing, on_device=on_device, pack_host_snapshots=tag in self._pack_host_tags
        ):
            _attach_tp_attrs(snapshot, param, set_defaults_if_not_set_tensor_model_parallel_attributes)
            backup_dict[name] = snapshot

        for name, param in self._source_getter():
            if id(param) not in self._shared_cpu_buffer_ids:
                backup_dict[name].copy_(param.detach(), non_blocking=_NON_BLOCKING)
        device_module.synchronize()
        if tag == "actor":
            self._actor_backup_pending = False

    @torch.no_grad()
    def materialize_shared_cpu_buffers(self) -> None:
        if not self._shared_cpu_buffer_ids:
            return

        from megatron.core.tensor_parallel import set_defaults_if_not_set_tensor_model_parallel_attributes

        shared_names = [name for name, param in self._source_getter() if id(param) in self._shared_cpu_buffer_ids]
        for tag, backup in self._backups.items():
            shared_buffers = [(name, backup[name]) for name in shared_names if name in backup]
            for name, shared, snapshot in _allocate_snapshots(
                shared_buffers,
                on_device=self._backup_on_device[tag],
                pack_host_snapshots=tag in self._pack_host_tags,
            ):
                snapshot.copy_(shared)
                _attach_tp_attrs(snapshot, shared, set_defaults_if_not_set_tensor_model_parallel_attributes)
                backup[name] = snapshot
        self._shared_cpu_buffer_ids.clear()

    @torch.no_grad()
    def copy(self, *, src_tag: str, dst_tag: str):
        destination = self._backups[dst_tag]
        if not destination:
            return
        source = self.get(src_tag)
        for name, param in self._source_getter():
            if id(param) not in self._shared_cpu_buffer_ids:
                destination[name].copy_(source[name])

    @torch.no_grad()
    def restore(self, tag: str) -> None:
        backup_dict = self.get(tag)
        for name, param in self._source_getter():
            assert name in backup_dict
            if id(param) not in self._shared_cpu_buffer_ids:
                param.copy_(backup_dict[name], non_blocking=_NON_BLOCKING)
        device_module.synchronize()


class _TensorBackuperNoop(TensorBackuper):
    def __init__(self, source_getter, single_tag):
        super().__init__(source_getter=source_getter)
        self._single_tag = single_tag
        # Sanity check for safety
        self._backup_hash_dict = None

    @property
    def backup_tags(self):
        return [self._single_tag]

    def get(self, tag: str):
        tensors = {name: tensor.detach() for name, tensor in self._source_getter()}
        assert _compute_hash_dict(tensors) == self._backup_hash_dict
        return tensors

    def backup(self, tag: str, *, on_device: bool = False) -> None:
        assert tag == self._single_tag
        self._backup_hash_dict = _compute_hash_dict(dict(self._source_getter()))
        device_module.synchronize()

    def restore(self, tag: str) -> None:
        assert tag == self._single_tag
        assert _compute_hash_dict(dict(self._source_getter())) == self._backup_hash_dict
        device_module.synchronize()


def _compute_hash_dict(tensors: dict[str, torch.Tensor]):
    return {k: _compute_hash_tensor(v) for k, v in tensors.items()}


def _compute_hash_tensor(x: torch.Tensor):
    # Check this rank's shard. A CPU-offloaded DTensor still carries its NCCL
    # mesh; reducing its distributed hash would issue a collective on CPU data.
    x = getattr(x, "_local_tensor", x)
    # Not a real/good hash, but pretty fast
    raw = x.contiguous().view(-1).view(torch.uint8)
    full_word_bytes = raw.numel() // 4 * 4
    if full_word_bytes == 0:
        return raw.to(torch.uint32).sum().item()

    value = raw[:full_word_bytes].view(torch.uint32).sum()
    if full_word_bytes != raw.numel():
        value = value + raw[full_word_bytes:].to(torch.uint32).sum()
    return value.item()
