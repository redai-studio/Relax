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


def _attach_tp_attrs(snapshot: torch.Tensor, param: torch.Tensor, backfill_defaults) -> None:
    """Preserve TP metadata, including Relax's parallel_mode, on snapshots."""
    from megatron.core.tensor_parallel import copy_tensor_model_parallel_attributes

    copy_tensor_model_parallel_attributes(snapshot, param)
    if hasattr(param, "parallel_mode"):
        snapshot.parallel_mode = param.parallel_mode
    # Unmarked parameters need Megatron's non-parallel defaults.
    backfill_defaults(snapshot)


class TensorBackuper(ABC):
    @staticmethod
    def create(source_getter, single_tag, *, shared_cpu_buffers: Iterable[torch.Tensor] = ()):
        if single_tag is None:
            return _TensorBackuperNormal(source_getter=source_getter, shared_cpu_buffers=shared_cpu_buffers)
        else:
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
    def __init__(self, source_getter, *, shared_cpu_buffers: Iterable[torch.Tensor] = ()):
        super().__init__(source_getter=source_getter)
        # These host buffers are immutable until materialize_shared_cpu_buffers().
        self._shared_cpu_buffer_ids = {id(tensor) for tensor in shared_cpu_buffers}
        self._backups: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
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
        from torch.distributed.tensor import DTensor

        backup_dict = self._backups[tag]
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
        if on_device and missing:
            # Share storage per device/dtype to avoid per-parameter allocation fragmentation.
            by_device_dtype: dict[tuple[torch.device, torch.dtype], list[tuple[str, torch.Tensor]]] = defaultdict(list)
            for name, param in missing:
                if isinstance(param, DTensor):
                    # Preserve the mesh and local shard shape instead of allocating
                    # a plain tensor with the global shape.
                    snapshot = torch.empty_like(param, device=param.device)
                    _attach_tp_attrs(snapshot, param, set_defaults_if_not_set_tensor_model_parallel_attributes)
                    backup_dict[name] = snapshot
                    continue
                by_device_dtype[(param.device, param.dtype)].append((name, param))
            for (device, dtype), entries in by_device_dtype.items():
                flat_buffer = torch.empty(sum(p.numel() for _, p in entries), dtype=dtype, device=device)
                offset = 0
                for name, param in entries:
                    numel = param.numel()
                    snapshot = flat_buffer[offset : offset + numel].view(param.shape)
                    offset += numel
                    _attach_tp_attrs(snapshot, param, set_defaults_if_not_set_tensor_model_parallel_attributes)
                    backup_dict[name] = snapshot
        else:
            for name, param in missing:
                snapshot = torch.empty_like(param, device=torch.device("cpu"), pin_memory=_PIN_MEMORY)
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
        from megatron.core.tensor_parallel import set_defaults_if_not_set_tensor_model_parallel_attributes

        for name, param in self._source_getter():
            if id(param) not in self._shared_cpu_buffer_ids:
                continue
            for backup in self._backups.values():
                if name not in backup:
                    continue
                shared = backup[name]
                snapshot = torch.empty_like(shared, pin_memory=shared.is_pinned())
                snapshot.copy_(shared)
                _attach_tp_attrs(snapshot, shared, set_defaults_if_not_set_tensor_model_parallel_attributes)
                backup[name] = snapshot
        self._shared_cpu_buffer_ids.clear()

    @torch.no_grad()
    def copy(self, *, src_tag: str, dst_tag: str):
        destination = self._backups[dst_tag]
        if destination:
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
        ans = dict(self._source_getter())
        ans = {k: v.detach() for k, v in ans.items()}
        assert _compute_hash_dict(ans) == self._backup_hash_dict
        return ans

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
