# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Bounded double-buffered GPU StagingPool, NIXL link, and 5-stage Ping-Pong
engine.

Hard invariants:
1. All staging buffers (`h2d_buf[2]`, `tx_buf[2]`, `rx_buf[2]`) AND the Triton 2D
   descriptor buffer (`static_meta`) are allocated ONCE inside `TMS.disable()`.
2. ZERO dynamic GPU tensor allocations inside `TMS.disable()` on steady-state steps
   (eliminates the +64 MiB/cycle PyTorch CachingAllocator x TMS drift).
3. ZERO per-tensor `ibv_reg_mr` on SGLang parameters; only `tx_buf[2]` and `rx_buf[2]`
   are registered once at startup using scoped UCX backend config
   (`RCACHE_ENABLE=n,CUDA_IPC_CACHE=n,TLS=^rc_gda`).
4. Single-thread non-blocking Ping-Pong state machine driven by CUDA Event `.query()`
   and 8-byte NIXL `notif` messages (`struct.pack("<II", version, slot_id)`).
"""

from __future__ import annotations

import base64
import bisect
import collections
import ctypes
import ctypes.util
import logging
import os
import struct
import time
import uuid
import weakref
from collections import defaultdict
from contextlib import AbstractContextManager, nullcontext
from multiprocessing import shared_memory
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import torch.multiprocessing.reductions as _torch_reductions

from .common import IPC_DTYPES
from .schedule import DEFAULT_SLOT_BYTES, RectOp, ReplicaCollectiveGroup, ReplicaCollectiveStep, TransferSlot
from .transport import (
    _QUARANTINED_RESOURCES,
    HixlTransport,
    NixlUcxTransport,
    hixl_fabric_mem_disabled,
    resolve_hixl_fabric_mem,
    resolve_transport_kind,
)


logger = logging.getLogger(__name__)


def _is_accel_device(device: torch.device) -> bool:
    return device.type in ("cuda", "npu")


def _accel_module(device: torch.device | str):
    dev_type = device.type if isinstance(device, torch.device) else str(device)
    if dev_type == "cuda":
        return torch.cuda
    if dev_type == "npu":
        mod = getattr(torch, "npu", None)
        if mod is None:
            raise RuntimeError("torch.npu is unavailable")
        return mod
    raise ValueError(f"Unsupported accelerator device type: {dev_type!r}")


class _CpuNoopObj:
    def record(self, _stream: Any = None) -> None: ...
    def query(self) -> bool:
        return True

    def synchronize(self) -> None: ...
    def wait_event(self, _ev: Any) -> None: ...


class _CpuNoopAccel:
    Stream = staticmethod(lambda device=None: _CpuNoopObj())
    Event = staticmethod(lambda: _CpuNoopObj())
    current_stream = staticmethod(lambda device=None: _CpuNoopObj())
    stream = staticmethod(lambda _s: nullcontext())
    set_device = staticmethod(lambda _d: None)


def _device_ops(device: torch.device):
    return _accel_module(device) if _is_accel_device(device) else _CpuNoopAccel


def _alloc_cpu_staging(shape: tuple[int, ...] | int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if _is_accel_device(device):
        try:
            return torch.empty(shape, dtype=dtype, pin_memory=True)
        except Exception:
            if device.type == "cuda":
                raise
    return torch.empty(shape, dtype=dtype)


_SAFE_VIEW_DTYPE: dict[int, torch.dtype] = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
_NPU_TRITON_SCATTER_OK: dict[int, bool] = {}


def _probe_npu_triton_scatter(device: torch.device) -> bool:
    dev_idx = device.index if device.index is not None else 0
    if dev_idx in _NPU_TRITON_SCATTER_OK:
        return _NPU_TRITON_SCATTER_OK[dev_idx]
    ok = False
    try:
        from .rectangle_kernel import launch_general

        src = torch.arange(64, dtype=torch.int32).to(dtype=torch.int16, device=device)
        dst = torch.zeros(72, dtype=torch.int16, device=device)
        chk, bad = (
            torch.ones((2,), dtype=torch.int32, device=device),
            torch.zeros((2,), dtype=torch.int32, device=device),
        )
        meta = torch.tensor(
            [
                [src.data_ptr(), dst.data_ptr(), 0, 0, 2, 13, 16, 20],
                [src.data_ptr(), dst.data_ptr(), 40, 48, 1, 9, 9, 9],
            ],
            dtype=torch.int64,
            device=device,
        )
        launch_general(meta, itemsize=2)
        launch_general(meta, checks=chk, itemsize=2)
        dst[3] = dst[3] ^ 1
        launch_general(meta, checks=bad, itemsize=2)
        _accel_module(device).current_stream(device).synchronize()
        exp, sc = torch.zeros(72, dtype=torch.int16), torch.arange(64, dtype=torch.int32).to(dtype=torch.int16)
        exp[0:13], exp[20:33], exp[48:57] = sc[0:13], sc[16:29], sc[40:49]
        ok = bool(torch.equal(dst.cpu(), exp) and not chk.any().item() and bad.cpu().tolist() == [1, 0])
    except Exception as exc:
        logger.warning("[Shard P2P] Ascend NPU Triton probe unavailable on %s (%s); using torch_view", device, exc)
    _NPU_TRITON_SCATTER_OK[dev_idx] = ok
    return ok


def resolve_scatter_backend(device: torch.device, override: str | None = None) -> str:
    raw = str(override if override is not None else "auto").strip().lower()
    if raw not in ("auto", "triton", "torch_view"):
        raise ValueError(f"Unsupported scatter_backend={raw!r}")
    if raw == "auto":
        return (
            "triton"
            if (device.type == "cuda" or (device.type == "npu" and _probe_npu_triton_scatter(device)))
            else "torch_view"
        )
    return "torch_view" if (raw == "triton" and not _is_accel_device(device)) else raw


def _coalesce_contiguous_rects(
    rects: Sequence[RectOp], *, max_merged_bytes: int = 64 * 1024 * 1024
) -> tuple[RectOp, ...]:
    out: list[RectOp] = []
    for op in rects:
        tb = op.rows * op.row_bytes
        if (
            op.rows > 1
            and op.row_bytes > 0
            and op.src_offset >= 0
            and op.dst_offset >= 0
            and op.src_stride == op.dst_stride == op.row_bytes
            and tb <= max_merged_bytes
        ):
            op = RectOp(op.src_key, op.dst_key, op.src_offset, op.dst_offset, 1, tb, tb, tb, op.itemsize)
        if (
            out
            and op.rows == 1
            and op.row_bytes > 0
            and op.src_offset >= 0
            and op.dst_offset >= 0
            and out[-1].rows == 1
            and (out[-1].src_key, out[-1].dst_key, out[-1].itemsize) == (op.src_key, op.dst_key, op.itemsize)
            and out[-1].src_offset + out[-1].row_bytes == op.src_offset
            and out[-1].dst_offset + out[-1].row_bytes == op.dst_offset
            and out[-1].row_bytes + op.row_bytes <= max_merged_bytes
        ):
            mb = out[-1].row_bytes + op.row_bytes
            out[-1] = RectOp(
                out[-1].src_key,
                out[-1].dst_key,
                out[-1].src_offset,
                out[-1].dst_offset,
                1,
                mb,
                mb,
                mb,
                out[-1].itemsize,
            )
        else:
            out.append(op)
    return tuple(out)


def _safe_flat_u8(tensor: torch.Tensor, *, name: str) -> torch.Tensor:
    if not tensor.is_contiguous():
        raise RuntimeError(f"torch_view scatter requires contiguous tensor for {name!r}, got stride={tensor.stride()}")
    n = int(tensor.numel())
    if n == 0:
        return torch.empty(0, dtype=torch.uint8, device=tensor.device)
    return (
        tensor.as_strided((1,), (1,), storage_offset=tensor.storage_offset()).view(torch.uint8)
        if n == 1
        else tensor.reshape(-1).view(torch.uint8)
    )


def apply_rects_device_views(
    rects: Sequence[RectOp],
    src_tensors: Mapping[str, torch.Tensor],
    dst_tensors: Mapping[str, torch.Tensor],
    *,
    verify: bool = False,
) -> list[str]:
    src_cache, dst_cache, mismatches = {}, {}, []
    for op in rects if verify else _coalesce_contiguous_rects(rects):
        if (
            op.itemsize not in _SAFE_VIEW_DTYPE
            or op.rows <= 0
            or op.row_bytes <= 0
            or op.src_offset < 0
            or op.dst_offset < 0
        ):
            raise ValueError(f"Invalid RectOp: {op}")
        su = src_cache.setdefault(op.src_key, _safe_flat_u8(src_tensors[op.src_key], name=op.src_key))
        du = dst_cache.setdefault(op.dst_key, _safe_flat_u8(dst_tensors[op.dst_key], name=op.dst_key))
        if op.src_offset + (op.rows - 1) * op.src_stride + op.row_bytes > int(su.numel()) or op.dst_offset + (
            op.rows - 1
        ) * op.dst_stride + op.row_bytes > int(du.numel()):
            raise ValueError(f"RectOp out of bounds: {op}")
        it = op.itemsize
        bits = (
            su.storage_offset()
            | int(su.numel())
            | du.storage_offset()
            | int(du.numel())
            | op.src_offset
            | op.dst_offset
            | op.row_bytes
        )
        if op.rows > 1:
            bits |= op.src_stride | op.dst_stride
        eb = it if bits % it == 0 else 1
        sf, df = (su, du) if eb == 1 else (su.view(_SAFE_VIEW_DTYPE[it]), du.view(_SAFE_VIEW_DTYPE[it]))
        s0, d0, cols = op.src_offset // eb, op.dst_offset // eb, op.row_bytes // eb
        if op.rows == 1:
            sv, dv = sf[s0 : s0 + cols], df[d0 : d0 + cols]
        else:
            sv = sf.as_strided((op.rows, cols), (op.src_stride // eb, 1), storage_offset=sf.storage_offset() + s0)
            dv = df.as_strided((op.rows, cols), (op.dst_stride // eb, 1), storage_offset=df.storage_offset() + d0)
        if verify and not bool(torch.equal(dv, sv)):
            mismatches.append(f"{op.dst_key}@off={op.dst_offset}(rows={op.rows},row_bytes={op.row_bytes})")
        dv.copy_(sv)
    return mismatches


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


_NOTIF_STRUCT = struct.Struct("<II")  # (version: uint32, slot_id: uint32)
_DEFAULT_MAX_STATIC_RECTS = 16384  # 16384 * 7 * 8B = 917 KiB pre-allocated GPU meta
_MUX_VER_BITS = 24
_MUX_VER_MASK = (1 << _MUX_VER_BITS) - 1
_MUX_SLOT_BITS = 23
_MUX_SLOT_MASK = (1 << _MUX_SLOT_BITS) - 1
_MUX_SRC_BITS = 16
_MUX_SRC_MASK = (1 << _MUX_SRC_BITS) - 1


def make_shm_name(prefix: str, tag: str, a: int, b: int) -> str:
    return f"{prefix}{tag}_{a}_{b}"


def _tms_disable_ctx() -> AbstractContextManager:
    """Return `torch_memory_saver.disable()` only when TMS is actively
    capturing.

    SGLang allocates weights inside explicit `region()` blocks (so outside
    `region()`, `tms_get_interesting_region()` is already False), and Actor
    enters `disable_during_update()` before calling `update_weights()`. Calling
    `disable()` when already inactive triggers TMS's internal assertion;
    returning `nullcontext()` cleanly allocates outside TMS.
    """
    if "torch_memory_saver" not in os.environ.get("LD_PRELOAD", ""):
        return nullcontext()
    from torch_memory_saver import torch_memory_saver

    if not getattr(torch_memory_saver, "enabled", False):
        return nullcontext()
    impl = getattr(torch_memory_saver, "_impl", None)
    if impl is None:
        return nullcontext()
    cdll = getattr(getattr(impl, "_binary_wrapper", None), "cdll", None)
    if cdll is not None and hasattr(cdll, "tms_get_interesting_region"):
        if not cdll.tms_get_interesting_region():
            return nullcontext()
    return torch_memory_saver.disable()


def pack_notif(version: int, slot_id: int) -> bytes:
    return _NOTIF_STRUCT.pack(version & 0xFFFFFFFF, slot_id & 0xFFFFFFFF)


def unpack_notif(payload: bytes) -> tuple[int, int]:
    return _NOTIF_STRUCT.unpack(payload[:8])


def _pack_u64(version: int, slot_id: int) -> int:
    return ((version & 0xFFFFFFFF) << 32) | (slot_id & 0xFFFFFFFF)


def _unpack_u64(value: int) -> tuple[int, int]:
    return (value >> 32) & 0xFFFFFFFF, value & 0xFFFFFFFF


_ATOMIC_ACQUIRE = 2
_ATOMIC_RELEASE = 3
_UNPROBED_ATOMICS = object()
_SHM_ATOMIC_U64_OPS: tuple[Any, Any] | object | None = _UNPROBED_ATOMICS


def _probe_shm_atomic_u64_ops() -> tuple[Any, Any] | None:
    global _SHM_ATOMIC_U64_OPS
    if _SHM_ATOMIC_U64_OPS is not _UNPROBED_ATOMICS:
        return _SHM_ATOMIC_U64_OPS  # type: ignore[return-value]
    probe = ctypes.c_uint64(0)
    addr = ctypes.addressof(probe)
    for lib_name in ("libatomic.so.1", ctypes.util.find_library("atomic"), None, "libgcc_s.so.1"):
        try:
            lib = ctypes.CDLL(lib_name)
            load8, store8 = getattr(lib, "__atomic_load_8", None), getattr(lib, "__atomic_store_8", None)
            if load8 and store8:
                load8.argtypes, load8.restype = [ctypes.c_void_p, ctypes.c_int], ctypes.c_uint64
                store8.argtypes, store8.restype = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int], None
                store8(addr, 0x123456789ABCDEF0, _ATOMIC_RELEASE)
                if int(load8(addr, _ATOMIC_ACQUIRE)) == 0x123456789ABCDEF0:
                    _SHM_ATOMIC_U64_OPS = (load8, store8)
                    return _SHM_ATOMIC_U64_OPS
        except Exception:
            continue
    _SHM_ATOMIC_U64_OPS = None
    return None


class _ShmSignalBase:
    """Shared POSIX SHM lifecycle base with hardware acquire/release atomic
    `uint64` signal word publication (`__atomic_load_8`/`__atomic_store_8`)."""

    def __init__(self, name: str, *, create: bool, num_words: int) -> None:
        self.name = name
        self._owner = create
        self._closed = False
        self._words: Any = None
        self._words_addr: int = 0
        self._atomic_load: Any = None
        self._atomic_store: Any = None
        self._shm = shared_memory.SharedMemory(name=name, create=create, size=num_words * 8)
        if not create:
            try:
                from multiprocessing import resource_tracker

                resource_tracker.unregister(self._shm._name, "shared_memory")
            except Exception:
                pass
        self._words = (ctypes.c_uint64 * num_words).from_buffer(self._shm.buf)
        self._words_addr = ctypes.addressof(self._words)
        ops = _probe_shm_atomic_u64_ops()
        if ops is not None and (self._words_addr % 8 == 0):
            self._atomic_load, self._atomic_store = ops
        if create:
            for i in range(num_words):
                self._store_u64(i, 0)

    def _load_u64(self, idx: int) -> int:
        if self._atomic_load is not None:
            return int(self._atomic_load(self._words_addr + idx * 8, _ATOMIC_ACQUIRE))
        return int(self._words[idx])

    def _store_u64(self, idx: int, val: int) -> None:
        v64 = int(val) & 0xFFFFFFFFFFFFFFFF
        if self._atomic_store is not None:
            self._atomic_store(self._words_addr + idx * 8, v64, _ATOMIC_RELEASE)
        else:
            self._words[idx] = v64

    def close(self) -> None:
        if self._closed:
            return
        self._atomic_load = None
        self._atomic_store = None
        self._words_addr = 0
        self._words = None
        shm = getattr(self, "_shm", None)
        if shm is not None:
            try:
                shm.close()
            except BufferError:
                return
            except Exception:
                pass
            if self._owner:
                try:
                    shm.unlink()
                except (FileNotFoundError, OSError):
                    pass
        self._closed = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class LocalIpcSignalChannel(_ShmSignalBase):
    """Zero-socket, 32B POSIX SHM 2-slot ping-pong signal ring for same-host
    IPC pairs (`u64[0..1]` ready, `u64[2..3]` ack)."""

    def __init__(self, name: str, *, create: bool) -> None:
        super().__init__(name, create=create, num_words=4)
        self._last_ready_seen = [0, 0]
        self._last_ack_seen = [0, 0]

    def _poll_pair(self, base: int, seen: list[int]) -> list[tuple[int, int]]:
        events: list[tuple[int, int]] = []
        for p in (0, 1):
            val = self._load_u64(base + p)
            if val != 0 and val != seen[p]:
                seen[p] = val
                ver, sid_plus_one = _unpack_u64(val)
                events.append((ver, sid_plus_one - 1))
        return events

    def signal_ready(self, version: int, slot_id: int) -> None:
        self._store_u64(slot_id & 1, _pack_u64(version, slot_id + 1))

    def poll_ready(self) -> list[tuple[int, int]]:
        return self._poll_pair(0, self._last_ready_seen)

    def signal_ack(self, version: int, slot_id: int) -> None:
        self._store_u64(2 + (slot_id & 1), _pack_u64(version, slot_id + 1))

    def poll_ack(self) -> list[tuple[int, int]]:
        return self._poll_pair(2, self._last_ack_seen)


class MultiplexedIpcSignalChannel(_ShmSignalBase):
    """Lock-free, O(1)-channel-count POSIX SHM SPSC ring multiplexing all
    `src_ranks` sharing one same-host `(relay_rank, follower_rank)` GPU pair."""

    def __init__(self, name: str, *, create: bool, src_ranks: Sequence[int]) -> None:
        ordered_srcs = tuple(sorted({int(r) for r in src_ranks}))
        if not ordered_srcs:
            raise ValueError("MultiplexedIpcSignalChannel requires at least one src_rank")
        if len(ordered_srcs) > _MUX_SRC_MASK + 1:
            raise ValueError(f"Too many multiplexed src_ranks ({len(ordered_srcs)} > {_MUX_SRC_MASK + 1})")
        self.src_ranks = ordered_srcs
        self._src_to_idx: dict[int, int] = {r: i for i, r in enumerate(ordered_srcs)}
        cap_shift = (max(16, 4 * len(ordered_srcs) + 16) - 1).bit_length()
        self._cap = 1 << cap_shift
        self._cap_shift = cap_shift
        self._mask = self._cap - 1
        super().__init__(name, create=create, num_words=self._cap * 2)
        self._ready_prod = 0
        self._ready_cons = 0
        self._ack_prod = 0
        self._ack_cons = 0

    def _pack_entry(self, idx: int, src_rank: int, version: int, slot_id: int) -> int:
        phase = ((idx >> self._cap_shift) & 1) ^ 1
        return (
            (phase << 63)
            | ((self._src_to_idx[src_rank] & _MUX_SRC_MASK) << 47)
            | ((slot_id & _MUX_SLOT_MASK) << 24)
            | (version & _MUX_VER_MASK)
        )

    def _poll_ring(self, base: int, cons: int) -> tuple[list[tuple[int, int, int]], int]:
        events: list[tuple[int, int, int]] = []
        mask, cap_shift, src_ranks = self._mask, self._cap_shift, self.src_ranks
        while True:
            expected_phase = ((cons >> cap_shift) & 1) ^ 1
            word = self._load_u64(base + (cons & mask))
            if ((word >> 63) & 1) != expected_phase:
                break
            events.append(
                (src_ranks[(word >> 47) & _MUX_SRC_MASK], word & _MUX_VER_MASK, (word >> 24) & _MUX_SLOT_MASK)
            )
            cons += 1
        return events, cons

    def signal_ready(self, src_rank: int, version: int, slot_id: int) -> None:
        idx = self._ready_prod
        self._store_u64(idx & self._mask, self._pack_entry(idx, src_rank, version, slot_id))
        self._ready_prod = idx + 1

    def poll_ready(self) -> list[tuple[int, int, int]]:
        events, self._ready_cons = self._poll_ring(0, self._ready_cons)
        return events

    def signal_ack(self, src_rank: int, version: int, slot_id: int) -> None:
        idx = self._ack_prod
        self._store_u64(self._cap + (idx & self._mask), self._pack_entry(idx, src_rank, version, slot_id))
        self._ack_prod = idx + 1

    def poll_ack(self) -> list[tuple[int, int, int]]:
        events, self._ack_cons = self._poll_ring(self._cap, self._ack_cons)
        return events

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _npu_rebuild_tensor_fn():
    try:
        import torch_npu.multiprocessing.reductions as npu_reductions
    except ImportError as exc:
        raise RuntimeError("torch_npu.multiprocessing.reductions is unavailable for NPU IPC") from exc
    return getattr(npu_reductions, "rebuild_npu_tensor", None)


def export_ipc_buffer(tensor: torch.Tensor) -> dict[str, Any]:
    """Export one permanent CUDA or NPU IPC handle for a contiguous 2D staging
    buffer."""
    dev_type = tensor.device.type
    if dev_type not in ("cuda", "npu") or not tensor.is_contiguous() or tensor.ndim != 2:
        raise ValueError("Staging IPC export requires a contiguous 2D CUDA or NPU tensor")
    reduce_fn = getattr(_torch_reductions, "_reduce_tensor_original", _torch_reductions.reduce_tensor)
    rebuild, args = reduce_fn(tensor.detach())
    if dev_type == "cuda":
        valid_rebuilds = tuple(
            fn
            for fn in (
                getattr(_torch_reductions, "rebuild_cuda_tensor", None),
                getattr(_torch_reductions, "_rebuild_cuda_tensor_original", None),
            )
            if fn is not None
        )
    else:
        npu_rebuild = _npu_rebuild_tensor_fn()
        valid_rebuilds = (npu_rebuild,) if npu_rebuild is not None else ()
    if rebuild not in valid_rebuilds or len(args) != 15 or args[10]:
        raise RuntimeError(
            f"Unsupported PyTorch {dev_type.upper()} IPC reduction protocol: "
            f"rebuild={rebuild!r}, nargs={len(args)}, requires_grad={args[10] if len(args) > 10 else None}"
        )
    return {
        "device_type": dev_type,
        "storage_device": int(args[6]),
        "shape": list(args[1]),
        "stride": list(args[2]),
        "dtype": str(tensor.dtype),
        "offset": args[3],
        "storage_size": args[8],
        "storage_offset": args[9],
        "handle": base64.b64encode(args[7]).decode(),
        "ref_handle": base64.b64encode(args[11]).decode(),
        "ref_offset": args[12],
        "event": base64.b64encode(args[13]).decode(),
        "event_sync": args[14],
    }


def release_unconsumed_ipc_buffer(payload: Mapping[str, Any]) -> None:
    """Release the producer-side IPC refcount created by `export_ipc_buffer`
    ONLY when consumer delivery is confirmed impossible (pre-dispatch abort)."""
    ref_b64 = payload.get("ref_handle")
    if not ref_b64:
        return
    ref_handle = base64.b64decode(ref_b64)
    ref_offset = int(payload["ref_offset"])
    dev_type = str(payload.get("device_type", "cuda"))
    storage_device = int(payload.get("storage_device") or 0)
    attr = "_release_ipc_counter_npu" if dev_type == "npu" else "_release_ipc_counter"
    release_fn = getattr(torch.storage.TypedStorage, attr, None) or getattr(torch.UntypedStorage, attr, None)
    if release_fn is None:
        raise RuntimeError(f"torch.storage.TypedStorage.{attr} is unavailable")
    release_fn(ref_handle, ref_offset, device=storage_device)


def import_ipc_buffer(payload: Mapping[str, Any], device_index: int) -> torch.Tensor:
    """Map an Actor's permanent staging buffer directly into the consumer
    CUDA/NPU context."""
    dtype = IPC_DTYPES[payload["dtype"]]
    dev_type = str(payload.get("device_type", "cuda"))
    if dev_type == "npu":
        rebuild_fn = _npu_rebuild_tensor_fn()
        if rebuild_fn is None:
            raise RuntimeError("rebuild_npu_tensor is unavailable")
    else:
        rebuild_fn = getattr(_torch_reductions, "_rebuild_cuda_tensor_original", _torch_reductions.rebuild_cuda_tensor)
    rebuilt = rebuild_fn(
        torch.Tensor,
        tuple(payload["shape"]),
        tuple(payload["stride"]),
        payload["offset"],
        torch.storage.TypedStorage,
        dtype,
        device_index,
        base64.b64decode(payload["handle"]),
        payload["storage_size"],
        payload["storage_offset"],
        False,
        base64.b64decode(payload["ref_handle"]),
        payload["ref_offset"],
        base64.b64decode(payload["event"]),
        payload["event_sync"],
    )
    if rebuilt.numel() > 0 and rebuilt.data_ptr() == 0:
        raise RuntimeError(
            f"Imported {dev_type.upper()} IPC buffer mapped to null pointer (0x0); "
            "host driver/firmware may not support device IPC"
        )
    return rebuilt


_UCX_ENGINE_CONFIG = "RCACHE_ENABLE=n,CUDA_IPC_CACHE=n,TLS=^rc_gda"
_NCCL_TO_UCX_IB_ENV: tuple[tuple[str, str, str], ...] = (
    ("NCCL_IB_GID_INDEX", "UCX_IB_GID_INDEX", "IB_GID_INDEX"),
    ("NCCL_IB_SL", "UCX_IB_SL", "IB_SL"),
    ("NCCL_IB_TC", "UCX_IB_TRAFFIC_CLASS", "IB_TRAFFIC_CLASS"),
)


def _matches_nccl_ib_hca(hca_name: str, nccl_ib_hca: str, port: str | None = None) -> bool:
    """Evaluate standard `NCCL_IB_HCA` include/exclude filter expressions,
    honoring leading `^` negation, list-wide/per-entry `=` exact match, and
    optional `:port` suffixes."""
    spec = nccl_ib_hca.strip()
    if not spec:
        return True
    exclude = spec.startswith("^")
    if exclude:
        spec = spec[1:]
    list_exact = spec.startswith("=")
    if list_exact:
        spec = spec[1:]
    items = [tok.strip() for tok in spec.split(",") if tok.strip()]
    if not items:
        return True

    def _hit(tok: str) -> bool:
        exact = list_exact or tok.startswith("=")
        tok = tok.removeprefix("=")
        if ":" in tok:
            base, req_port = tok.split(":", 1)
        else:
            base, req_port = tok, None
        name_ok = (hca_name == base) if exact else hca_name.startswith(base)
        if not name_ok:
            return False
        return req_port is None or port is None or port == req_port

    matched = any(_hit(tok) for tok in items)
    return (not matched) if exclude else matched


def _select_gpu_affine_rdma_devices(
    device: torch.device | None,
    *,
    env: Mapping[str, str] | None = None,
    ib_root: str = "/sys/class/infiniband",
    pci_root: str = "/sys/bus/pci/devices",
) -> str | None:
    """Resolve the PCIe-nearest active RDMA HCA(s) (`<hca>:<port>`) for
    `device` via Linux sysfs PCI topology so each GPU uses its dedicated PIX-
    local NIC instead of funneling all GPUs through `mlx5_0:1`.

    Returns `None` when sysfs topology is unavailable, `UCX_NET_DEVICES` is
    explicitly configured, or all active HCAs have equal PCIe distance.
    """
    env_map = os.environ if env is None else env
    if device is None or device.type != "cuda":
        return None
    if env_map.get("UCX_NET_DEVICES", "").strip():
        return None
    if not os.path.isdir(ib_root):
        return None
    try:
        props = torch.cuda.get_device_properties(device)
        pci_domain = getattr(props, "pci_domain_id", None)
        pci_bus = getattr(props, "pci_bus_id", None)
        pci_dev = getattr(props, "pci_device_id", None)
        if pci_domain is None or pci_bus is None or pci_dev is None:
            return None
        gpu_bdf = f"{int(pci_domain):04x}:{int(pci_bus):02x}:{int(pci_dev):02x}.0"
        gpu_sysfs = os.path.join(pci_root, gpu_bdf)
        if not os.path.exists(gpu_sysfs):
            return None
        gpu_parts = os.path.realpath(gpu_sysfs).split(os.sep)
    except Exception:
        return None

    nccl_hca = env_map.get("NCCL_IB_HCA", "")
    active: list[tuple[int, str, str]] = []
    try:
        entries = sorted(os.listdir(ib_root))
    except OSError:
        return None
    for hca in entries:
        hca_dev = os.path.join(ib_root, hca, "device")
        ports_dir = os.path.join(ib_root, hca, "ports")
        if not os.path.exists(hca_dev) or not os.path.isdir(ports_dir):
            continue
        active_port: str | None = None
        try:
            for port in sorted(os.listdir(ports_dir), key=lambda p: (len(p), p)):
                if not _matches_nccl_ib_hca(hca, nccl_hca, port=port):
                    continue
                state_path = os.path.join(ports_dir, port, "state")
                try:
                    with open(state_path, encoding="utf-8") as fh:
                        if fh.read().strip().startswith("4:"):
                            active_port = port
                            break
                except OSError:
                    continue
        except OSError:
            continue
        if active_port is None:
            continue
        hca_parts = os.path.realpath(hca_dev).split(os.sep)
        depth = 0
        for gp, hp in zip(gpu_parts, hca_parts, strict=False):
            if gp != hp:
                break
            depth += 1
        active.append((depth, hca, active_port))

    if len(active) <= 1:
        return None
    max_depth = max(d for d, _, _ in active)
    # Require a shared PCIe root bridge/switch ancestor beyond `/sys/devices` (depth >= 4)
    # and a strictly closer subset than the full host HCA set.
    if max_depth < 4:
        return None
    best = [(hca, port) for d, hca, port in active if d == max_depth]
    if not best or len(best) >= len(active):
        return None
    # NIXL's UCX plugin splits `engine_config` on `,`, so a comma-joined
    # `NET_DEVICES=a:1,b:1` silently drops every HCA after the first. Pick a
    # single deterministic sibling HCA per GPU index to avoid truncation and
    # spread same-bridge GPUs across equal-distance HCAs.
    hca, port = best[(device.index or 0) % len(best)]
    return f"{hca}:{port}"


def build_ucx_engine_config(
    device: torch.device | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Build scoped NIXL UCX `engine_config` string without mutating
    `os.environ`.

    - Always sets `RCACHE_ENABLE=n,CUDA_IPC_CACHE=n,TLS=^rc_gda`.
    - Inherits cluster RoCEv2/IB lossless QoS settings (`NCCL_IB_GID_INDEX`,
      `NCCL_IB_SL`, `NCCL_IB_TC`) when the corresponding `UCX_IB_*` variable is
      not explicitly set.
    - Binds each CUDA device to its PCIe-nearest active RDMA HCA (`NET_DEVICES`)
      when multi-NIC sysfs topology is available and `UCX_NET_DEVICES` is unset.
    """
    env_map = os.environ if env is None else env
    parts = [_UCX_ENGINE_CONFIG]
    for nccl_key, ucx_key, cfg_key in _NCCL_TO_UCX_IB_ENV:
        if env_map.get(ucx_key, "").strip():
            continue
        val = env_map.get(nccl_key, "").strip()
        if val:
            parts.append(f"{cfg_key}={val}")
    net_devs = _select_gpu_affine_rdma_devices(device, env=env_map)
    if net_devs:
        parts.append(f"NET_DEVICES={net_devs}")
    return ",".join(parts)


def _has_active_efa(ib_root: str = "/sys/class/infiniband") -> bool:
    """EFA is exposed under infiniband but requires the libfabric provider."""
    from pathlib import Path

    for port in Path(ib_root).glob("*/ports/*/state"):
        try:
            driver = (port.parents[2] / "device" / "driver").resolve().name
            if driver == "efa" and port.read_text().strip().startswith("4:"):
                return True
        except OSError:
            continue
    return False


def create_nixl_agent(name_prefix: str, *, device: torch.device | None = None) -> Any:
    """Instantiate a NIXL agent with scoped backend config (no `os.environ`
    mutation).

    Passes scoped ``engine_config`` (disabling rcache/cuda-ipc-cache/rc_gda,
    inheriting cluster ``NCCL_IB_*`` RoCEv2 QoS when ``UCX_IB_*`` is unset, and
    binding to the GPU's PCIe-nearest RDMA HCA when available) so other modules
    in Actor/Rollout are untouched and explicit ``UCX_*`` overrides still win.
    """
    from nixl._api import nixl_agent, nixl_agent_config, nixl_thread_sync_t

    agent = nixl_agent(
        f"{name_prefix}-{uuid.uuid4().hex[:10]}",
        nixl_agent_config(backends=[], sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_STRICT),
    )
    plugins = agent.get_plugin_list()
    # UCX cannot connect to AWS EFA devices selected by PCIe affinity.
    # Respect explicit device selection on mixed-fabric hosts.
    use_efa = (
        "LIBFABRIC" in plugins
        and not os.environ.get("UCX_NET_DEVICES", "").strip()
        and not os.environ.get("NCCL_IB_HCA", "").strip()
        and _has_active_efa()
    )
    if use_efa:
        agent.create_backend("LIBFABRIC", {})
        if "UCX" not in plugins:
            return agent
        # Keep a common transport with UCX-only peers. Do not pin UCX to
        # an EFA device picked by the RDMA affinity heuristic.
        device = None
    if "UCX" not in plugins:
        raise RuntimeError("NIXL UCX backend is required for Shard P2P")
    agent.create_backend("UCX", {"engine_config": build_ucx_engine_config(device)})
    return agent


def remap_remote_packs_to_live_params(slot: TransferSlot) -> tuple[RectOp, ...]:
    """Remap `slot.remote_packs` from `h2d_buf` offsets directly to live GPU
    source parameter names and byte offsets using O(R log S) binary search."""
    if not slot.remote_packs:
        return ()
    slices = sorted(slot.source_chunk.param_slices, key=lambda item: item[2])
    starts = [item[2] for item in slices]
    remapped: list[RectOp] = []
    for op in slot.remote_packs:
        idx = bisect.bisect_right(starts, op.src_offset) - 1
        if idx < 0:
            raise RuntimeError(f"Could not map live GPU slice for {op}")
        pname, poff, boff, nbytes = slices[idx]
        op_span = (op.rows - 1) * op.src_stride + op.row_bytes
        if not (boff <= op.src_offset and op.src_offset + op_span <= boff + nbytes):
            raise RuntimeError(
                f"Live GPU rect exceeds source slice bounds: op={op}, slice=({pname}, {poff}, {boff}, {nbytes})"
            )
        remapped.append(
            RectOp(
                src_key=pname,
                dst_key="tx_buf",
                src_offset=poff + (op.src_offset - boff),
                dst_offset=op.dst_offset,
                rows=op.rows,
                row_bytes=op.row_bytes,
                src_stride=op.src_stride,
                dst_stride=op.dst_stride,
                itemsize=op.itemsize,
            )
        )
    return tuple(remapped)


def _validate_rect_alignment(op: RectOp) -> int:
    it = op.itemsize
    if (
        it <= 0
        or op.rows <= 0
        or op.row_bytes <= 0
        or op.src_offset < 0
        or op.dst_offset < 0
        or (op.row_bytes | op.src_offset | op.dst_offset | op.src_stride | op.dst_stride) % it != 0
    ):
        raise ValueError(f"Invalid/misaligned RectOp for itemsize={it}: {op}")
    return it


def _group_rects(
    rects: Sequence[RectOp], src_ptrs: Mapping[str, int], dst_ptrs: Mapping[str, int], *, general: bool
) -> dict[Any, torch.Tensor]:
    grouped: dict[Any, list[list[int]]] = defaultdict(list)
    for op in rects:
        it = _validate_rect_alignment(op)
        cols, sp, dp, so, do, ss, ds = (
            op.row_bytes // it,
            src_ptrs[op.src_key],
            dst_ptrs[op.dst_key],
            op.src_offset // it,
            op.dst_offset // it,
            op.src_stride // it,
            op.dst_stride // it,
        )
        if general:
            grouped[it].append([sp, dp, so, do, op.rows, cols, ss, ds])
        else:
            grouped[(op.rows * cols, cols, it)].append([sp, dp, so, do, cols, ss, ds])
    return {k: torch.tensor(rows, dtype=torch.int64, device="cpu") for k, rows in grouped.items()}


def group_rects_cpu(
    rects: Sequence[RectOp], src_ptrs: Mapping[str, int], dst_ptrs: Mapping[str, int]
) -> dict[tuple[int, int, int], torch.Tensor]:
    return _group_rects(rects, src_ptrs, dst_ptrs, general=False)


def group_rects_cpu_general(
    rects: Sequence[RectOp], src_ptrs: Mapping[str, int], dst_ptrs: Mapping[str, int]
) -> dict[int, torch.Tensor]:
    return _group_rects(rects, src_ptrs, dst_ptrs, general=True)


def launch_device_meta_slices(
    dev_slices: Sequence[tuple[Any, ...]], *, device: torch.device, stream: Any | None = None
) -> int:
    from .rectangle_kernel import launch, launch_general

    if not dev_slices:
        return 0
    dev_mod = _accel_module(device) if _is_accel_device(device) else None
    with dev_mod.stream(stream) if (stream is not None and dev_mod is not None) else nullcontext():
        if device.type == "npu":
            for meta_slice, itemsize in dev_slices:
                launch_general(meta_slice, itemsize=itemsize)
        else:
            for meta_slice, elements, columns, itemsize in dev_slices:
                launch(meta_slice, elements, columns, itemsize=itemsize)
    return len(dev_slices)


def launch_static_rects(
    cpu_groups: Mapping[tuple[int, int, int], torch.Tensor],
    static_meta: torch.Tensor,
    stream: Any | None = None,
    *,
    verify: bool = False,
    grouped_ops: Mapping[tuple[int, int, int], Sequence[RectOp]] | None = None,
    pinned_meta_ring: _PinnedMetaRing | None = None,
    launch_count_out: list[int] | None = None,
) -> list[str]:
    from .rectangle_kernel import check_slots_per_rect, launch

    max_rows, mismatches = static_meta.shape[0], []
    dev_mod = _accel_module(static_meta.device) if _is_accel_device(static_meta.device) else None
    with dev_mod.stream(stream) if (stream is not None and dev_mod is not None) else nullcontext():
        if not verify and pinned_meta_ring is not None and dev_mod is not None and cpu_groups:
            total_rects = sum(int(t.shape[0]) for t in cpu_groups.values())
            if 0 < total_rects <= max_rows:
                cur_stream = stream if stream is not None else dev_mod.current_stream(static_meta.device)
                pbuf, done_ev = pinned_meta_ring.acquire(total_rects, cols=7)
                slices, cursor = [], 0
                for (elems, cols, it), desc in cpu_groups.items():
                    cnt = int(desc.shape[0])
                    if cnt > 0:
                        pbuf[cursor : cursor + cnt].copy_(desc)
                        slices.append((cursor, cnt, elems, cols, it))
                        cursor += cnt
                if cursor > 0:
                    static_meta[:cursor].copy_(pbuf[:cursor], non_blocking=True)
                    done_ev.record(cur_stream)
                    for off, cnt, elems, cols, it in slices:
                        launch(static_meta[off : off + cnt], elems, cols, itemsize=it)
                        if launch_count_out is not None:
                            launch_count_out[0] += 1
                return mismatches

        for key, cpu_desc in cpu_groups.items():
            elems, cols, it = key
            total, tpr = cpu_desc.shape[0], check_slots_per_rect(static_meta.device, elems)
            for start in range(0, total, max_rows):
                cnt = min(max_rows, total - start)
                view = static_meta[:cnt]
                view.copy_(cpu_desc[start : start + cnt], non_blocking=False)
                if not verify:
                    launch(view, elems, cols, itemsize=it)
                else:
                    checks = torch.ones((cnt, tpr), dtype=torch.int32, device=static_meta.device)
                    launch(view, elems, cols, checks=checks.reshape(-1), itemsize=it)
                    if checks.any().item():
                        ops = grouped_ops.get(key) if grouped_ops is not None else None
                        for idx in checks.any(dim=1).nonzero(as_tuple=False).flatten().tolist()[:10]:
                            if ops is not None and start + idx < len(ops):
                                op = ops[start + idx]
                                mismatches.append(
                                    f"{op.dst_key}@off={op.dst_offset}(rows={op.rows},row_bytes={op.row_bytes})"
                                )
                            else:
                                mismatches.append(f"rect[{key}][{start + idx}]")
                if launch_count_out is not None:
                    launch_count_out[0] += 1
    return mismatches


class _PinnedRing:
    def __init__(self, elem_count: int, dtype: torch.dtype, *, slots: int, device: torch.device | None) -> None:
        self._slots, self._cursor = max(2, int(slots)), 0
        dev = device if device is not None else torch.device("cuda")
        ops = _device_ops(dev)
        self._bufs = [_alloc_cpu_staging(elem_count, dtype, dev) for _ in range(self._slots)]
        self._events, self._used = [ops.Event() for _ in range(self._slots)], [False] * self._slots

    def _next_slot(self) -> int:
        idx = self._cursor
        self._cursor = (idx + 1) % self._slots
        if self._used[idx]:
            self._events[idx].synchronize()
        return idx


class _PinnedMetaRing(_PinnedRing):
    def __init__(self, max_rows: int, *, slots: int = 8, cols: int = 8, device: torch.device | None = None) -> None:
        self._max_rows, self._cols = max_rows, max(7, int(cols))
        super().__init__(max_rows * self._cols, torch.int64, slots=slots, device=device)

    def acquire(self, rows: int, *, cols: int = 7) -> tuple[torch.Tensor, Any]:
        req_rows, req_cols = int(rows), int(cols)
        if not (0 <= req_rows <= self._max_rows and 0 < req_cols <= self._cols):
            raise ValueError(f"Invalid meta acquire rows={req_rows}, cols={req_cols}")
        idx = self._next_slot()
        self._used[idx] = True
        return self._bufs[idx][: req_rows * req_cols].view(req_rows, req_cols), self._events[idx]


class _PinnedH2DRing(_PinnedRing):
    def __init__(
        self, chunk_bytes: int = 32 * 1024 * 1024, *, slots: int = 6, device: torch.device | None = None
    ) -> None:
        self._chunk_bytes = max(1024 * 1024, int(chunk_bytes))
        super().__init__(self._chunk_bytes, torch.uint8, slots=slots, device=device)

    def copy_cpu_u8_to_gpu(self, src_u8: torch.Tensor, dst_gpu_u8: torch.Tensor, stream: Any) -> None:
        if src_u8.numel() == 0:
            return
        if src_u8.is_pinned():
            dst_gpu_u8[: int(src_u8.numel())].copy_(src_u8, non_blocking=True)
            return
        batch = self.begin_run(dst_gpu_u8, stream)
        batch.stage_u8(0, src_u8)
        batch.flush()

    def begin_run(self, dst_gpu_u8: torch.Tensor, stream: Any) -> _PinnedH2DBatch:
        return _PinnedH2DBatch(self, dst_gpu_u8, stream)


class _PinnedH2DBatch:
    def __init__(self, ring: _PinnedH2DRing, dst_gpu_u8: torch.Tensor, stream: Any) -> None:
        self._ring, self._dst, self._stream = ring, dst_gpu_u8, stream
        self._non_blocking = _is_accel_device(dst_gpu_u8.device)
        self._cur_idx: int | None = None
        self._run_dst_off = self._run_len = 0

    def _prepare(self, dst_pos: int, align: int = 1) -> int:
        cmax = self._ring._chunk_bytes
        if self._cur_idx is not None and (
            dst_pos != self._run_dst_off + self._run_len or self._run_len % align != 0 or cmax - self._run_len < align
        ):
            self.flush()
        if self._cur_idx is None:
            self._cur_idx, self._run_dst_off, self._run_len = self._ring._next_slot(), dst_pos, 0
        return self._cur_idx

    def flush(self) -> None:
        idx = self._cur_idx
        if idx is not None and self._run_len > 0:
            n, d0 = self._run_len, self._run_dst_off
            self._dst[d0 : d0 + n].copy_(self._ring._bufs[idx][:n], non_blocking=self._non_blocking)
            self._ring._events[idx].record(self._stream)
            self._ring._used[idx] = True
        self._cur_idx, self._run_len = None, 0

    def stage_u8(self, buf_off: int, src_u8: torch.Tensor) -> None:
        total, cmax, off = int(src_u8.numel()), self._ring._chunk_bytes, 0
        while off < total:
            idx = self._prepare(buf_off + off)
            take = min(cmax - self._run_len, total - off)
            self._ring._bufs[idx][self._run_len : self._run_len + take].copy_(src_u8[off : off + take])
            self._run_len += take
            off += take
            if self._run_len >= cmax:
                self.flush()

    def stage_cast(self, buf_off: int, src_typed_1d: torch.Tensor, wire_dtype: torch.dtype) -> None:
        total_elems, we, cmax, eoff = int(src_typed_1d.numel()), wire_dtype.itemsize, self._ring._chunk_bytes, 0
        while eoff < total_elems:
            idx = self._prepare(buf_off + eoff * we, align=we)
            take_e = min((cmax - self._run_len) // we, total_elems - eoff)
            tb = take_e * we
            self._ring._bufs[idx][self._run_len : self._run_len + tb].view(wire_dtype).copy_(
                src_typed_1d[eoff : eoff + take_e]
            )
            self._run_len += tb
            eoff += take_e
            if cmax - self._run_len < we:
                self.flush()


def apply_rects_cpu(
    rects: Sequence[RectOp],
    src_tensors: Mapping[str, torch.Tensor],
    dst_tensors: Mapping[str, torch.Tensor],
) -> None:
    """Pure-CPU reference implementation of `RectOp` copies (used in CPU unit
    tests)."""
    for op in rects:
        src_u8 = src_tensors[op.src_key].contiguous().reshape(-1).view(torch.uint8)
        dst_u8 = dst_tensors[op.dst_key].contiguous().reshape(-1).view(torch.uint8)
        for row in range(op.rows):
            s0 = op.src_offset + row * op.src_stride
            d0 = op.dst_offset + row * op.dst_stride
            dst_u8[d0 : d0 + op.row_bytes].copy_(src_u8[s0 : s0 + op.row_bytes])


DEFAULT_MAX_INFLIGHT_RDMA_WRITES = 8
DEFAULT_MAX_INFLIGHT_HIXL_WRITES = 64


def _resolve_max_inflight_writes(max_inflight_writes: int | None, *, transport_kind: str | None = None) -> int:
    if max_inflight_writes is not None:
        val = int(max_inflight_writes)
        if val < 0:
            raise ValueError(f"max_inflight_writes must be >= 0, got {val}")
        return val
    return DEFAULT_MAX_INFLIGHT_HIXL_WRITES if transport_kind == "hixl" else DEFAULT_MAX_INFLIGHT_RDMA_WRITES


def _free_hixl_storage(ptr: int, device: torch.device) -> None:
    import acl

    with torch.npu.device(device):
        status = acl.rt.free(ptr)
    if status:
        logger.error("HIXL staging aclrtFree failed on %s with status %s", device, status)


def _alloc_hixl_huge_pages(shape: tuple[int, int], device: torch.device) -> torch.Tensor:
    """Use ordinary HCCS pages for TX/RX only. Do not change the process-wide NPU allocator."""
    import acl
    import torch_npu

    rows, width = shape
    size = rows * width
    # aclrtMemMallocPolicy in acl_rt.h. PyACL takes the numeric value.
    acl_mem_malloc_huge_only = 1
    with torch.npu.device(device):
        # ACL and HCCL cannot reuse PyTorch's idle blocks from the native verification pass.
        # Return them once when each persistent staging buffer is created.
        torch.npu.empty_cache()
        ptr, status = acl.rt.malloc(size, acl_mem_malloc_huge_only)
        if status:
            raise RuntimeError(f"HIXL could not allocate {size} bytes of huge pages on {device}: status={status}")
        try:
            storage = torch_npu._C._construct_storage_from_data_pointer(ptr, device, size)
        except BaseException:
            _free_hixl_storage(ptr, device)
            raise
        # The storage is non-owning. Keep the allocation alive through slot views, including quarantine.
        weakref.finalize(storage, _free_hixl_storage, ptr, device).atexit = False
        meta = {
            "device": device,
            "dtype": torch.uint8,
            "size": shape,
            "stride": (width, 1),
            "storage_offset": 0,
            "nbytes": size,
            "data_ptr": ptr,
        }
        return torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(meta, storage)


class StagingPool:
    """Persistent bounded double-buffered GPU/NPU staging memory for one Actor
    or Rollout rank (allocated ONCE inside `torch_memory_saver.disable()`)."""

    def __init__(
        self,
        device: torch.device,
        *,
        slot_bytes: int = DEFAULT_SLOT_BYTES,
        allocate_h2d: bool = False,
        allocate_tx: bool = False,
        allocate_rx: bool = False,
        allocate_static_meta: bool = False,
        max_static_rects: int = _DEFAULT_MAX_STATIC_RECTS,
        agent_prefix: str = "relax-sp2p",
        transport_kind: str | None = None,
    ) -> None:
        self.device = device
        self.slot_bytes = slot_bytes
        self._max_static_rects = max_static_rects
        self._agent_prefix = agent_prefix
        self.transport_kind = resolve_transport_kind(device, transport_kind)
        self.h2d_buf: torch.Tensor | None = None
        self._tx_storage: torch.Tensor | None = None
        self._rx_storage: torch.Tensor | None = None
        self.static_meta: torch.Tensor | None = None
        self.pinned_meta_ring: _PinnedMetaRing | None = None
        self._pinned_h2d_ring: _PinnedH2DRing | None = None
        self._quant_scratch_u8: torch.Tensor | None = None
        self.transport: NixlUcxTransport | HixlTransport | None = None
        self.tx_bufs: list[torch.Tensor] = []
        self.rx_bufs: list[torch.Tensor] = []
        self._vmm_mem_pools: list[Any] = []
        self._pool_poisoned = False
        self.imported_ipc_bufs: dict[int, torch.Tensor] = {}
        self.imported_relay_ipc_bufs: dict[int, torch.Tensor] = {}
        self._live_pack_cache: dict[int, tuple[RectOp, ...]] = {}
        self._device_meta_cache: dict[int, list[Any]] = {}
        if allocate_static_meta or allocate_h2d or allocate_tx or allocate_rx:
            with _tms_disable_ctx():
                self._ensure_static_meta()
        if allocate_h2d:
            self.ensure_h2d_allocated()
        if allocate_tx:
            self.ensure_tx_allocated(agent_prefix=agent_prefix)
        if allocate_rx:
            self.ensure_rx_allocated(agent_prefix=agent_prefix)

    @property
    def _peer_names(self) -> dict[int, str]:
        return self.transport._peer_names if self.transport is not None else {}

    def _alloc_transport_storage(self, shape: tuple[int, int]) -> torch.Tensor:
        if self.transport_kind == "hixl" and self.device.type == "npu" and hixl_fabric_mem_disabled():
            return _alloc_hixl_huge_pages(shape, self.device)
        if self.transport_kind == "hixl" and self.device.type == "npu" and resolve_hixl_fabric_mem(self.device):
            prev_conf = os.environ.get("PYTORCH_NPU_ALLOC_CONF", "").strip()
            conf_tokens = [tok.strip() for tok in prev_conf.split(",") if tok.strip()]
            has_exp = any(tok.split(":", 1)[0].strip() == "expandable_segments" for tok in conf_tokens)
            restore_conf = (
                prev_conf
                if has_exp
                else (f"{prev_conf},expandable_segments:False" if prev_conf else "expandable_segments:False")
            )
            mem_pool = torch.npu.MemPool()
            torch.npu.memory._set_allocator_settings("expandable_segments:True")
            try:
                with torch.npu.use_mem_pool(mem_pool):
                    buf = torch.empty(shape, dtype=torch.uint8, device=self.device)
            finally:
                torch.npu.memory._set_allocator_settings(restore_conf)
            self._vmm_mem_pools.append(mem_pool)
            return buf
        return torch.empty(shape, dtype=torch.uint8, device=self.device)

    def _maybe_init_transport(self, prefix: str) -> None:
        if self.transport is not None:
            return
        if self.transport_kind == "nixl" and self.device.type == "cuda":
            self.transport = NixlUcxTransport(self.device, agent_prefix=prefix)
        elif self.transport_kind == "hixl" and self.device.type == "npu":
            self.transport = HixlTransport(self.device)

    def _quarantine_buffers(self) -> tuple[torch.Tensor, ...]:
        return tuple(
            t
            for t in (self.h2d_buf, self._tx_storage, self._rx_storage, *self.tx_bufs, *self.rx_bufs)
            if t is not None
        )

    @property
    def poisoned(self) -> bool:
        return bool(self._pool_poisoned or (self.transport is not None and self.transport.poisoned))

    @property
    def agent(self) -> Any:
        return self.transport.agent if isinstance(self.transport, NixlUcxTransport) else None

    @agent.setter
    def agent(self, value: Any) -> None:
        if value is None:
            if isinstance(self.transport, NixlUcxTransport):
                self.transport = None
        else:
            self.transport = NixlUcxTransport(self.device, agent=value)

    def _ensure_static_meta(self) -> None:
        if _is_accel_device(self.device):
            _accel_module(self.device).set_device(self.device)
            if self.static_meta is None:
                self.static_meta = torch.empty((2, self._max_static_rects, 7), dtype=torch.int64, device=self.device)
                self.pinned_meta_ring = _PinnedMetaRing(self._max_static_rects, device=self.device)

    def ensure_h2d_allocated(self) -> torch.Tensor:
        if self.h2d_buf is None:
            with _tms_disable_ctx():
                self._ensure_static_meta()
                self.h2d_buf = torch.empty((2, self.slot_bytes), dtype=torch.uint8, device=self.device)
        return self.h2d_buf

    def _alloc_and_register(
        self, *, is_tx: bool, agent_prefix: str | None = None, transport_kind: str | None = None
    ) -> None:
        if transport_kind is not None:
            self.transport_kind = resolve_transport_kind(self.device, transport_kind)
        if self.tx_bufs if is_tx else self.rx_bufs:
            return
        with _tms_disable_ctx():
            self._ensure_static_meta()
            storage = self._alloc_transport_storage((2, self.slot_bytes))
            bufs = [storage[0], storage[1]]
            self._maybe_init_transport(agent_prefix or self._agent_prefix)
            registered: list[Any] = []
            if self.transport is not None:
                try:
                    for b in bufs:
                        registered.append(self.transport.register_buffer(b))
                except Exception as exc:
                    for reg in reversed(registered):
                        if not self.transport.deregister_buffer(reg, quarantine_buffers=(storage,)):
                            self.poison(f"Failed to roll back partial buffer registration after {exc}")
                    raise
            if is_tx:
                self._tx_storage, self.tx_bufs = storage, bufs
            else:
                self._rx_storage, self.rx_bufs = storage, bufs

    def ensure_tx_allocated(self, *, agent_prefix: str | None = None, transport_kind: str | None = None) -> None:
        self._alloc_and_register(is_tx=True, agent_prefix=agent_prefix, transport_kind=transport_kind)

    def ensure_rx_allocated(self, *, agent_prefix: str | None = None, transport_kind: str | None = None) -> None:
        self._alloc_and_register(is_tx=False, agent_prefix=agent_prefix, transport_kind=transport_kind)

    def endpoint_metadata(self) -> dict[str, Any]:
        meta_b64 = self.transport.local_metadata_b64() if self.transport is not None else ""
        agent_name = self.transport.agent_name if self.transport is not None else ""
        return {
            "transport": self.transport_kind,
            "slot_bytes": self.slot_bytes,
            "device_index": self.device.index if _is_accel_device(self.device) else -1,
            "rx_ptrs": [b.data_ptr() for b in self.rx_bufs],
            "agent_metadata": meta_b64,
            "agent_name": agent_name,
        }

    def export_h2d_ipc(self) -> dict[str, Any]:
        if self.h2d_buf is None:
            raise RuntimeError("StagingPool has no h2d_buf to export")
        return export_ipc_buffer(self.h2d_buf)

    def export_rx_ipc(self) -> dict[str, Any]:
        if self._rx_storage is None:
            raise RuntimeError("StagingPool has no rx_buf storage to export")
        return export_ipc_buffer(self._rx_storage)

    def _import_ipc(self, bufs: dict[int, torch.Tensor], peer_rank: int, payload: Mapping[str, Any]) -> None:
        if not _is_accel_device(self.device):
            raise RuntimeError("Device IPC import requires a CUDA or NPU StagingPool")
        prev = bufs.get(peer_rank)
        with _tms_disable_ctx():
            _accel_module(self.device).set_device(self.device)
            bufs[peer_rank] = import_ipc_buffer(payload, self.device.index)
        del prev

    def import_source_ipc(self, src_rank: int, payload: Mapping[str, Any]) -> None:
        self._import_ipc(self.imported_ipc_bufs, src_rank, payload)

    def release_source_ipc(self, src_rank: int) -> None:
        self.imported_ipc_bufs.pop(src_rank, None)

    def import_relay_ipc(self, relay_rank: int, payload: Mapping[str, Any]) -> None:
        self._import_ipc(self.imported_relay_ipc_bufs, relay_rank, payload)

    def release_relay_ipc(self, relay_rank: int) -> None:
        self.imported_relay_ipc_bufs.pop(relay_rank, None)

    def sync_peers(
        self, desired_peers: Mapping[int, Mapping[str, Any]], *, peer_order: Sequence[int] | None = None
    ) -> None:
        if self.transport is not None:
            self.transport.sync_peers(
                desired_peers, peer_order=peer_order, quarantine_buffers=self._quarantine_buffers()
            )

    def connect_peer(self, peer_rank: int, meta: Mapping[str, Any]) -> None:
        if self.transport is not None:
            self.transport.connect_peer(peer_rank, meta, quarantine_buffers=self._quarantine_buffers())

    def disconnect_peer(self, peer_rank: int) -> None:
        if self.transport is not None:
            self.transport.disconnect_peer(peer_rank, quarantine_buffers=self._quarantine_buffers())

    def post_rdma_write(
        self, dst_rank: int, ping: int, tx_offset: int, rx_offset: int, nbytes: int, *, version: int, slot_id: int
    ) -> tuple[Any, bool]:
        if self.transport is None:
            raise RuntimeError("Transport not initialized on StagingPool")
        return self.transport.post_write(
            dst_rank, ping, self.tx_bufs[ping].data_ptr(), tx_offset, rx_offset, nbytes, pack_notif(version, slot_id)
        )

    def get_live_remote_packs(self, slot: TransferSlot) -> tuple[RectOp, ...]:
        cached = self._live_pack_cache.get(id(slot))
        if cached is None:
            cached = remap_remote_packs_to_live_params(slot)
            self._live_pack_cache[id(slot)] = cached
        return cached

    def ensure_pinned_h2d_ring(self) -> _PinnedH2DRing | None:
        if not _is_accel_device(self.device):
            return None
        if self._pinned_h2d_ring is None:
            with _tms_disable_ctx():
                self._pinned_h2d_ring = _PinnedH2DRing(device=self.device)
        return self._pinned_h2d_ring

    def ensure_quant_scratch(self, min_bytes: int) -> torch.Tensor:
        if self._quant_scratch_u8 is None or int(self._quant_scratch_u8.numel()) < min_bytes:
            alloc_bytes = max(32 * 1024 * 1024, ((min_bytes + 4095) // 4096) * 4096)
            if _is_accel_device(self.device):
                _accel_module(self.device).set_device(self.device)
            self._quant_scratch_u8 = torch.empty(alloc_bytes, dtype=torch.uint8, device=self.device)
        return self._quant_scratch_u8

    def release_quant_scratch(self) -> None:
        self._quant_scratch_u8 = None

    def clear_live_pack_cache(self) -> None:
        self._live_pack_cache.clear()
        self._device_meta_cache.clear()

    def _get_device_meta(
        self, rects: Sequence[RectOp], src_ptrs: Mapping[str, int], dst_ptrs: Mapping[str, int], *, stream: Any
    ) -> tuple[list[tuple[Any, ...]], bool]:
        dev_mod = _accel_module(self.device)
        cur_stream = stream if stream is not None else dev_mod.current_stream(self.device)
        entry = self._device_meta_cache.get(id(rects))
        if entry is not None and entry[0] is rects:
            _, src_keys, dst_keys, cached_sig, dev_slices, upload_ev = entry
            if (tuple(src_ptrs[k] for k in src_keys), tuple(dst_ptrs[k] for k in dst_keys)) == cached_sig:
                if upload_ev is not None:
                    if upload_ev.query():
                        entry[5] = None
                    else:
                        cur_stream.wait_event(upload_ev)
                return dev_slices, True
        eff = _coalesce_contiguous_rects(rects)
        src_keys = tuple(dict.fromkeys(op.src_key for op in eff))
        dst_keys = tuple(dict.fromkeys(op.dst_key for op in eff))
        is_npu = self.device.type == "npu"
        cols = 8 if is_npu else 7
        items = (
            [((it,), t) for it, t in group_rects_cpu_general(eff, src_ptrs, dst_ptrs).items() if t.shape[0] > 0]
            if is_npu
            else [(k, t) for k, t in group_rects_cpu(eff, src_ptrs, dst_ptrs).items() if t.shape[0] > 0]
        )
        total_rows = sum(int(t.shape[0]) for _, t in items)
        dev_slices: list[tuple[Any, ...]] = []
        upload_ev: Any = None
        if total_rows > 0:
            with _tms_disable_ctx(), dev_mod.stream(cur_stream):
                dev_mod.set_device(self.device)
                dev_slab = torch.empty((total_rows, cols), dtype=torch.int64, device=self.device)
                if (
                    self.pinned_meta_ring is not None
                    and total_rows <= self.pinned_meta_ring._max_rows
                    and cols <= self.pinned_meta_ring._cols
                ):
                    pbuf, done_ev = self.pinned_meta_ring.acquire(total_rows, cols=cols)
                    cursor = 0
                    for key_t, desc in items:
                        cnt = int(desc.shape[0])
                        pbuf[cursor : cursor + cnt].copy_(desc)
                        dev_slices.append((dev_slab[cursor : cursor + cnt], *key_t))
                        cursor += cnt
                    dev_slab.copy_(pbuf, non_blocking=True)
                    done_ev.record(cur_stream)
                    upload_ev = dev_mod.Event()
                    upload_ev.record(cur_stream)
                else:
                    cursor = 0
                    for key_t, desc in items:
                        cnt = int(desc.shape[0])
                        sl = dev_slab[cursor : cursor + cnt]
                        sl.copy_(desc, non_blocking=False)
                        dev_slices.append((sl, *key_t))
                        cursor += cnt
        cur_sig = (tuple(src_ptrs[k] for k in src_keys), tuple(dst_ptrs[k] for k in dst_keys))
        self._device_meta_cache[id(rects)] = [rects, src_keys, dst_keys, cur_sig, dev_slices, upload_ev]
        return dev_slices, False

    def dispatch_rects(
        self,
        rects: Sequence[RectOp],
        src_map: Mapping[str, torch.Tensor],
        dst_map: Mapping[str, torch.Tensor],
        *,
        src_ptrs: Mapping[str, int],
        dst_ptrs: Mapping[str, int],
        ping: int,
        stream: Any,
        scatter_backend: str,
        verify: bool = False,
        use_device_meta: bool = True,
        grouped_ops: Mapping[tuple[int, int, int], Sequence[RectOp]] | None = None,
        stats: dict[str, int] | None = None,
    ) -> list[str]:
        if not rects:
            return []
        if not _is_accel_device(self.device) or scatter_backend == "torch_view":
            return apply_rects_device_views(rects, src_map, dst_map, verify=verify)
        if not verify and use_device_meta:
            dev_slices, hit = self._get_device_meta(rects, src_ptrs, dst_ptrs, stream=stream)
            if stats is not None:
                k = "meta_hits" if hit else "meta_misses"
                stats[k] = stats.get(k, 0) + 1
            launch_device_meta_slices(dev_slices, device=self.device, stream=stream)
            return []
        groups = group_rects_cpu(rects, src_ptrs, dst_ptrs)
        return launch_static_rects(
            groups,
            self.static_meta[ping],
            stream=stream,
            verify=verify,
            grouped_ops=grouped_ops,
            pinned_meta_ring=self.pinned_meta_ring,
        )

    def poison(self, reason: str) -> None:
        self._pool_poisoned = True
        qbufs = self._quarantine_buffers()
        if self.transport is not None:
            self.transport.poison(reason, quarantine_buffers=qbufs)
        elif qbufs:
            _QUARANTINED_RESOURCES.append((self, qbufs))

    def close(self) -> None:
        self.clear_live_pack_cache()
        self._pinned_h2d_ring = self.pinned_meta_ring = self._quant_scratch_u8 = None
        self.imported_ipc_bufs.clear()
        self.imported_relay_ipc_bufs.clear()
        if self.transport is not None:
            self.transport.close(quarantine_buffers=self._quarantine_buffers())
        if not self.poisoned:
            self.tx_bufs.clear()
            self.rx_bufs.clear()
            self._tx_storage = self._rx_storage = None
            self._vmm_mem_pools.clear()


class _BoundedQuantCache:
    """Per-stream LRU cache of online-quantized `(weight, scale)` pairs bounded
    by a byte budget so split matrices / separated w+s slots quantize once
    without accumulating unbounded VRAM across layers or waves."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self._items: collections.OrderedDict[
            tuple[int, str, str, str], tuple[tuple[torch.Tensor, torch.Tensor], int]
        ] = collections.OrderedDict()
        self._cur_bytes = 0

    def __contains__(self, key: tuple[int, str, str, str]) -> bool:
        return key in self._items

    def get(self, key: tuple[int, str, str, str]) -> tuple[torch.Tensor, torch.Tensor] | None:
        entry = self._items.get(key)
        if entry is None:
            return None
        self._items.move_to_end(key)
        return entry[0]

    def put(self, key: tuple[int, str, str, str], pair: tuple[torch.Tensor, torch.Tensor]) -> None:
        self.pop(key)
        nbytes = int(pair[0].numel() * pair[0].element_size() + pair[1].numel() * pair[1].element_size())
        while self._items and self._cur_bytes + nbytes > self.max_bytes:
            _, (_, evicted_nb) = self._items.popitem(last=False)
            self._cur_bytes -= evicted_nb
        self._items[key] = (pair, nbytes)
        self._cur_bytes += nbytes

    def pop(self, key: tuple[int, str, str, str]) -> None:
        entry = self._items.pop(key, None)
        if entry is not None:
            self._cur_bytes -= entry[1]

    def clear(self) -> None:
        self._items.clear()
        self._cur_bytes = 0


def _resolve_cpu_cast_cache_budget(device: torch.device) -> int:
    try:
        with open("/proc/meminfo", encoding="utf-8") as fp:
            kb = next((int(ln.split()[1]) for ln in fp if ln.startswith("MemAvailable:")), 0)
        lw = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "16" if device.type == "npu" else "8")))
        return min(8 << 30, max(0, (kb * 1024) // (4 * lw))) if kb > 0 else 0
    except OSError:
        return 0


class _BoundedCpuCastCache:
    def __init__(self, max_bytes: int) -> None:
        self.max_bytes, self._items, self._cur_bytes = max(0, int(max_bytes)), {}, 0

    def get(self, name: str) -> torch.Tensor | None:
        return self._items[name][0] if name in self._items else None

    def can_fit(self, nbytes: int) -> bool:
        return self.max_bytes > 0 and nbytes > 0 and self._cur_bytes + nbytes <= self.max_bytes

    def put(self, name: str, tensor_u8: torch.Tensor) -> None:
        self.pop(name)
        nb = int(tensor_u8.numel())
        if self.can_fit(nb):
            self._items[name] = (tensor_u8, nb)
            self._cur_bytes += nb

    def pop(self, name: str) -> None:
        if (e := self._items.pop(name, None)) is not None:
            self._cur_bytes -= e[1]

    def clear(self) -> None:
        self._items.clear()
        self._cur_bytes = 0


def build_cpu_cast_cache(
    slots: Sequence[TransferSlot],
    source_tensors: Mapping[str, torch.Tensor],
    cast_specs: Mapping[str, tuple[torch.dtype, torch.dtype]] | None,
    device: torch.device,
) -> tuple[_BoundedCpuCastCache | None, dict[str, int]]:
    budget, uses, bneed = _resolve_cpu_cast_cache_budget(device), {}, {}
    for sl in slots if cast_specs else ():
        for n, _, _, nb in sl.source_chunk.param_slices:
            cp, ts = cast_specs.get(n), source_tensors.get(n)
            if cp is not None and cp[0] != cp[1] and ts is not None and ts.device.type == "cpu":
                uses[n], bneed[n] = uses.get(n, 0) + 1, bneed.get(n, 0) + int(nb)
    for n in [
        k for k, u in uses.items() if u <= 1 or bneed[k] <= int(source_tensors[k].numel()) * cast_specs[k][1].itemsize
    ]:
        uses.pop(n, None)
    return (_BoundedCpuCastCache(budget) if (uses and budget > 0) else None), uses


def _slot_needs_h2d(
    slot: TransferSlot,
    source_tensors: Mapping[str, torch.Tensor],
    *,
    quant_recipes: Mapping[str, Any] | None = None,
    cast_specs: Mapping[str, tuple[torch.dtype, torch.dtype]] | None = None,
) -> tuple[bool, bool, bool]:
    has_cpu = any(
        not _is_accel_device(
            source_tensors[quant_recipes[n].base_param if quant_recipes and n in quant_recipes else n].device
        )
        for n, _, _, _ in slot.source_chunk.param_slices
    )
    has_cast = bool(cast_specs) and any(n in cast_specs for n, _, _, _ in slot.source_chunk.param_slices)
    return (bool(slot.local_ipc_scatters) or has_cpu or has_cast), has_cpu, has_cast


def load_source_chunk_into_buffer(
    slot: TransferSlot,
    source_tensors: Mapping[str, torch.Tensor],
    h2d_view: torch.Tensor,
    *,
    stream: Any | None = None,
    flat_u8_cache: dict[str, torch.Tensor] | None = None,
    quant_recipes: Mapping[str, Any] | None = None,
    cast_specs: Mapping[str, tuple[torch.dtype, torch.dtype]] | None = None,
    pool: StagingPool | None = None,
    quant_cache: _BoundedQuantCache | None = None,
    quant_uses: dict[tuple[int, str, str, str], int] | None = None,
    cpu_cast_cache: _BoundedCpuCastCache | None = None,
    cpu_cast_uses: dict[str, int] | None = None,
) -> None:
    """Copy a slot's contiguous source slices from CPU or GPU/NPU into
    `h2d_view`, performing online FP8/MXFP4 quantization or zero-temp
    FP32->BF16/FP16 casting inside the slot."""
    from .quant_kernels import materialize_quantized_pair

    wave_id = int(slot.wave_id)
    pair_refcount: dict[tuple[int, str, str, str], int] = quant_uses if quant_uses is not None else {}
    pair_full_slices: dict[tuple[int, str, str, str], dict[str, tuple[int, int, int]]] = {}
    slot_pair_counts: dict[tuple[int, str, str, str], int] = {}
    if quant_recipes:
        for param_name, param_off, buf_off, nbytes in slot.source_chunk.param_slices:
            recipe = quant_recipes.get(param_name)
            if recipe is not None:
                pkey = (wave_id, recipe.base_param, recipe.sub_id, recipe.quant_mode)
                slot_pair_counts[pkey] = slot_pair_counts.get(pkey, 0) + 1
                if quant_uses is None:
                    pair_refcount[pkey] = pair_refcount.get(pkey, 0) + 1
                if recipe.quant_mode == "mxfp4_g32" and param_off == 0:
                    pair_full_slices.setdefault(pkey, {}).setdefault(
                        recipe.part, (buf_off, nbytes, recipe.src_rows * recipe.src_cols)
                    )

    is_accel_dst = _is_accel_device(h2d_view.device)
    dev_mod = _accel_module(h2d_view.device) if is_accel_dst else None
    cur_stream = (
        (stream if stream is not None else dev_mod.current_stream(h2d_view.device))
        if (is_accel_dst and dev_mod is not None)
        else None
    )

    h2d_copy_fn = None
    if is_accel_dst and pool is not None and cur_stream is not None:

        def _stage_cpu_sub(cpu_sub: torch.Tensor) -> torch.Tensor:
            nb = int(cpu_sub.numel()) * int(cpu_sub.element_size())
            scratch = pool.ensure_quant_scratch(nb)
            flat_cpu = cpu_sub.reshape(-1).view(torch.uint8)
            if flat_cpu.is_pinned():
                scratch[:nb].copy_(flat_cpu, non_blocking=True)
            else:
                pool.ensure_pinned_h2d_ring().copy_cpu_u8_to_gpu(flat_cpu, scratch, cur_stream)
            return scratch[:nb].view(cpu_sub.dtype).reshape(cpu_sub.shape)

        h2d_copy_fn = _stage_cpu_sub

    active_quant_cache = quant_cache if quant_cache is not None else _BoundedQuantCache(1 << 60)
    direct_done: set[tuple[int, str, str, str]] = set()
    h2d_batch = (
        pool.ensure_pinned_h2d_ring().begin_run(h2d_view, cur_stream)
        if (is_accel_dst and pool is not None and cur_stream is not None)
        else None
    )
    ctx = dev_mod.stream(stream) if (stream is not None and dev_mod is not None) else nullcontext()
    with ctx:
        try:
            for param_name, param_off, buf_off, nbytes in slot.source_chunk.param_slices:
                recipe = quant_recipes.get(param_name) if quant_recipes else None
                if recipe is not None:
                    if h2d_batch is not None:
                        h2d_batch.flush()
                    pkey = (wave_id, recipe.base_param, recipe.sub_id, recipe.quant_mode)
                    if pkey in direct_done:
                        continue
                    if recipe.quant_mode == "mxfp4_g32" and pkey not in active_quant_cache:
                        fs = pair_full_slices.get(pkey)
                        if (
                            fs is not None
                            and "w" in fs
                            and "s" in fs
                            and slot_pair_counts.get(pkey, 0) == 2
                            and pair_refcount.get(pkey, 0) == 2
                        ):
                            w_off, w_nb, w_elems = fs["w"]
                            s_off, s_nb, _ = fs["s"]
                            if w_nb == w_elems // 2 and s_nb == w_elems // 32:
                                materialize_quantized_pair(
                                    source_tensors[recipe.base_param],
                                    recipe,
                                    device=h2d_view.device,
                                    h2d_copy_fn=h2d_copy_fn,
                                    packed_out=h2d_view[w_off : w_off + w_nb].view(
                                        recipe.src_rows, recipe.src_cols // 2
                                    ),
                                    scale_out=h2d_view[s_off : s_off + s_nb].view(
                                        recipe.src_rows, recipe.src_cols // 32
                                    ),
                                )
                                pair_refcount[pkey] = 0
                                direct_done.add(pkey)
                                continue
                    pair = active_quant_cache.get(pkey)
                    newly_created = pair is None
                    if pair is None:
                        pair = materialize_quantized_pair(
                            source_tensors[recipe.base_param], recipe, device=h2d_view.device, h2d_copy_fn=h2d_copy_fn
                        )
                    src_u8 = (pair[0] if recipe.part == "w" else pair[1]).contiguous().reshape(-1).view(torch.uint8)
                    h2d_view[buf_off : buf_off + nbytes].copy_(
                        src_u8[param_off : param_off + nbytes], non_blocking=is_accel_dst
                    )
                    rem = pair_refcount[pkey] - 1
                    pair_refcount[pkey] = rem
                    if rem <= 0:
                        active_quant_cache.pop(pkey)
                    elif newly_created:
                        active_quant_cache.put(pkey, pair)
                    continue

                cast_pair = cast_specs.get(param_name) if cast_specs else None
                if cast_pair is not None and cast_pair[0] != cast_pair[1]:
                    storage_dtype, wire_dtype = cast_pair
                    we = wire_dtype.itemsize
                    if (param_off | nbytes | buf_off) % we != 0:
                        raise ValueError(f"Unaligned cast slice for {param_name!r}: off={param_off}, nb={nbytes}")
                    cached_u8 = cpu_cast_cache.get(param_name) if cpu_cast_cache is not None else None
                    if cached_u8 is None:
                        t = source_tensors[param_name]
                        if t.dtype != storage_dtype:
                            raise ValueError(f"Source {param_name!r} dtype={t.dtype} != {storage_dtype}")
                        t = t if t.is_contiguous() else t.contiguous()
                        if (
                            t.device.type == "cpu"
                            and cpu_cast_cache is not None
                            and cpu_cast_uses is not None
                            and cpu_cast_uses.get(param_name, 0) > 1
                            and cpu_cast_cache.can_fit(int(t.numel()) * we)
                        ):
                            cached_u8 = t.to(dtype=wire_dtype).contiguous().reshape(-1).view(torch.uint8)
                            cpu_cast_cache.put(param_name, cached_u8)
                    if cached_u8 is not None:
                        src_slice = cached_u8[param_off : param_off + nbytes]
                        if h2d_batch is not None:
                            h2d_batch.stage_u8(buf_off, src_slice)
                        else:
                            h2d_view[buf_off : buf_off + nbytes].copy_(src_slice, non_blocking=is_accel_dst)
                    else:
                        elem_off, num_elems = param_off // we, nbytes // we
                        src_1d = t.reshape(-1)[elem_off : elem_off + num_elems]
                        if src_1d.device.type == "cpu" and h2d_batch is not None:
                            h2d_batch.stage_cast(buf_off, src_1d, wire_dtype)
                        else:
                            if h2d_batch is not None:
                                h2d_batch.flush()
                            dst_wire, max_c = (
                                h2d_view[buf_off : buf_off + nbytes].view(wire_dtype),
                                max(1, (16 * 1024 * 1024) // we),
                            )
                            for c0 in range(0, num_elems, max_c):
                                c1 = min(num_elems, c0 + max_c)
                                dst_wire[c0:c1].copy_(src_1d[c0:c1])
                    if cpu_cast_uses is not None and param_name in cpu_cast_uses:
                        cpu_cast_uses[param_name] = max(0, cpu_cast_uses[param_name] - 1)
                        if cpu_cast_uses[param_name] <= 0 and cpu_cast_cache is not None:
                            cpu_cast_cache.pop(param_name)
                    continue

                src_u8 = flat_u8_cache.get(param_name) if flat_u8_cache is not None else None
                if src_u8 is None:
                    t = source_tensors[param_name]
                    if not t.is_contiguous():
                        t = t.contiguous()
                    src_u8 = t.reshape(-1).view(torch.uint8)
                    if flat_u8_cache is not None:
                        flat_u8_cache[param_name] = src_u8
                src_slice = src_u8[param_off : param_off + nbytes]
                if h2d_batch is not None and src_slice.device.type == "cpu" and not src_slice.is_pinned():
                    h2d_batch.stage_u8(buf_off, src_slice)
                else:
                    if h2d_batch is not None:
                        h2d_batch.flush()
                    h2d_view[buf_off : buf_off + nbytes].copy_(
                        src_slice, non_blocking=(is_accel_dst and src_slice.device.type == "cpu")
                    )
        finally:
            if h2d_batch is not None:
                h2d_batch.flush()


def run_sender_slots_gpu(
    pool: StagingPool,
    slots: Sequence[TransferSlot],
    source_tensors: Mapping[str, torch.Tensor],
    *,
    version: int,
    local_signal_send: Any | None = None,
    local_ack_poll: Any | None = None,
    timeout_s: float = 120.0,
    max_inflight_writes: int | None = None,
    quant_recipes: Mapping[str, Any] | None = None,
    cast_specs: Mapping[str, tuple[torch.dtype, torch.dtype]] | None = None,
    scatter_backend: str | None = None,
    profile_out: dict[str, Any] | None = None,
    cpu_cast_cache: _BoundedCpuCastCache | None = None,
    cpu_cast_uses: dict[str, int] | None = None,
) -> None:
    """Single-thread non-blocking Ping-Pong sender loop (CUDA NIXL or Ascend
    NPU HIXL with same-host device IPC)."""
    if not slots:
        return
    device = pool.device
    resolved_scatter = resolve_scatter_backend(device, scatter_backend)
    if resolved_scatter == "triton" and any(bool(s.remote_packs) for s in slots):
        assert pool.static_meta is not None
    dev_mod = _device_ops(device)
    h2d_stream = dev_mod.Stream(device=device)
    pack_stream = dev_mod.Stream(device=device)
    caller_done = dev_mod.Event()
    caller_done.record(dev_mod.current_stream(device))
    h2d_stream.wait_event(caller_done)
    pack_stream.wait_event(caller_done)
    h2d_done = [dev_mod.Event() for _ in range(2)]
    pack_events = [dev_mod.Event(), dev_mod.Event()]

    remaining_local_acks = {s.slot_id: set(s.local_ipc_scatters.keys()) for s in slots}
    remaining_remote_acks = {s.slot_id: {w.dst_rank for w in s.remote_writes} for s in slots}
    unacked_slots = sum(1 for s in slots if remaining_local_acks[s.slot_id] or remaining_remote_acks[s.slot_id])
    peer_name_to_rank = pool.transport.peer_name_lookup() if pool.transport is not None else {}
    flat_u8_cache: dict[str, torch.Tensor] = {}
    inflight_cap = _resolve_max_inflight_writes(max_inflight_writes, transport_kind=pool.transport_kind)

    inflight_xfers: list[collections.deque[tuple[Any, bool]]] = [collections.deque(), collections.deque()]
    pending_writes: list[collections.deque[tuple[int, Any]]] = [collections.deque(), collections.deque()]
    packing: list[tuple[TransferSlot, Any, tuple[torch.Tensor, ...], bool] | None] = [None, None]
    last_local_slot_by_ping: list[int | None] = [None, None]
    last_remote_slot_by_ping: list[int | None] = [None, None]
    next_idx, total_slots = 0, len(slots)
    t_loop0 = last_progress = time.monotonic()
    prof_writes = 0

    def _remaining_ms() -> int:
        return int((last_progress + timeout_s - time.monotonic()) * 1000.0)

    def mark_ack(slot_id: int, dst_rank: int, *, is_local: bool) -> None:
        nonlocal unacked_slots, last_progress
        loc_req, rem_req = remaining_local_acks.get(slot_id), remaining_remote_acks.get(slot_id)
        if loc_req is None or rem_req is None:
            return
        had_any = bool(loc_req or rem_req)
        target = loc_req if is_local else rem_req
        if dst_rank in target:
            target.discard(dst_rank)
            last_progress = time.monotonic()
            if had_any and not loc_req and not rem_req:
                unacked_slots -= 1

    def _drain_pending_writes(p: int) -> None:
        nonlocal last_progress, prof_writes
        q = pending_writes[p]
        while q and (inflight_cap == 0 or len(inflight_xfers[p]) < inflight_cap):
            sid, pw = q.popleft()
            hdl, owned = pool.post_rdma_write(
                pw.dst_rank, p, pw.tx_offset, pw.rx_offset, pw.nbytes, version=version, slot_id=sid
            )
            prof_writes += 1
            last_progress = time.monotonic()
            if hdl is not None:
                inflight_xfers[p].append((hdl, owned))

    quant_cache_budget = max(int(pool.slot_bytes) * 2, 64 * 1024 * 1024)
    h2d_quant_cache = _BoundedQuantCache(quant_cache_budget)
    h2d_quant_uses: dict[tuple[int, str, str, str], int] = {}
    live_quant_cache = _BoundedQuantCache(quant_cache_budget)
    live_quant_uses: dict[tuple[int, str, str, str], int] = {}
    owns_cpu_cast_cache = cpu_cast_cache is None and cpu_cast_uses is None
    if owns_cpu_cast_cache:
        cpu_cast_cache, cpu_cast_uses = build_cpu_cast_cache(slots, source_tensors, cast_specs, device)
    if quant_recipes:
        for sl in slots:
            sl_wave = int(sl.wave_id)
            sl_need_h2d, _, _ = _slot_needs_h2d(sl, source_tensors, quant_recipes=quant_recipes, cast_specs=cast_specs)
            if pool.h2d_buf is not None and sl_need_h2d:
                for n, _, _, _ in sl.source_chunk.param_slices:
                    rec = quant_recipes.get(n)
                    if rec is not None:
                        pk = (sl_wave, rec.base_param, rec.sub_id, rec.quant_mode)
                        h2d_quant_uses[pk] = h2d_quant_uses.get(pk, 0) + 1
            else:
                seen_pks = {
                    (sl_wave, quant_recipes[n].base_param, quant_recipes[n].sub_id, quant_recipes[n].quant_mode)
                    for n, _, _, _ in sl.source_chunk.param_slices
                    if n in quant_recipes
                }
                for pk in seen_pks:
                    live_quant_uses[pk] = live_quant_uses.get(pk, 0) + 1

    try:
        while (
            unacked_slots > 0
            or next_idx < total_slots
            or packing[0] is not None
            or packing[1] is not None
            or bool(inflight_xfers[0])
            or bool(inflight_xfers[1])
            or bool(pending_writes[0])
            or bool(pending_writes[1])
        ):
            if time.monotonic() - last_progress > timeout_s:
                pending = [
                    s.slot_id for s in slots if remaining_local_acks[s.slot_id] or remaining_remote_acks[s.slot_id]
                ]
                missing = {s: sorted(remaining_local_acks[s] | remaining_remote_acks[s])[:8] for s in pending[:3]}
                raise TimeoutError(
                    f"Shard P2P sender timed out at v={version}, pending_slots={pending[:8]}, missing_dsts={missing}"
                )

            if pool.transport is not None:
                for sender_name, msgs in pool.transport.get_new_notifs().items():
                    dst_rank = peer_name_to_rank.get(sender_name)
                    if dst_rank is None:
                        continue
                    for msg in msgs:
                        rver, rslot = unpack_notif(msg)
                        if rver == (version & 0xFFFFFFFF):
                            mark_ack(rslot, dst_rank, is_local=False)

            if local_ack_poll is not None:
                for dst_rank, rver, rslot in local_ack_poll():
                    if rver == (version & 0xFFFFFFFF):
                        mark_ack(rslot, dst_rank, is_local=True)

            for p in (0, 1):
                if inflight_xfers[p]:
                    for _ in range(len(inflight_xfers[p])):
                        hdl, owned = inflight_xfers[p][0]
                        st = pool.transport.check_xfer_state(hdl, remaining_ms=_remaining_ms())
                        if st == "DONE":
                            if owned:
                                pool.transport.release_xfer_handle(hdl)
                            inflight_xfers[p].popleft()
                            last_progress = time.monotonic()
                        elif st == "PROC":
                            inflight_xfers[p].rotate(-1)
                        else:
                            raise RuntimeError(f"One-sided transfer failed with state={st}")
                if pending_writes[p]:
                    _drain_pending_writes(p)

            for p in (0, 1):
                if packing[p] is not None and not inflight_xfers[p] and not pending_writes[p]:
                    slot, ev, _keepalive, local_sent = packing[p]
                    if ev.query():
                        if not local_sent and slot.local_ipc_scatters and local_signal_send is not None:
                            local_signal_send(version, slot.slot_id, sorted(slot.local_ipc_scatters.keys()))
                            local_sent = True
                            last_progress = time.monotonic()
                        if slot.remote_writes:
                            last_rem = last_remote_slot_by_ping[p]
                            if last_rem is not None and remaining_remote_acks[last_rem]:
                                packing[p] = (slot, ev, _keepalive, local_sent)
                                continue
                            packing[p] = None
                            last_remote_slot_by_ping[p] = slot.slot_id
                            last_progress = time.monotonic()
                            for pw in slot.remote_writes:
                                pending_writes[p].append((slot.slot_id, pw))
                            _drain_pending_writes(p)
                        else:
                            packing[p] = None
                            last_progress = time.monotonic()

            if next_idx < total_slots:
                slot = slots[next_idx]
                p = slot.slot_id & 1
                last_loc = last_local_slot_by_ping[p]
                if (
                    (last_loc is None or not remaining_local_acks[last_loc])
                    and not inflight_xfers[p]
                    and not pending_writes[p]
                    and packing[p] is None
                ):
                    next_idx += 1
                    last_progress = time.monotonic()
                    if slot.local_ipc_scatters:
                        last_local_slot_by_ping[p] = slot.slot_id
                    need_h2d, has_cpu, has_cast = _slot_needs_h2d(
                        slot, source_tensors, quant_recipes=quant_recipes, cast_specs=cast_specs
                    )
                    if need_h2d and pool.h2d_buf is None:
                        raise RuntimeError(
                            f"Shard P2P slot {slot.slot_id} requires h2d_buf "
                            f"(local_ipc={bool(slot.local_ipc_scatters)}, cpu={has_cpu}, cast={has_cast})"
                        )
                    keepalive: list[torch.Tensor] = []
                    if pool.h2d_buf is not None and need_h2d:
                        load_source_chunk_into_buffer(
                            slot,
                            source_tensors,
                            pool.h2d_buf[p],
                            stream=h2d_stream,
                            flat_u8_cache=flat_u8_cache,
                            quant_recipes=quant_recipes,
                            cast_specs=cast_specs,
                            pool=pool,
                            quant_cache=h2d_quant_cache,
                            quant_uses=h2d_quant_uses,
                            cpu_cast_cache=cpu_cast_cache,
                            cpu_cast_uses=cpu_cast_uses,
                        )
                        h2d_done[p].record(h2d_stream)
                        with dev_mod.stream(pack_stream):
                            pack_stream.wait_event(h2d_done[p])
                            if slot.remote_packs:
                                pool.dispatch_rects(
                                    slot.remote_packs,
                                    {"h2d_buf": pool.h2d_buf[p]},
                                    {"tx_buf": pool.tx_bufs[p]},
                                    src_ptrs={"h2d_buf": pool.h2d_buf[p].data_ptr()},
                                    dst_ptrs={"tx_buf": pool.tx_bufs[p].data_ptr()},
                                    ping=p,
                                    stream=pack_stream,
                                    scatter_backend=resolved_scatter,
                                )
                            ev = pack_events[p]
                            ev.record(pack_stream)
                    else:
                        from .quant_kernels import materialize_quantized_pair

                        slot_wave, slot_live_pairs = int(slot.wave_id), {}
                        with dev_mod.stream(pack_stream):
                            if slot.remote_packs:
                                remapped = pool.get_live_remote_packs(slot)
                                src_map: dict[str, torch.Tensor] = {}
                                for op in remapped:
                                    pname = op.src_key
                                    if pname in src_map:
                                        continue
                                    recipe = quant_recipes.get(pname) if quant_recipes else None
                                    if recipe is not None:
                                        pkey = (slot_wave, recipe.base_param, recipe.sub_id, recipe.quant_mode)
                                        pair = slot_live_pairs.get(pkey)
                                        if pair is None:
                                            pair = live_quant_cache.get(pkey) or materialize_quantized_pair(
                                                source_tensors[recipe.base_param], recipe, device=device
                                            )
                                            slot_live_pairs[pkey] = pair
                                            keepalive.extend(pair)
                                        src_map[pname] = pair[0] if recipe.part == "w" else pair[1]
                                    else:
                                        t = source_tensors[pname]
                                        if not _is_accel_device(t.device) or not t.is_contiguous():
                                            raise RuntimeError(f"Live pack requires contiguous device tensor: {pname}")
                                        src_map[pname] = t
                                pool.dispatch_rects(
                                    remapped,
                                    src_map,
                                    {"tx_buf": pool.tx_bufs[p]},
                                    src_ptrs={k: v.data_ptr() for k, v in src_map.items()},
                                    dst_ptrs={"tx_buf": pool.tx_bufs[p].data_ptr()},
                                    ping=p,
                                    stream=pack_stream,
                                    scatter_backend=resolved_scatter,
                                    use_device_meta=not slot_live_pairs,
                                )
                            ev = pack_events[p]
                            ev.record(pack_stream)
                        for pkey, pair in slot_live_pairs.items():
                            live_quant_uses[pkey] = live_quant_uses.get(pkey, 1) - 1
                            if live_quant_uses[pkey] <= 0:
                                live_quant_cache.pop(pkey)
                            elif pkey not in live_quant_cache:
                                live_quant_cache.put(pkey, pair)
                    packing[p] = (slot, ev, tuple(keepalive), False)
    finally:
        for st in (h2d_stream, pack_stream):
            try:
                st.synchronize()
            except Exception:
                pass
        h2d_quant_cache.clear()
        live_quant_cache.clear()
        if owns_cpu_cast_cache and cpu_cast_cache is not None:
            cpu_cast_cache.clear()
        pool.release_quant_scratch()
        remaining_handles = list(inflight_xfers[0]) + list(inflight_xfers[1])
        inflight_xfers[0].clear()
        inflight_xfers[1].clear()
        if pool.transport is not None:
            pool.transport.abort_inflight(remaining_handles, quarantine_buffers=pool._quarantine_buffers())
        if profile_out is not None:
            profile_out["slots"] = profile_out.get("slots", 0) + total_slots
            profile_out["writes"] = profile_out.get("writes", 0) + prof_writes
            profile_out["total_s"] = profile_out.get("total_s", 0.0) + (time.monotonic() - t_loop0)


def run_receiver_slots_gpu(
    pool: StagingPool,
    slots: Sequence[TransferSlot],
    dst_rank: int,
    target_params: Mapping[str, torch.Tensor],
    *,
    version: int,
    local_signal_poll: Any | None = None,
    local_ack_send: Any | None = None,
    relay_signal_send: Any | None = None,
    relay_ack_poll: Any | None = None,
    relay_in_signal_poll: Any | None = None,
    relay_in_ack_send: Any | None = None,
    scatter_backend: str | None = None,
    timeout_s: float = 120.0,
    verify: bool = False,
    profile_out: dict[str, Any] | None = None,
    scatter_stream: Any | None = None,
    referenced_dst_keys: Sequence[str] | None = None,
) -> None:
    """Single-thread non-blocking receiver loop (CUDA NIXL or Ascend NPU HIXL
    with same-host device IPC and persistent Triton device metadata slabs)."""
    if not slots:
        return
    device = pool.device
    resolved_scatter = resolve_scatter_backend(device, scatter_backend)
    if resolved_scatter == "triton":
        assert pool.static_meta is not None
    dev_mod = _device_ops(device)
    if scatter_stream is None:
        scatter_stream = dev_mod.Stream(device=device)
    caller_done = dev_mod.Event()
    caller_done.record(dev_mod.current_stream(device))
    scatter_stream.wait_event(caller_done)

    if referenced_dst_keys is None:
        referenced_dst_keys = {
            op.dst_key
            for s in slots
            for rects in (s.local_ipc_scatters.get(dst_rank, ()), s.remote_scatters.get(dst_rank, ()))
            for op in rects
        }
    dst_ptrs = {name: target_params[name].data_ptr() for name in referenced_dst_keys if name in target_params}
    slot_lookup: dict[tuple[int, int], TransferSlot] = {(s.src_rank, s.slot_id): s for s in slots}
    peer_name_to_rank = pool.transport.peer_name_lookup() if pool.transport is not None else {}

    expected_count = len(slots)
    completed: set[tuple[int, int]] = set()
    pending_scatters: collections.deque[tuple[int, int, str, int, Any]] = collections.deque()
    event_pool: list[Any] = []
    leader_scatter_done: set[tuple[int, int]] = set()
    pending_relay_acks: dict[tuple[int, int], set[int]] = {}
    verify_failures: list[str] = []
    t_loop0 = last_progress = time.monotonic()
    prof_stats: dict[str, int] = {}

    def _remaining_ms() -> int:
        return int((last_progress + timeout_s - time.monotonic()) * 1000.0)

    def _maybe_finish_remote_leader(src_rank: int, slot_id: int) -> None:
        nonlocal last_progress
        key = (src_rank, slot_id)
        if key in completed or key not in leader_scatter_done or pending_relay_acks.get(key):
            return
        pending_relay_acks.pop(key, None)
        pool.transport.send_notif(src_rank, pack_notif(version, slot_id), remaining_ms=_remaining_ms())
        completed.add(key)
        last_progress = time.monotonic()

    def launch_slot_scatter(src_rank: int, slot_id: int, kind: str, relay_rank: int = -1) -> None:
        nonlocal last_progress
        last_progress = time.monotonic()
        slot, p = slot_lookup[(src_rank, slot_id)], slot_id & 1
        if kind == "local":
            rects, src_map = slot.local_ipc_scatters[dst_rank], {"h2d_buf": pool.imported_ipc_bufs[src_rank][p]}
        elif kind == "relay_in":
            rects, src_map = slot.remote_scatters[dst_rank], {"rx_buf": pool.imported_relay_ipc_bufs[relay_rank][p]}
        else:
            rects, src_map = slot.remote_scatters[dst_rank], {"rx_buf": pool.rx_bufs[p]}
        with dev_mod.stream(scatter_stream):
            ops_by_key: dict[tuple[int, int, int], list[RectOp]] | None = None
            if verify and resolved_scatter == "triton":
                ops_by_key = defaultdict(list)
                for op in rects:
                    cols = op.row_bytes // op.itemsize
                    ops_by_key[(op.rows * cols, cols, op.itemsize)].append(op)
            bad = pool.dispatch_rects(
                rects,
                src_map,
                target_params,
                src_ptrs={k: v.data_ptr() for k, v in src_map.items()},
                dst_ptrs=dst_ptrs,
                ping=p,
                stream=scatter_stream,
                scatter_backend=resolved_scatter,
                verify=verify,
                grouped_ops=ops_by_key,
                stats=prof_stats,
            )
            if bad and len(verify_failures) < 32:
                verify_failures.extend(bad[: 32 - len(verify_failures)])
            ev = event_pool.pop() if event_pool else dev_mod.Event()
            ev.record(scatter_stream)
        pending_scatters.append((src_rank, slot_id, kind, relay_rank, ev))

    ver32, ver24 = version & 0xFFFFFFFF, version & _MUX_VER_MASK
    try:
        while len(completed) < expected_count:
            if time.monotonic() - last_progress > timeout_s:
                raise TimeoutError(
                    f"Shard P2P receiver rank={dst_rank} timed out at v={version}: {len(completed)}/{expected_count}"
                )

            while pending_scatters and pending_scatters[0][4].query():
                src_rank, slot_id, kind, relay_rank, done_ev = pending_scatters.popleft()
                if len(event_pool) < 64:
                    event_pool.append(done_ev)
                last_progress = time.monotonic()
                if kind == "local":
                    if local_ack_send is not None:
                        local_ack_send(src_rank, dst_rank, version, slot_id)
                    completed.add((src_rank, slot_id))
                elif kind == "relay_in":
                    if relay_in_ack_send is not None:
                        relay_in_ack_send(src_rank, relay_rank, version, slot_id)
                    completed.add((src_rank, slot_id))
                else:
                    leader_scatter_done.add((src_rank, slot_id))
                    _maybe_finish_remote_leader(src_rank, slot_id)

            if pool.transport is not None:
                for sender_name, msgs in pool.transport.get_new_notifs().items():
                    src_rank = peer_name_to_rank.get(sender_name)
                    if src_rank is None:
                        continue
                    for msg in msgs:
                        rver, rslot = unpack_notif(msg)
                        if rver != ver32:
                            continue
                        key = (src_rank, rslot)
                        if key in slot_lookup:
                            last_progress = time.monotonic()
                            slot = slot_lookup[key]
                            if dst_rank in slot.relay_sources:
                                continue
                            followers = slot.relay_followers.get(dst_rank, ())
                            if followers:
                                pending_relay_acks[key] = set(followers)
                                if relay_signal_send is None:
                                    raise RuntimeError(f"Relay leader rank={dst_rank} missing relay_signal_send")
                                relay_signal_send(src_rank, version, rslot, followers)
                            if slot.remote_scatters.get(dst_rank):
                                launch_slot_scatter(src_rank, rslot, "remote")
                            else:
                                leader_scatter_done.add(key)
                                _maybe_finish_remote_leader(src_rank, rslot)

            if relay_ack_poll is not None:
                for src_rank, follower_rank, rver, rslot in relay_ack_poll():
                    if rver in (ver24, ver32):
                        rem = pending_relay_acks.get((src_rank, rslot))
                        if rem is not None:
                            last_progress = time.monotonic()
                            rem.discard(follower_rank)
                            _maybe_finish_remote_leader(src_rank, rslot)

            if local_signal_poll is not None:
                for src_rank, rver, rslot in local_signal_poll():
                    if rver == ver32 and (src_rank, rslot) in slot_lookup:
                        launch_slot_scatter(src_rank, rslot, "local")

            if relay_in_signal_poll is not None:
                for src_rank, relay_rank, rver, rslot in relay_in_signal_poll():
                    if rver in (ver24, ver32) and (src_rank, rslot) in slot_lookup:
                        launch_slot_scatter(src_rank, rslot, "relay_in", relay_rank=relay_rank)

        scatter_stream.synchronize()
        if verify_failures:
            raise RuntimeError(
                f"Shard P2P Triton bit-exact check failed on dst_rank={dst_rank} "
                f"(v={version}, mismatches={len(verify_failures)}): {verify_failures[:15]}"
            )
    finally:
        try:
            scatter_stream.synchronize()
        except Exception:
            pass
        if profile_out is not None:
            profile_out.update(
                scatter_backend=resolved_scatter,
                total_s=round(time.monotonic() - t_loop0, 3),
                meta_hits=prof_stats.get("meta_hits", 0),
                meta_misses=prof_stats.get("meta_misses", 0),
            )


def _invert_collective_rects(unpack_rects: Sequence[RectOp]) -> tuple[RectOp, ...]:
    return tuple(
        RectOp(
            op.dst_key,
            op.src_key,
            op.dst_offset,
            op.src_offset,
            op.rows,
            op.row_bytes,
            op.dst_stride,
            op.src_stride,
            op.itemsize,
        )
        for op in unpack_rects
    )


def _validate_collective_bufs(
    coll_bufs: Sequence[torch.Tensor] | None, *, bucket_bytes: int, expected_device: torch.device | None
) -> list[int]:
    if bucket_bytes <= 0:
        raise ValueError(f"Invalid collective bucket_bytes={bucket_bytes}")
    if coll_bufs is None:
        return []
    if len(coll_bufs) < 2 or any(
        not b.is_contiguous()
        or b.dtype != torch.uint8
        or int(b.numel()) < bucket_bytes
        or (expected_device is not None and b.device != expected_device)
        for b in coll_bufs[:2]
    ):
        raise ValueError(f"Invalid collective buffers (count={len(coll_bufs)}, bucket_bytes={bucket_bytes})")
    return [int(b.data_ptr()) for b in coll_bufs[:2]]


ParamCap = tuple[torch.dtype, tuple[int, ...], tuple[int, ...], torch.device, int, int]


def _tensor_npu_format(t: torch.Tensor) -> int:
    if t.device.type != "npu":
        return 2
    try:
        import torch_npu

        return int(torch_npu.get_npu_format(t))
    except Exception:
        return -1


def _param_cap_of(t: torch.Tensor, *, expected_device: torch.device | None, name: str) -> ParamCap:
    if not t.is_contiguous() or (expected_device is not None and t.device != expected_device):
        raise ValueError(f"Invalid target param {name!r}")
    fmt = _tensor_npu_format(t)
    if t.device.type == "npu" and fmt != 2:
        raise ValueError(f"Target param {name!r} has non-ND NPU format={fmt}")
    return (
        t.dtype,
        tuple(int(d) for d in t.shape),
        tuple(int(s) for s in t.stride()),
        t.device,
        fmt,
        int(t.numel()) * int(t.element_size()),
    )


def validate_param_caps(
    param_caps: Mapping[str, ParamCap],
    target_params: Mapping[str, torch.Tensor],
    *,
    expected_device: torch.device | None = None,
) -> dict[str, int]:
    """Fast O(num_params) steady-state validation of dtype, shape, stride,
    device, NPU format, and byte capacity for Stage-1 or Stage-2 targets."""
    ref_ptrs: dict[str, int] = {}
    for name, exp_cap in param_caps.items():
        t = target_params.get(name)
        if t is None:
            raise ValueError(f"Missing target param {name!r}")
        got_cap = _param_cap_of(t, expected_device=expected_device, name=name)
        if got_cap != exp_cap:
            raise ValueError(f"Target param {name!r} layout changed: got {got_cap!r} != bound {exp_cap!r}")
        ref_ptrs[name] = int(t.data_ptr())
    return ref_ptrs


def validate_slot_rects_against_params(
    slots: Sequence[TransferSlot],
    dst_rank: int,
    target_params: Mapping[str, torch.Tensor],
    *,
    expected_device: torch.device | None = None,
    param_caps_out: dict[str, ParamCap] | None = None,
) -> dict[str, int]:
    """Validate Stage-1 destination rects at bind and record full ParamCaps."""
    ref_ptrs: dict[str, int] = {}
    caps: dict[str, ParamCap] = {}
    for slot in slots:
        for rects in (slot.local_ipc_scatters.get(dst_rank, ()), slot.remote_scatters.get(dst_rank, ())):
            for op in rects:
                if op.dst_key not in caps:
                    t = target_params.get(op.dst_key)
                    if t is None:
                        raise ValueError(f"Missing Stage-1 target param {op.dst_key!r}")
                    caps[op.dst_key] = _param_cap_of(t, expected_device=expected_device, name=op.dst_key)
                    ref_ptrs[op.dst_key] = int(t.data_ptr())
                cap = caps[op.dst_key]
                es = int(target_params[op.dst_key].element_size())
                if es != op.itemsize or op.dst_offset + (op.rows - 1) * op.dst_stride + op.row_bytes > cap[5]:
                    raise ValueError(f"Stage-1 rect exceeds target param {op.dst_key!r}: {op}")
    if param_caps_out is not None:
        param_caps_out.update(caps)
    return ref_ptrs


def validate_collective_param_caps(
    param_caps: Mapping[str, ParamCap],
    target_params: Mapping[str, torch.Tensor],
    *,
    bucket_bytes: int,
    coll_bufs: Sequence[torch.Tensor] | None = None,
    expected_device: torch.device | None = None,
) -> tuple[dict[str, int], list[int]]:
    """Fast O(num_params) steady-state check reusing full ParamCaps proven at bind."""
    buf_ptrs = _validate_collective_bufs(coll_bufs, bucket_bytes=bucket_bytes, expected_device=expected_device)
    ref_ptrs = validate_param_caps(param_caps, target_params, expected_device=expected_device)
    return ref_ptrs, buf_ptrs


def validate_collective_rects_against_params(
    steps: Sequence[ReplicaCollectiveStep],
    target_params: Mapping[str, torch.Tensor],
    *,
    bucket_bytes: int,
    coll_bufs: Sequence[torch.Tensor] | None = None,
    expected_device: torch.device | None = None,
    param_caps_out: dict[str, ParamCap] | None = None,
) -> tuple[dict[str, int], list[int]]:
    buf_ptrs = _validate_collective_bufs(coll_bufs, bucket_bytes=bucket_bytes, expected_device=expected_device)
    ref_ptrs: dict[str, int] = {}
    caps: dict[str, ParamCap] = {}
    for step in steps:
        if not (0 < step.total_bytes <= bucket_bytes):
            raise ValueError(f"Collective step {step.step_id} total_bytes={step.total_bytes} out of range")
        for op in step.unpack_rects:
            if op.dst_key not in caps:
                t = target_params.get(op.dst_key)
                if t is None:
                    raise ValueError(f"Invalid collective target param {op.dst_key!r}")
                caps[op.dst_key] = _param_cap_of(t, expected_device=expected_device, name=op.dst_key)
                ref_ptrs[op.dst_key] = int(t.data_ptr())
            p_cap = caps[op.dst_key][5]
            es = int(target_params[op.dst_key].element_size())
            if es != op.itemsize or op.dst_offset + (op.rows - 1) * op.dst_stride + op.row_bytes > p_cap:
                raise ValueError(f"Collective rect exceeds target param {op.dst_key!r}: {op}")
    if param_caps_out is not None:
        param_caps_out.update(caps)
    return ref_ptrs, buf_ptrs


class ReplicaCollectiveCommError(RuntimeError):
    """Raised when a Stage-2 collective communication operation fails."""


def run_replica_collective_gpu(
    pool: StagingPool,
    steps: Sequence[ReplicaCollectiveStep],
    group_rank: int,
    coll_group: Any,
    coll_bufs: Sequence[torch.Tensor],
    target_params: Mapping[str, torch.Tensor],
    *,
    pack_rects_by_step: Sequence[tuple[RectOp, ...]] | None = None,
    scatter_backend: str | None = None,
    verify: bool = False,
    profile_out: dict[str, Any] | None = None,
    copy_stream: Any | None = None,
    comm_stream: Any | None = None,
    events: Sequence[Any] | None = None,
    param_ptrs: Mapping[str, int] | None = None,
    buf_ptrs: Sequence[int] | None = None,
) -> None:
    """Stage-2 double-buffered bucketed cross-replica broadcast (HCCL/NCCL/Gloo)."""
    if not steps:
        return
    device, is_accel = pool.device, _is_accel_device(pool.device)
    resolved_scatter = resolve_scatter_backend(device, scatter_backend)
    if is_accel and resolved_scatter == "triton":
        assert pool.static_meta is not None
    if param_ptrs is None or buf_ptrs is None:
        param_ptrs, buf_ptrs = validate_collective_rects_against_params(
            steps, target_params, bucket_bytes=int(coll_bufs[0].numel()), coll_bufs=coll_bufs, expected_device=device
        )
    dev_mod = _device_ops(device)
    if copy_stream is None:
        copy_stream = dev_mod.Stream(device=device)
    if comm_stream is None:
        comm_stream = dev_mod.Stream(device=device)
    if events is not None and len(events) >= 5:
        caller_done, pack_evs, buf_free_evs = events[0], (events[1], events[2]), (events[3], events[4])
    else:
        caller_done = dev_mod.Event()
        pack_evs = (dev_mod.Event(), dev_mod.Event())
        buf_free_evs = (dev_mod.Event(), dev_mod.Event())
    buf_free_armed = [False, False]
    inflight: list[tuple[Any, ReplicaCollectiveStep, int] | None] = [None, None]
    t0 = time.monotonic()
    total_bytes = 0
    prof_stats: dict[str, int] = {}
    verify_failures: list[str] = []
    local_exc: Exception | None = None
    comm_failed = False

    def _comm(fn: Any, msg: str) -> Any:
        nonlocal comm_failed
        try:
            return fn()
        except Exception as exc:
            comm_failed = True
            raise ReplicaCollectiveCommError(f"Collective {msg} failed rank={group_rank}: {exc}") from exc

    _comm(lambda: caller_done.record(dev_mod.current_stream(device)), "caller_done record")
    _comm(lambda: copy_stream.wait_event(caller_done), "copy_stream wait caller_done")
    _comm(lambda: comm_stream.wait_event(caller_done), "comm_stream wait caller_done")

    def _dispatch_coll(rects: Sequence[RectOp], p: int, *, is_pack: bool) -> None:
        nonlocal local_exc
        if local_exc is not None:
            return
        try:
            cmap, cptr = {"coll_buf": coll_bufs[p]}, {"coll_buf": buf_ptrs[p]}
            bad = pool.dispatch_rects(
                rects,
                target_params if is_pack else cmap,
                cmap if is_pack else target_params,
                src_ptrs=param_ptrs if is_pack else cptr,
                dst_ptrs=cptr if is_pack else param_ptrs,
                ping=p,
                stream=copy_stream,
                scatter_backend=resolved_scatter,
                verify=(verify and not is_pack),
                stats=prof_stats,
            )
            if bad and len(verify_failures) < 32:
                verify_failures.extend(bad[: 32 - len(verify_failures)])
        except Exception as exc:
            local_exc = exc

    def _drain_ping(p: int) -> None:
        if (item := inflight[p]) is None:
            return
        work, step, _ = item
        inflight[p] = None
        with dev_mod.stream(copy_stream):
            _comm(work.wait, f"work.wait step={step.step_id}")
            if group_rank != step.owner_group_rank:
                _dispatch_coll(step.unpack_rects, p, is_pack=False)
            _comm(lambda: buf_free_evs[p].record(copy_stream), f"buf_free record step={step.step_id}")
            buf_free_armed[p] = True

    try:
        for idx, step in enumerate(steps):
            p = idx & 1
            total_bytes += step.total_bytes
            _drain_ping(p)
            is_owner = group_rank == step.owner_group_rank
            if is_owner:
                p_rects = (
                    pack_rects_by_step[idx]
                    if pack_rects_by_step is not None and idx < len(pack_rects_by_step) and pack_rects_by_step[idx]
                    else _invert_collective_rects(step.unpack_rects)
                )
                with dev_mod.stream(copy_stream):
                    _dispatch_coll(p_rects, p, is_pack=True)
                    _comm(lambda: pack_evs[p].record(copy_stream), f"pack record step={step.step_id}")
            with dev_mod.stream(comm_stream):
                if is_owner:
                    _comm(lambda: comm_stream.wait_event(pack_evs[p]), f"pack wait step={step.step_id}")
                elif buf_free_armed[p]:
                    _comm(lambda: comm_stream.wait_event(buf_free_evs[p]), f"buf_free wait step={step.step_id}")
                work = _comm(
                    lambda: dist.broadcast(
                        coll_bufs[p][: step.total_bytes], src=step.owner_group_rank, group=coll_group, async_op=True
                    ),
                    f"broadcast step={step.step_id}",
                )
                inflight[p] = (work, step, idx)
            if not is_accel or verify:
                _drain_ping(p)
            elif inflight[p ^ 1] is not None:
                _drain_ping(p ^ 1)
        for p in sorted((p for p in (0, 1) if inflight[p] is not None), key=lambda x: inflight[x][2]):  # type: ignore[index]
            _drain_ping(p)
        _comm(lambda: (copy_stream.synchronize(), comm_stream.synchronize()), "stream sync")
        if local_exc is not None:
            raise local_exc
        if verify_failures:
            raise RuntimeError(
                f"Replica collective verify failed rank={group_rank} ({len(verify_failures)}): {verify_failures[:15]}"
            )
    finally:
        if not comm_failed:
            for st in (copy_stream, comm_stream):
                try:
                    st.synchronize()
                except Exception:
                    pass
        if profile_out is not None:
            profile_out.update(
                coll_comm_failed=bool(comm_failed),
                coll_s=round(time.monotonic() - t0, 3),
                coll_steps=len(steps),
                coll_gib=round(total_bytes / 1024**3, 3),
                meta_hits=int(profile_out.get("meta_hits", 0)) + prof_stats.get("meta_hits", 0),
                meta_misses=int(profile_out.get("meta_misses", 0)) + prof_stats.get("meta_misses", 0),
            )


def execute_schedule_cpu_sim(
    schedule_slots_by_src: Mapping[int, Sequence[TransferSlot]],
    actor_weights: Mapping[int, Mapping[str, torch.Tensor]],
    rollout_weights: Mapping[int, Mapping[str, torch.Tensor]],
    slot_bytes: int,
    *,
    quant_recipes_by_src: Mapping[int, Mapping[str, Any]] | None = None,
    replica_collective_groups: Sequence[ReplicaCollectiveGroup] = (),
) -> None:
    """Bit-exact CPU simulation of Stage-1 Ping-Pong + Stage-2 replica collective."""
    h2d_bufs = {src: [torch.zeros(slot_bytes, dtype=torch.uint8) for _ in range(2)] for src in schedule_slots_by_src}
    tx_bufs = {src: [torch.zeros(slot_bytes, dtype=torch.uint8) for _ in range(2)] for src in schedule_slots_by_src}
    rx_bufs: dict[int, list[torch.Tensor]] = {}

    waves_by_src: dict[int, dict[int, list[TransferSlot]]] = {}
    all_waves: set[int] = set()
    for src_rank, slots in schedule_slots_by_src.items():
        wmap: dict[int, list[TransferSlot]] = defaultdict(list)
        for slot in slots:
            w = getattr(slot, "wave_id", 0)
            wmap[w].append(slot)
            all_waves.add(w)
        waves_by_src[src_rank] = wmap

    for wave_id in sorted(all_waves):
        max_steps = max((len(wmap.get(wave_id, ())) for wmap in waves_by_src.values()), default=0)
        for step in range(max_steps):
            active_slots: list[TransferSlot] = []
            written_ranges: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
            for src_rank in sorted(schedule_slots_by_src):
                wslots = waves_by_src[src_rank].get(wave_id)
                if not wslots or step >= len(wslots):
                    continue
                slot = wslots[step]
                p = slot.slot_id & 1
                active_slots.append(slot)
                h2d_bufs[src_rank][p].zero_()
                tx_bufs[src_rank][p].zero_()
                load_source_chunk_into_buffer(
                    slot,
                    actor_weights[src_rank],
                    h2d_bufs[src_rank][p],
                    quant_recipes=quant_recipes_by_src.get(src_rank) if quant_recipes_by_src else None,
                )
                if slot.remote_packs:
                    apply_rects_cpu(
                        slot.remote_packs, {"h2d_buf": h2d_bufs[src_rank][p]}, {"tx_buf": tx_bufs[src_rank][p]}
                    )
                for pw in slot.remote_writes:
                    lo, hi = pw.rx_offset, pw.rx_offset + pw.nbytes
                    for prev_lo, prev_hi, prev_src in written_ranges[(pw.dst_rank, p)]:
                        if lo < prev_hi and prev_lo < hi:
                            raise AssertionError(
                                f"RX lane overlap in wave={wave_id} dst={pw.dst_rank} p={p}: "
                                f"src={src_rank}[{lo}:{hi}] vs src={prev_src}[{prev_lo}:{prev_hi}]"
                            )
                    written_ranges[(pw.dst_rank, p)].append((lo, hi, src_rank))
                    dst_rx = rx_bufs.setdefault(
                        pw.dst_rank, [torch.zeros(slot_bytes, dtype=torch.uint8) for _ in range(2)]
                    )
                    dst_rx[p][lo:hi].copy_(tx_bufs[src_rank][p][pw.tx_offset : pw.tx_offset + pw.nbytes])
            for slot in active_slots:
                p = slot.slot_id & 1
                for dst_rank, rects in slot.local_ipc_scatters.items():
                    apply_rects_cpu(rects, {"h2d_buf": h2d_bufs[slot.src_rank][p]}, rollout_weights[dst_rank])
                for dst_rank, rects in slot.remote_scatters.items():
                    buf_owner = slot.relay_sources.get(dst_rank, dst_rank)
                    apply_rects_cpu(rects, {"rx_buf": rx_bufs[buf_owner][p]}, rollout_weights[dst_rank])

    for group in replica_collective_groups:
        coll_buf = torch.zeros(group.bucket_bytes, dtype=torch.uint8)
        for step in group.steps:
            owner_rank = group.member_ranks[step.owner_group_rank]
            coll_buf[: step.total_bytes].zero_()
            apply_rects_cpu(
                _invert_collective_rects(step.unpack_rects), rollout_weights[owner_rank], {"coll_buf": coll_buf}
            )
            for g_rank, m_rank in enumerate(group.member_ranks):
                if g_rank != step.owner_group_rank:
                    apply_rects_cpu(step.unpack_rects, {"coll_buf": coll_buf}, rollout_weights[m_rank])
