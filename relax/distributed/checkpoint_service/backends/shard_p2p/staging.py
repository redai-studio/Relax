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
import os
import struct
import time
import uuid
from collections import defaultdict
from contextlib import AbstractContextManager, nullcontext
from multiprocessing import shared_memory
from typing import TYPE_CHECKING, Any

import torch
import torch.multiprocessing.reductions as _torch_reductions

from .common import IPC_DTYPES
from .schedule import DEFAULT_SLOT_BYTES, RectOp, TransferSlot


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


class _ShmSignalBase:
    """Shared POSIX SHM lifecycle base (`ctypes.c_uint64` view + `atexit` +
    idempotent `close`/`__del__`)."""

    def __init__(self, name: str, *, create: bool, num_words: int) -> None:
        self.name = name
        self._owner = create
        self._closed = False
        self._words: Any = None
        self._shm = shared_memory.SharedMemory(name=name, create=create, size=num_words * 8)
        if not create:
            # Python 3.12 registers attached SharedMemory objects with resource_tracker;
            # unregister non-owners so attaching workers never unlink the owner's SHM on exit.
            try:
                from multiprocessing import resource_tracker

                resource_tracker.unregister(self._shm._name, "shared_memory")
            except Exception:
                pass
        self._words = (ctypes.c_uint64 * num_words).from_buffer(self._shm.buf)
        if create:
            for i in range(num_words):
                self._words[i] = 0

    def close(self) -> None:
        if self._closed:
            return
        self._words = None
        shm = getattr(self, "_shm", None)
        if shm is not None:
            try:
                shm.close()
            except BufferError:
                # An external buffer view is still alive; leave _closed=False so a later
                # close/atexit call can finish closing and unlinking cleanly.
                return
            except Exception:
                pass
            if self._owner:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
                except OSError:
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
        words = self._words
        for p in (0, 1):
            val = int(words[base + p])
            if val != 0 and val != seen[p]:
                seen[p] = val
                ver, sid_plus_one = _unpack_u64(val)
                events.append((ver, sid_plus_one - 1))
        return events

    def signal_ready(self, version: int, slot_id: int) -> None:
        self._words[slot_id & 1] = _pack_u64(version, slot_id + 1)

    def poll_ready(self) -> list[tuple[int, int]]:
        return self._poll_pair(0, self._last_ready_seen)

    def signal_ack(self, version: int, slot_id: int) -> None:
        self._words[2 + (slot_id & 1)] = _pack_u64(version, slot_id + 1)

    def poll_ack(self) -> list[tuple[int, int]]:
        return self._poll_pair(2, self._last_ack_seen)


class MultiplexedIpcSignalChannel(_ShmSignalBase):
    """Lock-free, O(1)-channel-count POSIX SHM SPSC ring multiplexing all
    `src_ranks` sharing one same-host `(relay_rank, follower_rank)` GPU pair.

    Each aligned `ctypes.c_uint64` entry packs:
    - bit 63:      wrap phase (`((idx >> cap_shift) & 1) ^ 1`)
    - bits 47..62: `src_idx` (16-bit index into `src_ranks`)
    - bits 24..46: `slot_id` (23-bit slot id)
    - bits 0..23:  `version & 0xFFFFFF`
    """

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
        words, mask, cap_shift, src_ranks = self._words, self._mask, self._cap_shift, self.src_ranks
        while True:
            expected_phase = ((cons >> cap_shift) & 1) ^ 1
            word = int(words[base + (cons & mask)])
            if ((word >> 63) & 1) != expected_phase:
                break
            events.append(
                (src_ranks[(word >> 47) & _MUX_SRC_MASK], word & _MUX_VER_MASK, (word >> 24) & _MUX_SLOT_MASK)
            )
            cons += 1
        return events, cons

    def signal_ready(self, src_rank: int, version: int, slot_id: int) -> None:
        idx = self._ready_prod
        self._words[idx & self._mask] = self._pack_entry(idx, src_rank, version, slot_id)
        self._ready_prod = idx + 1

    def poll_ready(self) -> list[tuple[int, int, int]]:
        events, self._ready_cons = self._poll_ring(0, self._ready_cons)
        return events

    def signal_ack(self, src_rank: int, version: int, slot_id: int) -> None:
        idx = self._ack_prod
        self._words[self._cap + (idx & self._mask)] = self._pack_entry(idx, src_rank, version, slot_id)
        self._ack_prod = idx + 1

    def poll_ack(self) -> list[tuple[int, int, int]]:
        events, self._ack_cons = self._poll_ring(self._cap, self._ack_cons)
        return events


def export_ipc_buffer(tensor: torch.Tensor) -> dict[str, Any]:
    """Export one permanent CUDA IPC handle for a contiguous 2D staging
    buffer."""
    if not tensor.is_cuda or not tensor.is_contiguous() or tensor.ndim != 2:
        raise ValueError("Staging IPC export requires a contiguous 2D CUDA tensor")
    reduce_fn = getattr(_torch_reductions, "_reduce_tensor_original", _torch_reductions.reduce_tensor)
    rebuild, args = reduce_fn(tensor.detach())
    valid_rebuilds = tuple(
        fn
        for fn in (
            getattr(_torch_reductions, "rebuild_cuda_tensor", None),
            getattr(_torch_reductions, "_rebuild_cuda_tensor_original", None),
        )
        if fn is not None
    )
    if rebuild not in valid_rebuilds or len(args) != 15 or args[10]:
        raise RuntimeError(
            "Unsupported PyTorch CUDA IPC reduction protocol: "
            f"rebuild={rebuild!r}, nargs={len(args)}, requires_grad={args[10] if len(args) > 10 else None}"
        )
    return {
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


def import_ipc_buffer(payload: Mapping[str, Any], device_index: int) -> torch.Tensor:
    """Map an Actor's permanent staging buffer directly into the consumer GPU
    context."""
    dtype = IPC_DTYPES[payload["dtype"]]
    rebuild_fn = getattr(_torch_reductions, "_rebuild_cuda_tensor_original", _torch_reductions.rebuild_cuda_tensor)
    return rebuild_fn(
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


def group_rects_cpu(
    rects: Sequence[RectOp],
    src_ptrs: Mapping[str, int],
    dst_ptrs: Mapping[str, int],
) -> dict[tuple[int, int, int], torch.Tensor]:
    """Group RectOps into CPU int64 descriptor tensors ready for
    `static_meta.copy_()`.

    Grouping by ``(elements, columns, itemsize)`` ensures zero padded
    rectangles inside `rectangle_kernel.launch()`.
    """
    grouped: dict[tuple[int, int, int], list[list[int]]] = defaultdict(list)
    for op in rects:
        itemsize = op.itemsize
        if itemsize <= 0 or (
            op.row_bytes % itemsize != 0
            or op.src_offset % itemsize != 0
            or op.dst_offset % itemsize != 0
            or op.src_stride % itemsize != 0
            or op.dst_stride % itemsize != 0
        ):
            raise ValueError(
                f"Misaligned RectOp for itemsize={itemsize}: "
                f"src_off={op.src_offset} dst_off={op.dst_offset} "
                f"row_bytes={op.row_bytes} src_stride={op.src_stride} dst_stride={op.dst_stride}"
            )
        cols = op.row_bytes // itemsize
        elems = op.rows * cols
        grouped[(elems, cols, itemsize)].append(
            [
                src_ptrs[op.src_key],
                dst_ptrs[op.dst_key],
                op.src_offset // itemsize,
                op.dst_offset // itemsize,
                cols,
                op.src_stride // itemsize,
                op.dst_stride // itemsize,
            ]
        )
    return {key: torch.tensor(rows, dtype=torch.int64, device="cpu") for key, rows in grouped.items()}


def launch_static_rects(
    cpu_groups: Mapping[tuple[int, int, int], torch.Tensor],
    static_meta: torch.Tensor,
    stream: torch.cuda.Stream | None = None,
    *,
    verify: bool = False,
    grouped_ops: Mapping[tuple[int, int, int], Sequence[RectOp]] | None = None,
    pinned_meta_ring: _PinnedMetaRing | None = None,
) -> list[str]:
    """Execute 2D batched copies using pre-allocated `static_meta` (ZERO GPU
    allocs in steady state; optional Triton bit-exact `verify=True` audit).

    When ``pinned_meta_ring`` is supplied and ``not verify``, packs all shape
    groups for this call contiguously into a ring-buffered pinned CPU mirror
    and issues ONE async ``non_blocking=True`` H2D copy into ``static_meta``,
    eliminating per-shape-group ``cudaStreamSynchronize`` stalls.
    """
    from .rectangle_kernel import BLOCK_SIZE, launch

    max_rows = static_meta.shape[0]
    mismatches: list[str] = []
    ctx = torch.cuda.stream(stream) if stream is not None else nullcontext()
    with ctx:
        if not verify and pinned_meta_ring is not None and static_meta.is_cuda and cpu_groups:
            total_rects = sum(int(t.shape[0]) for t in cpu_groups.values())
            if 0 < total_rects <= max_rows:
                cur_stream = stream if stream is not None else torch.cuda.current_stream(static_meta.device)
                pinned_buf, done_ev = pinned_meta_ring.acquire(total_rects)
                slices: list[tuple[int, int, int, int, int]] = []
                cursor = 0
                for (elements, columns, itemsize), cpu_desc in cpu_groups.items():
                    count = int(cpu_desc.shape[0])
                    if count <= 0:
                        continue
                    pinned_buf[cursor : cursor + count].copy_(cpu_desc)
                    slices.append((cursor, count, elements, columns, itemsize))
                    cursor += count
                if cursor > 0:
                    static_meta[:cursor].copy_(pinned_buf[:cursor], non_blocking=True)
                    done_ev.record(cur_stream)
                    for off, count, elements, columns, itemsize in slices:
                        launch(static_meta[off : off + count], elements, columns, itemsize=itemsize)
                return mismatches

        for key, cpu_desc in cpu_groups.items():
            elements, columns, itemsize = key
            total = cpu_desc.shape[0]
            tiles_per_rect = (elements + BLOCK_SIZE - 1) // BLOCK_SIZE
            for start in range(0, total, max_rows):
                end = min(total, start + max_rows)
                count = end - start
                view = static_meta[:count]
                view.copy_(cpu_desc[start:end], non_blocking=False)
                if not verify:
                    launch(view, elements, columns, itemsize=itemsize)
                else:
                    checks = torch.ones((count, tiles_per_rect), dtype=torch.int32, device=static_meta.device)
                    launch(view, elements, columns, checks=checks.reshape(-1), itemsize=itemsize)
                    if checks.any().item():
                        bad_local = checks.any(dim=1).nonzero(as_tuple=False).flatten().tolist()
                        ops = grouped_ops.get(key) if grouped_ops is not None else None
                        for idx in bad_local[:10]:
                            if ops is not None and start + idx < len(ops):
                                op = ops[start + idx]
                                mismatches.append(
                                    f"{op.dst_key}@off={op.dst_offset}(rows={op.rows},row_bytes={op.row_bytes})"
                                )
                            else:
                                mismatches.append(f"rect[{key}][{start + idx}]")
    return mismatches


class _PinnedMetaRing:
    """Small event-synchronized ring of pinned CPU `(N, 7)` int64 descriptor
    buffers so async H2D copies of `static_meta` never stall or race across
    consecutive slots/senders."""

    def __init__(self, max_rows: int, *, slots: int = 8) -> None:
        self._max_rows = max_rows
        self._slots = max(2, slots)
        self._bufs = [torch.empty((max_rows, 7), dtype=torch.int64, pin_memory=True) for _ in range(self._slots)]
        self._events = [torch.cuda.Event() for _ in range(self._slots)]
        self._used = [False] * self._slots
        self._cursor = 0

    def acquire(self, rows: int) -> tuple[torch.Tensor, torch.cuda.Event]:
        idx = self._cursor
        self._cursor = (idx + 1) % self._slots
        if self._used[idx]:
            self._events[idx].synchronize()
        self._used[idx] = True
        return self._bufs[idx], self._events[idx]


class _PinnedH2DRing:
    """Ring-buffered pinned CPU staging + CUDA events for zero-stall async H2D
    copies from unpinned pageable CPU parameters (`--no-pin-cpu-params`)."""

    def __init__(self, chunk_bytes: int = 32 * 1024 * 1024, *, slots: int = 4) -> None:
        self._chunk_bytes = max(1024 * 1024, int(chunk_bytes))
        self._slots = max(2, int(slots))
        self._bufs = [torch.empty(self._chunk_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(self._slots)]
        self._events = [torch.cuda.Event() for _ in range(self._slots)]
        self._used = [False] * self._slots
        self._cursor = 0

    def copy_cpu_u8_to_gpu(self, src_u8: torch.Tensor, dst_gpu_u8: torch.Tensor, stream: torch.cuda.Stream) -> None:
        nbytes = int(src_u8.numel())
        if nbytes == 0:
            return
        if src_u8.is_pinned():
            dst_gpu_u8[:nbytes].copy_(src_u8, non_blocking=True)
            return
        off = 0
        chunk = self._chunk_bytes
        while off < nbytes:
            c = min(chunk, nbytes - off)
            idx = self._cursor
            self._cursor = (idx + 1) % self._slots
            if self._used[idx]:
                self._events[idx].synchronize()
            self._bufs[idx][:c].copy_(src_u8[off : off + c])
            dst_gpu_u8[off : off + c].copy_(self._bufs[idx][:c], non_blocking=True)
            self._events[idx].record(stream)
            self._used[idx] = True
            off += c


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


DEFAULT_MAX_INFLIGHT_RDMA_WRITES = 8  # Bounds instantaneous RDMA fan-out burst while saturating 400Gb/s NIC BDP


def _resolve_max_inflight_writes(max_inflight_writes: int | None) -> int:
    """Resolve per-buffer in-flight RDMA write cap (`0` = unlimited)."""
    if max_inflight_writes is not None:
        return max(0, int(max_inflight_writes))
    return DEFAULT_MAX_INFLIGHT_RDMA_WRITES


class StagingPool:
    """Persistent bounded double-buffered GPU staging memory for one Actor or
    Rollout rank.

    Allocated ONCE inside `torch_memory_saver.disable()` so:
    - Actor & Rollout keep native TMS enabled;
    - SGLang target weights are never registered with `ibv_reg_mr`;
    - Steady-state weight sync performs ZERO dynamic GPU allocations.
    """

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
    ) -> None:
        self.device = device
        self.slot_bytes = slot_bytes
        self._max_static_rects = max_static_rects
        self._agent_prefix = agent_prefix
        self.h2d_buf: torch.Tensor | None = None
        self.tx_bufs: list[torch.Tensor] = []
        self._rx_storage: torch.Tensor | None = None
        self.rx_bufs: list[torch.Tensor] = []
        self.static_meta: torch.Tensor | None = None
        self.pinned_meta_ring: _PinnedMetaRing | None = None
        self._pinned_h2d_ring: _PinnedH2DRing | None = None
        self._quant_scratch_u8: torch.Tensor | None = None
        self.agent: Any = None
        self._registrations: list[Any] = []
        self._peer_names: dict[int, str] = {}
        self._peer_meta_b64: dict[int, str] = {}
        self._peer_rx_ptrs: dict[int, tuple[int, int, int]] = {}  # dst_rank -> (ptr0, ptr1, dev_idx)
        self.imported_ipc_bufs: dict[int, torch.Tensor] = {}  # same-host src_rank -> mapped (2, slot_bytes)
        self.imported_relay_ipc_bufs: dict[int, torch.Tensor] = {}  # same-host relay_rank -> mapped (2, slot_bytes)
        self._live_pack_cache: dict[int, tuple[RectOp, ...]] = {}

        with _tms_disable_ctx():
            if device.type == "cuda" and (allocate_h2d or allocate_tx or allocate_rx or allocate_static_meta):
                torch.cuda.set_device(device)
                self.static_meta = torch.empty((2, max_static_rects, 7), dtype=torch.int64, device=device)
                self.pinned_meta_ring = _PinnedMetaRing(max_static_rects)
            if allocate_h2d:
                self.h2d_buf = torch.empty((2, slot_bytes), dtype=torch.uint8, device=device)
            if allocate_tx:
                self.tx_bufs = [torch.empty(slot_bytes, dtype=torch.uint8, device=device) for _ in range(2)]
            if allocate_rx:
                self._rx_storage = torch.empty((2, slot_bytes), dtype=torch.uint8, device=device)
                self.rx_bufs = [self._rx_storage[0], self._rx_storage[1]]
            if (allocate_tx or allocate_rx) and device.type == "cuda":
                self.agent = create_nixl_agent(agent_prefix, device=device)
                for buf in self.tx_bufs:
                    self._registrations.append(self.agent.register_memory(buf))
                for buf in self.rx_bufs:
                    self._registrations.append(self.agent.register_memory(buf))

    def ensure_rx_allocated(self, *, agent_prefix: str | None = None) -> None:
        """Lazily allocate `2 x slot_bytes` `rx_buf` storage and NIXL agent
        only on ranks that actually receive cross-host RDMA writes (saves 256
        MiB/GPU on single-node ranks and multi-node relay followers)."""
        if self.rx_bufs:
            return
        prefix = agent_prefix or self._agent_prefix
        with _tms_disable_ctx():
            if self.device.type == "cuda":
                torch.cuda.set_device(self.device)
                if self.static_meta is None:
                    self.static_meta = torch.empty(
                        (2, self._max_static_rects, 7), dtype=torch.int64, device=self.device
                    )
                    self.pinned_meta_ring = _PinnedMetaRing(self._max_static_rects)
            self._rx_storage = torch.empty((2, self.slot_bytes), dtype=torch.uint8, device=self.device)
            self.rx_bufs = [self._rx_storage[0], self._rx_storage[1]]
            if self.device.type == "cuda":
                if self.agent is None:
                    self.agent = create_nixl_agent(prefix, device=self.device)
                for buf in self.rx_bufs:
                    self._registrations.append(self.agent.register_memory(buf))

    def endpoint_metadata(self) -> dict[str, Any]:
        """Serialize fixed buffer metadata once at session setup (never per
        step)."""
        return {
            "slot_bytes": self.slot_bytes,
            "device_index": self.device.index if self.device.type == "cuda" else -1,
            "rx_ptrs": [b.data_ptr() for b in self.rx_bufs],
            "agent_metadata": (
                base64.b64encode(self.agent.get_agent_metadata()).decode() if self.agent is not None else ""
            ),
        }

    def export_h2d_ipc(self) -> dict[str, Any]:
        """Export one fresh CUDA IPC handle for `h2d_buf` (call once per local
        consumer)."""
        if self.h2d_buf is None:
            raise RuntimeError("StagingPool has no h2d_buf to export")
        return export_ipc_buffer(self.h2d_buf)

    def export_rx_ipc(self) -> dict[str, Any]:
        """Export one fresh CUDA IPC handle for `_rx_storage` (call once per
        same-host relay follower)."""
        if self._rx_storage is None:
            raise RuntimeError("StagingPool has no rx_buf storage to export")
        return export_ipc_buffer(self._rx_storage)

    def _import_ipc(
        self,
        bufs: dict[int, torch.Tensor],
        peer_rank: int,
        payload: Mapping[str, Any],
    ) -> None:
        if self.device.type != "cuda":
            raise RuntimeError("CUDA IPC import requires a CUDA StagingPool")
        # Keep any existing tensor alive during import_ipc_buffer so PyTorch's
        # `rebuild_cuda_tensor` hits `shared_cache` (avoiding redundant IPC open)
        # AND releases the producer's newly exported ref counter via `_release_ipc_counter`.
        prev = bufs.get(peer_rank)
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

    @staticmethod
    def _peer_fingerprint(meta: Mapping[str, Any]) -> tuple[str, tuple[int, int, int] | None]:
        meta_b64 = meta.get("agent_metadata") or ""
        rx_ptrs = meta.get("rx_ptrs") or []
        new_rx = (int(rx_ptrs[0]), int(rx_ptrs[1]), int(meta["device_index"])) if len(rx_ptrs) == 2 else None
        return meta_b64, new_rx

    def sync_peers(self, desired_peers: Mapping[int, Mapping[str, Any]]) -> None:
        """Synchronize remote NIXL peer table safely across failover rank
        permutations: disconnect ALL removed or changed ranks BEFORE connecting
        any new/shifted rank so NIXL never sees duplicate agent metadata."""
        desired_keys = set(desired_peers.keys())
        for stale_rank in sorted(set(self._peer_names) - desired_keys):
            self.disconnect_peer(stale_rank)
        for peer_rank in sorted(desired_keys):
            if peer_rank not in self._peer_names:
                continue
            meta_b64, new_rx = self._peer_fingerprint(desired_peers[peer_rank])
            if self._peer_meta_b64.get(peer_rank) != meta_b64 or self._peer_rx_ptrs.get(peer_rank) != new_rx:
                self.disconnect_peer(peer_rank)
        for peer_rank in sorted(desired_keys):
            self.connect_peer(peer_rank, desired_peers[peer_rank])

    def _peer_name_lookup(self) -> dict[Any, int]:
        """Map both `str` and `bytes` forms of NIXL agent names to peer rank.

        NIXL's `add_remote_agent()` returns `bytes` in some builds while
        `get_new_notifs()` keys its returned dict by `str`.
        """
        lookup: dict[Any, int] = {}
        for rank, name in self._peer_names.items():
            lookup[name] = rank
            if isinstance(name, (bytes, bytearray)):
                lookup[name.decode("utf-8")] = rank
            elif isinstance(name, str):
                lookup[name.encode("utf-8")] = rank
        return lookup

    def connect_peer(self, peer_rank: int, meta: Mapping[str, Any]) -> None:
        meta_b64, new_rx = self._peer_fingerprint(meta)
        if self.agent is None or not meta_b64:
            return
        if peer_rank in self._peer_names:
            if self._peer_meta_b64.get(peer_rank) == meta_b64 and self._peer_rx_ptrs.get(peer_rank) == new_rx:
                return
            self.disconnect_peer(peer_rank)
        peer_name = self.agent.add_remote_agent(base64.b64decode(meta_b64))
        self._peer_names[peer_rank] = peer_name
        self._peer_meta_b64[peer_rank] = meta_b64
        if new_rx is not None:
            self._peer_rx_ptrs[peer_rank] = new_rx

    def disconnect_peer(self, peer_rank: int) -> None:
        """Isolate and remove a single unhealthy/removed engine without
        affecting others."""
        peer_name = self._peer_names.pop(peer_rank, None)
        self._peer_meta_b64.pop(peer_rank, None)
        self._peer_rx_ptrs.pop(peer_rank, None)
        if peer_name is not None and self.agent is not None:
            self.agent.remove_remote_agent(peer_name)

    def post_rdma_write(
        self,
        dst_rank: int,
        ping: int,
        tx_offset: int,
        rx_offset: int,
        nbytes: int,
        *,
        version: int,
        slot_id: int,
    ) -> tuple[Any, bool]:
        """Post one contiguous NIXL RDMA Write piggybacking the 8-byte
        `(version, slot_id)` notif."""
        if self.agent is None:
            raise RuntimeError("NIXL agent not initialized on StagingPool")
        peer_name = self._peer_names[dst_rank]
        rx_ptr0, rx_ptr1, rx_dev = self._peer_rx_ptrs[dst_rank]
        rx_base = rx_ptr0 if ping == 0 else rx_ptr1
        src_ptr = self.tx_bufs[ping].data_ptr() + tx_offset
        dst_ptr = rx_base + rx_offset
        msg = pack_notif(version, slot_id)

        src_desc = self.agent.get_xfer_descs([(src_ptr, nbytes, self.device.index)], "VRAM")
        dst_desc = self.agent.get_xfer_descs([(dst_ptr, nbytes, rx_dev)], "VRAM")
        hdl = self.agent.initialize_xfer("WRITE", src_desc, dst_desc, peer_name, notif_msg=msg)
        st = self.agent.transfer(hdl)
        if st not in ("DONE", "PROC"):
            self.agent.release_xfer_handle(hdl)
            raise RuntimeError(f"NIXL transfer failed with state={st}")
        if st == "DONE":
            self.agent.release_xfer_handle(hdl)
            return None, False
        return hdl, True

    def get_live_remote_packs(self, slot: TransferSlot) -> tuple[RectOp, ...]:
        """Return cached address-free live-GPU `RectOp`s for `slot`."""
        key = id(slot)
        cached = self._live_pack_cache.get(key)
        if cached is None:
            cached = remap_remote_packs_to_live_params(slot)
            self._live_pack_cache[key] = cached
        return cached

    def ensure_pinned_h2d_ring(self) -> _PinnedH2DRing | None:
        if self.device.type != "cuda":
            return None
        if self._pinned_h2d_ring is None:
            self._pinned_h2d_ring = _PinnedH2DRing()
        return self._pinned_h2d_ring

    def ensure_quant_scratch(self, min_bytes: int) -> torch.Tensor:
        if self._quant_scratch_u8 is None or int(self._quant_scratch_u8.numel()) < min_bytes:
            alloc_bytes = max(32 * 1024 * 1024, ((min_bytes + 4095) // 4096) * 4096)
            torch.cuda.set_device(self.device)
            self._quant_scratch_u8 = torch.empty(alloc_bytes, dtype=torch.uint8, device=self.device)
        return self._quant_scratch_u8

    def release_quant_scratch(self) -> None:
        self._quant_scratch_u8 = None

    def clear_live_pack_cache(self) -> None:
        self._live_pack_cache.clear()

    def close(self) -> None:
        self._live_pack_cache.clear()
        self._quant_scratch_u8 = None
        self.imported_ipc_bufs.clear()
        self.imported_relay_ipc_bufs.clear()
        for peer_rank in list(self._peer_names):
            try:
                self.disconnect_peer(peer_rank)
            except Exception:
                pass
        for reg in list(self._registrations):
            if self.agent is not None:
                try:
                    self.agent.deregister_memory(reg)
                except Exception:
                    pass
        self._registrations.clear()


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


def load_source_chunk_into_buffer(
    slot: TransferSlot,
    source_tensors: Mapping[str, torch.Tensor],
    h2d_view: torch.Tensor,
    *,
    stream: torch.cuda.Stream | None = None,
    flat_u8_cache: dict[str, torch.Tensor] | None = None,
    quant_recipes: Mapping[str, Any] | None = None,
    pool: StagingPool | None = None,
    quant_cache: _BoundedQuantCache | None = None,
    quant_uses: dict[tuple[int, str, str, str], int] | None = None,
) -> None:
    """Copy a slot's contiguous source slices from CPU (pinned or unpinned) or
    GPU into `h2d_view`, performing online FP8/MXFP4 quantization inside the
    slot when ``param_name`` maps to a ``QuantizedSourceRecipe``."""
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
                    entry = pair_full_slices.setdefault(pkey, {})
                    if recipe.part not in entry:
                        entry[recipe.part] = (buf_off, nbytes, recipe.src_rows * recipe.src_cols)

    is_cuda_dst = h2d_view.is_cuda
    cur_stream = (
        (stream if stream is not None else torch.cuda.current_stream(h2d_view.device)) if is_cuda_dst else None
    )

    h2d_copy_fn = None
    if is_cuda_dst and pool is not None and cur_stream is not None:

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
    ctx = torch.cuda.stream(stream) if stream is not None else nullcontext()
    with ctx:
        for param_name, param_off, buf_off, nbytes in slot.source_chunk.param_slices:
            recipe = quant_recipes.get(param_name) if quant_recipes else None
            if recipe is not None:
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
                            packed_out = h2d_view[w_off : w_off + w_nb].view(recipe.src_rows, recipe.src_cols // 2)
                            scale_out = h2d_view[s_off : s_off + s_nb].view(recipe.src_rows, recipe.src_cols // 32)
                            materialize_quantized_pair(
                                source_tensors[recipe.base_param],
                                recipe,
                                device=h2d_view.device,
                                h2d_copy_fn=h2d_copy_fn,
                                packed_out=packed_out,
                                scale_out=scale_out,
                            )
                            pair_refcount[pkey] = 0
                            direct_done.add(pkey)
                            continue
                pair = active_quant_cache.get(pkey)
                newly_created = pair is None
                if pair is None:
                    pair = materialize_quantized_pair(
                        source_tensors[recipe.base_param],
                        recipe,
                        device=h2d_view.device,
                        h2d_copy_fn=h2d_copy_fn,
                    )
                part_tensor = pair[0] if recipe.part == "w" else pair[1]
                src_u8 = part_tensor.contiguous().reshape(-1).view(torch.uint8)
                h2d_view[buf_off : buf_off + nbytes].copy_(
                    src_u8[param_off : param_off + nbytes], non_blocking=is_cuda_dst
                )
                rem = pair_refcount[pkey] - 1
                pair_refcount[pkey] = rem
                if rem <= 0:
                    active_quant_cache.pop(pkey)
                elif newly_created:
                    active_quant_cache.put(pkey, pair)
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
            if (
                is_cuda_dst
                and src_slice.device.type == "cpu"
                and not src_slice.is_pinned()
                and pool is not None
                and cur_stream is not None
            ):
                pool.ensure_pinned_h2d_ring().copy_cpu_u8_to_gpu(
                    src_slice, h2d_view[buf_off : buf_off + nbytes], cur_stream
                )
            else:
                h2d_view[buf_off : buf_off + nbytes].copy_(
                    src_slice,
                    non_blocking=(is_cuda_dst and src_slice.device.type == "cpu"),
                )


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
    profile_out: dict[str, Any] | None = None,
) -> None:
    """Single-thread non-blocking Ping-Pong sender loop (Colocate CPU or Async
    GPU).

    Maintains strict 2-slot backpressure: slot `s` waits until all local + remote
    receivers of slot `s - 2` have returned their 8-byte `(version, s - 2)` ACK.
    Applies bounded per-buffer in-flight RDMA write pacing (`max_inflight_writes`)
    over host/rank-rotated `slot.remote_writes` to prevent switch Incast bursts.
    """
    if not slots:
        return
    assert pool.static_meta is not None
    device = pool.device
    h2d_stream = torch.cuda.Stream(device=device)
    pack_stream = torch.cuda.Stream(device=device)
    # Wait for any caller-stream writes (e.g. optimizer.step() on live GPU params)
    # before H2D/D2D staging or live-GPU Triton 2D Pack reads them.
    caller_done = torch.cuda.Event()
    caller_done.record(torch.cuda.current_stream(device))
    h2d_stream.wait_event(caller_done)
    pack_stream.wait_event(caller_done)
    h2d_done = [torch.cuda.Event() for _ in range(2)]

    # Remaining ACKs per slot_id = set of dst_ranks not yet ACKed (local + remote)
    remaining_acks: dict[int, set[int]] = {
        slot.slot_id: set(slot.local_ipc_scatters.keys()) | {w.dst_rank for w in slot.remote_writes} for slot in slots
    }
    unacked_slots = sum(1 for req in remaining_acks.values() if req)
    # Reverse map peer_name -> dst_rank for decoding NIXL ack notifications (handles bytes & str keys)
    peer_name_to_rank = pool._peer_name_lookup()
    flat_u8_cache: dict[str, torch.Tensor] = {}
    inflight_cap = _resolve_max_inflight_writes(max_inflight_writes)

    inflight_xfers: list[list[tuple[Any, bool]]] = [[], []]
    pending_writes: list[collections.deque[tuple[int, Any]]] = [collections.deque(), collections.deque()]
    packing: list[tuple[TransferSlot, torch.cuda.Event, tuple[torch.Tensor, ...]] | None] = [None, None]
    next_idx = 0
    total_slots = len(slots)
    t_loop0 = time.monotonic()
    last_progress = t_loop0
    prof_h2d_s = 0.0
    prof_pack_s = 0.0
    prof_post_s = 0.0
    prof_writes = 0

    def mark_ack(slot_id: int, dst_rank: int) -> None:
        nonlocal unacked_slots, last_progress
        req = remaining_acks.get(slot_id)
        if req and dst_rank in req:
            req.discard(dst_rank)
            last_progress = time.monotonic()
            if not req:
                unacked_slots -= 1

    def _drain_pending_writes(p: int) -> None:
        nonlocal last_progress, prof_post_s, prof_writes
        q = pending_writes[p]
        if not q:
            return
        t0 = time.monotonic()
        while q and (inflight_cap == 0 or len(inflight_xfers[p]) < inflight_cap):
            sid, pw = q.popleft()
            hdl, owned = pool.post_rdma_write(
                pw.dst_rank,
                p,
                pw.tx_offset,
                pw.rx_offset,
                pw.nbytes,
                version=version,
                slot_id=sid,
            )
            prof_writes += 1
            last_progress = time.monotonic()
            if hdl is not None:
                inflight_xfers[p].append((hdl, owned))
        prof_post_s += time.monotonic() - t0

    # Track per-stream, per-wave quantized pair reuse across adjacent multi-slot
    # matrices under a bounded byte budget so split matrices / separated w+s
    # slots quantize once without accumulating VRAM across waves.
    quant_cache_budget = max(int(pool.slot_bytes) * 2, 64 * 1024 * 1024)
    h2d_quant_cache = _BoundedQuantCache(quant_cache_budget)
    h2d_quant_uses: dict[tuple[int, str, str, str], int] = {}
    live_quant_cache = _BoundedQuantCache(quant_cache_budget)
    live_quant_uses: dict[tuple[int, str, str, str], int] = {}
    if quant_recipes:
        for sl in slots:
            sl_wave = int(sl.wave_id)
            sl_has_cpu = any(
                source_tensors[quant_recipes[n].base_param if n in quant_recipes else n].device.type != "cuda"
                for n, _, _, _ in sl.source_chunk.param_slices
            )
            sl_uses_h2d = pool.h2d_buf is not None and (bool(sl.local_ipc_scatters) or sl_has_cpu)
            if sl_uses_h2d:
                for n, _, _, _ in sl.source_chunk.param_slices:
                    rec = quant_recipes.get(n)
                    if rec is not None:
                        pk = (sl_wave, rec.base_param, rec.sub_id, rec.quant_mode)
                        h2d_quant_uses[pk] = h2d_quant_uses.get(pk, 0) + 1
            else:
                seen_sl_pks: set[tuple[int, str, str, str]] = set()
                for n, _, _, _ in sl.source_chunk.param_slices:
                    rec = quant_recipes.get(n)
                    if rec is not None:
                        seen_sl_pks.add((sl_wave, rec.base_param, rec.sub_id, rec.quant_mode))
                for pk in seen_sl_pks:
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
                pending = [s.slot_id for s in slots if remaining_acks[s.slot_id]]
                missing = {s: sorted(remaining_acks[s])[:8] for s in pending[:3]}
                raise TimeoutError(
                    f"Shard P2P sender timed out at v={version}, pending_slots={pending[:8]}, missing_dsts={missing}"
                )

            # 1. Drain remote 8B NIXL ACKs
            if pool.agent is not None:
                for sender_name, msgs in pool.agent.get_new_notifs().items():
                    dst_rank = peer_name_to_rank.get(sender_name)
                    if dst_rank is None:
                        continue
                    for msg in msgs:
                        rver, rslot = unpack_notif(msg)
                        if rver == (version & 0xFFFFFFFF):
                            mark_ack(rslot, dst_rank)

            # 2. Drain same-node IPC ACKs
            if local_ack_poll is not None:
                for dst_rank, rver, rslot in local_ack_poll():
                    if rver == (version & 0xFFFFFFFF):
                        mark_ack(rslot, dst_rank)

            # 3. Poll in-flight NIXL RDMA transfers and admit paced pending writes
            for p in (0, 1):
                if inflight_xfers[p]:
                    still_running: list[tuple[Any, bool]] = []
                    for hdl, owned in inflight_xfers[p]:
                        st = pool.agent.check_xfer_state(hdl)
                        if st == "DONE":
                            last_progress = time.monotonic()
                            if owned:
                                pool.agent.release_xfer_handle(hdl)
                        elif st == "PROC":
                            still_running.append((hdl, owned))
                        else:
                            if owned:
                                pool.agent.release_xfer_handle(hdl)
                            raise RuntimeError(f"NIXL transfer failed with state={st}")
                    inflight_xfers[p] = still_running
                if pending_writes[p]:
                    _drain_pending_writes(p)

            # 4. If a GPU H2D/Pack finished -> fire local IPC signal + enqueue paced remote NIXL writes
            for p in (0, 1):
                if packing[p] is not None and not inflight_xfers[p] and not pending_writes[p]:
                    slot, ev, _keepalive = packing[p]
                    if ev.query():
                        packing[p] = None
                        last_progress = time.monotonic()
                        if slot.local_ipc_scatters and local_signal_send is not None:
                            local_signal_send(version, slot.slot_id, sorted(slot.local_ipc_scatters.keys()))
                        if slot.remote_writes:
                            for pw in slot.remote_writes:
                                pending_writes[p].append((slot.slot_id, pw))
                            _drain_pending_writes(p)

            # 5. Launch next slot H2D + Triton 2D Pack when buffer p is free & (s - 2) acked
            if next_idx < total_slots:
                slot = slots[next_idx]
                p = slot.slot_id & 1
                prev_ready = next_idx < 2 or not remaining_acks[slots[next_idx - 2].slot_id]
                if prev_ready and not inflight_xfers[p] and not pending_writes[p] and packing[p] is None:
                    next_idx += 1
                    last_progress = time.monotonic()
                    # Determine if any source param in this chunk lives on CPU (Colocate/Hybrid) or uses local IPC
                    has_cpu_source = any(
                        source_tensors[
                            quant_recipes[name].base_param if quant_recipes and name in quant_recipes else name
                        ].device.type
                        != "cuda"
                        for name, _, _, _ in slot.source_chunk.param_slices
                    )
                    need_h2d_for_slot = bool(slot.local_ipc_scatters) or has_cpu_source
                    if need_h2d_for_slot and pool.h2d_buf is None:
                        raise RuntimeError(
                            f"Shard P2P slot {slot.slot_id} requires h2d_buf "
                            f"(local_ipc={bool(slot.local_ipc_scatters)}, has_cpu_source={has_cpu_source}) "
                            "but StagingPool has h2d_buf=None"
                        )
                    uses_h2d = pool.h2d_buf is not None and need_h2d_for_slot
                    keepalive: list[torch.Tensor] = []
                    if uses_h2d:
                        t_h0 = time.monotonic()
                        load_source_chunk_into_buffer(
                            slot,
                            source_tensors,
                            pool.h2d_buf[p],
                            stream=h2d_stream,
                            flat_u8_cache=flat_u8_cache,
                            quant_recipes=quant_recipes,
                            pool=pool,
                            quant_cache=h2d_quant_cache,
                            quant_uses=h2d_quant_uses,
                        )
                        h2d_done[p].record(h2d_stream)
                        prof_h2d_s += time.monotonic() - t_h0
                        t_p0 = time.monotonic()
                        with torch.cuda.stream(pack_stream):
                            pack_stream.wait_event(h2d_done[p])
                            if slot.remote_packs:
                                src_ptrs = {"h2d_buf": pool.h2d_buf[p].data_ptr()}
                                dst_ptrs = {"tx_buf": pool.tx_bufs[p].data_ptr()}
                                groups = group_rects_cpu(slot.remote_packs, src_ptrs, dst_ptrs)
                                launch_static_rects(
                                    groups,
                                    pool.static_meta[p],
                                    stream=pack_stream,
                                    pinned_meta_ring=pool.pinned_meta_ring,
                                )
                            ev = torch.cuda.Event()
                            ev.record(pack_stream)
                        prof_pack_s += time.monotonic() - t_p0
                    else:
                        # Async GPU live source: skip H2D completely, pack directly from live GPU params
                        # (or slot-local online quantized buffers released as soon as pack_stream completes).
                        from .quant_kernels import materialize_quantized_pair

                        t_p0 = time.monotonic()
                        slot_wave = int(slot.wave_id)
                        slot_live_pairs: dict[tuple[int, str, str, str], tuple[torch.Tensor, torch.Tensor]] = {}
                        with torch.cuda.stream(pack_stream):
                            if slot.remote_packs:
                                remapped = pool.get_live_remote_packs(slot)
                                src_ptrs: dict[str, int] = {}
                                for op in remapped:
                                    pname = op.src_key
                                    if pname in src_ptrs:
                                        continue
                                    recipe = quant_recipes.get(pname) if quant_recipes else None
                                    if recipe is not None:
                                        pkey = (slot_wave, recipe.base_param, recipe.sub_id, recipe.quant_mode)
                                        pair = slot_live_pairs.get(pkey)
                                        if pair is None:
                                            pair = live_quant_cache.get(pkey)
                                            if pair is None:
                                                pair = materialize_quantized_pair(
                                                    source_tensors[recipe.base_param], recipe, device=device
                                                )
                                            slot_live_pairs[pkey] = pair
                                            keepalive.extend(pair)
                                        part_t = pair[0] if recipe.part == "w" else pair[1]
                                        src_ptrs[pname] = part_t.data_ptr()
                                    else:
                                        t = source_tensors[pname]
                                        if t.device.type != "cuda" or not t.is_contiguous():
                                            raise RuntimeError(
                                                f"Live GPU pack requires contiguous CUDA tensor for {pname}, "
                                                f"got device={t.device} contiguous={t.is_contiguous()}"
                                            )
                                        src_ptrs[pname] = t.data_ptr()
                                groups = group_rects_cpu(remapped, src_ptrs, {"tx_buf": pool.tx_bufs[p].data_ptr()})
                                launch_static_rects(
                                    groups,
                                    pool.static_meta[p],
                                    stream=pack_stream,
                                    pinned_meta_ring=pool.pinned_meta_ring,
                                )
                            ev = torch.cuda.Event()
                            ev.record(pack_stream)
                        for pkey, pair in slot_live_pairs.items():
                            rem = live_quant_uses.get(pkey, 1) - 1
                            live_quant_uses[pkey] = rem
                            if rem <= 0:
                                live_quant_cache.pop(pkey)
                            elif pkey not in live_quant_cache:
                                live_quant_cache.put(pkey, pair)
                        prof_pack_s += time.monotonic() - t_p0
                    packing[p] = (slot, ev, tuple(keepalive))
    finally:
        for st in (h2d_stream, pack_stream):
            try:
                st.synchronize()
            except Exception:
                pass
        h2d_quant_cache.clear()
        live_quant_cache.clear()
        pool.release_quant_scratch()
        if pool.agent is not None:
            for p in (0, 1):
                for hdl, owned in inflight_xfers[p]:
                    if owned:
                        try:
                            pool.agent.release_xfer_handle(hdl)
                        except Exception:
                            pass
                inflight_xfers[p].clear()
        if profile_out is not None:
            total_s = time.monotonic() - t_loop0
            profile_out["slots"] = profile_out.get("slots", 0) + total_slots
            profile_out["writes"] = profile_out.get("writes", 0) + prof_writes
            profile_out["h2d_s"] = profile_out.get("h2d_s", 0.0) + prof_h2d_s
            profile_out["pack_s"] = profile_out.get("pack_s", 0.0) + prof_pack_s
            profile_out["post_s"] = profile_out.get("post_s", 0.0) + prof_post_s
            profile_out["total_s"] = profile_out.get("total_s", 0.0) + total_s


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
    timeout_s: float = 120.0,
    verify: bool = False,
) -> None:
    """Single-thread non-blocking receiver loop (0 ibv_reg_mr, 0 dynamic GPU
    allocs).

    Refreshes current SGLang parameter `data_ptr()` map once (~0.01 ms),
    receives same-node IPC signals, cross-node 8B NIXL notifs (with optional
    zero-memory same-host `rx_buf` CUDA-IPC relay fan-out to peer Rollout
    ranks), scatters via pre-allocated `static_meta`, and returns 8B ACKs upon
    CUDA event completion.
    """
    if not slots:
        return
    assert pool.static_meta is not None
    device = pool.device
    scatter_stream = torch.cuda.Stream(device=device)
    # Wait for prior caller-stream work (e.g. zero_params or inference forward) before scatter writes.
    caller_done = torch.cuda.Event()
    caller_done.record(torch.cuda.current_stream(device))
    scatter_stream.wait_event(caller_done)

    # Refresh live SGLang target data_ptr() ONCE per step (~0.01 ms, 0 ibv_reg_mr!)
    dst_ptrs = {name: tensor.data_ptr() for name, tensor in target_params.items()}
    slot_lookup: dict[tuple[int, int], TransferSlot] = {(s.src_rank, s.slot_id): s for s in slots}
    peer_name_to_rank = pool._peer_name_lookup()

    expected_count = len(slots)
    completed: set[tuple[int, int]] = set()
    # (src_rank, slot_id, kind, relay_rank, ev) where kind in {"local", "remote", "relay_in"}
    pending_scatters: collections.deque[tuple[int, int, str, int, torch.cuda.Event]] = collections.deque()
    leader_scatter_done: set[tuple[int, int]] = set()
    pending_relay_acks: dict[tuple[int, int], set[int]] = {}
    verify_failures: list[str] = []
    last_progress = time.monotonic()

    def _maybe_finish_remote_leader(src_rank: int, slot_id: int) -> None:
        nonlocal last_progress
        key = (src_rank, slot_id)
        if key in completed or key not in leader_scatter_done:
            return
        if pending_relay_acks.get(key):
            return
        pending_relay_acks.pop(key, None)
        pool.agent.send_notif(pool._peer_names[src_rank], pack_notif(version, slot_id))
        completed.add(key)
        last_progress = time.monotonic()

    def launch_slot_scatter(src_rank: int, slot_id: int, kind: str, relay_rank: int = -1) -> None:
        nonlocal last_progress
        last_progress = time.monotonic()
        slot = slot_lookup[(src_rank, slot_id)]
        p = slot_id & 1
        if kind == "local":
            rects = slot.local_ipc_scatters[dst_rank]
            src_ptrs = {"h2d_buf": pool.imported_ipc_bufs[src_rank][p].data_ptr()}
        elif kind == "relay_in":
            rects = slot.remote_scatters[dst_rank]
            src_ptrs = {"rx_buf": pool.imported_relay_ipc_bufs[relay_rank][p].data_ptr()}
        else:
            rects = slot.remote_scatters[dst_rank]
            src_ptrs = {"rx_buf": pool.rx_bufs[p].data_ptr()}
        groups = group_rects_cpu(rects, src_ptrs, dst_ptrs)
        ops_by_key: dict[tuple[int, int, int], list[RectOp]] | None = None
        if verify:
            ops_by_key = defaultdict(list)
            for op in rects:
                cols = op.row_bytes // op.itemsize
                ops_by_key[(op.rows * cols, cols, op.itemsize)].append(op)
        with torch.cuda.stream(scatter_stream):
            bad = launch_static_rects(
                groups,
                pool.static_meta[p],
                stream=scatter_stream,
                verify=verify,
                grouped_ops=ops_by_key,
                pinned_meta_ring=pool.pinned_meta_ring,
            )
            if bad and len(verify_failures) < 32:
                verify_failures.extend(bad[: 32 - len(verify_failures)])
            ev = torch.cuda.Event()
            ev.record(scatter_stream)
        pending_scatters.append((src_rank, slot_id, kind, relay_rank, ev))

    ver32 = version & 0xFFFFFFFF
    ver24 = version & _MUX_VER_MASK
    try:
        while len(completed) < expected_count:
            if time.monotonic() - last_progress > timeout_s:
                raise TimeoutError(
                    f"Shard P2P receiver rank={dst_rank} timed out at v={version}: {len(completed)}/{expected_count}"
                )

            # 1. Poll finished GPU scatters -> send 8B ACK (or mark leader scatter done) immediately
            while pending_scatters and pending_scatters[0][4].query():
                src_rank, slot_id, kind, relay_rank, _ = pending_scatters.popleft()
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

            # 2. Poll incoming cross-node 8B NIXL notifs (direct receiver or host relay leader)
            if pool.agent is not None:
                for sender_name, msgs in pool.agent.get_new_notifs().items():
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
                                    raise RuntimeError(
                                        f"Shard P2P relay leader rank={dst_rank} missing relay_signal_send callback"
                                    )
                                relay_signal_send(src_rank, version, rslot, followers)
                            if slot.remote_scatters.get(dst_rank):
                                launch_slot_scatter(src_rank, rslot, "remote")
                            else:
                                leader_scatter_done.add(key)
                                _maybe_finish_remote_leader(src_rank, rslot)

            # 3. Poll same-host relay follower ACKs (leader waits before ACKing remote Actor)
            if relay_ack_poll is not None:
                for src_rank, follower_rank, rver, rslot in relay_ack_poll():
                    if rver == ver24 or rver == ver32:
                        key = (src_rank, rslot)
                        rem = pending_relay_acks.get(key)
                        if rem is not None:
                            last_progress = time.monotonic()
                            rem.discard(follower_rank)
                            _maybe_finish_remote_leader(src_rank, rslot)

            # 4. Poll incoming same-host Actor IPC slot signals (colocate)
            if local_signal_poll is not None:
                for src_rank, rver, rslot in local_signal_poll():
                    if rver == ver32 and (src_rank, rslot) in slot_lookup:
                        launch_slot_scatter(src_rank, rslot, "local")

            # 5. Poll incoming same-host Rollout relay IPC slot signals (follower)
            if relay_in_signal_poll is not None:
                for src_rank, relay_rank, rver, rslot in relay_in_signal_poll():
                    if (rver == ver24 or rver == ver32) and (src_rank, rslot) in slot_lookup:
                        launch_slot_scatter(src_rank, rslot, "relay_in", relay_rank=relay_rank)

        scatter_stream.synchronize()
        if verify_failures:
            raise RuntimeError(
                f"Shard P2P Triton bit-exact consistency check failed on dst_rank={dst_rank} "
                f"(v={version}, mismatches={len(verify_failures)}): {verify_failures[:15]}"
            )
    finally:
        try:
            scatter_stream.synchronize()
        except Exception:
            pass


def execute_schedule_cpu_sim(
    schedule_slots_by_src: Mapping[int, Sequence[TransferSlot]],
    actor_weights: Mapping[int, Mapping[str, torch.Tensor]],
    rollout_weights: Mapping[int, Mapping[str, torch.Tensor]],
    slot_bytes: int,
    *,
    quant_recipes_by_src: Mapping[int, Mapping[str, Any]] | None = None,
) -> None:
    """Bit-exact CPU simulation of the full 5-stage Ping-Pong pipeline (for CPU
    unit tests).

    Exercises concurrent multi-sender fan-in into each dst's SHARED `2 * slot_bytes`
    `rx_buf` ring wave by wave (mirroring runtime Actor wave barriers): within each
    wave, all active senders write their slot into their exclusive RX lane in
    `rx_buf[dst][p]` BEFORE receivers scatter, directly verifying zero write-write
    lane collisions across concurrent senders.
    """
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
            # Phase A: ALL senders concurrently H2D, Pack, and RDMA-write step `step` of `wave_id`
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
            # Phase B: ALL receivers scatter both same-host IPC and shared/relayed rx_buf remote lanes
            for slot in active_slots:
                p = slot.slot_id & 1
                for dst_rank, rects in slot.local_ipc_scatters.items():
                    apply_rects_cpu(rects, {"h2d_buf": h2d_bufs[slot.src_rank][p]}, rollout_weights[dst_rank])
                for dst_rank, rects in slot.remote_scatters.items():
                    buf_owner = slot.relay_sources.get(dst_rank, dst_rank)
                    apply_rects_cpu(rects, {"rx_buf": rx_bufs[buf_owner][p]}, rollout_weights[dst_rank])
