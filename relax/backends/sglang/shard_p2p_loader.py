# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Minimal SGLang custom weight loader for Shard P2P.

Replaces V1's 1,500+ line loader/lease/guard/poison stack with 3 stateless-address ops:
1. `init_endpoint`: allocate fixed 2x128 MiB StagingPool + static_meta ONCE under
   `TMS.disable()`, register ONLY `rx_buf[2]` with NIXL, and return address-free
   `TargetRegionSpec` geometry (ordinary TP/GDN/QKV/Embed/LMHead + BF16/FP8/MXFP4 MoE).
2. `bind_schedule`: open 1 permanent CUDA IPC handle per same-host Actor, add remote
   Actor NIXL peers, and cache the address-free `SlotSchedule` for this worker rank.
3. `execute_sync`: refresh live SGLang `data_ptr()` (~0.01 ms, 0 `ibv_reg_mr`), run the
   non-blocking receiver loop, and trigger Qwen3.5 LazyValue refresh when needed.

Native SGLang TMS (`release_memory_occupation` / `resume_memory_occupation`) is NEVER
intercepted, leased, or poisoned.
"""

from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import os
import re
import struct
import sys
import time
import zlib
from array import array
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from functools import wraps
from typing import Any

import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import StorageWeakRef

from relax.distributed.checkpoint_service.backends.shard_p2p.common import (
    IPC_DTYPES,
    endpoint_identity_dict,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.layout import TensorRegion
from relax.distributed.checkpoint_service.backends.shard_p2p.schedule import (
    DEFAULT_SLOT_BYTES,
    PeerWriteOp,
    RectOp,
    SourceChunkSpec,
    TargetRegionSpec,
    TransferSlot,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.staging import (
    ABORT_SLOT_ID,
    LocalIpcSignalChannel,
    MultiplexedIpcSignalChannel,
    StagingPool,
    make_shm_name,
    pack_notif,
    reap_dead_pid_shm_files,
    run_receiver_slots_gpu,
)
from relax.utils.logging_utils import get_logger

from .native_expert_layout import static_expert_layout
from .tp_shard_adapters import full_copy_module, needs_native_refresh, target_parameter
from .tp_shard_layout import _linear_module, _target_regions


logger = get_logger(__name__)

SHARD_P2P_LOADER = "relax.backends.sglang.shard_p2p_loader.control"
_CMD_PREFIX = "relax.shard_p2p:"
_BF16_EXPERT_RE = re.compile(
    r"(?P<module>.*\.experts)\.(?P<expert>\d+)\."
    r"(?P<projection>w[123]|gate_proj|down_proj|up_proj)\.weight"
)
_PROJ_MAP = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}


@dataclass
class _ShardP2PReceiverState:
    pool: StagingPool
    rollout_rank: int
    tp_rank: int
    pp_rank: int
    replica_id: int
    identity: dict[str, Any]
    needs_native_refresh: bool = False
    topology_fingerprint: str = ""
    slots: tuple[TransferSlot, ...] = ()
    allgather_group: Any = None
    allgather_leader_rank: int = -1
    allgather_params: tuple[str, ...] = ()
    local_channels: dict[int, LocalIpcSignalChannel] = field(default_factory=dict)
    relay_out_channels: dict[int, MultiplexedIpcSignalChannel] = field(default_factory=dict)
    relay_in_channels: dict[int, MultiplexedIpcSignalChannel] = field(default_factory=dict)


def encode_command(
    op: str, payload: Mapping[str, Any] | None = None, *, compress: bool = True
) -> list[tuple[str, torch.Tensor]]:
    """Encode a control RPC into SGLang's `(name, empty_tensor)` convention.

    Payloads > 64 KiB are fast zlib-compressed and base64-encoded inside the
    command string (unless `compress=False`, e.g. when inner fields already
    carry pre-compressed binary blobs) while keeping the tensor empty (avoiding
    cross-process CPU storage FD sharing over HTTP).
    """
    body = json.dumps({"op": op, **(dict(payload) if payload else {})}, separators=(",", ":"))
    if compress and len(body) > 65536:
        b64 = base64.b64encode(zlib.compress(body.encode("utf-8"), level=1)).decode("ascii")
        return [(_CMD_PREFIX + "z:" + b64, torch.empty(0, dtype=torch.uint8))]
    return [(_CMD_PREFIX + body, torch.empty(0, dtype=torch.uint8))]


def decode_command(weights: Sequence[tuple[str, torch.Tensor]]) -> dict[str, Any]:
    if len(weights) != 1 or not weights[0][0].startswith(_CMD_PREFIX):
        raise ValueError("Invalid Shard P2P control command payload")
    payload = weights[0][0][len(_CMD_PREFIX) :]
    if payload.startswith("z:"):
        raw = zlib.decompress(base64.b64decode(payload[2:]))
        return json.loads(raw.decode("utf-8"))
    return json.loads(payload)


def _pack_rect_compact(op: RectOp, param_index: dict[str, int], param_table: list[str]) -> list[Any]:
    dst_idx = param_index.get(op.dst_key)
    if dst_idx is None:
        dst_idx = len(param_table)
        param_index[op.dst_key] = dst_idx
        param_table.append(op.dst_key)
    return [
        op.src_key,
        dst_idx,
        op.src_offset,
        op.dst_offset,
        op.rows,
        op.row_bytes,
        op.src_stride,
        op.dst_stride,
        op.itemsize,
    ]


def serialize_slot_for_dst(
    slot: TransferSlot, dst_rank: int, param_index: dict[str, int], param_table: list[str]
) -> list[Any]:
    """Serialize only the receiver-side scatters and relay metadata for
    `dst_rank` in compact interned tuple form (~250x smaller than raw full-slot
    JSON)."""
    local_ops = [_pack_rect_compact(op, param_index, param_table) for op in slot.local_ipc_scatters.get(dst_rank, ())]
    remote_ops = [_pack_rect_compact(op, param_index, param_table) for op in slot.remote_scatters.get(dst_rank, ())]
    followers = list(slot.relay_followers.get(dst_rank, ()))
    relay_src = slot.relay_sources.get(dst_rank, -1)
    if followers or relay_src >= 0:
        return [slot.slot_id, slot.src_rank, local_ops, remote_ops, followers, relay_src]
    return [slot.slot_id, slot.src_rank, local_ops, remote_ops]


def deserialize_compact_slot(raw: Sequence[Any], dst_rank: int, param_table: Sequence[str]) -> TransferSlot:
    slot_id, src_rank, local_raw, remote_raw = raw[:4]
    followers_raw = raw[4] if len(raw) > 4 else ()
    relay_src_raw = int(raw[5]) if len(raw) > 5 else -1

    def _unpack(items: Sequence[Sequence[Any]]) -> tuple[RectOp, ...]:
        return tuple(
            RectOp(
                src_key=str(it[0]),
                dst_key=param_table[int(it[1])],
                src_offset=int(it[2]),
                dst_offset=int(it[3]),
                rows=int(it[4]),
                row_bytes=int(it[5]),
                src_stride=int(it[6]),
                dst_stride=int(it[7]),
                itemsize=int(it[8]),
            )
            for it in items
        )

    local_scatters = {dst_rank: _unpack(local_raw)} if local_raw else {}
    remote_scatters = {dst_rank: _unpack(remote_raw)} if remote_raw else {}
    relay_followers = {dst_rank: tuple(int(f) for f in followers_raw)} if followers_raw else {}
    relay_sources = {dst_rank: relay_src_raw} if relay_src_raw >= 0 else {}
    return TransferSlot(
        slot_id=int(slot_id),
        src_rank=int(src_rank),
        source_chunk=SourceChunkSpec(chunk_id=int(slot_id), param_slices=(), total_bytes=0),
        local_ipc_scatters=local_scatters,
        remote_packs=(),
        remote_writes=(),
        remote_scatters=remote_scatters,
        relay_followers=relay_followers,
        relay_sources=relay_sources,
    )


_SCATTER_BIN_STRUCT = struct.Struct("<11q")
_CHUNK_HDR_STRUCT = struct.Struct("<II")
# Record kinds inside flat little-endian `<11q` binary scatter buffers:
#   0 = local_ipc_scatter RectOp
#   1 = remote_scatter RectOp
#   2 = relay_follower metadata (arg0 = follower_rank; ensures leader-only relay slots round-trip)
#   3 = relay_source metadata (arg0 = relay_rank)
_BIN_KIND_LOCAL = 0
_BIN_KIND_REMOTE = 1
_BIN_KIND_RELAY_FOLLOWER = 2
_BIN_KIND_RELAY_SOURCE = 3


def encode_src_dst_scatters_binary(
    slots: Sequence[TransferSlot], dst_param_index: Mapping[str, int]
) -> dict[int, bytes]:
    """Pack one Actor rank's receiver-side scatters and relay metadata into
    flat little-endian `<11q` byte buffers grouped by `dst_rank`."""
    by_dst: dict[int, array] = {}

    def _get_buf(dst_rank: int) -> array:
        buf = by_dst.get(dst_rank)
        if buf is None:
            buf = array("q")
            by_dst[dst_rank] = buf
        return buf

    for slot in slots:
        slot_id, src_rank = slot.slot_id, slot.src_rank
        for kind, mapping in ((_BIN_KIND_LOCAL, slot.local_ipc_scatters), (_BIN_KIND_REMOTE, slot.remote_scatters)):
            for dst_rank, ops in mapping.items():
                if not ops:
                    continue
                buf = _get_buf(dst_rank)
                for op in ops:
                    buf.extend(
                        (
                            slot_id,
                            src_rank,
                            kind,
                            dst_param_index[op.dst_key],
                            op.src_offset,
                            op.dst_offset,
                            op.rows,
                            op.row_bytes,
                            op.src_stride,
                            op.dst_stride,
                            op.itemsize,
                        )
                    )
        for relay_rank, followers in slot.relay_followers.items():
            if followers:
                buf = _get_buf(relay_rank)
                for follower_r in followers:
                    buf.extend((slot_id, src_rank, _BIN_KIND_RELAY_FOLLOWER, follower_r, 0, 0, 0, 0, 0, 0, 0))
        for dst_rank, relay_rank in slot.relay_sources.items():
            _get_buf(dst_rank).extend((slot_id, src_rank, _BIN_KIND_RELAY_SOURCE, relay_rank, 0, 0, 0, 0, 0, 0, 0))

    need_swap = sys.byteorder != "little"
    out: dict[int, bytes] = {}
    for dst_rank, buf in by_dst.items():
        if need_swap:
            buf.byteswap()
        out[dst_rank] = buf.tobytes()
    return out


def pack_rank_dst_chunks(dst_blobs: Mapping[int, bytes]) -> bytes:
    """Frame and zlib-compress one Actor rank's per-dst binary scatter blobs
    for compact `gather_object` transport."""
    if not dst_blobs:
        return b""
    parts: list[bytes] = []
    pack_hdr = _CHUNK_HDR_STRUCT.pack
    for dst_rank in sorted(dst_blobs):
        raw = dst_blobs[dst_rank]
        if raw:
            parts.append(pack_hdr(dst_rank, len(raw)))
            parts.append(raw)
    return zlib.compress(b"".join(parts), level=1) if parts else b""


def unpack_rank_dst_chunks(blob: bytes) -> list[tuple[int, bytes]]:
    """Unpack one Actor rank's compressed `(dst_rank, raw_int64_bytes)`
    list."""
    if not blob:
        return []
    raw = zlib.decompress(blob)
    mv = memoryview(raw)
    pos = 0
    total = len(raw)
    unpack_hdr = _CHUNK_HDR_STRUCT.unpack_from
    hdr_size = _CHUNK_HDR_STRUCT.size
    out: list[tuple[int, bytes]] = []
    while pos < total:
        dst_rank, nbytes = unpack_hdr(mv, pos)
        pos += hdr_size
        out.append((dst_rank, raw[pos : pos + nbytes]))
        pos += nbytes
    return out


def decode_dst_scatters_binary(b64_blob: str, dst_rank: int, param_table: Sequence[str]) -> tuple[TransferSlot, ...]:
    """Decode one Rollout rank's zlib+base64 `<11q` binary scatter blob into
    `TransferSlot`s (runs in parallel across all SGLang workers)."""
    if not b64_blob:
        return ()
    raw = zlib.decompress(base64.b64decode(b64_blob))
    if not raw:
        return ()
    if len(raw) % _SCATTER_BIN_STRUCT.size != 0:
        raise ValueError(f"Corrupted binary scatter payload ({len(raw)} bytes) for dst_rank={dst_rank}")

    local_by_key: dict[tuple[int, int], list[RectOp]] = defaultdict(list)
    remote_by_key: dict[tuple[int, int], list[RectOp]] = defaultdict(list)
    followers_by_key: dict[tuple[int, int], list[int]] = defaultdict(list)
    relay_src_by_key: dict[tuple[int, int], int] = {}
    all_keys: set[tuple[int, int]] = set()
    for (
        slot_id,
        src_rank,
        kind,
        arg0,
        src_off,
        dst_off,
        rows,
        row_bytes,
        src_stride,
        dst_stride,
        itemsize,
    ) in _SCATTER_BIN_STRUCT.iter_unpack(raw):
        key = (src_rank, slot_id)
        all_keys.add(key)
        if kind in (_BIN_KIND_REMOTE, _BIN_KIND_LOCAL):
            is_remote = kind == _BIN_KIND_REMOTE
            (remote_by_key if is_remote else local_by_key)[key].append(
                RectOp(
                    src_key="rx_buf" if is_remote else "h2d_buf",
                    dst_key=param_table[arg0],
                    src_offset=src_off,
                    dst_offset=dst_off,
                    rows=rows,
                    row_bytes=row_bytes,
                    src_stride=src_stride,
                    dst_stride=dst_stride,
                    itemsize=itemsize,
                )
            )
        elif kind == _BIN_KIND_RELAY_FOLLOWER:
            followers_by_key[key].append(arg0)
        elif kind == _BIN_KIND_RELAY_SOURCE:
            relay_src_by_key[key] = arg0
        else:
            raise ValueError(f"Unknown binary scatter record kind={kind} for dst_rank={dst_rank}")

    slots: list[TransferSlot] = []
    for src_rank, slot_id in sorted(all_keys):
        key = (src_rank, slot_id)
        loc = local_by_key.get(key)
        rem = remote_by_key.get(key)
        fol = followers_by_key.get(key)
        rsrc = relay_src_by_key.get(key)
        slots.append(
            TransferSlot(
                slot_id=slot_id,
                src_rank=src_rank,
                source_chunk=SourceChunkSpec(chunk_id=slot_id, param_slices=(), total_bytes=0),
                local_ipc_scatters={dst_rank: tuple(loc)} if loc else {},
                remote_packs=(),
                remote_writes=(),
                remote_scatters={dst_rank: tuple(rem)} if rem else {},
                relay_followers={dst_rank: tuple(fol)} if fol else {},
                relay_sources={dst_rank: rsrc} if rsrc is not None else {},
            )
        )
    return tuple(slots)


def serialize_slot(slot: TransferSlot) -> dict[str, Any]:
    return {
        "slot_id": slot.slot_id,
        "src_rank": slot.src_rank,
        "source_chunk": {
            "chunk_id": slot.source_chunk.chunk_id,
            "param_slices": [list(item) for item in slot.source_chunk.param_slices],
            "total_bytes": slot.source_chunk.total_bytes,
            "quant_mode": slot.source_chunk.quant_mode,
        },
        "local_ipc_scatters": {str(r): [asdict(op) for op in ops] for r, ops in slot.local_ipc_scatters.items()},
        "remote_packs": [asdict(op) for op in slot.remote_packs],
        "remote_writes": [asdict(pw) for pw in slot.remote_writes],
        "remote_scatters": {str(r): [asdict(op) for op in ops] for r, ops in slot.remote_scatters.items()},
        "relay_followers": {str(r): list(fs) for r, fs in slot.relay_followers.items()},
        "relay_sources": {str(r): int(src) for r, src in slot.relay_sources.items()},
        "wave_id": slot.wave_id,
    }


def deserialize_slot(raw: Mapping[str, Any]) -> TransferSlot:
    sc = raw["source_chunk"]
    return TransferSlot(
        slot_id=int(raw["slot_id"]),
        src_rank=int(raw["src_rank"]),
        source_chunk=SourceChunkSpec(
            chunk_id=int(sc["chunk_id"]),
            param_slices=tuple(tuple(item) for item in sc["param_slices"]),
            total_bytes=int(sc["total_bytes"]),
            quant_mode=sc.get("quant_mode"),
        ),
        local_ipc_scatters={
            int(r): tuple(RectOp(**op) for op in ops) for r, ops in raw.get("local_ipc_scatters", {}).items()
        },
        remote_packs=tuple(RectOp(**op) for op in raw.get("remote_packs", ())),
        remote_writes=tuple(PeerWriteOp(**pw) for pw in raw.get("remote_writes", ())),
        remote_scatters={
            int(r): tuple(RectOp(**op) for op in ops) for r, ops in raw.get("remote_scatters", {}).items()
        },
        relay_followers={int(r): tuple(int(f) for f in fs) for r, fs in raw.get("relay_followers", {}).items()},
        relay_sources={int(r): int(src) for r, src in raw.get("relay_sources", {}).items()},
        wave_id=int(raw.get("wave_id", 0)),
    )


def deserialize_target_regions(rollout_replies: Sequence[Mapping[str, Any]]) -> list[TargetRegionSpec]:
    """Convert `target_regions` payloads returned by `init_endpoint` into
    `TargetRegionSpec`s."""
    specs: list[TargetRegionSpec] = []
    for reply in rollout_replies:
        rank = int(reply["rollout_rank"])
        for raw in reply.get("target_regions", ()):
            itemsize = int(raw.get("itemsize") or IPC_DTYPES[raw["dtype"]].itemsize)
            specs.append(
                TargetRegionSpec(
                    target_rank=rank,
                    target_param=raw["param"],
                    logical_param=raw["hf"],
                    region=TensorRegion.from_descriptor(raw, itemsize=itemsize),
                    dtype=raw["dtype"],
                    nbytes=int(raw["nbytes"]),
                )
            )
    return specs


def _describe_model_params(model: torch.nn.Module) -> dict[str, dict[str, Any]]:
    """Return address-free shape/dtype/nbytes inventory for every contiguous
    parameter."""
    specs: dict[str, dict[str, Any]] = {}
    for name, param in model.named_parameters():
        tensor = param.detach()
        if not tensor.is_contiguous() or tensor.numel() == 0:
            continue
        specs[name] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "itemsize": tensor.element_size(),
            "nbytes": tensor.numel() * tensor.element_size(),
        }
    return specs


def _storage_byte_range(tensor: torch.Tensor) -> tuple[int, int] | None:
    if not tensor.is_contiguous():
        return None
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes == 0:
        return (0, 0)
    start = tensor.storage_offset() * tensor.element_size()
    return (start, start + nbytes)


def _byte_ranges_overlap(a: tuple[int, int] | None, b: tuple[int, int] | None) -> bool:
    if a is None or b is None:
        return True
    return a[0] < b[1] and b[0] < a[1]


def _find_aliased_params(
    model: torch.nn.Module,
    params: Mapping[str, torch.nn.Parameter],
    modules: Mapping[str, torch.nn.Module],
    candidate_specs: Mapping[str, Mapping[str, Any]],
) -> set[str]:
    shared: dict[Any, list[tuple[str, str, tuple[int, int] | None]]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for name, value in params.items():
        key = ("param", name)
        if key not in seen:
            seen.add(key)
            shared[StorageWeakRef(value.untyped_storage())].append(("param", name, _storage_byte_range(value)))
    for name, value in model.named_buffers(remove_duplicate=False):
        key = ("buffer", name)
        if key not in seen:
            seen.add(key)
            shared[StorageWeakRef(value.untyped_storage())].append(("buffer", name, _storage_byte_range(value)))
    aliased: set[str] = set()
    overlapping_groups: list[list[tuple[str, str]]] = []
    for owners in shared.values():
        if len(owners) < 2:
            continue
        group_overlaps: list[tuple[str, str]] = []
        for idx, (kind_i, name_i, rng_i) in enumerate(owners):
            if any(
                _byte_ranges_overlap(rng_i, rng_j)
                for jdx, (_kind_j, _name_j, rng_j) in enumerate(owners)
                if jdx != idx
            ):
                group_overlaps.append((kind_i, name_i))
                if kind_i == "param":
                    aliased.add(name_i)
        if len(group_overlaps) >= 2:
            overlapping_groups.append(group_overlaps)
    native_mappings = None
    for owners in overlapping_groups:
        if any(kind != "param" for kind, _ in owners):
            continue
        names = {name for _, name in owners}
        aliases = [modules.get(name.rpartition(".")[0]) for name in names]
        if any(module is not aliases[0] for module in aliases) or aliases[0] is None:
            continue
        parameter = next(iter(names))
        if not full_copy_module(aliases[0], params[parameter]) or any(
            params[name] is not params[parameter] for name in names
        ):
            continue
        if native_mappings is None:
            native_mappings = [target_parameter(model, hf) for hf in candidate_specs]
        selected = [mapping for mapping in native_mappings if mapping is not None and mapping[0] in names]
        if len(selected) == 1 and selected[0][1] is None:
            aliased.discard(selected[0][0])
    return aliased


def _bf16_fused_moe_targets(
    model: torch.nn.Module,
    candidate_specs: Mapping[str, Mapping[str, Any]],
    modules: Mapping[str, torch.nn.Module],
    params: Mapping[str, torch.nn.Parameter],
    aliased: set[str],
    rejected: set[str] | None = None,
    *,
    require_cuda: bool = False,
) -> list[dict[str, Any]]:
    """Extract address-free target regions for BF16 `FusedMoE`
    (`UnquantizedFusedMoEMethod`)."""
    if not any(spec.get("dtype") == str(torch.bfloat16) and ".experts." in hf for hf, spec in candidate_specs.items()):
        return []
    layout = static_expert_layout()
    remap = getattr(model, "remap_weight_name_to_dpsk_hf_format", None)
    mapper = getattr(model, "hf_to_sglang_mapper", None)

    def _reject(hf_name: str) -> None:
        if rejected is not None:
            rejected.add(hf_name)

    if layout is None:
        for hf, spec in sorted(candidate_specs.items()):
            if spec.get("dtype") == str(torch.bfloat16) and ".experts." in hf:
                _reject(hf)
        return []
    fused_moe, locations = layout

    results: list[dict[str, Any]] = []
    for hf, spec in sorted(candidate_specs.items()):
        if spec.get("dtype") != str(torch.bfloat16) or ".experts." not in hf:
            continue
        name = remap(hf) if remap is not None else hf
        if mapper is not None:
            mapped = mapper.apply_list([name])
            if not mapped:
                continue
            name = mapped[0]
        match = _BF16_EXPERT_RE.fullmatch(name)
        if match is None:
            continue
        module_name = match["module"]
        module = modules.get(module_name)
        if module is None and module_name.startswith("model.language_model."):
            module_name = "model." + module_name[len("model.language_model.") :]
            module = modules.get(module_name)
        elif module is None and module_name.startswith("language_model."):
            module_name = module_name[len("language_model.") :]
            module = modules.get(module_name)
        if module is None:
            continue
        if (
            not isinstance(module, fused_moe)
            or getattr(module, "scheme", None) is not None
            or getattr(module, "use_triton_kernels", False)
            or getattr(module, "use_presharded_weights", False)
            or getattr(module, "num_fused_shared_experts", 0) != 0
            or not getattr(getattr(module, "moe_runner_config", None), "is_gated", True)
        ):
            _reject(hf)
            continue
        method = getattr(module, "quant_method", None)
        if type(method).__name__ != "UnquantizedFusedMoEMethod":
            _reject(hf)
            continue

        projection = _PROJ_MAP.get(match["projection"], match["projection"])
        param_name = f"{module_name}.{'w2' if projection == 'w2' else 'w13'}_weight"
        if param_name in aliased:
            _reject(hf)
            continue
        param = params.get(param_name)
        if (
            param is None
            or (require_cuda and param.device.type != "cuda")
            or param.dtype != torch.bfloat16
            or param.ndim != 3
            or not param.is_contiguous()
            or getattr(param, "is_transposed", False)
            or getattr(param, "_sglang_require_global_experts", False)
        ):
            _reject(hf)
            continue

        expert = int(match["expert"])
        num_logical = module._num_global_routed if locations is None else locations.num_logical_experts
        if expert >= num_logical:
            _reject(hf)
            continue
        physical = (
            (expert,) if locations is None else locations.logical_to_all_physical(module.layer_id, expert, False)
        )
        owned = [local for p in physical if (local := module._map_global_expert_id_to_local_expert_id(p)) >= 0]
        if not owned:
            continue
        if len(owned) != 1:
            _reject(hf)
            continue
        local_expert = owned[0]

        source_shape = list(spec["shape"])
        if len(source_shape) != 2:
            _reject(hf)
            continue
        _, rows, columns = param.shape
        gate_or_up = projection != "w2"
        if local_expert >= param.shape[0] or (gate_or_up and rows % 2):
            _reject(hf)
            continue
        shape = [rows // 2 if gate_or_up else rows, columns]
        axis = 0 if gate_or_up else 1
        expected = shape.copy()
        expected[axis] *= module.moe_tp_size
        if source_shape != expected:
            _reject(hf)
            continue
        offset = [0, 0]
        offset[axis] = module.moe_tp_rank * shape[axis]
        swap = bool(getattr(method, "load_up_proj_weight_first", False))
        dest_row = (projection == ("w1" if swap else "w3")) * shape[0] if gate_or_up else 0
        results.append(
            {
                "hf": hf,
                "param": param_name,
                "global_shape": source_shape,
                "offset": offset,
                "shape": shape,
                "storage_offset": local_expert * rows * columns + dest_row * columns,
                "stride": columns,
                "dtype": str(param.dtype),
                "itemsize": param.element_size(),
                "nbytes": param.numel() * param.element_size(),
            }
        )
    return results


@torch.no_grad()
def describe_target_regions_with_rejections(
    model: torch.nn.Module,
    tp_rank: int,
    candidate_specs: Mapping[str, Mapping[str, Any]],
    *,
    valid_tp_pairs: set[tuple[int, int]] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Resolve address-free target regions AND record any logical params owned
    by this rank that failed direct eligibility so no peer partially syncs
    them."""
    if not candidate_specs:
        return [], []
    if valid_tp_pairs is None:
        valid_tp_pairs = _valid_tp_pairs_for_worker(tp_rank)
    params = dict(model.named_parameters(remove_duplicate=False))
    modules = dict(model.named_modules(remove_duplicate=False))
    has_cuda = any(p.device.type == "cuda" for p in params.values())
    aliased = _find_aliased_params(model, params, modules, candidate_specs)

    results: list[dict[str, Any]] = []
    rejected: set[str] = set()
    # 1. Ordinary BF16 TP / GDN / QKV / Merged MLP / VocabParallelEmbedding / ParallelLMHead / Replicated
    for hf, spec in sorted(candidate_specs.items()):
        mapping = target_parameter(model, hf)
        if mapping is None:
            continue
        name, shard = mapping
        param = params.get(name)
        module = modules.get(name.rpartition(".")[0])
        if param is None or module is None:
            continue
        if name in aliased:
            rejected.add(hf)
            continue
        kind = _linear_module(module, param, tp_rank, valid_tp_pairs=valid_tp_pairs, require_cuda=has_cuda)
        if kind is None:
            rejected.add(hf)
            continue
        nbytes = param.numel() * param.element_size()
        itemsize = param.element_size()
        emitted = list(
            _target_regions(name, param, module, kind, shard, hf, dict(spec), valid_tp_pairs=valid_tp_pairs)
        )
        if not emitted:
            rejected.add(hf)
            continue
        for region in emitted:
            region["itemsize"] = itemsize
            region["nbytes"] = nbytes
            results.append(region)

    # 2. BF16 FusedMoE (`UnquantizedFusedMoEMethod`)
    results.extend(
        _bf16_fused_moe_targets(
            model, candidate_specs, modules, params, aliased, rejected=rejected, require_cuda=has_cuda
        )
    )

    return results, sorted(rejected)


@torch.no_grad()
def describe_target_regions(
    model: torch.nn.Module,
    tp_rank: int,
    candidate_specs: Mapping[str, Mapping[str, Any]],
    *,
    valid_tp_pairs: set[tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """Resolve address-free target regions for ordinary TP, GDN, Embed/LMHead,
    and MoE experts."""
    regions, _ = describe_target_regions_with_rejections(
        model, tp_rank, candidate_specs, valid_tp_pairs=valid_tp_pairs
    )
    return regions


def _sglang_parallel_state() -> tuple[Any, Any, Any]:
    """Resolve SGLang `(parallel_state_mod, parallel_ctx, tp_group)` in one
    place for both worker context and valid TP-pair derivation."""
    from sglang.srt.distributed import parallel_state

    parallel = None
    try:
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
    except Exception:
        get_parallel_ps = getattr(parallel_state, "get_parallel", None)
        if callable(get_parallel_ps):
            parallel = get_parallel_ps()
    tp_group = getattr(parallel, "tp_group", None) if parallel is not None else None
    if tp_group is None:
        tp_group = parallel_state.get_tp_group()
    return parallel_state, parallel, tp_group


def _valid_tp_pairs_for_worker(tp_rank: int) -> set[tuple[int, int]] | None:
    """Return all `(rank, size)` TP pairs valid for linear/embedding modules on
    this SGLang worker, including `attn_tp` under `--enable-dp-attention` and
    replicated `(0, 1)`."""
    multi_rank = dist.is_initialized() and dist.get_world_size() > 1
    try:
        _, parallel, tp_group = _sglang_parallel_state()
        pairs: set[tuple[int, int]] = {(int(tp_group.rank_in_group), int(tp_group.world_size)), (0, 1)}
        if parallel is not None:
            attn_r = getattr(parallel, "attn_tp_rank", None)
            attn_sz = getattr(parallel, "attn_tp_size", None)
            if isinstance(attn_r, int) and isinstance(attn_sz, int) and attn_sz >= 1:
                pairs.add((attn_r, attn_sz))
        return pairs
    except Exception as exc:
        if multi_rank:
            raise RuntimeError(f"Failed to resolve valid TP pairs in multi-rank worker: {exc}") from exc
        return None


def _get_worker_context() -> tuple[int, int, int, Any | None]:
    """Return `(tp_rank, pp_rank, engine_local_rank, engine_cpu_group)` across
    arbitrary SGLang TP × PP layouts."""
    multi_rank = dist.is_initialized() and dist.get_world_size() > 1
    try:
        parallel_state, parallel, tp_group = _sglang_parallel_state()
        tp_rank = int(tp_group.rank_in_group)

        pp_group = getattr(parallel, "pp_group", None) if parallel is not None else None
        if pp_group is None:
            try:
                pp_group = parallel_state.get_pp_group()
            except Exception:
                if multi_rank and int(tp_group.world_size) < dist.get_world_size():
                    raise
                pp_group = None
        pp_rank = int(pp_group.rank_in_group) if pp_group is not None else 0
        pp_size = int(pp_group.world_size) if pp_group is not None else 1

        if pp_size > 1:
            world_group = getattr(parallel, "world_group", None) if parallel is not None else None
            if world_group is None:
                world_group = parallel_state.get_world_group()
            return tp_rank, pp_rank, int(world_group.rank_in_group), world_group.cpu_group
        return tp_rank, pp_rank, tp_rank, tp_group.cpu_group
    except Exception as exc:
        if multi_rank:
            raise RuntimeError(f"Failed to resolve SGLang parallel context in multi-rank worker: {exc}") from exc
        return 0, 0, 0, None


def _handle_init_endpoint(
    model: torch.nn.Module, cmd: Mapping[str, Any], tp_rank: int, pp_rank: int, local_rank: int
) -> dict[str, Any]:
    reap_dead_pid_shm_files()
    slot_bytes = int(cmd.get("slot_bytes", DEFAULT_SLOT_BYTES))
    allocate_rx = bool(cmd.get("allocate_rx", True))
    candidate_specs = cmd.get("candidate_specs") or {}
    model_params = list(model.parameters())
    device = next((p.device for p in model_params if p.device.type == "cuda"), model_params[0].device)
    state: _ShardP2PReceiverState | None = getattr(model, "_relax_shard_p2p_state", None)
    rollout_rank = int(cmd.get("base_rollout_rank", 0)) + local_rank
    if state is None or state.pool.slot_bytes != slot_bytes or state.pool.tainted:
        if state is not None:
            state.pool.close()
        pool = StagingPool(
            device,
            slot_bytes=slot_bytes,
            allocate_h2d=False,
            allocate_tx=False,
            allocate_rx=allocate_rx,
            allocate_static_meta=True,
            agent_prefix=f"rollout-sp2p-p{pp_rank}-t{tp_rank}",
        )
        ident = endpoint_identity_dict(device)
        state = _ShardP2PReceiverState(
            pool=pool,
            rollout_rank=rollout_rank,
            tp_rank=tp_rank,
            pp_rank=pp_rank,
            replica_id=int(cmd.get("replica_id", 0)),
            identity=ident,
            needs_native_refresh=needs_native_refresh(model),
        )
        model._relax_shard_p2p_state = state
    else:
        state.rollout_rank = rollout_rank
        state.tp_rank = tp_rank
        state.pp_rank = pp_rank
        state.replica_id = int(cmd.get("replica_id", 0))
        state.needs_native_refresh = needs_native_refresh(model)
        if allocate_rx:
            state.pool.ensure_rx_allocated(agent_prefix=f"rollout-sp2p-p{pp_rank}-t{tp_rank}")

    target_regions, rejected_logical_params = (
        describe_target_regions_with_rejections(model, tp_rank, candidate_specs) if candidate_specs else ([], [])
    )
    return {
        "rollout_rank": state.rollout_rank,
        "tp_rank": state.tp_rank,
        "pp_rank": state.pp_rank,
        "replica_id": state.replica_id,
        "identity": state.identity,
        "endpoint": state.pool.endpoint_metadata(),
        "params": _describe_model_params(model),
        "target_regions": target_regions,
        "rejected_logical_params": rejected_logical_params,
        "needs_native_refresh": state.needs_native_refresh,
    }


def _handle_prepare_rx_and_relay(model: torch.nn.Module, cmd: Mapping[str, Any]) -> dict[str, Any]:
    """Lazily allocate `rx_buf` + NIXL agent ONLY on ranks that receive cross-
    host RDMA writes, create POSIX SHM signal rings, and export fresh per-
    follower CUDA IPC handles for relay leaders (0 extra VRAM)."""
    state: _ShardP2PReceiverState = model._relax_shard_p2p_state
    my_key = str(state.rollout_rank)
    ensure_rx_ranks = {int(r) for r in cmd.get("ensure_rx_ranks", ())}
    reqs = cmd.get("relay_requests_by_rank", {}).get(my_key, [])
    if state.rollout_rank in ensure_rx_ranks or reqs:
        state.pool.ensure_rx_allocated(agent_prefix=f"rollout-sp2p-p{state.pp_rank}-t{state.tp_rank}")

    if "relay_requests_by_rank" in cmd:
        for ch in state.relay_out_channels.values():
            ch.close()
        state.relay_out_channels.clear()

    reap_dead_pid_shm_files()

    unique_followers: set[int] = set()
    relay_shm_names: dict[str, str] = {}
    for req in reqs:
        follower_r = int(req["follower"])
        raw_shm = req.get("shm_name")
        if raw_shm:
            shm_name = str(raw_shm)
        else:
            relay_tag = str(req.get("relay_tag", "rly"))
            shm_name = make_shm_name("rsp_m", relay_tag, state.rollout_rank, follower_r)
        raw_srcs = req.get("src_ranks")
        src_ranks = [int(s) for s in raw_srcs] if raw_srcs is not None else [int(req["src_rank"])]
        state.relay_out_channels[follower_r] = MultiplexedIpcSignalChannel(shm_name, create=True, src_ranks=src_ranks)
        relay_shm_names[str(follower_r)] = shm_name
        unique_followers.add(follower_r)

    exports: dict[str, Any] = {}
    if state.pool.device.type == "cuda" and unique_followers:
        for follower_r in sorted(unique_followers):
            exports[str(follower_r)] = state.pool.export_rx_ipc()
    return {
        "rollout_rank": state.rollout_rank,
        "endpoint": state.pool.endpoint_metadata(),
        "relay_ipc_exports": exports,
        "relay_shm_names": relay_shm_names,
    }


def _handle_bind_schedule(model: torch.nn.Module, cmd: Mapping[str, Any], tp_rank: int) -> dict[str, Any]:
    state: _ShardP2PReceiverState = model._relax_shard_p2p_state
    my_key = str(state.rollout_rank)
    ipc_handles = cmd.get("ipc_handles_by_dst", {}).get(my_key, {})
    active_ipc_srcs = {int(s) for s in ipc_handles}
    for stale_src in sorted(set(state.pool.imported_ipc_bufs) - active_ipc_srcs):
        state.pool.release_source_ipc(stale_src)
    for src_rank_str, ipc_payload in ipc_handles.items():
        state.pool.import_source_ipc(int(src_rank_str), ipc_payload)
    for ch in state.local_channels.values():
        ch.close()
    state.local_channels.clear()
    for src_rank_str, shm_name in cmd.get("ipc_signal_names_by_dst", {}).get(my_key, {}).items():
        state.local_channels[int(src_rank_str)] = LocalIpcSignalChannel(str(shm_name), create=False)

    active_relay_leaders = cmd.get("active_relay_leaders")
    should_clear_relay_out = bool(cmd.get("clear_relay_out", False)) or (
        active_relay_leaders is not None and state.rollout_rank not in {int(r) for r in active_relay_leaders}
    )
    if should_clear_relay_out:
        for ch in state.relay_out_channels.values():
            ch.close()
        state.relay_out_channels.clear()
    relay_ipc_handles = cmd.get("relay_ipc_handles_by_dst", {}).get(my_key, {})
    active_relay_srcs = {int(r) for r in relay_ipc_handles}
    for stale_relay in sorted(set(state.pool.imported_relay_ipc_bufs) - active_relay_srcs):
        state.pool.release_relay_ipc(stale_relay)
    for relay_rank_str, ipc_payload in relay_ipc_handles.items():
        state.pool.import_relay_ipc(int(relay_rank_str), ipc_payload)
    for ch in state.relay_in_channels.values():
        ch.close()
    state.relay_in_channels.clear()
    for item in cmd.get("relay_in_signals_by_dst", {}).get(my_key, ()):
        relay_r = int(item["relay_rank"])
        raw_srcs = item.get("src_ranks")
        src_ranks = [int(s) for s in raw_srcs] if raw_srcs is not None else [int(item["src_rank"])]
        state.relay_in_channels[relay_r] = MultiplexedIpcSignalChannel(
            str(item["shm_name"]), create=False, src_ranks=src_ranks
        )

    actor_endpoints = cmd.get("actor_endpoints", {})
    remote_srcs_by_dst = cmd.get("remote_srcs_by_dst")
    if remote_srcs_by_dst is not None:
        needed_srcs = {str(s) for s in remote_srcs_by_dst.get(my_key, ())}
        actor_endpoints = {k: v for k, v in actor_endpoints.items() if k in needed_srcs}
    state.pool.sync_peers({int(src_rank_str): peer_meta for src_rank_str, peer_meta in actor_endpoints.items()})
    slots_bin_by_dst = cmd.get("slots_bin_by_dst")
    param_table = cmd.get("param_table")
    if slots_bin_by_dst is not None and param_table is not None:
        state.slots = decode_dst_scatters_binary(slots_bin_by_dst.get(my_key, ""), state.rollout_rank, param_table)
    else:
        raw_slots = cmd.get("slots_by_dst", {}).get(my_key, [])
        if param_table is not None:
            state.slots = tuple(deserialize_compact_slot(item, state.rollout_rank, param_table) for item in raw_slots)
        else:
            state.slots = tuple(deserialize_slot(item) for item in raw_slots)
    state.topology_fingerprint = str(cmd.get("topology_fingerprint", ""))
    state.allgather_leader_rank = int(cmd.get("rank_to_leader", {}).get(my_key, state.rollout_rank))
    state.allgather_params = tuple(cmd.get("allgather_params", ()))
    return {
        "rollout_rank": state.rollout_rank,
        "bound_slots": len(state.slots),
        "topology_fingerprint": state.topology_fingerprint,
    }


def _handle_execute_sync(model: torch.nn.Module, cmd: Mapping[str, Any]) -> dict[str, Any]:
    state: _ShardP2PReceiverState = model._relax_shard_p2p_state
    if state.pool.tainted:
        raise RuntimeError("Rollout StagingPool is tainted after prior aborted RDMA transfer; rebind required")
    version = int(cmd["version"])
    timeout_s = float(cmd.get("timeout_s", 120.0))
    verify = bool(cmd.get("verify", False))
    try:
        # Refresh live parameter data_ptr() ONCE (~0.01 ms, 0 ibv_reg_mr, 0 dynamic GPU allocs!)
        live_params = {name: p.detach() for name, p in model.named_parameters()}
        if state.slots:
            local_channels = state.local_channels
            relay_out = state.relay_out_channels
            relay_in = state.relay_in_channels

            def poll_local_signals() -> list[tuple[int, int, int]]:
                events: list[tuple[int, int, int]] = []
                for src_r, ch in local_channels.items():
                    for ver, slot_id in ch.poll_ready():
                        events.append((src_r, ver, slot_id))
                return events

            def send_local_ack(src_r: int, _dst_r: int, ver: int, slot_id: int) -> None:
                local_channels[src_r].signal_ack(ver, slot_id)

            def send_relay_signal(src_r: int, ver: int, slot_id: int, followers: Sequence[int]) -> None:
                for follower_r in followers:
                    relay_out[follower_r].signal_ready(src_r, ver, slot_id)

            def poll_relay_acks() -> list[tuple[int, int, int, int]]:
                acks: list[tuple[int, int, int, int]] = []
                for follower_r, ch in relay_out.items():
                    for src_r, ver, slot_id in ch.poll_ack():
                        acks.append((src_r, follower_r, ver, slot_id))
                return acks

            def poll_relay_in_signals() -> list[tuple[int, int, int, int]]:
                events: list[tuple[int, int, int, int]] = []
                for relay_r, ch in relay_in.items():
                    for src_r, ver, slot_id in ch.poll_ready():
                        events.append((src_r, relay_r, ver, slot_id))
                return events

            def send_relay_in_ack(src_r: int, relay_r: int, ver: int, slot_id: int) -> None:
                relay_in[relay_r].signal_ack(src_r, ver, slot_id)

            def send_abort(ver: int) -> None:
                if state.pool.agent is not None:
                    payload = pack_notif(ver, ABORT_SLOT_ID)
                    for peer_name in list(state.pool._peer_names.values()):
                        try:
                            state.pool.agent.send_notif(peer_name, payload)
                        except Exception:
                            pass
                for ch in local_channels.values():
                    try:
                        ch.signal_ack(ver, ABORT_SLOT_ID)
                    except Exception:
                        pass
                for ch in relay_out.values():
                    try:
                        ch.signal_ready(ch.src_ranks[0], ver, ABORT_SLOT_ID)
                    except Exception:
                        pass
                for ch in relay_in.values():
                    try:
                        ch.signal_ack(ch.src_ranks[0], ver, ABORT_SLOT_ID)
                    except Exception:
                        pass

            run_receiver_slots_gpu(
                state.pool,
                state.slots,
                state.rollout_rank,
                live_params,
                version=version,
                local_signal_poll=poll_local_signals if local_channels else None,
                local_ack_send=send_local_ack if local_channels else None,
                relay_signal_send=send_relay_signal if relay_out else None,
                relay_ack_poll=poll_relay_acks if relay_out else None,
                relay_in_signal_poll=poll_relay_in_signals if relay_in else None,
                relay_in_ack_send=send_relay_in_ack if relay_in else None,
                abort_send=send_abort,
                timeout_s=timeout_s,
                verify=verify,
            )
        if state.needs_native_refresh and hasattr(model, "load_weights"):
            model.load_weights([])
    except Exception:
        # Unconfirmed remote RDMA writes may still be in flight after any failure
        # during execute_sync; quarantine the RX pool so rebind allocates fresh storage.
        state.pool.tainted = True
        raise
    return {
        "rollout_rank": state.rollout_rank,
        "version": version,
        "slots_applied": len(state.slots),
        "verified": verify,
    }


_FP_WORD_CHUNK = 4 * 1024 * 1024  # 16 MiB of int32 words -> <= 64 MiB temporary GPU peak


def tensor_bitwise_fingerprint(tensor: torch.Tensor) -> list[int]:
    """Compute a fast, order-sensitive, bit-exact GPU/CPU fingerprint with zero
    D2H bulk copy.

    Returns ``[nbytes, sum_u32, pos_weighted_hash, sum_sq_mix, tail_val]``
    where every raw byte (including IEEE-754 NaN/Inf/sign-bit patterns)
    contributes.
    """
    t = tensor.detach().contiguous()
    u8 = t.reshape(-1).view(torch.uint8)
    nbytes = int(u8.numel())
    if nbytes == 0:
        return [0, 0, 0, 0, 0]
    rem = nbytes & 3
    tail_val = 0
    if rem:
        tail_bytes = u8[nbytes - rem :].to(torch.int64).tolist()
        for shift, b in enumerate(tail_bytes):
            tail_val |= b << (8 * shift)
    nwords = nbytes >> 2
    if nwords == 0:
        return [nbytes, 0, 0, 0, tail_val]
    words = u8[: nwords << 2].view(torch.int32)
    mask32 = 0xFFFFFFFF
    s0 = 0
    s1 = 0
    s2 = 0
    device = words.device
    for start in range(0, nwords, _FP_WORD_CHUNK):
        end = min(nwords, start + _FP_WORD_CHUNK)
        w = words[start:end].to(torch.int64) & mask32
        idx = torch.arange(start + 1, end + 1, dtype=torch.int64, device=device)
        s0 = (s0 + int(w.sum(dtype=torch.int64).item())) & 0xFFFFFFFFFFFFFFFF
        s1 = (s1 + int((((w ^ 0x9E3779B9) * idx) & 0xFFFFFFFFFFFF).sum(dtype=torch.int64).item())) & 0xFFFFFFFFFFFFFFFF
        s2 = (s2 + int((((w * w) ^ (w >> 13)) & 0xFFFFFFFFFFFF).sum(dtype=torch.int64).item())) & 0xFFFFFFFFFFFFFFFF
    return [nbytes, s0, s1, s2, tail_val]


def compare_weight_fingerprints(
    native_fps: Sequence[Sequence[Mapping[str, Any]]],
    p2p_fps: Sequence[Sequence[Mapping[str, Any]]],
) -> tuple[int, list[str]]:
    """Compare native vs Shard P2P bitwise fingerprints across all engines and
    workers, returning `(checked_count, mismatch_descriptions)`."""
    if not native_fps or len(native_fps) != len(p2p_fps):
        raise ValueError(f"Invalid fingerprint engine counts: native={len(native_fps)} p2p={len(p2p_fps)}")
    checked = 0
    mismatches: list[str] = []
    for eng_idx, (nat_eng, p2p_eng) in enumerate(zip(native_fps, p2p_fps, strict=True)):
        if not nat_eng or len(nat_eng) != len(p2p_eng):
            raise ValueError(
                f"Engine {eng_idx} worker fingerprint reply count mismatch: native={len(nat_eng)} p2p={len(p2p_eng)}"
            )

        def _worker_key(entry: Mapping[str, Any]) -> tuple[int, int, int]:
            tp_r = int(entry["tp_rank"])
            return (int(entry.get("pp_rank", 0)), tp_r, int(entry.get("local_rank", tp_r)))

        nat_by_worker = {_worker_key(e): e for e in nat_eng}
        p2p_by_worker = {_worker_key(e): e for e in p2p_eng}
        if len(nat_by_worker) != len(nat_eng) or set(nat_by_worker) != set(p2p_by_worker):
            raise ValueError(
                f"Engine {eng_idx} worker identity mismatch: native={sorted(nat_by_worker)} p2p={sorted(p2p_by_worker)}"
            )
        for wkey in sorted(nat_by_worker):
            pp_r, tp_r, _ = wkey
            nat_map = nat_by_worker[wkey]["fingerprints"]
            p2p_map = p2p_by_worker[wkey]["fingerprints"]
            for pname in sorted(set(nat_map) | set(p2p_map)):
                checked += 1
                nat_fp = nat_map.get(pname)
                cur_fp = p2p_map.get(pname)
                if cur_fp != nat_fp:
                    if nat_fp is None:
                        tag = "EXTRA"
                        nbytes = cur_fp[0] if cur_fp else 0
                    elif cur_fp is None:
                        tag = "MISSING"
                        nbytes = nat_fp[0]
                    else:
                        is_zero = cur_fp[1] == 0 and cur_fp[3] == 0 and cur_fp[4] == 0
                        tag = "ZERO" if is_zero else "DIFF"
                        nbytes = nat_fp[0]
                    mismatches.append(f"{tag}:eng{eng_idx}.pp{pp_r}.tp{tp_r}.{pname}(bytes={nbytes})")
    if checked == 0:
        raise ValueError("Empty fingerprint comparison (checked=0)")
    return checked, mismatches


def _handle_fingerprints(model: torch.nn.Module, tp_rank: int) -> dict[str, Any]:
    """Return fast GPU-native bitwise fingerprints for all CUDA parameters
    (~0.15s, 0 CPU copies).

    CPU-offloaded host tables (e.g., Qwen4ExpPinnedHostEmbedding) are never
    touched by Shard P2P and are skipped when CUDA parameters are present so
    audit RPCs do not block hashing tens of GB in host memory.
    """
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    params = list(model.named_parameters())
    has_cuda = any(p.device.type == "cuda" for _, p in params)
    fps: dict[str, list[int]] = {}
    for name, param in params:
        if has_cuda and param.device.type != "cuda":
            continue
        fps[name] = tensor_bitwise_fingerprint(param)
    return {"tp_rank": tp_rank, "fingerprints": fps}


def _handle_zero_params(model: torch.nn.Module, tp_rank: int) -> dict[str, Any]:
    """Zero all CUDA model parameters in-place before Shard P2P consistency-
    check pass (preserving CPU-offloaded host tables untouched by Shard
    P2P)."""
    params = list(model.named_parameters())
    has_cuda = any(p.device.type == "cuda" for _, p in params)
    count = 0
    for _, param in params:
        if has_cuda and param.device.type != "cuda":
            continue
        param.detach().zero_()
        count += 1
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return {"tp_rank": tp_rank, "zeroed": count}


_PLE_SHARD_KEY_RE = re.compile(r"^(?P<prefix>.+)\.ngram_embedding\.shard_(?P<idx>\d+)\.weight$")
_SAFETENSORS_DTYPE_TO_TORCH: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F8_E4M3": torch.float8_e4m3fn,
}


def _read_safetensors_header(path: str) -> tuple[int, dict[str, Any]]:
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise EOFError(f"truncated safetensors header length in {path}")
        hlen = struct.unpack("<Q", raw_len)[0]
        hdr = json.loads(f.read(hlen))
    return 8 + hlen, hdr


def _read_exact_into(f: Any, mv: memoryview) -> None:
    nbytes = len(mv)
    off = 0
    while off < nbytes:
        n = f.readinto(mv[off:])
        if not n:
            raise EOFError(f"short safetensors read ({off}/{nbytes} bytes)")
        off += n


def _handle_load_frozen_ple_from_hf(model: torch.nn.Module, cmd: Mapping[str, Any], tp_rank: int) -> dict[str, Any]:
    """Load frozen PLE n-gram table slices directly from local HF safetensors
    into each TP rank's host/device embedding buffer, with fast boundary
    preflight and full-slice chunked BLAKE2b post-load verification."""
    from relax.backends.megatron.weight_update.qwen_ple_filter import (
        compute_ple_slice_digest,
        normalize_hf_ple_module_prefix,
    )

    def _fail(reason: str) -> dict[str, Any]:
        return {"loaded": False, "tp_rank": tp_rank, "reason": reason}

    hf_checkpoint = str(cmd.get("hf_checkpoint") or "")
    table_specs = cmd.get("tables") or {}
    if not hf_checkpoint or not os.path.isdir(hf_checkpoint):
        return _fail(f"hf_checkpoint not a local directory: {hf_checkpoint!r}")
    if not isinstance(table_specs, Mapping) or not table_specs:
        return _fail("empty table specs")

    ple_modules: dict[str, torch.nn.Module] = {}
    for mod_name, mod in model.named_modules():
        emb = getattr(mod, "ngram_embedding", None)
        if (
            emb is not None
            and isinstance(emb, torch.nn.Module)
            and hasattr(emb, "weight")
            and hasattr(emb, "shard_indices")
        ):
            ple_modules[mod_name] = emb

    unknown_local = sorted(set(ple_modules.keys()) - set(table_specs.keys()))
    if unknown_local:
        return _fail(f"unexpected local PLE modules not in Actor specs: {unknown_local}")
    if not ple_modules:
        return {"loaded": True, "tp_rank": tp_rank, "tables": {}, "load_s": 0.0, "bytes_read": 0}

    try:
        index_path = os.path.join(hf_checkpoint, "model.safetensors.index.json")
        single_path = os.path.join(hf_checkpoint, "model.safetensors")
        if os.path.isfile(index_path):
            with open(index_path, encoding="utf-8") as f:
                weight_map = json.load(f).get("weight_map") or {}
        elif os.path.isfile(single_path):
            _, hdr = _read_safetensors_header(single_path)
            weight_map = {k: "model.safetensors" for k in hdr if k != "__metadata__"}
        else:
            return _fail("missing model.safetensors.index.json and model.safetensors")
    except Exception as exc:
        return _fail(f"failed reading safetensors index: {type(exc).__name__}: {exc}")

    shards_by_table: dict[str, dict[int, tuple[str, str]]] = defaultdict(dict)
    for raw_key, fname in weight_map.items():
        if ".ngram_embedding.shard_" not in raw_key:
            continue
        norm_key = raw_key.replace("model.language_model.", "model.") if "language_model" in raw_key else raw_key
        m = _PLE_SHARD_KEY_RE.match(norm_key)
        if m is None:
            continue
        tkey = normalize_hf_ple_module_prefix(m.group("prefix"))
        shards_by_table[tkey][int(m.group("idx"))] = (raw_key, str(fname))

    model_cfg = getattr(model, "config", None)
    text_cfg = getattr(model_cfg, "text_config", model_cfg)
    cfg_split_parts = getattr(text_cfg, "split_ngram_parts", getattr(model_cfg, "split_ngram_parts", None))

    header_cache: dict[str, tuple[int, dict[str, Any]]] = {}

    def _get_header(fname: str) -> tuple[int, dict[str, Any]]:
        cached = header_cache.get(fname)
        if cached is not None:
            return cached
        fpath = os.path.join(hf_checkpoint, fname)
        info = _read_safetensors_header(fpath)
        header_cache[fname] = info
        return info

    # Phase 1: validate metadata, plan overlapping slices, and run fast preflight
    # digest check directly from safetensors before reading tens of GB.
    file_jobs: dict[str, list[tuple[int, int, int, int, torch.nn.Module, int]]] = defaultdict(list)
    table_runtime: list[tuple[str, torch.nn.Module, int, int, list[tuple[int, int, str]]]] = []

    try:
        for tkey, emb in sorted(ple_modules.items()):
            spec = table_specs[tkey]
            shard_map = shards_by_table.get(tkey)
            if not shard_map:
                return _fail(f"no HF PLE shards found for {tkey}")
            num_shards = len(shard_map)
            if set(shard_map.keys()) != set(range(num_shards)):
                return _fail(f"non-contiguous HF PLE shard indices for {tkey}")
            if cfg_split_parts is not None and int(cfg_split_parts) != num_shards:
                return _fail(f"shard count mismatch for {tkey}: hf={num_shards} config={cfg_split_parts}")

            org_vocab_size = int(getattr(emb, "org_vocab_size", 0))
            actor_total_rows = int(spec["total_rows"])
            dim = int(spec["dim"])
            if org_vocab_size <= 0 or actor_total_rows != org_vocab_size:
                return _fail(f"row count mismatch for {tkey}: actor={actor_total_rows} rollout={org_vocab_size}")
            if emb.weight.ndim != 2 or int(emb.weight.shape[1]) != dim:
                return _fail(f"dim mismatch for {tkey}: actor={dim} rollout={tuple(emb.weight.shape)}")
            if str(emb.weight.dtype) != str(spec["dtype"]):
                return _fail(f"dtype mismatch for {tkey}: actor={spec['dtype']} rollout={emb.weight.dtype}")

            tp_start = int(emb.shard_indices.org_vocab_start_index)
            tp_end = int(emb.shard_indices.org_vocab_end_index)
            expected_local_rows = tp_end - tp_start
            if expected_local_rows < 0 or expected_local_rows > int(emb.weight.shape[0]):
                return _fail(
                    f"invalid TP range for {tkey}: [{tp_start}, {tp_end}) vs weight rows {emb.weight.shape[0]}"
                )

            # Validate full-table chunk alignment: every overlapping chunk must lie strictly
            # inside [tp_start, tp_end) and tile 100% of expected_local_rows (fail-closed).
            raw_chunks = spec.get("chunks") or []
            local_chunks: list[tuple[int, int, str]] = []
            chunk_covered = 0
            for c_start_raw, c_end_raw, c_digest in raw_chunks:
                c_start, c_end = int(c_start_raw), int(c_end_raw)
                if c_end <= tp_start or c_start >= tp_end:
                    continue
                if c_start < tp_start or c_end > tp_end or c_end <= c_start:
                    return _fail(
                        f"chunk [{c_start}, {c_end}) straddles Rollout TP slice [{tp_start}, {tp_end}) for {tkey}"
                    )
                local_chunks.append((c_start, c_end, str(c_digest)))
                chunk_covered += c_end - c_start
            if chunk_covered != expected_local_rows:
                return _fail(
                    f"incomplete chunk coverage for {tkey}: covered={chunk_covered} expected={expected_local_rows}"
                )

            shard_size = (org_vocab_size + num_shards - 1) // num_shards
            local_preflight = [
                (int(r), str(d)) for r, d in (spec.get("preflight") or []) if tp_start <= int(r) < tp_end
            ]
            if expected_local_rows > 0:
                lo_idx = tp_start // shard_size
                hi_idx = min(num_shards - 1, (tp_end - 1) // shard_size)
                covered = 0
                shard_spans: list[tuple[int, int, str, int, int]] = []
                itemsize = emb.weight.element_size()
                row_bytes = dim * itemsize
                for s_idx in range(lo_idx, hi_idx + 1):
                    raw_key, fname = shard_map[s_idx]
                    data_base, hdr = _get_header(fname)
                    meta = hdr.get(raw_key)
                    if meta is None:
                        return _fail(f"missing key {raw_key} in {fname}")
                    st_dtype = _SAFETENSORS_DTYPE_TO_TORCH.get(str(meta.get("dtype")))
                    if st_dtype != emb.weight.dtype:
                        return _fail(
                            f"safetensors dtype mismatch for {raw_key}: {meta.get('dtype')} vs {emb.weight.dtype}"
                        )
                    st_shape = meta.get("shape") or []
                    if len(st_shape) != 2 or int(st_shape[1]) != dim:
                        return _fail(f"safetensors shape mismatch for {raw_key}: {st_shape} vs dim={dim}")
                    actual_rows = int(st_shape[0])
                    is_last_shard = s_idx == num_shards - 1
                    expected_shard_rows = org_vocab_size - s_idx * shard_size if is_last_shard else shard_size
                    if actual_rows <= 0 or actual_rows != expected_shard_rows:
                        return _fail(
                            f"non-uniform shard row count for {raw_key}: actual={actual_rows} expected={expected_shard_rows}"
                        )
                    beg_off, end_off = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                    if end_off - beg_off != actual_rows * row_bytes:
                        return _fail(f"corrupt data_offsets for {raw_key} in {fname}")

                    shard_start = s_idx * shard_size
                    shard_end = shard_start + actual_rows
                    ov_start = max(shard_start, tp_start)
                    ov_end = min(shard_end, tp_end)
                    if ov_start < ov_end:
                        n_rows = ov_end - ov_start
                        local_start = ov_start - tp_start
                        src_start = ov_start - shard_start
                        file_offset = data_base + beg_off + src_start * row_bytes
                        file_jobs[fname].append((file_offset, local_start, n_rows, n_rows * row_bytes, emb, dim))
                        shard_spans.append((shard_start, shard_end, fname, data_base + beg_off, row_bytes))
                        covered += n_rows
                if covered != expected_local_rows:
                    return _fail(
                        f"incomplete shard coverage for {tkey}: covered={covered} expected={expected_local_rows}"
                    )

                # Fast preflight on boundary local samples before loading full slice.
                preflight = [local_preflight[0]] if local_preflight else []
                if len(local_preflight) > 1:
                    preflight.append(local_preflight[-1])
                for g_row, expected_digest in preflight:
                    matched_span = next((sp for sp in shard_spans if sp[0] <= g_row < sp[1]), None)
                    if matched_span is None:
                        return _fail(f"preflight sample row {g_row} not covered for {tkey}")
                    s_start, _s_end, fname, shard_data_off, rbytes = matched_span
                    with open(os.path.join(hf_checkpoint, fname), "rb") as f:
                        f.seek(shard_data_off + (g_row - s_start) * rbytes)
                        raw_row = f.read(rbytes)
                    if len(raw_row) != rbytes:
                        return _fail(f"preflight short read for {tkey}[{g_row}]")
                    got_digest = hashlib.blake2b(raw_row, digest_size=8).hexdigest()
                    if got_digest != expected_digest:
                        return _fail(f"preflight_fingerprint_mismatch({tkey}[{g_row}])")

            table_runtime.append((tkey, emb, tp_start, tp_end, local_chunks))
    except Exception as exc:
        return _fail(f"preflight error: {type(exc).__name__}: {exc}")

    # Phase 2: zero-copy parallel file load directly into emb.weight.data.
    t_io0 = time.monotonic()
    total_bytes_read = 0

    def _run_file(item: tuple[str, list[tuple[int, int, int, int, torch.nn.Module, int]]]) -> int:
        fname, jobs = item
        jobs_sorted = sorted(jobs, key=lambda x: x[0])
        read_bytes = 0
        with open(os.path.join(hf_checkpoint, fname), "rb") as f:
            for file_offset, local_start, n_rows, nbytes, emb, dim in jobs_sorted:
                f.seek(file_offset)
                target = emb.weight.data[local_start : local_start + n_rows]
                if target.device.type == "cpu" and target.is_contiguous():
                    mv = memoryview((ctypes.c_char * nbytes).from_address(target.data_ptr()))
                    _read_exact_into(f, mv)
                else:
                    buf = bytearray(nbytes)
                    _read_exact_into(f, memoryview(buf))
                    src = torch.frombuffer(buf, dtype=emb.weight.dtype).view(n_rows, dim)
                    target.copy_(src.to(device=target.device, dtype=target.dtype))
                read_bytes += nbytes
        return read_bytes

    try:
        file_items = list(file_jobs.items())
        if len(file_items) <= 1:
            for item in file_items:
                total_bytes_read += _run_file(item)
        else:
            with ThreadPoolExecutor(max_workers=min(2, len(file_items))) as ex:
                for nbytes in ex.map(_run_file, file_items):
                    total_bytes_read += nbytes
    except Exception as exc:
        return _fail(f"io load error: {type(exc).__name__}: {exc}")
    load_s = time.monotonic() - t_io0

    # Phase 3: zero trailing padding rows and verify 100% of local chunks via full BLAKE2b digests.
    verified_by_table: dict[str, list[int]] = {}
    for tkey, emb, tp_start, tp_end, local_chunks in table_runtime:
        local_rows = tp_end - tp_start
        if int(emb.weight.shape[0]) > local_rows:
            emb.weight.data[local_rows:].zero_()

        def _verify_chunk(
            chunk: tuple[int, int, str], _emb: torch.nn.Module = emb, _tp_start: int = tp_start
        ) -> tuple[int, int, bool]:
            c_start, c_end, exp_digest = chunk
            got = compute_ple_slice_digest(_emb.weight.data[c_start - _tp_start : c_end - _tp_start])
            return c_start, c_end, got == exp_digest

        verified_chunks: list[int] = []
        if len(local_chunks) <= 1 or emb.weight.device.type != "cpu":
            results_v = [_verify_chunk(ch) for ch in local_chunks]
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(local_chunks))) as ex:
                results_v = list(ex.map(_verify_chunk, local_chunks))
        for c_start, c_end, matched in results_v:
            if not matched:
                return _fail(f"post_load_chunk_digest_mismatch({tkey}[{c_start}:{c_end}])")
            verified_chunks.append(c_start)
        verified_by_table[tkey] = verified_chunks

    if torch.cuda.is_available() and any(emb.weight.device.type == "cuda" for _, emb, _, _, _ in table_runtime):
        torch.cuda.synchronize()
    return {
        "loaded": True,
        "tp_rank": tp_rank,
        "tables": verified_by_table,
        "load_s": round(load_s, 4),
        "bytes_read": total_bytes_read,
    }


@torch.no_grad()
def control(model: torch.nn.Module, weights: Sequence[tuple[str, torch.Tensor]]) -> None:
    """SGLang custom_weight_loader entry point for Shard P2P."""
    tp_rank, pp_rank, local_rank, engine_cpu_group = _get_worker_context()
    op = "unknown"
    try:
        cmd = decode_command(weights)
        op = str(cmd["op"])
        if op == "init_endpoint":
            reply = _handle_init_endpoint(model, cmd, tp_rank, pp_rank, local_rank)
        elif op == "prepare_rx_and_relay":
            reply = _handle_prepare_rx_and_relay(model, cmd)
        elif op == "bind_schedule":
            reply = _handle_bind_schedule(model, cmd, tp_rank)
        elif op == "execute_sync":
            reply = _handle_execute_sync(model, cmd)
        elif op == "load_frozen_ple_from_hf":
            reply = _handle_load_frozen_ple_from_hf(model, cmd, tp_rank)
            reply["pp_rank"] = pp_rank
            reply["local_rank"] = local_rank
        elif op == "fingerprints":
            reply = _handle_fingerprints(model, tp_rank)
            reply["pp_rank"] = pp_rank
            reply["local_rank"] = local_rank
        elif op == "zero_params":
            reply = _handle_zero_params(model, tp_rank)
        elif op == "retire":
            state = model.__dict__.pop("_relax_shard_p2p_state", None)
            if state is not None:
                for ch_map in (state.local_channels, state.relay_out_channels, state.relay_in_channels):
                    for ch in ch_map.values():
                        ch.close()
                    ch_map.clear()
                state.pool.close()
            reply = {"rollout_rank": local_rank, "retired": True}
        else:
            raise ValueError(f"Unsupported Shard P2P control op: {op}")
        entry: dict[str, Any] = {"ok": True, "reply": reply}
    except Exception as exc:
        entry = {
            "ok": False,
            "op": op,
            "tp_rank": tp_rank,
            "pp_rank": pp_rank,
            "local_rank": local_rank,
            "error": str(exc) or type(exc).__name__,
        }

    if engine_cpu_group is not None and dist.is_initialized() and dist.get_world_size(engine_cpu_group) > 1:
        entries: list[dict[str, Any] | None] = [None] * dist.get_world_size(engine_cpu_group)
        dist.all_gather_object(entries, entry, group=engine_cpu_group)
    else:
        entries = [entry]

    errors = [item for item in entries if item is not None and not item.get("ok", False)]
    if errors:
        detail = "; ".join(
            f"rank(local={item.get('local_rank')},tp={item.get('tp_rank')},pp={item.get('pp_rank')}) "
            f"op={item.get('op', op)}: {item.get('error')}"
            for item in errors
        )
        raise RuntimeError(f"Shard P2P receiver control failed: {detail}")

    replies = [item["reply"] for item in entries if item is not None]
    model._relax_shard_p2p_reply = json.dumps({"op": op, "replies": replies}, separators=(",", ":"))


def _resolve_manager_models(manager: Any) -> tuple[Any, ...]:
    selector = getattr(manager, "_select_runners", None)
    if callable(selector):
        return tuple(runner.weight_updater.get_model() for _, runner in selector("all"))
    models = []
    if hasattr(manager, "tp_worker") and hasattr(manager.tp_worker, "model_runner"):
        models.append(manager.tp_worker.model_runner.model)
    return tuple(models)


def install_reply_forwarder(manager_type: type | None = None) -> None:
    """Attach a minimal reply forwarder on `update_weights_from_tensor` (no
    leases, no TMS hooks)."""
    if manager_type is None:
        from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager

        manager_type = SchedulerWeightUpdaterManager
    original = getattr(manager_type, "update_weights_from_tensor", None)
    if original is None or getattr(original, "_relax_shard_p2p_reply_forwarder", False):
        return

    @wraps(original)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        models = _resolve_manager_models(self)
        for model in models:
            model.__dict__.pop("_relax_shard_p2p_reply", None)
        try:
            result = original(self, *args, **kwargs)
            replies = [r for model in models if (r := model.__dict__.pop("_relax_shard_p2p_reply", None)) is not None]
            if replies and getattr(result, "success", True) is True:
                result.message = replies[0]
            return result
        finally:
            for model in models:
                model.__dict__.pop("_relax_shard_p2p_reply", None)

    wrapped._relax_shard_p2p_reply_forwarder = True
    setattr(manager_type, "update_weights_from_tensor", wrapped)
