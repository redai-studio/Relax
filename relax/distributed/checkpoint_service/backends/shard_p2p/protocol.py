# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Shared control-plane protocol, `<11q` binary scatter codec, target-region
deserialization, and bitwise fingerprint verification for Shard P2P."""

from __future__ import annotations

import base64
import hashlib
import json
import struct
import sys
import zlib
from array import array
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import torch

from .common import IPC_DTYPES, SHARD_P2P_LOADER
from .layout import TensorRegion
from .schedule import RectOp, ReplicaCollectiveStep, SourceChunkSpec, TargetRegionSpec, TransferSlot


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


_CMD_PREFIX = "relax.shard_p2p:"
_SCATTER_BIN_STRUCT = struct.Struct("<11q")
_COLL_STEP_STRUCT = struct.Struct("<10q")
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

__all__ = [
    "SHARD_P2P_LOADER",
    "collective_steps_body_digest",
    "collective_steps_digest",
    "compare_weight_fingerprints",
    "decode_collective_steps_binary",
    "decode_command",
    "decode_dst_scatters_binary",
    "deserialize_target_regions",
    "encode_collective_steps_binary",
    "encode_command",
    "encode_src_dst_scatters_binary",
    "encode_target_regions_blob",
    "pack_rank_dst_chunks",
    "unpack_rank_dst_chunks",
]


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


def encode_collective_steps_binary(steps: Sequence[ReplicaCollectiveStep], dst_param_index: Mapping[str, int]) -> str:
    """Pack a ReplicaCollectiveGroup's steps into a zlib+base64 ``<10q`` blob."""
    buf = array(
        "q",
        (
            v
            for s in steps
            for op in s.unpack_rects
            for v in (
                s.step_id,
                s.owner_group_rank,
                s.total_bytes,
                dst_param_index[op.dst_key],
                op.src_offset,
                op.dst_offset,
                op.rows,
                op.row_bytes,
                op.dst_stride,
                op.itemsize,
            )
        ),
    )
    if not buf:
        return ""
    if sys.byteorder != "little":
        buf.byteswap()
    return base64.b64encode(zlib.compress(buf.tobytes(), level=1)).decode("ascii")


def collective_steps_body_digest(steps: Sequence[ReplicaCollectiveStep]) -> str:
    h = hashlib.sha256(f"{len(steps)}|".encode())
    for s in steps:
        h.update(f"S:{s.step_id}:{s.owner_group_rank}:{s.total_bytes}:{len(s.unpack_rects)};".encode())
        for op in s.unpack_rects:
            h.update(
                f"R:{len(op.dst_key)}:{op.dst_key}:{op.src_offset}:{op.dst_offset}:{op.rows}:{op.row_bytes}:{op.dst_stride}:{op.itemsize};".encode()
            )
    return h.hexdigest()


def collective_steps_digest(
    group_name: str,
    group_rank: int,
    world_size: int,
    bucket_bytes: int,
    steps: Sequence[ReplicaCollectiveStep],
    *,
    steps_body_digest: str | None = None,
) -> str:
    body = steps_body_digest if steps_body_digest is not None else collective_steps_body_digest(steps)
    return hashlib.sha256(f"{group_name}|{group_rank}|{world_size}|{bucket_bytes}|{body}".encode()).hexdigest()[:16]


def decode_collective_steps_binary(
    b64_blob: str,
    param_table: Sequence[str],
    *,
    bucket_bytes: int | None = None,
    world_size: int | None = None,
    require_non_empty: bool = False,
) -> tuple[ReplicaCollectiveStep, ...]:
    """Decode and validate a zlib+base64 ``<10q`` collective step blob."""
    raw = zlib.decompress(base64.b64decode(b64_blob)) if b64_blob else b""
    if not raw:
        if require_non_empty:
            raise ValueError("Empty binary collective payload for active collective group")
        return ()
    if len(raw) % _COLL_STEP_STRUCT.size != 0:
        raise ValueError(f"Corrupted binary collective payload ({len(raw)} bytes)")
    rects_by_step, meta_by_step, spans_by_step = {}, {}, {}
    for sid, owner, total, pidx, boff, poff, rows, rbytes, pstride, isz in _COLL_STEP_STRUCT.iter_unpack(raw):
        if (
            sid < 0
            or owner < 0
            or total <= 0
            or (world_size is not None and owner >= world_size)
            or (bucket_bytes is not None and total > bucket_bytes)
            or not (0 <= pidx < len(param_table))
            or isz not in (1, 2, 4, 8)
            or rows <= 0
            or rbytes <= 0
            or boff < 0
            or poff < 0
            or pstride < 0
            or (rows > 1 and pstride < rbytes)
            or (boff | poff | rbytes | pstride) % isz != 0
            or boff + rows * rbytes > total
        ):
            raise ValueError(f"Invalid collective rect/header in step {sid}")
        prev = meta_by_step.setdefault(sid, (owner, total))
        if prev != (owner, total):
            raise ValueError(f"Conflicting metadata for collective step {sid}: {prev} != {(owner, total)}")
        spans_by_step.setdefault(sid, []).append((boff, boff + rows * rbytes))
        rects_by_step.setdefault(sid, []).append(
            RectOp("coll_buf", param_table[pidx], boff, poff, rows, rbytes, rbytes, pstride, isz)
        )
    ordered_ids = sorted(meta_by_step)
    if ordered_ids != list(range(len(ordered_ids))):
        raise ValueError(f"Non-contiguous collective step ids: {ordered_ids[:16]}")
    for sid in ordered_ids:
        spans = sorted(spans_by_step[sid])
        if any(spans[i][0] < spans[i - 1][1] for i in range(1, len(spans))):
            raise ValueError(f"Overlapping coll_buf spans in collective step {sid}")
    return tuple(
        ReplicaCollectiveStep(sid, meta_by_step[sid][0], meta_by_step[sid][1], tuple(rects_by_step[sid]))
        for sid in ordered_ids
    )


def encode_target_regions_blob(target_regions: Sequence[Mapping[str, Any]]) -> str:
    """Pack a worker's `target_regions` list into a compact zlib-compressed
    string-interned JSON blob for fast multi-node `init_endpoint` transfer."""
    param_idx: dict[str, int] = {}
    params_tbl: list[str] = []
    dtype_idx: dict[str, int] = {}
    dtypes_tbl: list[str] = []
    rows: list[list[Any]] = []
    for r in target_regions:
        p = r["param"]
        pi = param_idx.get(p)
        if pi is None:
            pi = len(params_tbl)
            param_idx[p] = pi
            params_tbl.append(p)
        dt = r["dtype"]
        di = dtype_idx.get(dt)
        if di is None:
            di = len(dtypes_tbl)
            dtype_idx[dt] = di
            dtypes_tbl.append(dt)
        gs = r["global_shape"]
        off = r["offset"]
        sh = r["shape"]
        rows.append(
            [
                pi,
                r["hf"],
                int(gs[0]),
                int(gs[1]),
                int(off[0]),
                int(off[1]),
                int(sh[0]),
                int(sh[1]),
                int(r["storage_offset"]),
                int(r["stride"]),
                di,
                int(r.get("itemsize") or IPC_DTYPES[dt].itemsize),
                int(r["nbytes"]),
            ]
        )
    raw = json.dumps({"p": params_tbl, "d": dtypes_tbl, "r": rows}, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=1)).decode("ascii")


def _decode_reply_target_regions(reply: Mapping[str, Any]) -> list[TargetRegionSpec]:
    rank = int(reply["rollout_rank"])
    blob = reply.get("target_regions_blob")
    if blob:
        payload = json.loads(zlib.decompress(base64.b64decode(blob)).decode("utf-8"))
        params_tbl = payload["p"]
        dtypes_tbl = payload["d"]
        specs: list[TargetRegionSpec] = []
        for row in payload["r"]:
            pi, hf, g0, g1, o0, o1, s0, s1, soff, stride, di, itemsize, nbytes = row
            dt = dtypes_tbl[di]
            specs.append(
                TargetRegionSpec(
                    target_rank=rank,
                    target_param=params_tbl[pi],
                    logical_param=hf,
                    region=TensorRegion.from_descriptor(
                        {
                            "global_shape": (g0, g1),
                            "offset": (o0, o1),
                            "shape": (s0, s1),
                            "storage_offset": soff,
                            "stride": stride,
                        },
                        itemsize=itemsize,
                    ),
                    dtype=dt,
                    nbytes=nbytes,
                )
            )
        return specs
    specs = []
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


def deserialize_target_regions(rollout_replies: Sequence[Mapping[str, Any]]) -> list[TargetRegionSpec]:
    """Convert `target_regions` or compressed `target_regions_blob` payloads
    returned by `init_endpoint` into `TargetRegionSpec`s."""
    has_blobs = sum(1 for r in rollout_replies if r.get("target_regions_blob"))
    if has_blobs > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(rollout_replies))) as pool_exec:
            chunks = list(pool_exec.map(_decode_reply_target_regions, rollout_replies))
        specs: list[TargetRegionSpec] = []
        for chunk in chunks:
            specs.extend(chunk)
        return specs
    specs = []
    for reply in rollout_replies:
        specs.extend(_decode_reply_target_regions(reply))
    return specs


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
