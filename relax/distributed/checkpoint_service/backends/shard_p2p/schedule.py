# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Static address-free SlotSchedule planner for Shard P2P.

Plans once per topology change and caches forever across steady-state steps:
- Unifies ordinary TP, PP head/tail (`embed_tokens`/`lm_head`), BF16 experts, and
  quantized FP8/MXFP4 experts under one `TensorRegion` geometry abstraction.
- Deduplicates homogeneous Rollout replica layouts so geometric intersection and
  `validate_coverage` run once per unique target layout rather than once per replica.
- Separates global write planning (`plan_global_writes`, compact int64 arrays on
  rank 0) from per-source bin-packing (`pack_source_slots`, parallel across all
  Actor ranks) so large clusters avoid rank-0 CPU/memory bottlenecks.
- Supports host-level RDMA deduplication + same-host CUDA-IPC `rx_buf` relay
  (0 extra VRAM), demand-weighted adaptive RX lane sizing, deadlock-free
  Latin-square grouped sender waves for high fan-in clusters, and host/rank-rotated
  remote write ordering to avoid lockstep Incast.
"""

from __future__ import annotations

import hashlib
import math
import sys
import zlib
from array import array
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .plan import fingerprint, region_write, validate_coverage
from .topology import (
    EndpointIdentity,
    HostAllGatherGroup,
    HostKey,
    build_host_allgather_groups,
)


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .layout import TensorRegion


DEFAULT_SLOT_BYTES = 128 * 1024 * 1024  # Locked in by Phase 0 16xH20 microbench
DEFAULT_MIN_LANE_BYTES = (
    16 * 1024 * 1024
)  # Target minimum adaptive RX lane size (>= 8 MiB FP8 expert tiles) before grouping waves
DEFAULT_COLLECTIVE_BUCKET_BYTES = 128 * 1024 * 1024  # Stage-2 cross-replica broadcast bucket size
_WRITE_STRIDE_INTS = 11  # (dst_rank, src_p, dst_p, src_off, dst_off, rows, row_b, src_s, dst_s, itemsize, quant)


def _array_to_le_bytes(arr: array) -> bytes:
    if sys.byteorder != "little":
        arr = array("q", arr)
        arr.byteswap()
    return arr.tobytes()


def _le_bytes_to_array(raw: bytes) -> array:
    arr = array("q")
    if raw:
        arr.frombytes(raw)
        if sys.byteorder != "little":
            arr.byteswap()
    return arr


def _resolve_min_lane_bytes(slot_bytes: int, min_lane_bytes: int | None) -> int:
    """Resolve minimum adaptive RX lane target for grouped wave planning.

    Returns `0` to keep all senders in a single wave (no wave barriers).
    """
    if min_lane_bytes is not None:
        return max(0, min(slot_bytes, int(min_lane_bytes)))
    if slot_bytes >= 32 * 1024 * 1024:
        return min(DEFAULT_MIN_LANE_BYTES, slot_bytes // 4)
    if slot_bytes >= 1024 * 1024:
        return slot_bytes // 4
    # Tiny buffers used in synthetic unit tests stay single-wave unless explicitly requested.
    return 0


def _align_up(offset: int, align: int) -> int:
    return ((offset + align - 1) // align) * align if align > 1 else offset


def _dedup_aligned_tx_bytes(
    cur_sigs: Mapping[int, int],
    trial_rx: Mapping[int, int],
    trial_align: Mapping[int, int],
    added_by_relay: Mapping[int, Sequence[tuple[int, int, int, int, int, int, int]]],
    peer_rank_pos: Mapping[int, int],
) -> int:
    """Compute exact aligned TX bytes after multicast deduplication across
    relays, matching `flush_slot()` ordering."""
    n_pos = len(peer_rank_pos)
    cursor = 0
    seen_sigs: set[tuple[int, tuple[tuple[int, int, int, int, int, int, int], ...]]] = set()
    for rr in sorted(trial_rx.keys(), key=lambda r: (peer_rank_pos.get(r, n_pos), r)):
        added = added_by_relay.get(rr)
        nsig = (cur_sigs.get(rr, 0), tuple(added) if added else ())
        if nsig not in seen_sigs:
            seen_sigs.add(nsig)
            cursor = _align_up(cursor, trial_align.get(rr, 1)) + trial_rx[rr]
    return cursor


def _resolve_wave_strategy(wave_strategy: str | None) -> str:
    """Resolve multi-wave assignment strategy (`auto`, `latin`,
    `sender_grouped`)."""
    val = (wave_strategy or "auto").strip().lower()
    if val not in ("auto", "latin", "sender_grouped"):
        raise ValueError(f"Unsupported wave_strategy={wave_strategy!r}; expected auto|latin|sender_grouped")
    return val


def _allocate_adaptive_rx_lanes(
    senders: Sequence[int],
    demands: Mapping[int, int],
    min_units: Mapping[int, int],
    slot_bytes: int,
) -> dict[int, tuple[int, int]]:
    """Allocate non-overlapping RX lanes inside `slot_bytes` proportional to
    each sender's deduplicated remote byte demand (water-filling).

    Guarantees:
    - Sum of lane capacities <= `slot_bytes` with 0 overlap.
    - No sender receives more than its aligned total demand when other senders
      still need room (eliminating wasted idle RX space from light senders).
    - Every sender receives at least `min_units[s]` (its largest single-row
      requirement) whenever `sum(min_units) <= slot_bytes`.
    - 64 KiB alignment whenever `slot_bytes >= len(senders) * 65536`.
    """
    ordered = sorted(senders)
    n = len(ordered)
    if n == 0:
        return {}
    if n == 1:
        return {ordered[0]: (0, slot_bytes)}

    align = 16
    for cand in (65536, 4096, 256, 16):
        if slot_bytes >= n * cand:
            align = cand
            break
    else:
        raise ValueError(
            f"slot_bytes ({slot_bytes} B) is too small to allocate {n} aligned RX lanes (minimum {n * 16} B)"
        )
    total_units = slot_bytes // align

    req_min: dict[int, int] = {}
    req_max: dict[int, int] = {}
    for s in ordered:
        d = max(1, int(demands.get(s, 1)))
        m = max(1, int(min_units.get(s, 1)))
        mn_u = max(1, (m + align - 1) // align)
        mx_u = max(mn_u, (d + align - 1) // align)
        req_min[s] = mn_u
        req_max[s] = mx_u

    if sum(req_min.values()) > total_units:
        # Uniform fallback if oversized row minimums exceed slot_bytes combined;
        # always preserve `align`-byte lane bases and capacities so Triton element
        # offsets (`offset // itemsize`) can never truncate silently.
        lane_units = max(1, total_units // n)
        lane_cap = lane_units * align
        return {s: (idx * lane_cap, lane_cap) for idx, s in enumerate(ordered)}

    alloc = dict(req_min)
    remaining = total_units - sum(alloc.values())
    while remaining > 0:
        uncapped = [s for s in ordered if alloc[s] < req_max[s]]
        if not uncapped:
            break
        total_weight = sum(max(1, int(demands.get(s, 1))) for s in uncapped)
        progressed = 0
        for s in uncapped:
            w = max(1, int(demands.get(s, 1)))
            share = (remaining * w) // total_weight
            add = min(req_max[s] - alloc[s], share)
            if add > 0:
                alloc[s] += add
                progressed += add
        remaining -= progressed
        if progressed == 0:
            # Fewer units left than uncapped senders: hand 1 unit each to highest demand/alloc ratio
            ranked = sorted(
                uncapped,
                key=lambda s: (int(demands.get(s, 1)) / max(1, alloc[s]), int(demands.get(s, 1)), -s),
                reverse=True,
            )
            for s in ranked[:remaining]:
                alloc[s] += 1
            remaining = 0
            break

    lanes: dict[int, tuple[int, int]] = {}
    cursor = 0
    for s in ordered:
        cap = alloc[s] * align
        lanes[s] = (cursor, cap)
        cursor += cap
    return lanes


@dataclass(frozen=True, slots=True)
class SourceRegionSpec:
    """One logical matrix region owned by an Actor rank (address-free)."""

    source_rank: int
    source_param: str  # Megatron parameter key in weights_getter()
    logical_param: str  # Canonical logical / HF parameter name
    region: TensorRegion
    dtype: str
    quant_mode: str | None = None


@dataclass(frozen=True, slots=True)
class TargetRegionSpec:
    """One logical matrix region owned by a Rollout rank (address-free)."""

    target_rank: int
    target_param: str  # SGLang parameter name in model.named_parameters()
    logical_param: str  # Canonical logical / HF parameter name
    region: TensorRegion
    dtype: str
    nbytes: int  # Full target parameter byte capacity


@dataclass(frozen=True, slots=True)
class SourceChunkSpec:
    """Contiguous group of source parameters loaded into Actor's h2d_buf per
    slot."""

    chunk_id: int
    param_slices: tuple[tuple[str, int, int, int], ...]  # (source_param, param_byte_off, buf_byte_off, nbytes)
    total_bytes: int
    quant_mode: str | None = None


@dataclass(frozen=True, slots=True)
class RectOp:
    """2D strided rectangle copy descriptor (feeds `rectangle_kernel.py`
    directly).

    All offsets and strides are in **bytes** (converted to element units right
    before writing into the pre-allocated GPU `static_meta` buffer).
    """

    src_key: str  # Source param name, "h2d_buf", or "rx_buf"
    dst_key: str  # Target param name or "tx_buf"
    src_offset: int
    dst_offset: int
    rows: int
    row_bytes: int
    src_stride: int
    dst_stride: int
    itemsize: int


@dataclass(frozen=True, slots=True)
class PeerWriteOp:
    """One contiguous cross-node NIXL/HIXL RDMA write within a slot."""

    src_rank: int
    dst_rank: int
    tx_offset: int
    rx_offset: int
    nbytes: int


@dataclass(frozen=True, slots=True)
class ReplicaCollectiveStep:
    """One bounded (<= bucket_bytes) cross-replica broadcast step in Stage 2."""

    step_id: int
    owner_group_rank: int
    total_bytes: int
    unpack_rects: tuple[RectOp, ...]


@dataclass(frozen=True, slots=True)
class ReplicaCollectiveGroup:
    """Homogeneous multi-replica Rollout collective group sharing an exact
    `(pp_rank, tp_rank, accepted_geom_sig)` layout across distinct physical
    devices."""

    group_id: int
    pp_rank: int
    tp_rank: int
    member_ranks: tuple[int, ...]  # sorted rollout_ranks; index i == group_rank i
    bucket_bytes: int
    steps: tuple[ReplicaCollectiveStep, ...]
    total_bytes: int


@dataclass(frozen=True, slots=True)
class TransferSlot:
    """One bounded (<= slot_bytes) step in the Ping-Pong staging pipeline."""

    slot_id: int
    src_rank: int
    source_chunk: SourceChunkSpec
    local_ipc_scatters: dict[int, tuple[RectOp, ...]]  # same-host dst_rank -> scatter from IPC(h2d_buf)
    remote_packs: tuple[RectOp, ...]  # pack from h2d_buf/live_gpu -> contiguous tx_buf
    remote_writes: tuple[PeerWriteOp, ...]  # 1 contiguous RDMA write per cross-host dst_rank (or host relay_rank)
    remote_scatters: dict[int, tuple[RectOp, ...]]  # cross-host dst_rank -> scatter from rx_buf/IPC(rx_buf) -> params
    relay_followers: dict[int, tuple[int, ...]] = field(
        default_factory=dict
    )  # relay_rank -> same-host follower dst_ranks reading relay_rank's rx_buf via CUDA IPC
    relay_sources: dict[int, int] = field(
        default_factory=dict
    )  # follower dst_rank -> same-host relay_rank whose rx_buf holds this slot's bytes
    wave_id: int = 0  # Grouped RX wave index (0 when single-wave; Actor barriers between waves)


@dataclass(frozen=True, slots=True)
class SlotSchedule:
    """Cached static transfer schedule for all ranks (0 physical addresses
    embedded)."""

    topology_fingerprint: str
    slot_bytes: int
    slots_by_src: dict[int, tuple[TransferSlot, ...]]
    slots_by_dst: dict[int, tuple[TransferSlot, ...]]
    direct_logical_params: frozenset[str]
    fallback_logical_params: frozenset[str]
    host_allgather_groups: tuple[HostAllGatherGroup, ...]
    rank_to_leader: dict[int, int]
    total_local_bytes: int
    total_remote_bytes: int
    num_waves: int = 1
    direct_replica_bytes: int = 0
    total_replica_bytes: int = 0
    replica_collective_groups: tuple[ReplicaCollectiveGroup, ...] = ()


@dataclass(frozen=True, slots=True)
class GlobalWritePlan:
    """Compact rank-0 output of Phase 1 before parallel per-Actor bin-packing.

    Stores verified writes as flat little-endian int64 arrays partitioned by
    `src_rank` (avoiding millions of Python dicts/RectOps on rank 0).
    """

    topology_fingerprint: str
    slot_bytes: int
    direct_logical_params: frozenset[str]
    fallback_logical_params: frozenset[str]
    host_allgather_groups: tuple[HostAllGatherGroup, ...]
    rank_to_leader: dict[int, int]
    dst_param_table: tuple[str, ...]
    quant_table: tuple[str | None, ...]
    actor_boot_by_rank: dict[int, str]
    rollout_boot_by_rank: dict[int, str]
    src_param_tables: dict[int, tuple[str, ...]]
    src_write_arrays: dict[int, array]
    peer_rx_lanes_by_src: dict[int, dict[int, tuple[int, int]]]
    dst_to_relay_by_src: dict[int, dict[int, int]]
    relay_wave_by_src: dict[int, dict[int, int]]
    peer_order_by_src: dict[int, tuple[int, ...]]
    relay_links: tuple[tuple[int, int, int], ...]  # unique (src_rank, relay_rank, follower_rank)
    num_waves: int
    direct_replica_bytes: int
    total_replica_bytes: int
    replica_collective_groups: tuple[ReplicaCollectiveGroup, ...] = ()

    def encode_src_payload(
        self, src_rank: int
    ) -> tuple[tuple[str, ...], bytes, dict[int, tuple[int, int]], dict[int, int], dict[int, int], tuple[int, ...]]:
        """Serialize one Actor rank's Phase-1 write slice as zlib-compressed
        int64 bytes for fast Gloo scatter."""
        raw = _array_to_le_bytes(self.src_write_arrays[src_rank])
        compressed = zlib.compress(raw, level=1) if raw else b""
        return (
            self.src_param_tables[src_rank],
            compressed,
            self.peer_rx_lanes_by_src[src_rank],
            self.dst_to_relay_by_src[src_rank],
            self.relay_wave_by_src[src_rank],
            self.peer_order_by_src[src_rank],
        )


@dataclass(frozen=True, slots=True)
class _ShardReplicaGroup:
    ordered_entries: tuple[tuple[SourceRegionSpec, int], ...]  # (spec, src_param_idx)
    by_host_key: dict[HostKey, tuple[tuple[SourceRegionSpec, int], ...]]
    key_str: str
    rep0: SourceRegionSpec
    uniform_region: bool


# Compact unpacked write record for Phase-2 per-source bin-packing:
# (dst_rank, dst_param_idx, src_offset, dst_offset, rows, row_bytes, src_stride, dst_stride, itemsize)
_WriteRec = tuple[int, int, int, int, int, int, int, int, int]


def _split_row_chunks_rec(
    rec: _WriteRec,
    max_span_bytes: int,
    max_payload_bytes: int,
) -> list[_WriteRec]:
    """Split an oversized 1D contiguous or 2D strided write respecting separate
    H2D span (`max_span_bytes`) and packed TX/RX lane payload
    (`max_payload_bytes`) limits."""
    dst_rank, dst_p_idx, src_off, dst_off, rows, row_bytes, src_stride, dst_stride, itemsize = rec
    span_bytes = (rows - 1) * src_stride + row_bytes
    payload_bytes = rows * row_bytes
    if span_bytes <= max_span_bytes and payload_bytes <= max_payload_bytes:
        return [rec]

    # Contiguous 1D write (e.g. oversized embed_tokens/lm_head): slice along bytes aligned to itemsize.
    if rows == 1 and src_stride == row_bytes == dst_stride:
        eff_max = min(max_span_bytes, max_payload_bytes)
        chunk_bytes = (eff_max // itemsize) * itemsize
        if chunk_bytes <= 0:
            raise ValueError(f"slot_bytes ({eff_max} B) smaller than itemsize ({itemsize} B)")
        parts: list[_WriteRec] = []
        off = 0
        while off < row_bytes:
            take = min(chunk_bytes, row_bytes - off)
            parts.append((dst_rank, dst_p_idx, src_off + off, dst_off + off, 1, take, take, take, itemsize))
            off += take
        return parts

    # 2D strided write:
    #   H2D source span:    (r - 1) * src_stride + row_bytes <= max_span_bytes
    #   Packed TX/RX lane:  r * row_bytes <= max_payload_bytes
    if row_bytes > max_span_bytes or row_bytes > max_payload_bytes:
        raise ValueError(
            f"Single row width ({row_bytes} B) exceeds staging limit "
            f"(span={max_span_bytes} B, payload={max_payload_bytes} B)"
        )
    max_rows_span = 1 + (max_span_bytes - row_bytes) // src_stride if src_stride > 0 else rows
    max_rows_payload = max_payload_bytes // row_bytes
    rows_per_chunk = max(1, min(max_rows_span, max_rows_payload))
    parts = []
    row_start = 0
    while row_start < rows:
        take = min(rows_per_chunk, rows - row_start)
        parts.append(
            (
                dst_rank,
                dst_p_idx,
                src_off + row_start * src_stride,
                dst_off + row_start * dst_stride,
                take,
                row_bytes,
                src_stride,
                dst_stride,
                itemsize,
            )
        )
        row_start += take
    return parts


def _group_source_blocks(
    writes: list[_WriteRec],
    max_bytes: int,
    peer_rx_lane: Mapping[int, tuple[int, int]],
    dst_to_relay: Mapping[int, int],
    peer_rank_pos: Mapping[int, int] | None = None,
) -> list[tuple[int, int, list[_WriteRec]]]:
    """Coalesce writes on the same source param into H2D blocks that respect
    `slot_bytes`, TX staging capacity, host-deduped RDMA payload, and every
    remote relay peer's `lane_cap`.

    Sorting by `(lo, hi, rotated_relay_pos, dst_rank, dst_param_idx)` places
    identical source slices destined for different Rollout replicas adjacent
    while rotating remote relay order across slots per Actor to avoid lockstep
    all-to-one Incast even when each remote relay fills a full slot.
    """
    annotated: list[tuple[int, int, _WriteRec]] = []
    for w in writes:
        lo = w[2]
        hi = lo + (w[4] - 1) * w[6] + w[5]
        annotated.append((lo, hi, w))
    if peer_rank_pos:
        n_pos = len(peer_rank_pos)
        annotated.sort(
            key=lambda item: (
                item[0],
                item[1],
                -1 if item[2][0] not in dst_to_relay else peer_rank_pos.get(dst_to_relay[item[2][0]], n_pos),
                item[2][0],
                item[2][1],
            )
        )
    else:
        annotated.sort(key=lambda item: (item[0], item[1], item[2][0], item[2][1]))

    eff_peer_pos = peer_rank_pos or {}

    # Group adjacent identical source-rect writes so multicast writes across
    # remote relays transition their TX dedup signature atomically.
    batches: list[tuple[int, int, list[_WriteRec]]] = []
    for lo, hi, w in annotated:
        if hi - lo > max_bytes:
            raise ValueError(f"Source write span ({hi - lo} B) exceeds slot_bytes ({max_bytes} B)")
        if (
            batches
            and batches[-1][0] == lo
            and batches[-1][1] == hi
            and batches[-1][2][0][2] == w[2]
            and batches[-1][2][0][4] == w[4]
            and batches[-1][2][0][5] == w[5]
            and batches[-1][2][0][6] == w[6]
            and batches[-1][2][0][8] == w[8]
        ):
            batches[-1][2].append(w)
        else:
            batches.append((lo, hi, [w]))

    blocks: list[tuple[int, int, list[_WriteRec]]] = []
    cur_lo = -1
    cur_hi = -1
    cur_ws: list[_WriteRec] = []
    cur_peer_rx: dict[int, int] = {}
    cur_peer_align: dict[int, int] = {}
    cur_seen_relay_rects: set[tuple[int, int, int, int, int, int]] = set()
    cur_relay_sig: dict[int, int] = {}
    sig_table: dict[tuple[int, tuple[tuple[int, int, int, int, int, int, int], ...]], int] = {}

    for lo, hi, batch_ws in batches:
        w0 = batch_ws[0]
        itemsize = w0[8]
        payload = w0[4] * w0[5]
        added_rx: dict[int, int] = {}
        added_align: dict[int, int] = {}
        added_by_relay: dict[int, tuple[tuple[int, int, int, int, int, int, int], ...]] = {}
        new_rect_keys: list[tuple[int, int, int, int, int, int]] = []
        for w in batch_ws:
            relay_r = dst_to_relay.get(w[0])
            if relay_r is None:
                continue
            rkey = (relay_r, w[2], w[4], w[5], w[6], itemsize)
            if rkey not in cur_seen_relay_rects and relay_r not in added_rx:
                prev_rx = cur_peer_rx.get(relay_r, 0)
                rx_rel_off = _align_up(prev_rx, itemsize)
                added_rx[relay_r] = rx_rel_off + payload
                added_align[relay_r] = math.lcm(cur_peer_align.get(relay_r, 1), itemsize)
                added_by_relay[relay_r] = ((rx_rel_off, w0[2], w0[4], w0[5], w0[6], itemsize, payload),)
                new_rect_keys.append(rkey)

        if cur_ws:
            fits_h2d = max(cur_hi, hi) - cur_lo <= max_bytes
            fits_lane = all(end <= peer_rx_lane[rr][1] for rr, end in added_rx.items())
            fits_tx = True
            if added_rx and fits_h2d and fits_lane:
                trial_rx = {**cur_peer_rx, **added_rx}
                trial_align = {**cur_peer_align, **added_align}
                fits_tx = (
                    _dedup_aligned_tx_bytes(cur_relay_sig, trial_rx, trial_align, added_by_relay, eff_peer_pos)
                    <= max_bytes
                )
            if fits_h2d and fits_tx and fits_lane:
                if hi > cur_hi:
                    cur_hi = hi
                cur_ws.extend(batch_ws)
                if added_rx:
                    cur_seen_relay_rects.update(new_rect_keys)
                    for rr, end_rx in added_rx.items():
                        cur_peer_rx[rr] = end_rx
                        cur_peer_align[rr] = added_align[rr]
                        nsig_key = (cur_relay_sig.get(rr, 0), added_by_relay[rr])
                        sid = sig_table.get(nsig_key)
                        if sid is None:
                            sid = len(sig_table) + 1
                            sig_table[nsig_key] = sid
                        cur_relay_sig[rr] = sid
                continue
            blocks.append((cur_lo, cur_hi, cur_ws))

        cur_lo = lo
        cur_hi = hi
        cur_ws = list(batch_ws)
        cur_peer_rx = {}
        cur_peer_align = {}
        cur_seen_relay_rects = set()
        cur_relay_sig = {}
        sig_table = {}
        init_item_desc = (0, w0[2], w0[4], w0[5], w0[6], itemsize, payload)
        for w in batch_ws:
            relay_r = dst_to_relay.get(w[0])
            if relay_r is None:
                continue
            rkey = (relay_r, w[2], w[4], w[5], w[6], itemsize)
            if rkey not in cur_seen_relay_rects:
                cur_seen_relay_rects.add(rkey)
                cur_peer_rx[relay_r] = payload
                cur_peer_align[relay_r] = itemsize
                nsig_key = (0, (init_item_desc,))
                sid = sig_table.get(nsig_key)
                if sid is None:
                    sid = len(sig_table) + 1
                    sig_table[nsig_key] = sid
                cur_relay_sig[relay_r] = sid
    if cur_ws:
        blocks.append((cur_lo, cur_hi, cur_ws))
    return blocks


def _geom_entry_key(t: TargetRegionSpec) -> tuple:
    r = t.region
    s = r.shard
    return (t.logical_param, s.offset, s.shape, s.storage_offset, r.row_stride, r.itemsize, r.storage_offset)


def _uniform_2d_cover(rects: Sequence[tuple[int, int, int, int]], max_r: int, max_c: int) -> bool:
    """Return True iff `rects` cover `[0, max_r) x [0, max_c)` with zero gaps and uniform multiplicity."""
    if max_r <= 0 or max_c <= 0 or not rects:
        return False
    full = (0, 0, max_r, max_c)
    if len(rects) == 1 or all(r == full for r in rects):
        return rects[0] == full
    rs = sorted({0, max_r, *(r0 for r0, _, _, _ in rects), *(r1 for _, _, r1, _ in rects)})
    cs = sorted({0, max_c, *(c0 for _, c0, _, _ in rects), *(c1 for _, _, _, c1 in rects)})
    r_idx, c_idx = {v: i for i, v in enumerate(rs)}, {v: i for i, v in enumerate(cs)}
    grid = [[0] * (len(cs) - 1) for _ in range(len(rs) - 1)]
    for r0, c0, r1, c1 in rects:
        if r0 < 0 or c0 < 0 or r1 > max_r or c1 > max_c or r1 <= r0 or c1 <= c0:
            return False
        for ri in range(r_idx[r0], r_idx[r1]):
            row = grid[ri]
            for ci in range(c_idx[c0], c_idx[c1]):
                row[ci] += 1
    expected = grid[0][0]
    return expected > 0 and all(cell == expected for row in grid for cell in row)


def _engine_logical_coverage_ok(
    lp: str,
    geoms_for_lp: Sequence[int],
    dst_ranks_by_geom: Sequence[Sequence[int]],
    geom_lp_rects: Sequence[Mapping[str, list[tuple[int, int, int, int]]]],
    rollout_by_rank: Mapping[int, EndpointIdentity],
    expected_workers_by_rep_pp: Mapping[tuple[int, int], set[int]],
    all_replica_ids: set[int],
    actor_rows: int,
    actor_cols: int,
) -> bool:
    """Verify every Rollout engine covers the full logical span of `lp` with
    uniform multiplicity and complete per-PP-stage worker ownership (catching
    silent single-worker / DP-Attention misses inside an engine)."""
    per_rep_rects: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    per_rep_pp_ranks: dict[tuple[int, int], set[int]] = defaultdict(set)
    for gid in geoms_for_lp:
        rects = geom_lp_rects[gid].get(lp)
        if not rects:
            continue
        for dst_rank in dst_ranks_by_geom[gid]:
            ep = rollout_by_rank[dst_rank]
            per_rep_rects[ep.replica_id].extend(rects)
            per_rep_pp_ranks[(ep.replica_id, ep.pp_rank)].add(dst_rank)
    if set(per_rep_rects.keys()) != all_replica_ids:
        return False
    is_expert = ".experts." in lp
    allow_row_clip = ("embed" in lp) or ("lm_head" in lp) or (lp == "head.weight")
    for rep_id in all_replica_ids:
        if not is_expert:
            for (r_id, pp_r), seen_ranks in per_rep_pp_ranks.items():
                if r_id == rep_id and seen_ranks != expected_workers_by_rep_pp[(rep_id, pp_r)]:
                    return False
        rects = per_rep_rects[rep_id]
        max_r = max(r1 for _, _, r1, _ in rects)
        max_c = max(c1 for _, _, _, c1 in rects)
        if max_c != actor_cols:
            return False
        if allow_row_clip:
            if not (0 < max_r <= actor_rows):
                return False
        elif max_r != actor_rows:
            return False
        if not _uniform_2d_cover(rects, max_r, max_c):
            return False
    return True


def _build_replica_collective_steps(
    group_id: int,
    num_members: int,
    rects_by_owner: Mapping[int, Sequence[tuple[int, int, int, int, int, int]]],
    dst_param_table: Sequence[str],
    bucket_bytes: int,
) -> tuple[tuple[ReplicaCollectiveStep, ...], int]:
    """Coalesce and bucket each collective owner's target rects into `<= bucket_bytes` steps."""
    if num_members < 2 or bucket_bytes <= 0:
        return (), 0
    buckets_by_owner: list[list[tuple[int, tuple[RectOp, ...]]]] = [[] for _ in range(num_members)]
    for owner in range(num_members):
        raw_rects = rects_by_owner.get(owner)
        if not raw_rects:
            continue
        merged: list[tuple[int, int, int, int, int, int]] = []
        for p, o, r, rb, ds, it in sorted(
            ((p, o, 1, r * rb, r * rb, it) if (r == 1 or ds == rb) else (p, o, r, rb, ds, it))
            for p, o, r, rb, ds, it in raw_rects
        ):
            if (
                merged
                and r == 1
                and ds == rb
                and merged[-1][0] == p
                and merged[-1][2] == 1
                and merged[-1][3] == merged[-1][4]
                and merged[-1][5] == it
                and merged[-1][1] + merged[-1][3] == o
            ):
                nrb = merged[-1][3] + rb
                merged[-1] = (p, merged[-1][1], 1, nrb, nrb, it)
            else:
                merged.append((p, o, r, rb, ds, it))
        chunked: list[tuple[int, int, int, int, int, int]] = []
        for p, o, r, rb, ds, it in merged:
            if r * rb <= bucket_bytes:
                chunked.append((p, o, r, rb, ds, it))
            elif r == 1 and ds == rb:
                step_b = (bucket_bytes // it) * it
                if step_b <= 0:
                    raise ValueError(f"collective_bucket_bytes ({bucket_bytes}) < itemsize ({it})")
                chunked.extend(
                    (p, o + off, 1, min(step_b, rb - off), min(step_b, rb - off), it) for off in range(0, rb, step_b)
                )
            else:
                if rb > bucket_bytes:
                    raise ValueError(f"Strided collective row_bytes ({rb}) > bucket ({bucket_bytes})")
                max_r = max(1, bucket_bytes // rb)
                chunked.extend((p, o + ro * ds, min(max_r, r - ro), rb, ds, it) for ro in range(0, r, max_r))
        cur_rects, cur_used = [], 0
        for p, o, r, rb, ds, it in sorted(chunked, key=lambda x: (-x[5], x[0], x[1], x[2], x[3], x[4])):
            aligned = _align_up(cur_used, it)
            if cur_rects and aligned + r * rb > bucket_bytes:
                buckets_by_owner[owner].append((cur_used, tuple(cur_rects)))
                cur_rects, cur_used, aligned = [], 0, 0
            cur_rects.append(RectOp("coll_buf", dst_param_table[p], aligned, o, r, rb, rb, ds, it))
            cur_used = aligned + r * rb
        if cur_rects:
            buckets_by_owner[owner].append((cur_used, tuple(cur_rects)))

    steps: list[ReplicaCollectiveStep] = []
    total_bytes, rot = 0, group_id % num_members
    order = [(rot + i) % num_members for i in range(num_members)]
    for idx in range(max((len(b) for b in buckets_by_owner), default=0)):
        for owner in order:
            if idx < len(buckets_by_owner[owner]):
                sb, rects = buckets_by_owner[owner][idx]
                steps.append(ReplicaCollectiveStep(len(steps), owner, sb, rects))
                total_bytes += sb
    return tuple(steps), total_bytes


def plan_global_writes(
    actor_endpoints: Sequence[EndpointIdentity],
    rollout_endpoints: Sequence[EndpointIdentity],
    source_regions: Sequence[SourceRegionSpec],
    target_regions: Sequence[TargetRegionSpec],
    *,
    slot_bytes: int = DEFAULT_SLOT_BYTES,
    all_logical_params: Sequence[str] | None = None,
    enable_replica_allgather: bool = False,
    enable_host_ipc_relay: bool = True,
    enable_replica_collective: bool = False,
    prefer_remote_replica: bool = False,
    collective_bucket_bytes: int | None = None,
    rejected_logical_params: Sequence[str] | frozenset[str] = (),
    min_lane_bytes: int | None = None,
    replica_total_bytes: int | None = None,
    source_is_live_gpu: bool = False,
    wave_strategy: str | None = None,
    atomic_source_groups: Mapping[str, frozenset[str] | Sequence[str]] | None = None,
) -> GlobalWritePlan:
    """Phase 1 (runs once on rank 0): deduplicated geometry matching, exact
    coverage proof, topology-aware owner assignment, optional striped
    multi-replica collective planning, host-level relay election, grouped wave
    + adaptive RX lane planning, and compact int64 partitioning by `src_rank`."""
    if slot_bytes <= 0:
        raise ValueError("slot_bytes must be positive")
    if enable_replica_collective and enable_replica_allgather:
        raise ValueError("enable_replica_collective and enable_replica_allgather are mutually exclusive")
    eff_coll_bucket = (
        int(collective_bucket_bytes) if collective_bucket_bytes is not None else DEFAULT_COLLECTIVE_BUCKET_BYTES
    )
    if enable_replica_collective and eff_coll_bucket <= 0:
        raise ValueError(f"collective_bucket_bytes must be positive, got {eff_coll_bucket}")

    actor_by_rank = {ep.rank: ep for ep in actor_endpoints}
    rollout_by_rank = {ep.rank: ep for ep in rollout_endpoints}
    if len(actor_by_rank) != len(actor_endpoints) or len(rollout_by_rank) != len(rollout_endpoints):
        raise ValueError("Duplicate rank in actor or rollout endpoints")

    if enable_replica_allgather:
        rank_to_leader, ag_groups = build_host_allgather_groups(rollout_endpoints)
    else:
        rank_to_leader = {ep.rank: ep.rank for ep in rollout_endpoints}
        ag_groups = []
    leader_ranks = set(rank_to_leader.values())

    actor_host_key_by_rank = {ep.rank: ep.host_key for ep in actor_endpoints}
    actor_boot_by_rank = {ep.rank: ep.boot_id for ep in actor_endpoints}
    rollout_boot_by_rank = {ep.rank: ep.boot_id for ep in rollout_endpoints}
    rollout_host_scope_by_rank = {
        ep.rank: f"{ep.hostname}:{ep.boot_id}:{ep.ipc_ns}" if ep.ipc_ns else f"{ep.hostname}:{ep.boot_id}"
        for ep in rollout_endpoints
    }
    rollout_host_key_by_rank = {ep.rank: ep.host_key for ep in rollout_endpoints}

    # 1. Index Actor sources by logical_param, pre-intern per-rank src_param_idx, and pre-group replicas
    sorted_actor_ranks = sorted(actor_by_rank)
    src_param_indices: dict[int, dict[str, int]] = {r: {} for r in sorted_actor_ranks}
    src_param_tables: dict[int, list[str]] = {r: [] for r in sorted_actor_ranks}
    sources_by_param: dict[str, list[tuple[SourceRegionSpec, int]]] = defaultdict(list)
    for src in source_regions:
        src_r = src.source_rank
        if src_r not in actor_by_rank:
            raise ValueError(f"Unknown source rank {src_r}")
        sp_map = src_param_indices[src_r]
        sp_name = src.source_param
        sp_idx = sp_map.get(sp_name)
        if sp_idx is None:
            sp_list = src_param_tables[src_r]
            sp_idx = len(sp_list)
            sp_map[sp_name] = sp_idx
            sp_list.append(sp_name)
        sources_by_param[src.logical_param].append((src, sp_idx))

    shards_by_logical: dict[str, tuple[_ShardReplicaGroup, ...]] = {}
    for logical_param, src_list in sources_by_param.items():
        replicas_by_shard: dict[tuple, list[tuple[SourceRegionSpec, int]]] = defaultdict(list)
        for src, sp_idx in src_list:
            key = (src.region.shard.offset, src.region.shard.shape, src.dtype, src.quant_mode)
            replicas_by_shard[key].append((src, sp_idx))
        groups: list[_ShardReplicaGroup] = []
        for shard_key, entries in sorted(replicas_by_shard.items()):
            ordered = tuple(sorted(entries, key=lambda item: item[0].source_rank))
            by_host_lists: dict[HostKey, list[tuple[SourceRegionSpec, int]]] = defaultdict(list)
            for item in ordered:
                sr = item[0].source_rank
                if actor_boot_by_rank[sr]:
                    by_host_lists[actor_host_key_by_rank[sr]].append(item)
            rep0 = ordered[0][0]
            groups.append(
                _ShardReplicaGroup(
                    ordered_entries=ordered,
                    by_host_key={hk: tuple(v) for hk, v in by_host_lists.items()},
                    key_str=f"{logical_param}:{shard_key[0]}:{shard_key[1]}",
                    rep0=rep0,
                    uniform_region=all(s.region == rep0.region for s, _ in ordered),
                )
            )
        shards_by_logical[logical_param] = tuple(groups)

    # 2. Group leader target regions by (dst_rank, target_param)
    targets_by_rank_param: dict[tuple[int, str], list[TargetRegionSpec]] = defaultdict(list)
    target_meta_by_rank_param: dict[tuple[int, str], tuple[int, str]] = {}
    seen_logical_targets: set[str] = set()

    for tgt in target_regions:
        tr = tgt.target_rank
        if tr not in rollout_by_rank:
            raise ValueError(f"Unknown target rank {tr}")
        if tr not in leader_ranks:
            continue
        rp = (tr, tgt.target_param)
        lst = targets_by_rank_param.get(rp)
        if lst is None:
            targets_by_rank_param[rp] = [tgt]
            target_meta_by_rank_param[rp] = (tgt.nbytes, tgt.dtype)
        else:
            lst.append(tgt)

    # 3. Deduplicated template geometry matching & validate_coverage (1x per unique target layout)
    quant_index: dict[str | None, int] = {None: 0}
    quant_table: list[str | None] = [None]

    geom_id_by_key: dict[tuple, int] = {}
    geom_target_param: list[str] = []
    geom_lp_rects: list[dict[str, list[tuple[int, int, int, int]]]] = []
    geom_covered: list[bool] = []
    geom_templates: list[tuple] = []
    dst_ranks_by_geom: list[list[int]] = []
    graph: dict[tuple, set[tuple]] = defaultdict(set)

    for (dst_rank, target_param), tgts in targets_by_rank_param.items():
        nbytes, dtype = target_meta_by_rank_param[(dst_rank, target_param)]
        if len(tgts) == 1:
            keys_tuple = (_geom_entry_key(tgts[0]),)
            ordered_tgts: list[TargetRegionSpec] | None = None
        else:
            key_list = [_geom_entry_key(t) for t in tgts]
            if all(key_list[i] <= key_list[i + 1] for i in range(len(key_list) - 1)):
                keys_tuple = tuple(key_list)
                ordered_tgts = None
            else:
                paired = sorted(zip(key_list, range(len(tgts)), strict=True))
                keys_tuple = tuple(k for k, _ in paired)
                ordered_tgts = [tgts[i] for _, i in paired]

        geom_key = (target_param, nbytes, dtype, keys_tuple)
        gid = geom_id_by_key.get(geom_key)
        if gid is not None:
            dst_ranks_by_geom[gid].append(dst_rank)
            continue

        gid = len(geom_target_param)
        geom_id_by_key[geom_key] = gid
        geom_target_param.append(target_param)
        lp_rects: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
        geom_lp_rects.append(lp_rects)
        dst_ranks_by_geom.append([dst_rank])

        g_node = ("geom", gid)
        g_adj = graph[g_node]
        iter_tgts = tgts if ordered_tgts is None else ordered_tgts
        probe_writes: list[dict] = []
        tmpl_entries: list[tuple] = []
        idx = 0
        for t in iter_tgts:
            seen_logical_targets.add(t.logical_param)
            r0, c0 = t.region.shard.offset
            sr, sc_ = t.region.shard.shape
            lp_rects[t.logical_param].append((r0, c0, r0 + sr, c0 + sc_))
            l_node = ("logical", t.logical_param)
            g_adj.add(l_node)
            graph[l_node].add(g_node)
            shard_groups = shards_by_logical.get(t.logical_param)
            if not shard_groups:
                continue
            for sg in shard_groups:
                if sg.rep0.dtype != t.dtype:
                    continue
                w = region_write(sg.rep0.region, t.region, id=f"t{idx}", source_rank=0, param=target_param)
                if w is None:
                    continue
                idx += 1
                probe_writes.append(w)
                q_mode = sg.rep0.quant_mode
                q_idx = quant_index.get(q_mode)
                if q_idx is None:
                    q_idx = len(quant_table)
                    quant_index[q_mode] = q_idx
                    quant_table.append(q_mode)
                tmpl_entries.append(
                    (
                        sg,
                        t,
                        w["src_offset"],
                        w["src_stride"],
                        w["dst_offset"],
                        w["dst_stride"],
                        w["rows"],
                        w["row_bytes"],
                        sg.rep0.region.itemsize,
                        q_idx,
                    )
                )

        is_covered = False
        if probe_writes:
            # Fast exact check when every write is a contiguous byte strip (`dst_stride == row_bytes`);
            # falls back to general 2D `validate_coverage` for any strided/non-contiguous layout.
            fast_ok = nbytes > 0
            intervals: list[tuple[int, int]] = []
            if fast_ok:
                for w in probe_writes:
                    rb = w["row_bytes"]
                    rows_w = w["rows"]
                    if rows_w <= 0 or rb <= 0 or w["dst_stride"] != rb:
                        fast_ok = False
                        break
                    lo = w["dst_offset"]
                    hi = lo + rows_w * rb
                    if lo < 0 or hi > nbytes:
                        fast_ok = False
                        break
                    intervals.append((lo, hi))
            if fast_ok:
                if len(intervals) == 1:
                    is_covered = intervals[0] == (0, nbytes)
                else:
                    intervals.sort()
                    cur = 0
                    exact = True
                    for lo, hi in intervals:
                        if lo != cur:
                            exact = False
                            break
                        cur = hi
                    is_covered = exact and cur == nbytes
            else:
                layout = {target_param: {"nbytes": nbytes, "dtype": dtype}}
                try:
                    covered = validate_coverage(probe_writes, layout, source_world_size=1)
                    is_covered = target_param in covered
                except ValueError:
                    is_covered = False
        geom_covered.append(is_covered)
        geom_templates.append(tuple(tmpl_entries) if is_covered else ())

    # 4. Connected-component atomic fallback check over `(atomic_source_group <-> logical_param <-> geom_id)`
    normalized_atomic_groups: dict[str, frozenset[str]] = {}
    if atomic_source_groups:
        for raw_key, children in atomic_source_groups.items():
            child_set = frozenset(str(c) for c in children)
            if not child_set:
                continue
            rg_key = str(raw_key)
            normalized_atomic_groups[rg_key] = child_set
            rg_node = ("raw_group", rg_key)
            rg_adj = graph[rg_node]
            for lp in child_set:
                l_node = ("logical", lp)
                rg_adj.add(l_node)
                graph[l_node].add(rg_node)

    rejected_set = frozenset(rejected_logical_params)
    all_replica_ids = {rollout_by_rank[r].replica_id for r in leader_ranks}
    expected_workers_by_rep_pp: dict[tuple[int, int], set[int]] = defaultdict(set)
    for r in leader_ranks:
        ep = rollout_by_rank[r]
        expected_workers_by_rep_pp[(ep.replica_id, ep.pp_rank)].add(r)
    actor_span_by_lp: dict[str, tuple[int, int]] = {
        lp: (
            max(sg.rep0.region.shard.offset[0] + sg.rep0.region.shard.shape[0] for sg in sgs),
            max(sg.rep0.region.shard.offset[1] + sg.rep0.region.shard.shape[1] for sg in sgs),
        )
        for lp, sgs in shards_by_logical.items()
    }
    direct_logical: set[str] = set()
    accepted_geoms: list[int] = []
    visited: set[tuple] = set()

    for start_node in sorted(graph):
        if start_node in visited:
            continue
        stack = [start_node]
        comp_logical: list[str] = []
        comp_geoms: list[int] = []
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            if node[0] == "logical":
                comp_logical.append(node[1])
            elif node[0] == "geom":
                comp_geoms.append(node[1])
            for nb in graph[node]:
                if nb not in visited:
                    stack.append(nb)
        if not comp_logical or not comp_geoms:
            continue
        if any(lp in rejected_set or lp not in shards_by_logical for lp in comp_logical):
            continue
        if not all(geom_covered[gid] for gid in comp_geoms):
            continue
        if any(
            not (lp_geoms := [nb[1] for nb in graph[("logical", lp)] if nb[0] == "geom"])
            or not _engine_logical_coverage_ok(
                lp,
                lp_geoms,
                dst_ranks_by_geom,
                geom_lp_rects,
                rollout_by_rank,
                expected_workers_by_rep_pp,
                all_replica_ids,
                *actor_span_by_lp[lp],
            )
            for lp in comp_logical
        ):
            continue
        direct_logical.update(comp_logical)
        accepted_geoms.extend(sorted(comp_geoms))

    for raw_key, child_set in normalized_atomic_groups.items():
        in_direct = child_set & direct_logical
        if in_direct and len(in_direct) != len(child_set):
            raise AssertionError(
                f"Atomic source group {raw_key!r} split across direct/fallback: "
                f"direct={sorted(in_direct)}, missing={sorted(child_set - in_direct)}"
            )

    if all_logical_params is not None:
        universe = set(all_logical_params)
    elif normalized_atomic_groups:
        universe = set(seen_logical_targets)
        for child_set in normalized_atomic_groups.values():
            universe.update(child_set)
    else:
        universe = set(seen_logical_targets)
    fallback_logical = frozenset(universe - direct_logical)

    # Single-replica logical direct / total bytes for consistent coverage reporting
    # (uses logical shard areas so Rollout TP-replicated 1D norms/routers never skew direct_pct).
    rep0_id = min((ep.replica_id for ep in rollout_endpoints), default=0)
    rep0_ranks = {ep.rank for ep in rollout_endpoints if ep.replica_id == rep0_id}
    direct_replica_bytes = 0
    for lp in direct_logical:
        for sg in shards_by_logical[lp]:
            r_shape = sg.rep0.region.shard.shape
            direct_replica_bytes += r_shape[0] * r_shape[1] * sg.rep0.region.itemsize
    if replica_total_bytes is not None:
        total_replica_bytes = int(replica_total_bytes)
    else:
        total_replica_bytes = sum(
            nb for (dst_r, _), (nb, _) in target_meta_by_rank_param.items() if dst_r in rep0_ranks
        )
    if total_replica_bytes > 0 and direct_replica_bytes > total_replica_bytes:
        direct_replica_bytes = total_replica_bytes

    # 4.5 Optional homogeneous multi-replica collective group discovery.
    coll_group_members: list[tuple[int, ...]] = []
    coll_group_pp_tp: list[tuple[int, int]] = []
    rank_to_coll_group: dict[int, tuple[int, int]] = {}
    if enable_replica_collective and len(all_replica_ids) >= 2 and accepted_geoms:
        phys_dev = {
            ep.rank: ((ep.boot_id, ep.gpu_uuid) if (ep.boot_id and ep.gpu_uuid) else None) for ep in rollout_endpoints
        }
        dev_cnt = defaultdict(int)
        for pdk in phys_dev.values():
            if pdk is not None:
                dev_cnt[pdk] += 1
        geom_coll_ok = {
            gid: all(
                it in (1, 2, 4, 8) and it <= eff_coll_bucket and not (rows > 1 and ds != rb and rb > eff_coll_bucket)
                for _, _, _, _, _, ds, rows, rb, it, _ in geom_templates[gid]
            )
            for gid in accepted_geoms
        }
        gids_by_rank: dict[int, list[int]] = defaultdict(list)
        for gid in accepted_geoms:
            for dr in dst_ranks_by_geom[gid]:
                gids_by_rank[dr].append(gid)
        by_coll_sig: dict[tuple[int, int, tuple[int, ...]], list[int]] = defaultdict(list)
        for dr in sorted(leader_ranks):
            pdk, r_gids = phys_dev.get(dr), tuple(sorted(gids_by_rank.get(dr, ())))
            if pdk is not None and dev_cnt[pdk] == 1 and r_gids and all(geom_coll_ok[g] for g in r_gids):
                by_coll_sig[(rollout_by_rank[dr].pp_rank, rollout_by_rank[dr].tp_rank, r_gids)].append(dr)
        for (pp_r, tp_r, _), raw_m in sorted(by_coll_sig.items()):
            members = tuple(sorted(raw_m))
            if len(members) >= 2 and len({rollout_by_rank[r].replica_id for r in members}) == len(members):
                cg_id = len(coll_group_members)
                coll_group_members.append(members)
                coll_group_pp_tp.append((pp_r, tp_r))
                for gr, r in enumerate(members):
                    rank_to_coll_group[r] = (cg_id, gr)

    coll_owner_bytes: list[list[int]] = [[0] * len(m) for m in coll_group_members]
    coll_rects_by_group_owner: list[dict[int, list[tuple[int, int, int, int, int, int]]]] = [
        defaultdict(list) for _ in coll_group_members
    ]
    all_rollout_scopes = sorted({(rollout_host_scope_by_rank[r], rollout_host_key_by_rank[r]) for r in leader_ranks})
    rollout_scope_idx = {sc: idx for idx, sc in enumerate(all_rollout_scopes)}
    n_all_rollout_scopes = max(1, len(all_rollout_scopes))

    # 5. Materialize compact per-src_rank int64 write arrays & gather remote topology stats.
    dst_param_index: dict[str, int] = {}
    dst_param_table: list[str] = []
    src_write_lists: dict[int, list[int]] = {r: [] for r in sorted_actor_ranks}
    src_local_bytes_est: dict[int, int] = defaultdict(int)
    remote_dsts_by_src_host: dict[tuple[int, HostKey], set[int]] = defaultdict(set)
    remote_dst_bytes: dict[tuple[int, int], int] = defaultdict(int)
    remote_demand_keyed: dict[tuple[int, Any], int] = defaultdict(int)
    remote_min_unit_keyed: dict[tuple[int, Any], int] = defaultdict(int)

    host_groups_cache: dict[tuple[int, ...], tuple[tuple[str, str, HostKey, tuple[int, ...]], ...]] = {}
    remote_scope_cache: dict[
        tuple[tuple[int, ...], tuple[HostKey, ...]],
        tuple[tuple[tuple[str, HostKey], ...], dict[tuple[str, HostKey], int]],
    ] = {}
    pool_affinity_cache: dict[tuple[tuple[int, ...], tuple[tuple[str, HostKey], ...]], tuple[int, int]] = {}
    blake2b = hashlib.blake2b

    def _hmod(key: str, n: int) -> int:
        return int.from_bytes(blake2b(key.encode(), digest_size=8).digest(), "little") % n

    def _emit_stage1_write(
        chosen: SourceRegionSpec,
        src_p_idx: int,
        dst_p_idx: int,
        target_dsts: tuple[int, ...],
        dst_boot: str,
        dst_hkey: HostKey,
        sg: _ShardReplicaGroup,
        t_spec: TargetRegionSpec,
        src_off: int,
        src_stride: int,
        dst_off: int,
        dst_stride: int,
        rows: int,
        row_bytes: int,
        itemsize: int,
        q_idx: int,
        seen_gid_remote: set[tuple[int, Any, int, int, int, int, int, int]] | None,
    ) -> tuple[int, int, int, int] | None:
        if not sg.uniform_region and chosen.region != sg.rep0.region:
            w = region_write(chosen.region, t_spec.region)
            if w is None:
                return None
            c_src_off, c_src_stride = w["src_offset"], w["src_stride"]
            c_dst_off, c_dst_stride = w["dst_offset"], w["dst_stride"]
            c_rows, c_row_bytes = w["rows"], w["row_bytes"]
        else:
            c_src_off, c_src_stride = src_off, src_stride
            c_dst_off, c_dst_stride = dst_off, dst_stride
            c_rows, c_row_bytes = rows, row_bytes

        src_r = chosen.source_rank
        nbytes = c_rows * c_row_bytes
        if bool(dst_boot) and actor_host_key_by_rank[src_r] == dst_hkey:
            src_local_bytes_est[src_r] += nbytes
        else:
            remote_dsts_by_src_host[(src_r, dst_hkey)].update(target_dsts)
            for dr in target_dsts:
                remote_dst_bytes[(src_r, dr)] += nbytes
            unit = itemsize if (c_rows == 1 and c_src_stride == c_row_bytes == c_dst_stride) else c_row_bytes
            d_targets: Sequence[Any] = (dst_hkey,) if enable_host_ipc_relay else target_dsts
            for d_target in d_targets:
                if seen_gid_remote is None:
                    remote_demand_keyed[(src_r, d_target)] += nbytes
                else:
                    d_rect = (
                        src_r,
                        d_target,
                        src_p_idx,
                        c_src_off,
                        c_rows,
                        c_row_bytes,
                        c_src_stride,
                        itemsize,
                    )
                    if d_rect not in seen_gid_remote:
                        seen_gid_remote.add(d_rect)
                        remote_demand_keyed[(src_r, d_target)] += nbytes
                if unit > remote_min_unit_keyed[(src_r, d_target)]:
                    remote_min_unit_keyed[(src_r, d_target)] = unit

        w_list = src_write_lists[src_r]
        for dst_rank in target_dsts:
            w_list.extend(
                (
                    dst_rank,
                    src_p_idx,
                    dst_p_idx,
                    c_src_off,
                    c_dst_off,
                    c_rows,
                    c_row_bytes,
                    c_src_stride,
                    c_dst_stride,
                    itemsize,
                    q_idx,
                )
            )
        return (c_dst_off, c_rows, c_row_bytes, c_dst_stride)

    for gid in accepted_geoms:
        target_param = geom_target_param[gid]
        dst_p_idx = dst_param_index.get(target_param)
        if dst_p_idx is None:
            dst_p_idx = len(dst_param_table)
            dst_param_index[target_param] = dst_p_idx
            dst_param_table.append(target_param)

        raw_dsts = dst_ranks_by_geom[gid]
        if rank_to_coll_group:
            direct_dsts_list: list[int] = []
            coll_gid_counts: dict[int, int] = defaultdict(int)
            for dr in raw_dsts:
                cg_info = rank_to_coll_group.get(dr)
                if cg_info is None:
                    direct_dsts_list.append(dr)
                else:
                    coll_gid_counts[cg_info[0]] += 1
            for cg_id, cnt in coll_gid_counts.items():
                if cnt != len(coll_group_members[cg_id]):
                    raise AssertionError(
                        f"Collective group {cg_id} partially overlaps geom {gid}: {cnt} != {len(coll_group_members[cg_id])}"
                    )
            coll_gids_for_geom = sorted(coll_gid_counts)
        else:
            direct_dsts_list = raw_dsts
            coll_gids_for_geom = []

        tmpl_entries = geom_templates[gid]
        has_dup_sg = len(tmpl_entries) > 1 and len({id(e[0]) for e in tmpl_entries}) < len(tmpl_entries)
        seen_gid_remote: set[tuple[int, Any, int, int, int, int, int, int]] | None = set() if has_dup_sg else None

        # 5a. Striped locality-first Stage-1 owner assignment for collective groups
        for cg_id in coll_gids_for_geom:
            members, ob_vec, orects = (
                coll_group_members[cg_id],
                coll_owner_bytes[cg_id],
                coll_rects_by_group_owner[cg_id],
            )
            for tmpl in tmpl_entries:
                sg = tmpl[0]
                # A replica can receive a shard on behalf of the entire group. Prefer a remote
                # owner when colocated processes cannot import each other's device allocations.
                candidates = [
                    i
                    for i, mr in enumerate(members)
                    if rollout_boot_by_rank[mr]
                    and (rollout_host_key_by_rank[mr] in sg.by_host_key) != prefer_remote_replica
                ]
                og = min(candidates or range(len(members)), key=lambda i: (ob_vec[i], i))
                owner_r = members[og]
                dst_boot, dst_scope, dst_hkey = (
                    rollout_boot_by_rank[owner_r],
                    rollout_host_scope_by_rank[owner_r],
                    rollout_host_key_by_rank[owner_r],
                )
                local_pool = sg.by_host_key.get(dst_hkey) if dst_boot else None
                pool = local_pool or sg.ordered_entries
                if prefer_remote_replica and local_pool and len(sg.by_host_key) > 1:
                    # If every replica host has a source copy, choose a copy on a different host.
                    pool = tuple(e for e in sg.ordered_entries if actor_host_key_by_rank[e[0].source_rank] != dst_hkey)
                    local_pool = None
                plen = len(pool)
                if plen == 1:
                    chosen, src_p_idx = pool[0]
                elif local_pool:
                    r_ep = rollout_by_rank[owner_r]
                    matched = next(
                        (
                            (cs, ci)
                            for cs, ci in pool
                            if (r_ep.gpu_uuid and actor_by_rank[cs.source_rank].gpu_uuid == r_ep.gpu_uuid)
                            or (not r_ep.gpu_uuid and actor_by_rank[cs.source_rank].local_rank == r_ep.local_rank)
                        ),
                        None,
                    )
                    chosen, src_p_idx = (
                        matched if matched is not None else pool[_hmod(f"{sg.key_str}:{owner_r}", plen)]
                    )
                elif enable_host_ipc_relay:
                    k = max(1, math.ceil(plen / n_all_rollout_scopes))
                    poff = _hmod(repr(tuple(s.source_rank for s, _ in pool)), plen)
                    sub = 0 if k == 1 else _hmod(sg.key_str, k)
                    chosen, src_p_idx = pool[(rollout_scope_idx[(dst_scope, dst_hkey)] * k + sub + poff) % plen]
                else:
                    chosen, src_p_idx = pool[_hmod(f"{sg.key_str}:{owner_r}", plen)]
                emitted_dst = _emit_stage1_write(
                    chosen, src_p_idx, dst_p_idx, (owner_r,), dst_boot, dst_hkey, *tmpl, seen_gid_remote
                )
                if emitted_dst is not None:
                    e_off, e_r, e_rb, e_ds = emitted_dst
                    ob_vec[og] += e_r * e_rb
                    orects[og].append((dst_p_idx, e_off, e_r, e_rb, e_ds, tmpl[8]))

        if not direct_dsts_list:
            continue

        dsts_key = tuple(sorted(direct_dsts_list))
        host_groups = host_groups_cache.get(dsts_key)
        if host_groups is None:
            by_host: dict[tuple[str, str, HostKey], list[int]] = {}
            for dr in dsts_key:
                hk_trip = (rollout_boot_by_rank[dr], rollout_host_scope_by_rank[dr], rollout_host_key_by_rank[dr])
                by_host.setdefault(hk_trip, []).append(dr)
            host_groups = tuple((*k, tuple(v)) for k, v in by_host.items())
            host_groups_cache[dsts_key] = host_groups

        for dst_boot, dst_scope, dst_hkey, host_dsts in host_groups:
            for tmpl in tmpl_entries:
                sg = tmpl[0]
                local_pool = sg.by_host_key.get(dst_hkey) if dst_boot else None
                is_local_pool = bool(local_pool)
                pool = local_pool if is_local_pool else sg.ordered_entries
                pool_len = len(pool)

                if pool_len == 1 or (enable_host_ipc_relay and not is_local_pool):
                    if pool_len == 1:
                        chosen0, src_p_idx0 = pool[0]
                    else:
                        sg_hosts_key = tuple(sorted(sg.by_host_key))
                        rc_key = (dsts_key, sg_hosts_key)
                        rc_entry = remote_scope_cache.get(rc_key)
                        if rc_entry is None:
                            rem_scopes = tuple(
                                sorted((sc, hk) for bt, sc, hk, _ in host_groups if not (bt and hk in sg.by_host_key))
                            )
                            rc_entry = (rem_scopes, {k: idx for idx, k in enumerate(rem_scopes)})
                            remote_scope_cache[rc_key] = rc_entry
                        rem_scopes, rem_idx_map = rc_entry
                        pool_ranks = tuple(s.source_rank for s, _ in pool)
                        aff_key = (pool_ranks, rem_scopes)
                        aff = pool_affinity_cache.get(aff_key)
                        if aff is None:
                            pool_offset = len(pool_affinity_cache) % pool_len
                            n_remote_scopes = max(1, len(rem_scopes))
                            k = max(1, math.ceil(pool_len / n_remote_scopes))
                            aff = (pool_offset, k)
                            pool_affinity_cache[aff_key] = aff
                        pool_offset, k = aff
                        s_idx = rem_idx_map[(dst_scope, dst_hkey)]
                        if k == 1:
                            chosen0, src_p_idx0 = pool[(s_idx + pool_offset) % pool_len]
                        else:
                            chosen0, src_p_idx0 = pool[(s_idx * k + _hmod(sg.key_str, k) + pool_offset) % pool_len]
                    owner_batches: Any = ((chosen0, src_p_idx0, host_dsts),)
                else:
                    owner_batches = [(*pool[_hmod(f"{sg.key_str}:{dr}", pool_len)], (dr,)) for dr in host_dsts]

                for chosen, src_p_idx, target_dsts in owner_batches:
                    _emit_stage1_write(
                        chosen, src_p_idx, dst_p_idx, target_dsts, dst_boot, dst_hkey, *tmpl, seen_gid_remote
                    )

    src_write_arrays: dict[int, array] = {r: array("q", src_write_lists[r]) for r in sorted_actor_ranks}
    src_write_lists.clear()

    # 5b. Materialize Stage-2 bucketed cross-replica collective steps
    replica_collective_groups = tuple(
        ReplicaCollectiveGroup(
            cg_id, coll_group_pp_tp[cg_id][0], coll_group_pp_tp[cg_id][1], members, eff_coll_bucket, steps, gbytes
        )
        for cg_id, members in enumerate(coll_group_members)
        for steps, gbytes in (
            _build_replica_collective_steps(
                cg_id, len(members), coll_rects_by_group_owner[cg_id], dst_param_table, eff_coll_bucket
            ),
        )
        if steps
    )

    # 6. Optional host-level cross-node RDMA deduplication + demand-weighted balanced relay election
    remote_relay_for: dict[tuple[int, HostKey], int] = {}
    if enable_host_ipc_relay:
        relay_load: dict[int, int] = defaultdict(int)
        ordered_pairs = sorted(
            remote_dsts_by_src_host.items(),
            key=lambda item: (len(item[1]), item[0][1], item[0][0]),
        )
        for (src_r, host_key), dsts in ordered_pairs:
            # Prefer GPUs on this host that consume the dominant payload (e.g. EP expert owner)
            # to eliminate unnecessary intra-host NVLink relay of non-replicated shards, while
            # load-balancing evenly among equally-demanding consumers (e.g. replicated attention).
            max_demand = max(remote_dst_bytes[(src_r, r)] for r in dsts)
            top_dsts = [r for r in sorted(dsts) if remote_dst_bytes[(src_r, r)] * 10 >= max_demand * 9]
            chosen_relay = min(top_dsts, key=lambda r: (relay_load[r], -remote_dst_bytes[(src_r, r)], r))
            relay_load[chosen_relay] += 1
            remote_relay_for[(src_r, host_key)] = chosen_relay

    dst_to_relay_by_src: dict[int, dict[int, int]] = {r: {} for r in sorted_actor_ranks}
    remote_senders_by_relay: dict[int, set[int]] = defaultdict(set)
    demand_by_src_relay: dict[tuple[int, int], int] = {}
    min_unit_by_src_relay: dict[tuple[int, int], int] = {}
    relay_links_set: set[tuple[int, int, int]] = set()

    for (src_r, host_key), dsts in remote_dsts_by_src_host.items():
        if enable_host_ipc_relay:
            relay_r = remote_relay_for[(src_r, host_key)]
            remote_senders_by_relay[relay_r].add(src_r)
            demand_by_src_relay[(src_r, relay_r)] = remote_demand_keyed[(src_r, host_key)]
            min_unit_by_src_relay[(src_r, relay_r)] = remote_min_unit_keyed[(src_r, host_key)]
            for dst_r in dsts:
                dst_to_relay_by_src[src_r][dst_r] = relay_r
                if dst_r != relay_r:
                    relay_links_set.add((src_r, relay_r, dst_r))
        else:
            for dst_r in dsts:
                dst_to_relay_by_src[src_r][dst_r] = dst_r
                remote_senders_by_relay[dst_r].add(src_r)
                demand_by_src_relay[(src_r, dst_r)] = remote_demand_keyed[(src_r, dst_r)]
                min_unit_by_src_relay[(src_r, dst_r)] = remote_min_unit_keyed[(src_r, dst_r)]

    # 7. Grouped sender waves (Latin square across hosts/ranks) + Demand-weighted adaptive RX lanes
    eff_min_lane = _resolve_min_lane_bytes(slot_bytes, min_lane_bytes)
    num_waves = 1
    if eff_min_lane > 0 and remote_senders_by_relay:
        max_needed_waves = 1
        for relay_r, senders in remote_senders_by_relay.items():
            if len(senders) <= 1:
                continue
            needed_buf = sum(
                min(eff_min_lane, max(65536 if slot_bytes >= 65536 else 1, demand_by_src_relay[(s, relay_r)]))
                for s in senders
            )
            w_req = max(1, math.ceil(needed_buf / slot_bytes))
            w_req = min(w_req, len(senders))
            if w_req > max_needed_waves:
                max_needed_waves = w_req
        num_waves = max_needed_waves

    active_remote_srcs = sorted({s for senders in remote_senders_by_relay.values() for s in senders})
    active_remote_relays = sorted(remote_senders_by_relay.keys())
    src_hosts = sorted({actor_by_rank[r].host_key for r in active_remote_srcs})
    dst_hosts = sorted({rollout_by_rank[r].host_key for r in active_remote_relays})
    src_host_idx_map = {hk: i for i, hk in enumerate(src_hosts)}
    dst_host_idx_map = {hk: i for i, hk in enumerate(dst_hosts)}

    relay_wave_by_src: dict[int, dict[int, int]] = {r: {} for r in sorted_actor_ranks}
    if num_waves <= 1:
        num_waves = 1
        for relay_r, senders in remote_senders_by_relay.items():
            for s in senders:
                relay_wave_by_src[s][relay_r] = 0
    else:

        def _assign_groups(
            ranks: Sequence[int],
            ep_by_rank: Mapping[int, EndpointIdentity],
            host_idx_map: Mapping[HostKey, int],
            by_host: bool,
        ) -> dict[int, int]:
            if by_host and len(host_idx_map) >= num_waves:
                return {r: host_idx_map[ep_by_rank[r].host_key] % num_waves for r in ranks}
            return {r: idx % num_waves for idx, r in enumerate(ranks)}

        def _max_wave_needed(sg: Mapping[int, int], dg: Mapping[int, int]) -> int:
            wave_buf: dict[tuple[int, int], int] = defaultdict(int)
            unit_floor = 65536 if slot_bytes >= 65536 else 1
            for relay_r, senders in remote_senders_by_relay.items():
                d = dg[relay_r]
                for s in senders:
                    w = (d - sg[s]) % num_waves
                    wave_buf[(w, relay_r)] += min(eff_min_lane, max(unit_floor, demand_by_src_relay[(s, relay_r)]))
            return max(wave_buf.values(), default=0)

        # Choose wave placement strategy:
        # - `latin`: host-level Latin square keeps 100% of host NICs active in every wave (optimal for
        #   fully_async live GPU sources and RDMA-bound multi-host MoE transfers).
        # - `sender_grouped`: uniform dst_grp=0 so each Actor rank sends in exactly ONE wave (1.0x H2D,
        #   eliminating cross-wave CPU->GPU reloads in H2D-bound Colocate topologies).
        # - `auto`: selects `sender_grouped` only when CPU-offloaded H2D dominates remote RDMA TX;
        #   otherwise prefers `latin` with greedy load-balanced fallback if any wave overflows slot_bytes.
        eff_wave_strategy = _resolve_wave_strategy(wave_strategy)
        use_sender_grouped = eff_wave_strategy == "sender_grouped"
        if eff_wave_strategy == "auto" and not source_is_live_gpu:
            remote_tx_by_src: dict[int, int] = defaultdict(int)
            for (s, _rr), dem in demand_by_src_relay.items():
                remote_tx_by_src[s] += dem
            max_remote_tx = max(remote_tx_by_src.values(), default=0)
            max_local_h2d = max(src_local_bytes_est.values(), default=0)
            if max_local_h2d > max_remote_tx > 0:
                use_sender_grouped = True

        if use_sender_grouped:
            dst_grp = {r: 0 for r in active_remote_relays}
            src_grp = _assign_groups(active_remote_srcs, actor_by_rank, src_host_idx_map, by_host=False)
        else:
            src_grp = _assign_groups(active_remote_srcs, actor_by_rank, src_host_idx_map, by_host=True)
            dst_grp = _assign_groups(active_remote_relays, rollout_by_rank, dst_host_idx_map, by_host=True)
        if _max_wave_needed(src_grp, dst_grp) > slot_bytes:
            relays_by_src: dict[int, list[int]] = defaultdict(list)
            for relay_r, senders in remote_senders_by_relay.items():
                for s in senders:
                    relays_by_src[s].append(relay_r)
            unit_floor = 65536 if slot_bytes >= 65536 else 1
            wave_relay_load: dict[tuple[int, int], int] = defaultdict(int)
            grp_count: list[int] = [0] * num_waves
            src_grp = {}
            ordered_srcs = sorted(
                active_remote_srcs,
                key=lambda s: (-sum(demand_by_src_relay[(s, rr)] for rr in relays_by_src[s]), s),
            )
            for s in ordered_srcs:
                s_relays = relays_by_src[s]
                best_g = 0
                best_score: tuple[int, int, int, int] | None = None
                for g in range(num_waves):
                    worst_load = 0
                    sum_load = 0
                    for rr in s_relays:
                        w = (dst_grp[rr] - g) % num_waves
                        inc = min(eff_min_lane, max(unit_floor, demand_by_src_relay[(s, rr)]))
                        ld = wave_relay_load[(w, rr)] + inc
                        if ld > worst_load:
                            worst_load = ld
                        sum_load += ld
                    score = (worst_load, sum_load, grp_count[g], g)
                    if best_score is None or score < best_score:
                        best_score = score
                        best_g = g
                src_grp[s] = best_g
                grp_count[best_g] += 1
                for rr in s_relays:
                    w = (dst_grp[rr] - best_g) % num_waves
                    wave_relay_load[(w, rr)] += min(eff_min_lane, max(unit_floor, demand_by_src_relay[(s, rr)]))

        used_waves: set[int] = set()
        raw_wave: dict[tuple[int, int], int] = {}
        for relay_r, senders in remote_senders_by_relay.items():
            d = dst_grp[relay_r]
            for s in senders:
                w = (d - src_grp[s]) % num_waves
                raw_wave[(s, relay_r)] = w
                used_waves.add(w)
        wave_remap = {old_w: new_w for new_w, old_w in enumerate(sorted(used_waves))}
        num_waves = max(1, len(wave_remap))
        for (s, relay_r), old_w in raw_wave.items():
            relay_wave_by_src[s][relay_r] = wave_remap[old_w]

    # Allocate demand-weighted adaptive RX lanes independently per (wave_id, relay_r)
    senders_by_wave_relay: dict[tuple[int, int], list[int]] = defaultdict(list)
    for relay_r, senders in remote_senders_by_relay.items():
        for s in senders:
            w = relay_wave_by_src[s][relay_r]
            senders_by_wave_relay[(w, relay_r)].append(s)

    peer_rx_lanes_by_src: dict[int, dict[int, tuple[int, int]]] = {r: {} for r in sorted_actor_ranks}
    for (_w, relay_r), wave_senders in senders_by_wave_relay.items():
        w_demands = {s: demand_by_src_relay[(s, relay_r)] for s in wave_senders}
        w_mins = {s: min_unit_by_src_relay[(s, relay_r)] for s in wave_senders}
        lanes = _allocate_adaptive_rx_lanes(wave_senders, w_demands, w_mins, slot_bytes)
        for s, lane in lanes.items():
            peer_rx_lanes_by_src[s][relay_r] = lane

    # 8. Host- and rank-rotated peer write ordering per Actor rank to eliminate lockstep all-to-one Incast
    n_dst_hosts = max(1, len(dst_hosts))
    n_rollout_ranks = max(1, (max(rollout_by_rank) + 1) if rollout_by_rank else 1)
    peer_order_by_src: dict[int, tuple[int, ...]] = {}
    for src_r in sorted_actor_ranks:
        my_relays = sorted(peer_rx_lanes_by_src[src_r].keys())
        if len(my_relays) <= 1:
            peer_order_by_src[src_r] = tuple(my_relays)
            continue
        src_h_idx = src_host_idx_map.get(actor_by_rank[src_r].host_key, src_r)
        peer_order_by_src[src_r] = tuple(
            sorted(
                my_relays,
                key=lambda rr: (
                    (dst_host_idx_map[rollout_by_rank[rr].host_key] - src_h_idx) % n_dst_hosts,
                    (rr - src_r) % n_rollout_ranks,
                    rr,
                ),
            )
        )

    coll_plan_fp_summary = [
        (
            g.group_id,
            g.pp_rank,
            g.tp_rank,
            g.member_ranks,
            g.bucket_bytes,
            g.total_bytes,
            [
                (
                    s.step_id,
                    s.owner_group_rank,
                    s.total_bytes,
                    [
                        (op.dst_key, op.src_offset, op.dst_offset, op.rows, op.row_bytes, op.dst_stride, op.itemsize)
                        for op in s.unpack_rects
                    ],
                )
                for s in g.steps
            ],
        )
        for g in replica_collective_groups
    ]
    fp = fingerprint(
        {
            "slot_bytes": slot_bytes,
            "enable_host_ipc_relay": enable_host_ipc_relay,
            "enable_replica_collective": enable_replica_collective,
            "collective_bucket_bytes": eff_coll_bucket if enable_replica_collective else 0,
            "replica_collective_plan": coll_plan_fp_summary,
            "num_waves": num_waves,
            "actors": [
                (ep.rank, ep.host_key, ep.local_rank, ep.boot_id, ep.gpu_uuid)
                for ep in sorted(actor_endpoints, key=lambda e: e.rank)
            ],
            "rollouts": [
                (ep.rank, ep.host_key, ep.local_rank, ep.boot_id, ep.gpu_uuid, ep.replica_id, ep.pp_rank, ep.tp_rank)
                for ep in sorted(rollout_endpoints, key=lambda e: e.rank)
            ],
            "direct": sorted(direct_logical),
            "fallback": sorted(fallback_logical),
        }
    )

    return GlobalWritePlan(
        topology_fingerprint=fp,
        slot_bytes=slot_bytes,
        direct_logical_params=frozenset(direct_logical),
        fallback_logical_params=fallback_logical,
        host_allgather_groups=tuple(ag_groups),
        rank_to_leader=rank_to_leader,
        dst_param_table=tuple(dst_param_table),
        quant_table=tuple(quant_table),
        actor_boot_by_rank=actor_boot_by_rank,
        rollout_boot_by_rank=rollout_boot_by_rank,
        src_param_tables={r: tuple(t) for r, t in src_param_tables.items()},
        src_write_arrays=src_write_arrays,
        peer_rx_lanes_by_src=peer_rx_lanes_by_src,
        dst_to_relay_by_src=dst_to_relay_by_src,
        relay_wave_by_src=relay_wave_by_src,
        peer_order_by_src=peer_order_by_src,
        relay_links=tuple(sorted(relay_links_set)),
        num_waves=num_waves,
        direct_replica_bytes=direct_replica_bytes,
        total_replica_bytes=total_replica_bytes,
        replica_collective_groups=replica_collective_groups,
    )


def pack_source_slots(
    src_rank: int,
    *,
    slot_bytes: int,
    src_param_table: Sequence[str],
    dst_param_table: Sequence[str],
    quant_table: Sequence[str | None],
    writes_data: array | bytes,
    peer_rx_lane: Mapping[int, tuple[int, int]],
    dst_to_relay: Mapping[int, int] | None = None,
    relay_wave: Mapping[int, int] | None = None,
    peer_order: Sequence[int] | None = None,
) -> tuple[tuple[TransferSlot, ...], int, int]:
    """Phase 2 (runs independently in parallel on every Actor rank): split and
    lane-aware + host-dedup bin-pack this rank's verified writes into
    `<= slot_bytes` Ping-Pong `TransferSlot`s, partitioned by wave and ordered
    by Incast-avoiding peer rotation.

    Returns `(slots, total_local_bytes, total_remote_bytes)`.
    """
    if isinstance(writes_data, (bytes, bytearray, memoryview)):
        raw = zlib.decompress(writes_data) if writes_data else b""
        arr = _le_bytes_to_array(raw)
    else:
        arr = writes_data

    n_ints = len(arr)
    if n_ints == 0:
        return (), 0, 0
    if n_ints % _WRITE_STRIDE_INTS != 0:
        raise ValueError(f"Corrupted write array length {n_ints} for src_rank={src_rank}")

    # Backward-compatible default: when dst_to_relay is omitted, remote dst_ranks map to themselves
    eff_dst_to_relay: Mapping[int, int] = dst_to_relay if dst_to_relay is not None else {r: r for r in peer_rx_lane}
    eff_relay_wave: Mapping[int, int] = relay_wave if relay_wave is not None else {}
    peer_rank_pos: dict[int, int] = {r: i for i, r in enumerate(peer_order)} if peer_order else {}

    # 1. Split oversized writes with independent H2D span & RX lane payload limits and group by (wave, src_p, quant).
    #    Co-locate same-host local IPC writes for `(src_p_idx, q_idx)` into that param's earliest remote wave
    #    (if any) so multi-wave Colocate avoids loading the same CPU source tensor over H2D twice.
    by_wave_src_param: dict[int, dict[tuple[int, int], list[_WriteRec]]] = defaultdict(lambda: defaultdict(list))
    local_by_src_param: dict[tuple[int, int], list[_WriteRec]] = defaultdict(list)
    remote_waves_by_src_param: dict[tuple[int, int], set[int]] = defaultdict(set)
    for i in range(0, n_ints, _WRITE_STRIDE_INTS):
        dst_rank = arr[i]
        src_p_idx = arr[i + 1]
        dst_p_idx = arr[i + 2]
        src_off = arr[i + 3]
        dst_off = arr[i + 4]
        rows = arr[i + 5]
        row_bytes = arr[i + 6]
        src_stride = arr[i + 7]
        dst_stride = arr[i + 8]
        itemsize = arr[i + 9]
        q_idx = arr[i + 10]

        rec: _WriteRec = (dst_rank, dst_p_idx, src_off, dst_off, rows, row_bytes, src_stride, dst_stride, itemsize)
        key = (src_p_idx, q_idx)
        relay_r = eff_dst_to_relay.get(dst_rank)
        span_bytes = (rows - 1) * src_stride + row_bytes
        if relay_r is not None:
            lane = peer_rx_lane[relay_r]
            max_payload = min(slot_bytes, lane[1])
            wave_id = eff_relay_wave.get(relay_r, 0)
            remote_waves_by_src_param[key].add(wave_id)
            bucket = by_wave_src_param[wave_id][key]
            if span_bytes <= slot_bytes and rows * row_bytes <= max_payload:
                bucket.append(rec)
            else:
                bucket.extend(_split_row_chunks_rec(rec, slot_bytes, max_payload))
        else:
            bucket = local_by_src_param[key]
            if span_bytes <= slot_bytes and rows * row_bytes <= slot_bytes:
                bucket.append(rec)
            else:
                bucket.extend(_split_row_chunks_rec(rec, slot_bytes, slot_bytes))

    for key, local_recs in local_by_src_param.items():
        rw = remote_waves_by_src_param.get(key)
        target_wave = min(rw) if rw else 0
        by_wave_src_param[target_wave][key].extend(local_recs)

    # 2. Lane-aware + host-dedup block coalescing & slot bin-packing per wave
    slots: list[TransferSlot] = []
    total_local_bytes = 0
    total_remote_bytes = 0
    slot_id = 0

    for wave_id in sorted(by_wave_src_param):
        by_src_param = by_wave_src_param[wave_id]
        cur_chunks: list[tuple[str, int, int, int]] = []
        cur_h2d_used = 0
        cur_peer_rx_used: dict[int, int] = {}
        cur_peer_align: dict[int, int] = {}
        cur_relay_sig: dict[int, int] = {}
        slot_sig_table: dict[tuple[int, tuple[tuple[int, int, int, int, int, int, int], ...]], int] = {}
        cur_quant: str | None = None
        cur_local: dict[int, list[RectOp]] = defaultdict(list)
        # relay_rank -> list of deduplicated (rx_rel_off, rel_src_off, rows, row_bytes, src_stride, itemsize, nbytes)
        cur_remote_packs_by_relay: dict[int, list[tuple[int, int, int, int, int, int, int]]] = defaultdict(list)
        # relay_rank -> {dst_rank -> list of (dst_param, rx_rel_off, dst_off, rows, row_bytes, dst_stride, itemsize)}
        cur_remote_scatters_by_relay: dict[int, dict[int, list[tuple[str, int, int, int, int, int, int]]]] = (
            defaultdict(lambda: defaultdict(list))
        )
        # relay_rank -> {(source_param, src_off, rows, row_bytes, src_stride, itemsize): rx_rel_off}
        cur_relay_dedup: dict[int, dict[tuple[str, int, int, int, int, int], int]] = defaultdict(dict)

        def flush_slot(cur_wave: int = wave_id) -> None:
            nonlocal slot_id, cur_chunks, cur_h2d_used, cur_peer_rx_used, cur_peer_align
            nonlocal cur_relay_sig, slot_sig_table, cur_quant
            nonlocal cur_local, cur_remote_packs_by_relay, cur_remote_scatters_by_relay, cur_relay_dedup
            nonlocal total_local_bytes, total_remote_bytes
            if not cur_local and not cur_remote_packs_by_relay:
                return

            remote_packs: list[RectOp] = []
            remote_writes: list[PeerWriteOp] = []
            remote_scatters: dict[int, tuple[RectOp, ...]] = {}
            relay_followers: dict[int, tuple[int, ...]] = {}
            relay_sources: dict[int, int] = {}
            tx_cursor = 0
            # Multicast TX dedup: RDMA WRITE only reads tx_buf, so remote relays with identical
            # packed byte streams share a single packed copy in tx_buf (saving up to M x pack BW
            # and M x tx_buf capacity when replicating across M hosts).
            packed_tx_off: dict[tuple[tuple[int, int, int, int, int, int, int], ...], int] = {}

            ordered_relays = sorted(
                cur_remote_packs_by_relay.keys(),
                key=lambda rr: (peer_rank_pos.get(rr, len(peer_rank_pos)), rr),
            )
            for relay_rank in ordered_relays:
                pack_items = cur_remote_packs_by_relay[relay_rank]
                pack_key = tuple(pack_items)
                lane_base, lane_cap = peer_rx_lane[relay_rank]
                rx_cursor = cur_peer_rx_used[relay_rank]
                if rx_cursor > lane_cap:
                    raise RuntimeError(f"Peer RX lane overflow: {rx_cursor} > {lane_cap}")
                peer_start = packed_tx_off.get(pack_key)
                if peer_start is None:
                    peer_start = _align_up(tx_cursor, cur_peer_align[relay_rank])
                    for rx_rel_off, rel_src_off, rows, row_bytes, src_stride, itemsize, _nbytes in pack_items:
                        remote_packs.append(
                            RectOp(
                                src_key="h2d_buf",
                                dst_key="tx_buf",
                                src_offset=rel_src_off,
                                dst_offset=peer_start + rx_rel_off,
                                rows=rows,
                                row_bytes=row_bytes,
                                src_stride=src_stride,
                                dst_stride=row_bytes,
                                itemsize=itemsize,
                            )
                        )
                    tx_cursor = peer_start + rx_cursor
                    if tx_cursor > slot_bytes:
                        raise RuntimeError(f"TX staging buffer overflow: {tx_cursor} > {slot_bytes}")
                    packed_tx_off[pack_key] = peer_start
                remote_writes.append(
                    PeerWriteOp(
                        src_rank=src_rank,
                        dst_rank=relay_rank,
                        tx_offset=peer_start,
                        rx_offset=lane_base,
                        nbytes=rx_cursor,
                    )
                )
                consumers = cur_remote_scatters_by_relay[relay_rank]
                followers: list[int] = []
                for dst_rank in sorted(consumers):
                    shifted = tuple(
                        RectOp(
                            src_key="rx_buf",
                            dst_key=dst_param,
                            src_offset=lane_base + rx_rel_off,
                            dst_offset=dst_off,
                            rows=rows,
                            row_bytes=row_bytes,
                            src_stride=row_bytes,
                            dst_stride=dst_stride,
                            itemsize=itemsize,
                        )
                        for dst_param, rx_rel_off, dst_off, rows, row_bytes, dst_stride, itemsize in consumers[
                            dst_rank
                        ]
                    )
                    remote_scatters[dst_rank] = shifted
                    if dst_rank != relay_rank:
                        followers.append(dst_rank)
                        relay_sources[dst_rank] = relay_rank
                if followers:
                    relay_followers[relay_rank] = tuple(followers)
                total_remote_bytes += rx_cursor

            for ops in cur_local.values():
                for op in ops:
                    total_local_bytes += op.rows * op.row_bytes

            slots.append(
                TransferSlot(
                    slot_id=slot_id,
                    src_rank=src_rank,
                    source_chunk=SourceChunkSpec(
                        chunk_id=slot_id,
                        param_slices=tuple(cur_chunks),
                        total_bytes=cur_h2d_used,
                        quant_mode=cur_quant,
                    ),
                    local_ipc_scatters={r: tuple(ops) for r, ops in sorted(cur_local.items())},
                    remote_packs=tuple(remote_packs),
                    remote_writes=tuple(remote_writes),
                    remote_scatters=remote_scatters,
                    relay_followers=relay_followers,
                    relay_sources=relay_sources,
                    wave_id=cur_wave,
                )
            )
            slot_id += 1
            cur_chunks = []
            cur_h2d_used = 0
            cur_peer_rx_used = {}
            cur_peer_align = {}
            cur_relay_sig = {}
            slot_sig_table = {}
            cur_quant = None
            cur_local = defaultdict(list)
            cur_remote_packs_by_relay = defaultdict(list)
            cur_remote_scatters_by_relay = defaultdict(lambda: defaultdict(list))
            cur_relay_dedup = defaultdict(dict)

        # Group by (quant_mode, target_relays, src_param) so non-quantized and quantized
        # params do not interleave/flush slots prematurely, and params multicasting to the
        # same set of remote relays co-pack into identical TX streams (1x tx_buf copy).
        def _group_sort_key(kv: tuple[tuple[int, int], list[_WriteRec]]) -> tuple[str, tuple[int, ...], str]:
            (sp_idx, qi), ws = kv
            q_str = "" if quant_table[qi] is None else quant_table[qi]
            relays = tuple(sorted({rr for w in ws if (rr := eff_dst_to_relay.get(w[0])) is not None}))
            return (q_str, relays, src_param_table[sp_idx])

        ordered_groups = sorted(by_src_param.items(), key=_group_sort_key)

        for (src_p_idx, q_idx), group_writes in ordered_groups:
            source_param = src_param_table[src_p_idx]
            quant_mode = quant_table[q_idx]
            for block_lo, block_hi, block_ws in _group_source_blocks(
                group_writes, slot_bytes, peer_rx_lane, eff_dst_to_relay, peer_rank_pos=peer_rank_pos
            ):
                block_bytes = block_hi - block_lo
                block_align = max((w[8] for w in block_ws), default=1)
                aligned_h2d = _align_up(cur_h2d_used, block_align)
                sim_peer_rx: dict[int, int] = {}
                sim_peer_align: dict[int, int] = {}
                block_items_by_relay: dict[int, list[tuple[int, int, int, int, int, int, int]]] = defaultdict(list)
                block_seen: set[tuple[int, str, int, int, int, int, int]] = set()
                for w in block_ws:
                    relay_r = eff_dst_to_relay.get(w[0])
                    if relay_r is not None:
                        rkey = (source_param, w[2], w[4], w[5], w[6], w[8])
                        full_k = (relay_r, *rkey)
                        if rkey not in cur_relay_dedup[relay_r] and full_k not in block_seen:
                            block_seen.add(full_k)
                            w_itemsize = w[8]
                            nbytes = w[4] * w[5]
                            base_rx = sim_peer_rx.get(relay_r, cur_peer_rx_used.get(relay_r, 0))
                            rx_rel_off = _align_up(base_rx, w_itemsize)
                            sim_peer_rx[relay_r] = rx_rel_off + nbytes
                            base_align = sim_peer_align.get(relay_r, cur_peer_align.get(relay_r, 1))
                            sim_peer_align[relay_r] = math.lcm(base_align, w_itemsize)
                            block_items_by_relay[relay_r].append(
                                (rx_rel_off, aligned_h2d + (w[2] - block_lo), w[4], w[5], w[6], w_itemsize, nbytes)
                            )

                lane_overflow = any(end > peer_rx_lane[rr][1] for rr, end in sim_peer_rx.items())
                tx_overflow = False
                if sim_peer_rx and not lane_overflow:
                    trial_rx = {**cur_peer_rx_used, **sim_peer_rx}
                    trial_align = {**cur_peer_align, **sim_peer_align}
                    tx_overflow = (
                        _dedup_aligned_tx_bytes(
                            cur_relay_sig, trial_rx, trial_align, block_items_by_relay, peer_rank_pos
                        )
                        > slot_bytes
                    )
                if (cur_local or cur_remote_packs_by_relay) and (
                    cur_quant != quant_mode or aligned_h2d + block_bytes > slot_bytes or tx_overflow or lane_overflow
                ):
                    flush_slot()
                    aligned_h2d = 0

                cur_quant = quant_mode
                buf_off = aligned_h2d
                cur_chunks.append((source_param, block_lo, buf_off, block_bytes))
                cur_h2d_used = buf_off + block_bytes
                added_actual_by_relay: dict[int, list[tuple[int, int, int, int, int, int, int]]] = defaultdict(list)

                for (
                    dst_rank,
                    dst_p_idx,
                    src_off,
                    dst_off,
                    rows,
                    row_bytes,
                    src_stride,
                    dst_stride,
                    itemsize,
                ) in block_ws:
                    rel_src_off = buf_off + (src_off - block_lo)
                    dst_param = dst_param_table[dst_p_idx]
                    relay_r = eff_dst_to_relay.get(dst_rank)
                    if relay_r is None:
                        cur_local[dst_rank].append(
                            RectOp(
                                src_key="h2d_buf",
                                dst_key=dst_param,
                                src_offset=rel_src_off,
                                dst_offset=dst_off,
                                rows=rows,
                                row_bytes=row_bytes,
                                src_stride=src_stride,
                                dst_stride=dst_stride,
                                itemsize=itemsize,
                            )
                        )
                    else:
                        dedup_k = (source_param, src_off, rows, row_bytes, src_stride, itemsize)
                        rx_rel_off = cur_relay_dedup[relay_r].get(dedup_k)
                        if rx_rel_off is None:
                            rx_rel_off = _align_up(cur_peer_rx_used.get(relay_r, 0), itemsize)
                            cur_relay_dedup[relay_r][dedup_k] = rx_rel_off
                            nbytes = rows * row_bytes
                            item_tup = (rx_rel_off, rel_src_off, rows, row_bytes, src_stride, itemsize, nbytes)
                            cur_remote_packs_by_relay[relay_r].append(item_tup)
                            added_actual_by_relay[relay_r].append(item_tup)
                            cur_peer_rx_used[relay_r] = rx_rel_off + nbytes
                            cur_peer_align[relay_r] = math.lcm(cur_peer_align.get(relay_r, 1), itemsize)
                        cur_remote_scatters_by_relay[relay_r][dst_rank].append(
                            (dst_param, rx_rel_off, dst_off, rows, row_bytes, dst_stride, itemsize)
                        )

                for rr, items_added in added_actual_by_relay.items():
                    nsig_key = (cur_relay_sig.get(rr, 0), tuple(items_added))
                    sid = slot_sig_table.get(nsig_key)
                    if sid is None:
                        sid = len(slot_sig_table) + 1
                        slot_sig_table[nsig_key] = sid
                    cur_relay_sig[rr] = sid

        flush_slot()

    return tuple(slots), total_local_bytes, total_remote_bytes


def build_slot_schedule(
    actor_endpoints: Sequence[EndpointIdentity],
    rollout_endpoints: Sequence[EndpointIdentity],
    source_regions: Sequence[SourceRegionSpec],
    target_regions: Sequence[TargetRegionSpec],
    *,
    slot_bytes: int = DEFAULT_SLOT_BYTES,
    all_logical_params: Sequence[str] | None = None,
    enable_replica_allgather: bool = False,
    enable_host_ipc_relay: bool = True,
    enable_replica_collective: bool = False,
    prefer_remote_replica: bool = False,
    collective_bucket_bytes: int | None = None,
    rejected_logical_params: Sequence[str] | frozenset[str] = (),
    min_lane_bytes: int | None = None,
    replica_total_bytes: int | None = None,
    source_is_live_gpu: bool = False,
    wave_strategy: str | None = None,
    atomic_source_groups: Mapping[str, frozenset[str] | Sequence[str]] | None = None,
) -> SlotSchedule:
    """Build a verified, bounded-slot static transfer schedule in-process.

    Composes `plan_global_writes` (Phase 1) and `pack_source_slots` (Phase 2).
    Distributed Colocate / Async runs Phase 1 on rank 0 and Phase 2 in parallel
    across all Actor ranks.
    """
    global_plan = plan_global_writes(
        actor_endpoints,
        rollout_endpoints,
        source_regions,
        target_regions,
        slot_bytes=slot_bytes,
        all_logical_params=all_logical_params,
        enable_replica_allgather=enable_replica_allgather,
        enable_host_ipc_relay=enable_host_ipc_relay,
        enable_replica_collective=enable_replica_collective,
        prefer_remote_replica=prefer_remote_replica,
        collective_bucket_bytes=collective_bucket_bytes,
        rejected_logical_params=rejected_logical_params,
        min_lane_bytes=min_lane_bytes,
        replica_total_bytes=replica_total_bytes,
        source_is_live_gpu=source_is_live_gpu,
        wave_strategy=wave_strategy,
        atomic_source_groups=atomic_source_groups,
    )
    slots_by_src: dict[int, tuple[TransferSlot, ...]] = {}
    slots_by_dst_lists: dict[int, list[TransferSlot]] = {
        ep.rank: [] for ep in sorted(rollout_endpoints, key=lambda e: e.rank)
    }
    total_local_bytes = 0
    total_remote_bytes = 0

    for src_rank in sorted(global_plan.src_write_arrays):
        src_slots, local_b, remote_b = pack_source_slots(
            src_rank,
            slot_bytes=slot_bytes,
            src_param_table=global_plan.src_param_tables[src_rank],
            dst_param_table=global_plan.dst_param_table,
            quant_table=global_plan.quant_table,
            writes_data=global_plan.src_write_arrays[src_rank],
            peer_rx_lane=global_plan.peer_rx_lanes_by_src[src_rank],
            dst_to_relay=global_plan.dst_to_relay_by_src[src_rank],
            relay_wave=global_plan.relay_wave_by_src[src_rank],
            peer_order=global_plan.peer_order_by_src[src_rank],
        )
        slots_by_src[src_rank] = src_slots
        total_local_bytes += local_b
        total_remote_bytes += remote_b
        for slot in src_slots:
            for dst_rank in sorted(
                set(slot.local_ipc_scatters) | set(slot.remote_scatters) | set(slot.relay_followers)
            ):
                slots_by_dst_lists[dst_rank].append(slot)

    return SlotSchedule(
        topology_fingerprint=global_plan.topology_fingerprint,
        slot_bytes=slot_bytes,
        slots_by_src=slots_by_src,
        slots_by_dst={r: tuple(slots) for r, slots in slots_by_dst_lists.items()},
        direct_logical_params=global_plan.direct_logical_params,
        fallback_logical_params=global_plan.fallback_logical_params,
        host_allgather_groups=global_plan.host_allgather_groups,
        rank_to_leader=global_plan.rank_to_leader,
        total_local_bytes=total_local_bytes,
        total_remote_bytes=total_remote_bytes,
        num_waves=global_plan.num_waves,
        direct_replica_bytes=global_plan.direct_replica_bytes,
        total_replica_bytes=global_plan.total_replica_bytes,
        replica_collective_groups=global_plan.replica_collective_groups,
    )
