# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Static address-free SlotSchedule planner for Shard P2P.

Plans once per topology change and caches forever across steady-state steps:
- Unifies ordinary TP, PP head/tail (`embed_tokens`/`lm_head`), BF16 experts, and
  quantized FP8/MXFP4 experts under one `TensorRegion` geometry abstraction.
- Routes same-host targets to permanent 1-handle CUDA IPC and cross-host targets to
  contiguous packed `slot_bytes` (default 128 MiB) NIXL RDMA writes.
- Proves 100% coverage of every directly synced parameter via `validate_coverage`;
  any unmapped/partially-covered parameter drops cleanly into `fallback_params`.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from .layout import TensorRegion
from .plan import fingerprint, region_write, validate_coverage
from .topology import (
    EndpointIdentity,
    HostAllGatherGroup,
    build_host_allgather_groups,
    same_host,
    select_source_owner,
)


DEFAULT_SLOT_BYTES = 128 * 1024 * 1024  # Locked in by Phase 0 16xH20 microbench


@dataclass(frozen=True)
class SourceRegionSpec:
    """One logical matrix region owned by an Actor rank (address-free)."""

    source_rank: int
    source_param: str  # Megatron parameter key in weights_getter()
    logical_param: str  # Canonical logical / HF parameter name
    region: TensorRegion
    dtype: str
    quant_mode: str | None = None


@dataclass(frozen=True)
class TargetRegionSpec:
    """One logical matrix region owned by a Rollout rank (address-free)."""

    target_rank: int
    target_param: str  # SGLang parameter name in model.named_parameters()
    logical_param: str  # Canonical logical / HF parameter name
    region: TensorRegion
    dtype: str
    nbytes: int  # Full target parameter byte capacity


@dataclass(frozen=True)
class SourceChunkSpec:
    """Contiguous group of source parameters loaded into Actor's h2d_buf per
    slot."""

    chunk_id: int
    param_slices: tuple[tuple[str, int, int, int], ...]  # (source_param, param_byte_off, buf_byte_off, nbytes)
    total_bytes: int
    quant_mode: str | None = None


@dataclass(frozen=True)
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


@dataclass(frozen=True)
class PeerWriteOp:
    """One contiguous cross-node NIXL RDMA write within a slot."""

    src_rank: int
    dst_rank: int
    tx_offset: int
    rx_offset: int
    nbytes: int


@dataclass(frozen=True)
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


@dataclass(frozen=True)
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


def _split_row_chunks(write: dict, max_bytes: int) -> list[dict]:
    """Split an oversized 1D contiguous or 2D strided write so every piece fits
    in <= max_bytes."""
    step_bytes = max(write["row_bytes"], write["src_stride"])
    span_bytes = (write["rows"] - 1) * write["src_stride"] + write["row_bytes"]
    if span_bytes <= max_bytes and write["rows"] * write["row_bytes"] <= max_bytes:
        return [write]

    # Contiguous 1D write (coalesced by plan._contiguous_write, e.g. 1.75 GiB embed_tokens/lm_head):
    # slice cleanly along bytes aligned to itemsize.
    if write["rows"] == 1 and write["src_stride"] == write["row_bytes"] == write["dst_stride"]:
        itemsize = write.get("itemsize", 2)
        chunk_bytes = (max_bytes // itemsize) * itemsize
        if chunk_bytes <= 0:
            raise ValueError(f"slot_bytes ({max_bytes} B) smaller than itemsize ({itemsize} B)")
        parts: list[dict] = []
        off = 0
        piece_idx = 0
        total = write["row_bytes"]
        while off < total:
            take = min(chunk_bytes, total - off)
            part = dict(write)
            part["id"] = f"{write['id']}#c{piece_idx}"
            part["src_offset"] = write["src_offset"] + off
            part["dst_offset"] = write["dst_offset"] + off
            part["rows"] = 1
            part["row_bytes"] = take
            part["src_stride"] = take
            part["dst_stride"] = take
            parts.append(part)
            off += take
            piece_idx += 1
        return parts

    if step_bytes > max_bytes:
        raise ValueError(f"Single row stride ({step_bytes} B) exceeds slot_bytes ({max_bytes} B) for {write['param']}")
    rows_per_chunk = max(1, max_bytes // step_bytes)
    parts = []
    row_start = 0
    piece_idx = 0
    while row_start < write["rows"]:
        take = min(rows_per_chunk, write["rows"] - row_start)
        part = dict(write)
        part["id"] = f"{write['id']}#r{piece_idx}"
        part["src_offset"] = write["src_offset"] + row_start * write["src_stride"]
        part["dst_offset"] = write["dst_offset"] + row_start * write["dst_stride"]
        part["rows"] = take
        parts.append(part)
        row_start += take
        piece_idx += 1
    return parts


def _group_source_blocks(writes: list[dict], max_bytes: int) -> list[tuple[int, int, list[dict]]]:
    """Coalesce overlapping/adjacent writes on the same source param into <=
    max_bytes blocks.

    Ensures a column-sharded matrix (e.g. W2 sliced across 4 or 8 rollout TP
    ranks) is H2D'd ONCE as one contiguous block instead of once per target TP
    rank.
    """
    annotated = []
    for w in writes:
        lo = w["src_offset"]
        hi = w["src_offset"] + (w["rows"] - 1) * w["src_stride"] + w["row_bytes"]
        annotated.append((lo, hi, w))
    annotated.sort(key=lambda item: (item[0], item[1], item[2]["target_rank"], item[2]["param"]))

    blocks: list[tuple[int, int, list[dict]]] = []
    cur_lo = -1
    cur_hi = -1
    cur_ws: list[dict] = []
    cur_remote_bytes = 0
    cur_seen_rects: set[tuple[int, int, int, int, int]] = set()
    for lo, hi, w in annotated:
        if hi - lo > max_bytes:
            raise ValueError(f"Source write span ({hi - lo} B) exceeds slot_bytes ({max_bytes} B)")
        rect_key = (w["src_offset"], w["rows"], w["row_bytes"], w["src_stride"], w.get("itemsize", 2))
        payload = 0 if rect_key in cur_seen_rects else w["rows"] * w["row_bytes"]
        if cur_ws and max(cur_hi, hi) - cur_lo <= max_bytes and cur_remote_bytes + payload <= max_bytes:
            cur_hi = max(cur_hi, hi)
            cur_ws.append(w)
            cur_remote_bytes += payload
            cur_seen_rects.add(rect_key)
        else:
            if cur_ws:
                blocks.append((cur_lo, cur_hi, cur_ws))
            cur_lo, cur_hi, cur_ws = lo, hi, [w]
            cur_remote_bytes = w["rows"] * w["row_bytes"]
            cur_seen_rects = {rect_key}
    if cur_ws:
        blocks.append((cur_lo, cur_hi, cur_ws))
    return blocks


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
    rejected_logical_params: Sequence[str] | frozenset[str] = (),
) -> SlotSchedule:
    """Build a verified, bounded-slot static transfer schedule.

    1. Optionally groups Rollout replicas per physical host (`boot_id`) so only host
       leaders receive cross-host writes while followers synchronize via intra-host NVLink.
    2. Intersects every active target region against candidate Actor source regions,
       selecting same-host Actor replicas first and hash-balancing cross-host ones.
    3. Verifies 100% coverage per connected component of `(logical_param <-> target_param)`
       via `validate_coverage`; any incomplete component drops cleanly to
       `fallback_logical_params` with zero duplicate writes for fused params.
    4. Packs each Actor rank's writes into Ping-Pong `TransferSlot`s of <= `slot_bytes`.
    """
    if slot_bytes <= 0:
        raise ValueError("slot_bytes must be positive")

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

    # Index sources by logical_param
    sources_by_param: dict[str, list[SourceRegionSpec]] = defaultdict(list)
    for src in source_regions:
        if src.source_rank not in actor_by_rank:
            raise ValueError(f"Unknown source rank {src.source_rank}")
        sources_by_param[src.logical_param].append(src)

    # Index leader targets by (target_rank, target_param) and logical_param
    targets_by_logical: dict[str, list[TargetRegionSpec]] = defaultdict(list)
    target_layouts_by_rank: dict[int, dict[str, dict]] = defaultdict(dict)
    for tgt in target_regions:
        if tgt.target_rank not in rollout_by_rank:
            raise ValueError(f"Unknown target rank {tgt.target_rank}")
        if tgt.target_rank not in leader_ranks:
            continue
        targets_by_logical[tgt.logical_param].append(tgt)
        target_layouts_by_rank[tgt.target_rank][tgt.target_param] = {"nbytes": tgt.nbytes, "dtype": tgt.dtype}

    # Resolve intersections & topology-aware owner selection per logical parameter,
    # while recording the bipartite graph `(logical_param) <-> (dst_rank, target_param)`.
    writes_by_rank_param: dict[tuple[int, str], list[dict]] = defaultdict(list)
    graph: dict[tuple, set[tuple]] = defaultdict(set)
    candidate_logical_params = sorted(targets_by_logical.keys())

    write_counter = 0
    for logical_param in candidate_logical_params:
        l_node = ("logical", logical_param)
        for tgt in targets_by_logical[logical_param]:
            t_node = ("target", tgt.target_rank, tgt.target_param)
            graph[l_node].add(t_node)
            graph[t_node].add(l_node)

        src_list = sources_by_param.get(logical_param, ())
        if not src_list:
            continue
        # Group identical logical source shards across DP/CP/EDP replicas
        replicas_by_shard: dict[tuple, list[SourceRegionSpec]] = defaultdict(list)
        for src in src_list:
            key = (src.region.shard.offset, src.region.shard.shape, src.dtype, src.quant_mode)
            replicas_by_shard[key].append(src)

        for tgt in targets_by_logical[logical_param]:
            dst_ep = rollout_by_rank[tgt.target_rank]
            for shard_key, replica_specs in sorted(replicas_by_shard.items()):
                rep_spec0 = replica_specs[0]
                if rep_spec0.dtype != tgt.dtype:
                    continue
                # Quick geometric intersection test on representative replica
                probe = region_write(rep_spec0.region, tgt.region, id="probe")
                if probe is None:
                    continue
                owner_ep = select_source_owner(
                    [actor_by_rank[s.source_rank] for s in replica_specs],
                    dst_ep,
                    f"{logical_param}:{shard_key[0]}:{shard_key[1]}",
                    group_remote_by_host=enable_host_ipc_relay,
                )
                chosen = next(s for s in replica_specs if s.source_rank == owner_ep.rank)
                w = region_write(
                    chosen.region,
                    tgt.region,
                    id=f"w{write_counter}",
                    source_rank=chosen.source_rank,
                    source_param=chosen.source_param,
                    target_rank=tgt.target_rank,
                    param=tgt.target_param,
                    logical_param=logical_param,
                    itemsize=chosen.region.itemsize,
                    quant_mode=chosen.quant_mode,
                )
                if w is not None:
                    write_counter += 1
                    writes_by_rank_param[(tgt.target_rank, tgt.target_param)].append(w)

    # Prove 100% coverage per connected component of `(logical_param <-> (dst_rank, target_param))`.
    # Guarantees:
    # 1. Fused SGLang params (`qkv_proj`, `gate_up_proj`, `w13_weight`) emit each write ONCE.
    # 2. If any constituent logical param is missing or incomplete, the entire fused component
    #    drops atomically into `fallback_logical_params` (never partially overwritten).
    max_source_rank = max(actor_by_rank) + 1 if actor_by_rank else 1
    rejected_set = frozenset(rejected_logical_params)
    direct_logical: set[str] = set()
    verified_writes: list[dict] = []
    visited: set[tuple] = set()
    for start_node in sorted(graph):
        if start_node in visited:
            continue
        stack = [start_node]
        comp_logical: list[str] = []
        comp_targets: list[tuple[int, str]] = []
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            if node[0] == "logical":
                comp_logical.append(node[1])
            else:
                comp_targets.append((node[1], node[2]))
            stack.extend(graph[node] - visited)
        if not comp_logical or not comp_targets:
            continue
        if any(lp in rejected_set or not sources_by_param.get(lp) for lp in comp_logical):
            continue
        ok = True
        comp_writes: list[dict] = []
        for dst_rank, target_param in sorted(comp_targets):
            ws = writes_by_rank_param.get((dst_rank, target_param), [])
            if not ws:
                ok = False
                break
            layout = {target_param: target_layouts_by_rank[dst_rank][target_param]}
            try:
                covered = validate_coverage(ws, layout, source_world_size=max_source_rank)
                if target_param not in covered:
                    ok = False
                    break
            except ValueError:
                ok = False
                break
            comp_writes.extend(ws)
        if ok:
            direct_logical.update(comp_logical)
            verified_writes.extend(comp_writes)

    universe = set(all_logical_params) if all_logical_params is not None else set(targets_by_logical.keys())
    fallback_logical = frozenset(universe - direct_logical)

    # Optional host-level cross-node RDMA deduplication + same-host CUDA-IPC rx_buf relay:
    # When multiple Rollout ranks on the same destination host need bytes from `src_rank`,
    # elect one balanced `relay_rank` on that host per `(src_rank, dst_host_key)` so `src_rank`
    # sends each unique source slice ONCE over RDMA into `relay_rank.rx_buf[ping]` and same-host
    # followers scatter directly from `relay_rank.rx_buf[ping]` over NVLink (0 extra GPU VRAM).
    remote_dsts_by_src_host: dict[tuple[int, str], set[int]] = defaultdict(set)
    for w in verified_writes:
        src_r, dst_r = w["source_rank"], w["target_rank"]
        if not same_host(actor_by_rank[src_r], rollout_by_rank[dst_r]):
            remote_dsts_by_src_host[(src_r, rollout_by_rank[dst_r].host_key)].add(dst_r)

    remote_relay_for: dict[tuple[int, str], int] = {}
    if enable_host_ipc_relay:
        relay_load: dict[int, int] = defaultdict(int)
        # Assign more constrained (smaller consumer set) pairs first to achieve 1-to-1 bijection
        # across GPUs on the destination host (e.g. TP0/TP1 groups before all-GPU MoE groups).
        ordered_pairs = sorted(
            remote_dsts_by_src_host.items(),
            key=lambda item: (len(item[1]), item[0][1], item[0][0]),
        )
        for (src_r, host_key), dsts in ordered_pairs:
            chosen_relay = min(sorted(dsts), key=lambda r: (relay_load[r], r))
            relay_load[chosen_relay] += 1
            remote_relay_for[(src_r, host_key)] = chosen_relay

    def _effective_remote_dst(src_r: int, dst_r: int) -> int:
        if enable_host_ipc_relay:
            return remote_relay_for[(src_r, rollout_by_rank[dst_r].host_key)]
        return dst_r

    # Compute per-(src, relay_dst) non-overlapping RX lanes inside each relay_dst's fixed rx_buf[ping]
    # so K concurrent cross-host senders never overwrite each other in rx_buf[ping].
    remote_senders_by_dst: dict[int, set[int]] = defaultdict(set)
    for w in verified_writes:
        src_r, dst_r = w["source_rank"], w["target_rank"]
        if not same_host(actor_by_rank[src_r], rollout_by_rank[dst_r]):
            remote_senders_by_dst[_effective_remote_dst(src_r, dst_r)].add(src_r)

    # (src_rank, relay_dst_rank) -> (rx_lane_offset, rx_lane_capacity)
    peer_rx_lane: dict[tuple[int, int], tuple[int, int]] = {}
    for relay_dst, senders in remote_senders_by_dst.items():
        ordered_senders = sorted(senders)
        n_senders = len(ordered_senders)
        # Align each lane to 64 KiB boundary while staying strictly inside slot_bytes
        raw_lane = slot_bytes // n_senders
        lane_cap = max(4096, (raw_lane // 65536) * 65536) if raw_lane >= 65536 else max(1, raw_lane)
        for idx, s_rank in enumerate(ordered_senders):
            peer_rx_lane[(s_rank, relay_dst)] = (idx * lane_cap, lane_cap)

    # Bin-pack verified writes per Actor source_rank into TransferSlots <= slot_bytes
    writes_by_src: dict[int, list[dict]] = defaultdict(list)
    for w in verified_writes:
        src_r, dst_r = w["source_rank"], w["target_rank"]
        eff_max = slot_bytes
        if not same_host(actor_by_rank[src_r], rollout_by_rank[dst_r]):
            eff_dst = _effective_remote_dst(src_r, dst_r)
            eff_max = min(eff_max, peer_rx_lane[(src_r, eff_dst)][1])
        for piece in _split_row_chunks(w, eff_max):
            writes_by_src[piece["source_rank"]].append(piece)

    slots_by_src: dict[int, list[TransferSlot]] = {r: [] for r in sorted(actor_by_rank)}
    slots_by_dst: dict[int, list[TransferSlot]] = {r: [] for r in sorted(rollout_by_rank)}
    total_local_bytes = 0
    total_remote_bytes = 0

    for src_rank in sorted(actor_by_rank):
        src_ep = actor_by_rank[src_rank]
        # Group writes by (source_param, quant_mode) so each contiguous source chunk H2Ds once
        by_src_param: dict[tuple[str, str | None], list[dict]] = defaultdict(list)
        for w in writes_by_src.get(src_rank, ()):
            by_src_param[(w["source_param"], w["quant_mode"])].append(w)

        slot_id = 0
        # Open accumulator for current slot
        cur_chunks: list[tuple[str, int, int, int]] = []  # (source_param, param_byte_off, buf_byte_off, nbytes)
        cur_h2d_used = 0
        cur_tx_used = 0
        cur_peer_rx_used: dict[int, int] = defaultdict(int)
        cur_quant: str | None = None
        cur_local: dict[int, list[RectOp]] = defaultdict(list)
        # relay_rank -> list of deduplicated (pack_op, nbytes)
        cur_remote_packs_by_relay: dict[int, list[tuple[RectOp, int]]] = defaultdict(list)
        # relay_rank -> {dst_rank -> list of (scat_op_with_rel_src_offset)}
        cur_remote_scatters_by_relay: dict[int, dict[int, list[RectOp]]] = defaultdict(lambda: defaultdict(list))
        # relay_rank -> {(source_param, src_off, rows, row_bytes, src_stride, itemsize): rx_rel_off}
        cur_relay_dedup: dict[int, dict[tuple[str, int, int, int, int, int], int]] = defaultdict(dict)

        def flush_slot() -> None:
            nonlocal slot_id, cur_chunks, cur_h2d_used, cur_tx_used, cur_peer_rx_used, cur_quant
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
            for relay_rank in sorted(cur_remote_packs_by_relay):
                pack_items = cur_remote_packs_by_relay[relay_rank]
                peer_start = tx_cursor
                lane_base, lane_cap = peer_rx_lane[(src_rank, relay_rank)]
                rx_cursor = 0
                for pack_op, nbytes in pack_items:
                    remote_packs.append(
                        RectOp(
                            src_key=pack_op.src_key,
                            dst_key="tx_buf",
                            src_offset=pack_op.src_offset,
                            dst_offset=tx_cursor,
                            rows=pack_op.rows,
                            row_bytes=pack_op.row_bytes,
                            src_stride=pack_op.src_stride,
                            dst_stride=pack_op.row_bytes,
                            itemsize=pack_op.itemsize,
                        )
                    )
                    tx_cursor += nbytes
                    rx_cursor += nbytes
                if rx_cursor > lane_cap:
                    raise RuntimeError(f"Peer RX lane overflow: {rx_cursor} > {lane_cap}")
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
                            dst_key=op.dst_key,
                            src_offset=lane_base + op.src_offset,
                            dst_offset=op.dst_offset,
                            rows=op.rows,
                            row_bytes=op.row_bytes,
                            src_stride=op.row_bytes,
                            dst_stride=op.dst_stride,
                            itemsize=op.itemsize,
                        )
                        for op in consumers[dst_rank]
                    )
                    remote_scatters[dst_rank] = shifted
                    if dst_rank != relay_rank:
                        followers.append(dst_rank)
                        relay_sources[dst_rank] = relay_rank
                if followers:
                    relay_followers[relay_rank] = tuple(followers)
                total_remote_bytes += rx_cursor

            for dst_rank, ops in cur_local.items():
                for op in ops:
                    total_local_bytes += op.rows * op.row_bytes

            slot = TransferSlot(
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
            )
            slots_by_src[src_rank].append(slot)
            for dst_rank in sorted(
                set(slot.local_ipc_scatters) | set(slot.remote_scatters) | set(slot.relay_followers)
            ):
                slots_by_dst[dst_rank].append(slot)

            slot_id += 1
            cur_chunks = []
            cur_h2d_used = 0
            cur_tx_used = 0
            cur_peer_rx_used = defaultdict(int)
            cur_quant = None
            cur_local = defaultdict(list)
            cur_remote_packs_by_relay = defaultdict(list)
            cur_remote_scatters_by_relay = defaultdict(lambda: defaultdict(list))
            cur_relay_dedup = defaultdict(dict)

        for (source_param, quant_mode), group_writes in sorted(by_src_param.items()):
            for block_lo, block_hi, block_writes in _group_source_blocks(group_writes, slot_bytes):
                need_peer_rx: dict[int, int] = defaultdict(int)
                seen_block_keys: set[tuple[int, str, int, int, int, int, int]] = set()
                for w in block_writes:
                    if not same_host(src_ep, rollout_by_rank[w["target_rank"]]):
                        relay_r = _effective_remote_dst(src_rank, w["target_rank"])
                        dkey = (
                            relay_r,
                            source_param,
                            w["src_offset"],
                            w["rows"],
                            w["row_bytes"],
                            w["src_stride"],
                            w["itemsize"],
                        )
                        if dkey not in seen_block_keys:
                            seen_block_keys.add(dkey)
                            need_peer_rx[relay_r] += w["rows"] * w["row_bytes"]

                # Check if any single block exceeds a relay peer's RX lane or total tx_buf; if so,
                # split by unique source rectangle so identical same-host replicas stay together and dedup!
                block_fits_lanes = (
                    all(need <= peer_rx_lane[(src_rank, rr)][1] for rr, need in need_peer_rx.items())
                    and sum(need_peer_rx.values()) <= slot_bytes
                )
                if block_fits_lanes:
                    sub_blocks = [(block_lo, block_hi, block_writes)]
                else:
                    grouped_rect: dict[tuple[int, int, int, int, int], list[dict]] = defaultdict(list)
                    for w in block_writes:
                        rkey = (w["src_offset"], w["rows"], w["row_bytes"], w["src_stride"], w["itemsize"])
                        grouped_rect[rkey].append(w)
                    sub_blocks = []
                    for rkey, ws in sorted(grouped_rect.items()):
                        r_lo = rkey[0]
                        r_hi = rkey[0] + (rkey[1] - 1) * rkey[3] + rkey[2]
                        r_payload = rkey[1] * rkey[2]
                        remote_relays = {
                            _effective_remote_dst(src_rank, w["target_rank"])
                            for w in ws
                            if not same_host(src_ep, rollout_by_rank[w["target_rank"]])
                        }
                        if len(remote_relays) * r_payload <= slot_bytes:
                            sub_blocks.append((r_lo, r_hi, ws))
                        else:
                            by_relay: dict[int | None, list[dict]] = defaultdict(list)
                            for w in ws:
                                rr = (
                                    None
                                    if same_host(src_ep, rollout_by_rank[w["target_rank"]])
                                    else _effective_remote_dst(src_rank, w["target_rank"])
                                )
                                by_relay[rr].append(w)
                            for rr_key in sorted(by_relay, key=lambda x: -1 if x is None else x):
                                sub_blocks.append((r_lo, r_hi, by_relay[rr_key]))

                for sub_lo, sub_hi, sub_ws in sub_blocks:
                    sub_bytes = sub_hi - sub_lo
                    sub_peer_rx: dict[int, int] = defaultdict(int)
                    sub_tx = 0
                    sub_seen: set[tuple[int, str, int, int, int, int, int]] = set()
                    for w in sub_ws:
                        if not same_host(src_ep, rollout_by_rank[w["target_rank"]]):
                            relay_r = _effective_remote_dst(src_rank, w["target_rank"])
                            rkey_full = (
                                source_param,
                                w["src_offset"],
                                w["rows"],
                                w["row_bytes"],
                                w["src_stride"],
                                w["itemsize"],
                            )
                            full_k = (relay_r, *rkey_full)
                            if rkey_full not in cur_relay_dedup[relay_r] and full_k not in sub_seen:
                                sub_seen.add(full_k)
                                nbytes = w["rows"] * w["row_bytes"]
                                sub_tx += nbytes
                                sub_peer_rx[relay_r] += nbytes
                    lane_overflow = any(
                        cur_peer_rx_used[rr] + need > peer_rx_lane[(src_rank, rr)][1]
                        for rr, need in sub_peer_rx.items()
                    )
                    if (cur_local or cur_remote_packs_by_relay) and (
                        cur_quant != quant_mode
                        or cur_h2d_used + sub_bytes > slot_bytes
                        or cur_tx_used + sub_tx > slot_bytes
                        or lane_overflow
                    ):
                        flush_slot()

                    cur_quant = quant_mode
                    buf_off = cur_h2d_used
                    cur_chunks.append((source_param, sub_lo, buf_off, sub_bytes))
                    cur_h2d_used += sub_bytes

                    for w in sub_ws:
                        rel_src_off = buf_off + (w["src_offset"] - sub_lo)
                        payload_bytes = w["rows"] * w["row_bytes"]
                        is_local = same_host(src_ep, rollout_by_rank[w["target_rank"]])
                        if is_local:
                            cur_local[w["target_rank"]].append(
                                RectOp(
                                    src_key="h2d_buf",
                                    dst_key=w["param"],
                                    src_offset=rel_src_off,
                                    dst_offset=w["dst_offset"],
                                    rows=w["rows"],
                                    row_bytes=w["row_bytes"],
                                    src_stride=w["src_stride"],
                                    dst_stride=w["dst_stride"],
                                    itemsize=w["itemsize"],
                                )
                            )
                        else:
                            relay_r = _effective_remote_dst(src_rank, w["target_rank"])
                            dedup_k = (
                                source_param,
                                w["src_offset"],
                                w["rows"],
                                w["row_bytes"],
                                w["src_stride"],
                                w["itemsize"],
                            )
                            rx_rel_off = cur_relay_dedup[relay_r].get(dedup_k)
                            if rx_rel_off is None:
                                rx_rel_off = cur_peer_rx_used[relay_r]
                                cur_relay_dedup[relay_r][dedup_k] = rx_rel_off
                                pack_op = RectOp(
                                    src_key="h2d_buf",
                                    dst_key="tx_buf",
                                    src_offset=rel_src_off,
                                    dst_offset=0,
                                    rows=w["rows"],
                                    row_bytes=w["row_bytes"],
                                    src_stride=w["src_stride"],
                                    dst_stride=w["row_bytes"],
                                    itemsize=w["itemsize"],
                                )
                                cur_remote_packs_by_relay[relay_r].append((pack_op, payload_bytes))
                                cur_tx_used += payload_bytes
                                cur_peer_rx_used[relay_r] += payload_bytes
                            scat_op = RectOp(
                                src_key="rx_buf",
                                dst_key=w["param"],
                                src_offset=rx_rel_off,
                                dst_offset=w["dst_offset"],
                                rows=w["rows"],
                                row_bytes=w["row_bytes"],
                                src_stride=w["row_bytes"],
                                dst_stride=w["dst_stride"],
                                itemsize=w["itemsize"],
                            )
                            cur_remote_scatters_by_relay[relay_r][w["target_rank"]].append(scat_op)

        flush_slot()

    fp = fingerprint(
        {
            "slot_bytes": slot_bytes,
            "enable_host_ipc_relay": enable_host_ipc_relay,
            "actors": [(ep.rank, ep.host_key, ep.local_rank) for ep in sorted(actor_endpoints, key=lambda e: e.rank)],
            "rollouts": [
                (ep.rank, ep.host_key, ep.local_rank, ep.replica_id, ep.pp_rank, ep.tp_rank)
                for ep in sorted(rollout_endpoints, key=lambda e: e.rank)
            ],
            "direct": sorted(direct_logical),
            "fallback": sorted(fallback_logical),
        }
    )
    return SlotSchedule(
        topology_fingerprint=fp,
        slot_bytes=slot_bytes,
        slots_by_src={r: tuple(slots) for r, slots in slots_by_src.items()},
        slots_by_dst={r: tuple(slots) for r, slots in slots_by_dst.items()},
        direct_logical_params=frozenset(direct_logical),
        fallback_logical_params=fallback_logical,
        host_allgather_groups=tuple(ag_groups),
        rank_to_leader=rank_to_leader,
        total_local_bytes=total_local_bytes,
        total_remote_bytes=total_remote_bytes,
    )
