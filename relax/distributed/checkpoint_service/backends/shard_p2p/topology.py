# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Topology-aware source routing, per-host AllGather grouping, and cross-host
relay planning."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence


HostKey = tuple[str, str, str]


@dataclass(frozen=True, slots=True)
class EndpointIdentity:
    """Static physical placement of one Actor or Rollout worker rank."""

    rank: int
    hostname: str
    boot_id: str
    local_rank: int
    gpu_uuid: str = ""
    replica_id: int = 0
    tp_rank: int = 0
    pp_rank: int = 0
    ipc_ns: str = ""

    @property
    def host_key(self) -> HostKey:
        return (self.hostname, self.boot_id, self.ipc_ns)


@dataclass(frozen=True, slots=True)
class HostAllGatherGroup:
    """Intra-host NVLink AllGather group for rollout replicas sharing one
    physical host.

    Unlike V1 (which disabled AllGather globally whenever rollout spanned >1
    host), Shard P2P groups replicas independently per physical ``(hostname,
    boot_id, ipc_ns)`` so multi-node rollout clusters still slash cross-node
    traffic by ``len(member_ranks)`` per host.
    """

    host_key: HostKey
    tp_rank: int
    pp_rank: int
    leader_rank: int
    member_ranks: tuple[int, ...]

    @property
    def follower_ranks(self) -> tuple[int, ...]:
        return tuple(rank for rank in self.member_ranks if rank != self.leader_rank)


def same_host(a: EndpointIdentity, b: EndpointIdentity) -> bool:
    """Return True when two workers share the same OS boot, container/host
    name, and IPC namespace so POSIX `/dev/shm` and CUDA IPC are mutually
    reachable."""
    return bool(a.boot_id) and a.host_key == b.host_key


def select_source_owner(
    candidates: Sequence[EndpointIdentity],
    dst: EndpointIdentity,
    shard_key: str,
    *,
    group_remote_by_host: bool = False,
) -> EndpointIdentity:
    """Pick the optimal Actor replica to feed ``dst`` for logical shard
    ``shard_key``.

    Priority:
    1. Prefer Actor replicas on the **same physical host** (`boot_id` match) so
       colocated DP/CP shards stay on zero-RDMA intra-node CUDA IPC.
    2. Among tied candidates (same-host or cross-node), pick deterministically by
       BLAKE2b hash of ``(shard_key, dst.rank)`` (or ``(shard_key, dst.host_key)``
       for cross-host targets when ``group_remote_by_host=True`` so all Rollout
       ranks sharing a destination host pick the same Actor DP/CP replica and
       deduplicate cross-node RDMA to strictly 1x per host while still balancing
       across parameters/layers).
    """
    if not candidates:
        raise ValueError(f"No source candidates available for {shard_key}")
    ordered = sorted(candidates, key=lambda ep: ep.rank)
    local = [ep for ep in ordered if same_host(ep, dst)]
    pool = local if local else ordered
    if len(pool) == 1:
        return pool[0]
    if group_remote_by_host and not local:
        scope = f"{dst.hostname}:{dst.boot_id}:{dst.ipc_ns}" if dst.ipc_ns else f"{dst.hostname}:{dst.boot_id}"
    else:
        scope = str(dst.rank)
    digest = hashlib.blake2b(f"{shard_key}:{scope}".encode(), digest_size=8).digest()
    index = int.from_bytes(digest, "little") % len(pool)
    return pool[index]


def build_host_allgather_groups(
    rollout_endpoints: Sequence[EndpointIdentity],
) -> tuple[dict[int, int], list[HostAllGatherGroup]]:
    """Group Rollout replicas per physical host for intra-host NVLink
    AllGather.

    Replicas with the same ``(host_key, pp_rank, tp_rank)`` hold identical parameter
    shards on the same physical machine. Only ``leader_rank`` receives cross-node
    writes; followers receive weights via intra-host NVLink broadcast/AllGather.

    Returns:
        ``(rank_to_leader, groups)`` where ``rank_to_leader`` maps every rollout
        rank to its intra-host leader rank (itself when sole occupant on that host).
    """
    buckets: dict[tuple[HostKey, int, int], list[EndpointIdentity]] = defaultdict(list)
    for ep in rollout_endpoints:
        buckets[(ep.host_key, ep.pp_rank, ep.tp_rank)].append(ep)

    rank_to_leader: dict[int, int] = {}
    groups: list[HostAllGatherGroup] = []
    for (host_key, pp_rank, tp_rank), members in sorted(buckets.items()):
        ordered = sorted(members, key=lambda ep: (ep.replica_id, ep.rank))
        leader = ordered[0].rank
        member_ranks = tuple(ep.rank for ep in ordered)
        for rank in member_ranks:
            rank_to_leader[rank] = leader
        if len(member_ranks) > 1:
            groups.append(
                HostAllGatherGroup(
                    host_key=host_key,
                    tp_rank=tp_rank,
                    pp_rank=pp_rank,
                    leader_rank=leader,
                    member_ranks=member_ranks,
                )
            )
    return rank_to_leader, groups


def build_replica_ring_relays(
    cross_host_leaders: Sequence[int],
    *,
    num_source_replicas: int,
) -> list[tuple[int, int]]:
    """Build cross-host ring relay hops when rollout leaders exceed actor
    replicas.

    Example: a large MoE deployment may have 1 EP32 expert copy across Actor ranks
    feeding multiple cross-host Rollout leaders. Instead of N-way incast from Actor ->
    all leaders, Actor writes once to ``leaders[0]`` and leaders relay along ``0->1->...``.
    """
    ordered = sorted(set(cross_host_leaders))
    if len(ordered) <= max(1, num_source_replicas):
        return []
    return [(ordered[i], ordered[i + 1]) for i in range(len(ordered) - 1)]
