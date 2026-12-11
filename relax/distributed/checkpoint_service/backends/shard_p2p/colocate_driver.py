# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Colocate Shard P2P driver: preserves native TMS, wakes ZERO Megatron NCCL
groups."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
import torch.distributed as dist

from relax.backends.sglang.shard_p2p_loader import (
    deserialize_target_regions,
    encode_command,
    serialize_slot_for_dst,
)
from relax.utils.logging_utils import get_logger

from .common import endpoint_identity_dict
from .schedule import (
    DEFAULT_SLOT_BYTES,
    SlotSchedule,
    SourceRegionSpec,
    TargetRegionSpec,
    build_slot_schedule,
)
from .staging import LocalIpcSignalChannel, StagingPool, run_sender_slots_gpu
from .topology import EndpointIdentity


logger = get_logger(__name__)


def _raise_if_any_rank_failed(error: str | None, group: Any, context: str) -> None:
    """Propagate a local failure across all Actor ranks so no peer hangs at a
    collective barrier."""
    if group is None or not dist.is_initialized():
        if error is not None:
            raise RuntimeError(f"{context}: {error}")
        return
    gathered: list[str | None] = [None] * dist.get_world_size(group=group)
    dist.all_gather_object(gathered, error, group=group)
    failures = [f"rank {rank}: {msg}" for rank, msg in enumerate(gathered) if msg is not None]
    if failures:
        raise RuntimeError(f"{context}: {'; '.join(failures)}")


def _wait_all_futures(
    futures: Sequence[Any],
    rpc_waiter: Callable[[Sequence[Any]], list[Mapping[str, Any]]],
    *,
    parse_replies: bool = True,
) -> tuple[list[list[dict[str, Any]]], str | None]:
    """Await every submitted future individually so one failure never leaves
    sibling receivers un-awaited, preserving the first error."""
    replies: list[list[dict[str, Any]]] = []
    first_error: str | None = None
    for fut in futures:
        try:
            res = rpc_waiter([fut])
            if parse_replies:
                for item in res:
                    replies.append(_parse_control_reply(item))
        except Exception as exc:
            if first_error is None:
                first_error = str(exc) or type(exc).__name__
    return replies, first_error


def _parse_control_reply(response: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not response or response.get("success") is not True:
        raise RuntimeError(f"SGLang Shard P2P control call failed: {response}")
    message = str(response.get("message", "")).strip()
    if not message.startswith("{"):
        return []
    decoder = json.JSONDecoder()
    decoded, _ = decoder.raw_decode(message)
    return list(decoded.get("replies", []))


class ColocateShardP2PDriver:
    """Actor-side Colocate driver for Shard P2P.

    Hard invariants:
    1. Native TMS stays 100% enabled on both Actor and Rollout.
    2. `process_groups_for_update` is empty `()` so Actor skips `reload_process_groups()`
       and `destroy_process_groups()` during weight sync (0 Megatron NCCL groups woken).
    3. StagingPool (`2 x slot_bytes`) + `static_meta` are allocated ONCE inside
       `TMS.disable()` and reused across all steps with 0 per-step `ibv_reg_mr`.
    4. Reads directly from `weights_backuper.get("actor")` (flat pinned CPU tensors)
       after Actor has released 100% of its GPU weights.
    """

    def __init__(
        self,
        *,
        rank: int,
        local_rank: int,
        world_size: int,
        gloo_group: Any,
        slot_bytes: int = DEFAULT_SLOT_BYTES,
        device: torch.device | None = None,
    ) -> None:
        self.rank = rank
        self.world_size = world_size
        self.gloo_group = gloo_group
        self.slot_bytes = slot_bytes
        self.device = device or torch.device("cuda", local_rank)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
            self.local_rank = self.device.index if self.device.index is not None else torch.cuda.current_device()
        else:
            self.local_rank = local_rank
        self.pool: StagingPool | None = None
        self.schedule: SlotSchedule | None = None
        self._rollout_endpoints: list[EndpointIdentity] = []
        self._actor_identity = endpoint_identity_dict(self.device)
        self._local_channels: dict[int, LocalIpcSignalChannel] = {}
        self._session_tag = uuid.uuid4().hex[:8]

    @property
    def process_groups_for_update(self) -> tuple:
        """Empty tuple tells `actor.py` to wake ZERO Megatron NCCL process
        groups."""
        return ()

    def ensure_pool(self, *, need_h2d: bool, need_tx: bool) -> StagingPool:
        if self.pool is not None:
            has_h2d = self.pool.h2d_buf is not None
            has_tx = bool(self.pool.tx_bufs)
            if (not need_h2d or has_h2d) and (not need_tx or has_tx):
                return self.pool
            need_h2d = need_h2d or has_h2d
            need_tx = need_tx or has_tx
            self.pool.close()
            self.pool = None
        self.pool = StagingPool(
            self.device,
            slot_bytes=self.slot_bytes,
            allocate_h2d=need_h2d,
            allocate_tx=need_tx,
            allocate_rx=False,
            agent_prefix=f"actor-sp2p-r{self.rank}",
        )
        return self.pool

    def plan_and_bind(
        self,
        *,
        rollout_engines: Sequence[Any],
        source_regions: Sequence[SourceRegionSpec],
        all_logical_params: Sequence[str],
        rpc_caller: Callable[[Any, list[tuple[str, torch.Tensor]]], Mapping[str, Any]],
        target_builder: Callable[[list[dict[str, Any]]], list[TargetRegionSpec]] | None = None,
        candidate_specs: Mapping[str, Mapping[str, Any]] | None = None,
        enable_replica_allgather: bool = False,
        enable_host_ipc_relay: bool | None = None,
        async_rpc_launcher: Callable[[Any, list[tuple[str, torch.Tensor]]], Any] | None = None,
        rpc_waiter: Callable[[Sequence[Any]], list[Mapping[str, Any]]] | None = None,
        engine_gpu_counts: Sequence[int] | None = None,
        source_is_live_gpu: bool = False,
    ) -> SlotSchedule:
        """Initialize Rollout StagingPools, compute static SlotSchedule, and
        bind once.

        Called on first sync or whenever Rollout topology changes; subsequent
        steps reuse `self.schedule` with zero control-plane re-planning.
        """
        use_dist = self.gloo_group is not None and dist.is_initialized()
        # 1. Gather Actor EndpointIdentities, SourceRegionSpecs, and candidate_specs to rank 0 only
        my_actor_ep = EndpointIdentity(
            rank=self.rank,
            hostname=self._actor_identity["hostname"],
            boot_id=self._actor_identity["boot_id"],
            local_rank=self.local_rank,
            gpu_uuid=self._actor_identity.get("gpu_uuid", ""),
        )
        local_specs = dict(candidate_specs) if candidate_specs else {}
        actor_eps: list[EndpointIdentity] = []
        all_source_regions: list[SourceRegionSpec] = []
        merged_specs: dict[str, Any] = {}
        if use_dist:
            gathered: list[Any] | None = [None] * self.world_size if self.rank == 0 else None
            dist.gather_object(
                (my_actor_ep, list(source_regions), local_specs),
                object_gather_list=gathered,
                dst=0,
                group=self.gloo_group,
            )
            if self.rank == 0:
                assert gathered is not None
                actor_eps = [item[0] for item in gathered]
                all_source_regions = [reg for item in gathered for reg in item[1]]
                for item in gathered:
                    merged_specs.update(item[2])
        else:
            actor_eps = [my_actor_ep]
            all_source_regions = list(source_regions)
            merged_specs = local_specs

        # 2. Rank 0 queries all Rollout engines concurrently for fixed endpoint metadata & target regions
        t_init0 = time.monotonic()
        rollout_replies: list[dict[str, Any]] = []
        init_error: str | None = None
        if self.rank == 0:
            try:
                can_parallel_init = (
                    async_rpc_launcher is not None
                    and rpc_waiter is not None
                    and engine_gpu_counts is not None
                    and len(engine_gpu_counts) == len(rollout_engines)
                )
                if can_parallel_init:
                    assert async_rpc_launcher is not None and rpc_waiter is not None and engine_gpu_counts is not None
                    init_futures: list[Any] = []
                    base_rank = 0
                    try:
                        for replica_id, (engine, eng_gpus) in enumerate(
                            zip(rollout_engines, engine_gpu_counts, strict=True)
                        ):
                            payload = encode_command(
                                "init_endpoint",
                                {
                                    "slot_bytes": self.slot_bytes,
                                    "base_rollout_rank": base_rank,
                                    "replica_id": replica_id,
                                    "candidate_specs": merged_specs,
                                },
                            )
                            init_futures.append(async_rpc_launcher(engine, payload))
                            base_rank += int(eng_gpus)
                    except Exception as exc:
                        init_error = str(exc) or type(exc).__name__
                        _wait_all_futures(init_futures, rpc_waiter)
                        init_futures = []
                    if init_error is None:
                        per_engine_replies, init_error = _wait_all_futures(
                            init_futures, rpc_waiter, parse_replies=True
                        )
                    if init_error is None:
                        for expected_cnt, replies in zip(engine_gpu_counts, per_engine_replies, strict=True):
                            if len(replies) != int(expected_cnt):
                                raise RuntimeError(
                                    f"init_endpoint reply count mismatch: expected {expected_cnt}, got {len(replies)}"
                                )
                            rollout_replies.extend(replies)
                else:
                    base_rank = 0
                    for replica_id, engine in enumerate(rollout_engines):
                        payload = encode_command(
                            "init_endpoint",
                            {
                                "slot_bytes": self.slot_bytes,
                                "base_rollout_rank": base_rank,
                                "replica_id": replica_id,
                                "candidate_specs": merged_specs,
                            },
                        )
                        replies = _parse_control_reply(rpc_caller(engine, payload))
                        rollout_replies.extend(replies)
                        base_rank += len(replies)
            except Exception as exc:
                init_error = str(exc) or type(exc).__name__

        _raise_if_any_rank_failed(init_error, self.gloo_group, "Shard P2P init_endpoint failed")

        # 2.5 Compute static SlotSchedule ONCE on rank 0 and scatter compact per-rank slices
        t_plan0 = time.monotonic()
        plan_error: str | None = None
        full_schedule: SlotSchedule | None = None
        rollout_eps: list[EndpointIdentity] = []
        scatter_payloads: list[tuple[tuple[Any, ...], dict[int, Any]]] | None = None
        common_meta: list[Any] = [None]
        if self.rank == 0:
            try:
                rollout_eps = [
                    EndpointIdentity(
                        rank=int(r["rollout_rank"]),
                        hostname=r["identity"]["hostname"],
                        boot_id=r["identity"]["boot_id"],
                        local_rank=int(r["identity"]["device_index"]),
                        gpu_uuid=r["identity"].get("gpu_uuid", ""),
                        replica_id=int(r.get("replica_id", 0)),
                        tp_rank=int(r.get("tp_rank", 0)),
                        pp_rank=int(r.get("pp_rank", 0)),
                    )
                    for r in rollout_replies
                ]
                self._rollout_endpoints = rollout_eps
                builder = target_builder if target_builder is not None else deserialize_target_regions
                target_regions = builder(rollout_replies)
                rejected_logical_params = frozenset(
                    lp for r in rollout_replies for lp in (r.get("rejected_logical_params") or ())
                )
                use_host_relay = (
                    (self.device.type == "cuda") if enable_host_ipc_relay is None else enable_host_ipc_relay
                )
                full_schedule = build_slot_schedule(
                    actor_eps,
                    rollout_eps,
                    all_source_regions,
                    target_regions,
                    slot_bytes=self.slot_bytes,
                    all_logical_params=sorted(set(all_logical_params) | set(merged_specs.keys())),
                    enable_replica_allgather=enable_replica_allgather,
                    enable_host_ipc_relay=use_host_relay,
                    rejected_logical_params=rejected_logical_params,
                )
                reply_endpoint_by_rank = {int(r["rollout_rank"]): r["endpoint"] for r in rollout_replies}
                scatter_payloads = []
                for src_r in range(self.world_size):
                    r_slots = full_schedule.slots_by_src.get(src_r, ())
                    r_remote_dsts = sorted({pw.dst_rank for slot in r_slots for pw in slot.remote_writes})
                    r_peer_endpoints = {dst_r: reply_endpoint_by_rank[dst_r] for dst_r in r_remote_dsts}
                    scatter_payloads.append((r_slots, r_peer_endpoints))
                common_meta[0] = (
                    full_schedule.topology_fingerprint,
                    full_schedule.direct_logical_params,
                    full_schedule.fallback_logical_params,
                    full_schedule.total_local_bytes,
                    full_schedule.total_remote_bytes,
                )
            except Exception as exc:
                plan_error = str(exc) or type(exc).__name__

        _raise_if_any_rank_failed(plan_error, self.gloo_group, "Shard P2P schedule planning failed")

        if use_dist:
            dist.broadcast_object_list(common_meta, src=0, group=self.gloo_group)
            my_scatter_box: list[Any] = [None]
            dist.scatter_object_list(
                my_scatter_box,
                scatter_payloads if self.rank == 0 else None,
                src=0,
                group=self.gloo_group,
            )
            my_slots, my_peer_endpoints = my_scatter_box[0]
        else:
            assert scatter_payloads is not None
            my_slots, my_peer_endpoints = scatter_payloads[0]

        if self.rank == 0:
            assert full_schedule is not None
            schedule = full_schedule
        else:
            fp, direct_logical, fallback_logical, total_local, total_remote = common_meta[0]
            schedule = SlotSchedule(
                topology_fingerprint=fp,
                slot_bytes=self.slot_bytes,
                slots_by_src={self.rank: my_slots} if my_slots else {},
                slots_by_dst={},
                direct_logical_params=direct_logical,
                fallback_logical_params=fallback_logical,
                host_allgather_groups=(),
                rank_to_leader={},
                total_local_bytes=total_local,
                total_remote_bytes=total_remote,
            )

        # 3. Allocate Actor StagingPool only on ranks that actually emit direct slots
        t_setup0 = time.monotonic()
        setup_error: str | None = None
        my_bind_contrib: tuple[int, dict[str, Any], dict[str, Any], dict[str, str]] = (self.rank, {}, {}, {})
        try:
            has_local_ipc = any(bool(slot.local_ipc_scatters) for slot in my_slots)
            need_h2d = bool(my_slots) and (not source_is_live_gpu or has_local_ipc)
            need_tx = any(bool(slot.remote_writes) for slot in my_slots)
            pool = self.ensure_pool(need_h2d=need_h2d, need_tx=need_tx)
            pool.clear_live_pack_cache()

            # Connect remote Rollout peers on Actor's NIXL agent
            my_remote_dsts = {pw.dst_rank for slot in my_slots for pw in slot.remote_writes}
            for stale_peer in sorted(set(pool._peer_names) - my_remote_dsts):
                pool.disconnect_peer(stale_peer)
            for dst_rank in sorted(my_remote_dsts):
                pool.connect_peer(dst_rank, my_peer_endpoints[dst_rank])

            # Export 1 fresh CUDA IPC handle + 32B POSIX shm signal ring per same-host Rollout consumer
            self._session_tag = uuid.uuid4().hex[:8]
            for ch in self._local_channels.values():
                ch.close()
            self._local_channels.clear()
            my_local_dsts = sorted({dst_rank for slot in my_slots for dst_rank in slot.local_ipc_scatters})
            my_ipc_exports = (
                {str(dst_rank): pool.export_h2d_ipc() for dst_rank in my_local_dsts}
                if self.device.type == "cuda" and my_local_dsts
                else {}
            )
            my_signal_names: dict[str, str] = {}
            for dst_rank in my_local_dsts:
                shm_name = f"rlxsp2p_{self._session_tag}_{self.rank}_{dst_rank}"
                self._local_channels[dst_rank] = LocalIpcSignalChannel(shm_name, create=True)
                my_signal_names[str(dst_rank)] = shm_name
            my_bind_contrib = (self.rank, pool.endpoint_metadata(), my_ipc_exports, my_signal_names)
        except Exception as exc:
            setup_error = str(exc) or type(exc).__name__

        _raise_if_any_rank_failed(setup_error, self.gloo_group, "Shard P2P local endpoint setup failed")

        all_contribs: list[Any] | None = [None] * self.world_size if self.rank == 0 else None
        if use_dist:
            dist.gather_object(my_bind_contrib, object_gather_list=all_contribs, dst=0, group=self.gloo_group)
        else:
            all_contribs = [my_bind_contrib]

        # 4. Rank 0 exports same-host Rollout rx_buf IPC handles (when relay links exist) and pushes
        # static SlotSchedule + IPC handles + Actor NIXL metadata concurrently to all Rollout engines
        t_bind0 = time.monotonic()
        bind_error: str | None = None
        relay_link_count = 0
        if self.rank == 0:
            try:
                assert all_contribs is not None
                actor_endpoints_meta = {str(r): meta for r, meta, _, _ in all_contribs if meta.get("agent_metadata")}
                ipc_handles_by_dst: dict[str, dict[str, Any]] = {}
                ipc_signal_names_by_dst: dict[str, dict[str, str]] = {}
                for src_r, _, exports, sig_names in all_contribs:
                    for dst_key, handle in exports.items():
                        ipc_handles_by_dst.setdefault(dst_key, {})[str(src_r)] = handle
                    for dst_key, shm_name in sig_names.items():
                        ipc_signal_names_by_dst.setdefault(dst_key, {})[str(src_r)] = shm_name

                # Group rollout ranks by replica_id so each engine only receives & parses its own slots
                ranks_by_replica: dict[int, list[int]] = {}
                replica_by_rank: dict[int, int] = {}
                for ep in rollout_eps:
                    ranks_by_replica.setdefault(ep.replica_id, []).append(ep.rank)
                    replica_by_rank[ep.rank] = ep.replica_id

                # Collect unique same-host relay links (src_rank, relay_rank, follower_rank)
                relay_links: set[tuple[int, int, int]] = set()
                for src_slots in schedule.slots_by_src.values():
                    for s in src_slots:
                        for relay_r, followers in s.relay_followers.items():
                            for f in followers:
                                relay_links.add((s.src_rank, relay_r, f))
                relay_link_count = len(relay_links)

                relay_ipc_handles_by_dst: dict[str, dict[str, Any]] = {}
                relay_in_signals_by_dst: dict[str, list[dict[str, Any]]] = {}
                if relay_links:
                    relay_tag = uuid.uuid4().hex[:6]
                    reqs_by_replica: dict[int, dict[str, list[dict[str, Any]]]] = {}
                    for src_r, relay_r, follower_r in sorted(relay_links):
                        shm_name = f"r{relay_tag}_{src_r}_{relay_r}_{follower_r}"
                        rep_id = replica_by_rank[relay_r]
                        reqs_by_replica.setdefault(rep_id, {}).setdefault(str(relay_r), []).append(
                            {"src_rank": src_r, "follower": follower_r, "shm_name": shm_name}
                        )
                        relay_in_signals_by_dst.setdefault(str(follower_r), []).append(
                            {"src_rank": src_r, "relay_rank": relay_r, "shm_name": shm_name}
                        )

                    export_cmds = [
                        (
                            rollout_engines[rep_id],
                            encode_command("export_relay_ipc", {"relay_requests_by_rank": reqs_by_rank}),
                        )
                        for rep_id, reqs_by_rank in sorted(reqs_by_replica.items())
                    ]
                    export_replies: list[dict[str, Any]] = []
                    if async_rpc_launcher is not None and rpc_waiter is not None:
                        exp_futures: list[Any] = []
                        try:
                            for engine, cmd in export_cmds:
                                exp_futures.append(async_rpc_launcher(engine, cmd))
                        except Exception as exc:
                            bind_error = str(exc) or type(exc).__name__
                            _wait_all_futures(exp_futures, rpc_waiter, parse_replies=False)
                            exp_futures = []
                        if bind_error is None:
                            per_eng, bind_error = _wait_all_futures(exp_futures, rpc_waiter, parse_replies=True)
                            if bind_error is None:
                                for rep_list in per_eng:
                                    export_replies.extend(rep_list)
                    else:
                        for engine, cmd in export_cmds:
                            export_replies.extend(_parse_control_reply(rpc_caller(engine, cmd)))
                    if bind_error is not None:
                        raise RuntimeError(f"export_relay_ipc failed: {bind_error}")
                    for rep in export_replies:
                        relay_r_str = str(rep["rollout_rank"])
                        for follower_str, handle in (rep.get("relay_ipc_exports") or {}).items():
                            relay_ipc_handles_by_dst.setdefault(follower_str, {})[relay_r_str] = handle

                bind_cmds: list[tuple[Any, list[tuple[str, torch.Tensor]]]] = []
                for replica_id, engine in enumerate(rollout_engines):
                    eng_ranks = [str(r) for r in ranks_by_replica.get(replica_id, ())]
                    param_index: dict[str, int] = {}
                    param_table: list[str] = []
                    eng_slots: dict[str, list[dict[str, Any]]] = {}
                    eng_remote_srcs: dict[str, list[int]] = {}
                    eng_needed_actor_keys: set[str] = set()
                    for rk in eng_ranks:
                        rk_int = int(rk)
                        dst_slots = schedule.slots_by_dst.get(rk_int, ())
                        eng_slots[rk] = [
                            serialize_slot_for_dst(s, rk_int, param_index, param_table) for s in dst_slots
                        ]
                        remote_srcs = sorted(
                            {
                                s.src_rank
                                for s in dst_slots
                                if rk_int not in s.relay_sources
                                and (s.remote_scatters.get(rk_int) or s.relay_followers.get(rk_int))
                            }
                        )
                        eng_remote_srcs[rk] = remote_srcs
                        for src_r in remote_srcs:
                            eng_needed_actor_keys.add(str(src_r))
                    eng_actor_endpoints = {
                        k: actor_endpoints_meta[k] for k in sorted(eng_needed_actor_keys) if k in actor_endpoints_meta
                    }
                    eng_ipc = {rk: ipc_handles_by_dst[rk] for rk in eng_ranks if rk in ipc_handles_by_dst}
                    eng_sig = {rk: ipc_signal_names_by_dst[rk] for rk in eng_ranks if rk in ipc_signal_names_by_dst}
                    eng_relay_ipc = {
                        rk: relay_ipc_handles_by_dst[rk] for rk in eng_ranks if rk in relay_ipc_handles_by_dst
                    }
                    eng_relay_sig = {
                        rk: relay_in_signals_by_dst[rk] for rk in eng_ranks if rk in relay_in_signals_by_dst
                    }
                    eng_leaders = {
                        rk: schedule.rank_to_leader[int(rk)] for rk in eng_ranks if int(rk) in schedule.rank_to_leader
                    }
                    bind_cmd = encode_command(
                        "bind_schedule",
                        {
                            "topology_fingerprint": schedule.topology_fingerprint,
                            "actor_endpoints": eng_actor_endpoints,
                            "remote_srcs_by_dst": eng_remote_srcs,
                            "ipc_handles_by_dst": eng_ipc,
                            "ipc_signal_names_by_dst": eng_sig,
                            "relay_ipc_handles_by_dst": eng_relay_ipc,
                            "relay_in_signals_by_dst": eng_relay_sig,
                            "clear_relay_out": not relay_links,
                            "param_table": param_table,
                            "slots_by_dst": eng_slots,
                            "rank_to_leader": eng_leaders,
                        },
                    )
                    bind_cmds.append((engine, bind_cmd))

                if async_rpc_launcher is not None and rpc_waiter is not None:
                    bind_futures: list[Any] = []
                    try:
                        for engine, cmd in bind_cmds:
                            bind_futures.append(async_rpc_launcher(engine, cmd))
                    except Exception as exc:
                        bind_error = str(exc) or type(exc).__name__
                        _wait_all_futures(bind_futures, rpc_waiter)
                        bind_futures = []
                    if bind_error is None:
                        _, bind_error = _wait_all_futures(bind_futures, rpc_waiter, parse_replies=True)
                else:
                    for engine, cmd in bind_cmds:
                        _parse_control_reply(rpc_caller(engine, cmd))
            except Exception as exc:
                bind_error = str(exc) or type(exc).__name__

        _raise_if_any_rank_failed(bind_error, self.gloo_group, "Shard P2P bind_schedule failed")

        self.schedule = schedule
        if self.rank == 0:
            logger.info(
                "Shard P2P bound schedule fp=%s direct=%d fallback=%d local_gib=%.2f remote_gib=%.2f "
                "relay_links=%d (init=%.1fs plan=%.1fs setup=%.1fs bind=%.1fs)",
                schedule.topology_fingerprint[:12],
                len(schedule.direct_logical_params),
                len(schedule.fallback_logical_params),
                schedule.total_local_bytes / 1024**3,
                schedule.total_remote_bytes / 1024**3,
                relay_link_count,
                t_plan0 - t_init0,
                t_setup0 - t_plan0,
                t_bind0 - t_setup0,
                time.monotonic() - t_bind0,
            )
        return schedule

    def sync_direct_weights(
        self,
        *,
        version: int,
        source_tensors: Mapping[str, torch.Tensor],
        rollout_engines: Sequence[Any],
        async_rpc_launcher: Callable[[Any, list[tuple[str, torch.Tensor]]], Any],
        rpc_waiter: Callable[[Sequence[Any]], list[Mapping[str, Any]]],
        timeout_s: float = 120.0,
        verify: bool = False,
    ) -> None:
        """Execute one steady-state weight sync (0 ibv_reg_mr, 0 dynamic GPU
        allocs, 0 NCCL PG reloads)."""
        if self.schedule is None or self.pool is None:
            raise RuntimeError("ColocateShardP2PDriver must call plan_and_bind() before sync_direct_weights()")

        # 1. Rank 0 fires non-blocking `execute_sync` RPC to all Rollout engines concurrently
        futures: list[Any] = []
        launch_error: str | None = None
        if self.rank == 0:
            try:
                exec_cmd = encode_command(
                    "execute_sync", {"version": version, "timeout_s": timeout_s, "verify": verify}
                )
                for engine in rollout_engines:
                    futures.append(async_rpc_launcher(engine, exec_cmd))
            except Exception as exc:
                launch_error = str(exc) or type(exc).__name__
                if futures:
                    _wait_all_futures(futures, rpc_waiter, parse_replies=False)
                    futures = []

        _raise_if_any_rank_failed(launch_error, self.gloo_group, "Shard P2P execute_sync launch failed")

        # 2. All Actor ranks run their non-blocking Ping-Pong sender loop concurrently
        sync_error: str | None = None
        my_slots = self.schedule.slots_by_src.get(self.rank, ())
        if my_slots and self.device.type == "cuda":
            local_channels = self._local_channels

            def send_local_signal(ver: int, slot_id: int, dst_ranks: Sequence[int]) -> None:
                for dst_r in dst_ranks:
                    local_channels[dst_r].signal_ready(ver, slot_id)

            def poll_local_acks() -> list[tuple[int, int, int]]:
                acks: list[tuple[int, int, int]] = []
                for dst_r, ch in local_channels.items():
                    for ver, slot_id in ch.poll_ack():
                        acks.append((dst_r, ver, slot_id))
                return acks

            try:
                run_sender_slots_gpu(
                    self.pool,
                    my_slots,
                    source_tensors,
                    version=version,
                    local_signal_send=send_local_signal if local_channels else None,
                    local_ack_poll=poll_local_acks if local_channels else None,
                    timeout_s=timeout_s,
                )
            except Exception as exc:
                sync_error = str(exc) or type(exc).__name__

        # 3. Wait for every Rollout engine execute_sync RPC individually so sibling refs always drain
        if self.rank == 0 and futures:
            _, wait_err = _wait_all_futures(futures, rpc_waiter, parse_replies=True)
            if wait_err is not None:
                sync_error = f"{sync_error}; {wait_err}" if sync_error else wait_err

        _raise_if_any_rank_failed(sync_error, self.gloo_group, "Shard P2P direct weight sync failed")

    def gather_fallback_params_cpu(
        self,
        local_fallback_tensors: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Gather `<1%` unmapped small fallback parameters purely on CPU via
        Gloo (0 GPU NCCL PGs)."""
        cpu_local = {name: t.detach().to("cpu", non_blocking=False) for name, t in local_fallback_tensors.items()}
        if self.gloo_group is None or not dist.is_initialized() or self.world_size <= 1:
            return cpu_local
        gathered = [None] * self.world_size
        dist.all_gather_object(gathered, cpu_local, group=self.gloo_group)
        merged: dict[str, torch.Tensor] = {}
        for part in gathered:
            for name, tensor in part.items():
                merged.setdefault(name, tensor)
        return merged

    def close(self) -> None:
        for ch in self._local_channels.values():
            ch.close()
        self._local_channels.clear()
        if self.pool is not None:
            self.pool.close()
            self.pool = None
        self.schedule = None
