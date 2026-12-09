# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Colocate Shard P2P driver: preserves native TMS, wakes ZERO Megatron NCCL
groups."""

from __future__ import annotations

import json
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

    def ensure_pool(self, *, need_h2d: bool = True, need_tx: bool = False) -> StagingPool:
        if self.pool is not None:
            return self.pool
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
    ) -> SlotSchedule:
        """Initialize Rollout StagingPools, compute static SlotSchedule, and
        bind once.

        Called on first sync or whenever Rollout topology changes; subsequent
        steps reuse `self.schedule` with zero control-plane re-planning.
        """
        # 1. Gather Actor EndpointIdentities, SourceRegionSpecs, and candidate_specs via Gloo first
        my_actor_ep = EndpointIdentity(
            rank=self.rank,
            hostname=self._actor_identity["hostname"],
            boot_id=self._actor_identity["boot_id"],
            local_rank=self.local_rank,
            gpu_uuid=self._actor_identity.get("gpu_uuid", ""),
        )
        local_specs = dict(candidate_specs) if candidate_specs else {}
        if self.gloo_group is not None and dist.is_initialized():
            gathered = [None] * self.world_size
            dist.all_gather_object(gathered, (my_actor_ep, list(source_regions), local_specs), group=self.gloo_group)
            actor_eps = [item[0] for item in gathered]
            all_source_regions = [reg for item in gathered for reg in item[1]]
            merged_specs: dict[str, Any] = {}
            for item in gathered:
                merged_specs.update(item[2])
        else:
            actor_eps = [my_actor_ep]
            all_source_regions = list(source_regions)
            merged_specs = local_specs

        # 2. Rank 0 queries all Rollout engines for fixed endpoint metadata & target regions
        rollout_replies: list[dict[str, Any]] = []
        init_error: str | None = None
        if self.rank == 0:
            try:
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

        broadcast_box = [rollout_replies]
        if self.gloo_group is not None and dist.is_initialized():
            dist.broadcast_object_list(broadcast_box, src=0, group=self.gloo_group)
        rollout_replies = broadcast_box[0]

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
        schedule = build_slot_schedule(
            actor_eps,
            rollout_eps,
            all_source_regions,
            target_regions,
            slot_bytes=self.slot_bytes,
            all_logical_params=all_logical_params,
            enable_replica_allgather=enable_replica_allgather,
        )

        # 3. Allocate Actor StagingPool only on ranks that actually emit direct slots
        setup_error: str | None = None
        my_bind_contrib: tuple[int, dict[str, Any], dict[str, Any], dict[str, str]] = (self.rank, {}, {}, {})
        try:
            my_slots = schedule.slots_by_src.get(self.rank, ())
            need_h2d = bool(my_slots)
            need_tx = any(bool(slot.remote_writes) for slot in my_slots)
            pool = self.ensure_pool(need_h2d=need_h2d, need_tx=need_tx)

            # Connect remote Rollout peers on Actor's NIXL agent
            reply_by_rank = {int(r["rollout_rank"]): r for r in rollout_replies}
            my_remote_dsts = {pw.dst_rank for slot in my_slots for pw in slot.remote_writes}
            for stale_peer in sorted(set(pool._peer_names) - my_remote_dsts):
                pool.disconnect_peer(stale_peer)
            for dst_rank in sorted(my_remote_dsts):
                pool.connect_peer(dst_rank, reply_by_rank[dst_rank]["endpoint"])

            # Export 1 fresh CUDA IPC handle + 16B POSIX shm signal ring per same-host Rollout consumer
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

        if self.gloo_group is not None and dist.is_initialized():
            all_contribs = [None] * self.world_size
            dist.all_gather_object(all_contribs, my_bind_contrib, group=self.gloo_group)
        else:
            all_contribs = [my_bind_contrib]

        # 4. Rank 0 pushes static SlotSchedule + IPC handles + Actor NIXL metadata ONCE to each Rollout engine
        bind_error: str | None = None
        if self.rank == 0:
            try:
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
                for ep in rollout_eps:
                    ranks_by_replica.setdefault(ep.replica_id, []).append(ep.rank)

                for replica_id, engine in enumerate(rollout_engines):
                    eng_ranks = [str(r) for r in ranks_by_replica.get(replica_id, ())]
                    param_index: dict[str, int] = {}
                    param_table: list[str] = []
                    eng_slots = {
                        rk: [
                            serialize_slot_for_dst(s, int(rk), param_index, param_table)
                            for s in schedule.slots_by_dst.get(int(rk), ())
                        ]
                        for rk in eng_ranks
                    }
                    eng_ipc = {rk: ipc_handles_by_dst[rk] for rk in eng_ranks if rk in ipc_handles_by_dst}
                    eng_sig = {rk: ipc_signal_names_by_dst[rk] for rk in eng_ranks if rk in ipc_signal_names_by_dst}
                    eng_leaders = {
                        rk: schedule.rank_to_leader[int(rk)] for rk in eng_ranks if int(rk) in schedule.rank_to_leader
                    }
                    bind_cmd = encode_command(
                        "bind_schedule",
                        {
                            "topology_fingerprint": schedule.topology_fingerprint,
                            "actor_endpoints": actor_endpoints_meta,
                            "ipc_handles_by_dst": eng_ipc,
                            "ipc_signal_names_by_dst": eng_sig,
                            "param_table": param_table,
                            "slots_by_dst": eng_slots,
                            "rank_to_leader": eng_leaders,
                        },
                    )
                    _parse_control_reply(rpc_caller(engine, bind_cmd))
            except Exception as exc:
                bind_error = str(exc) or type(exc).__name__

        _raise_if_any_rank_failed(bind_error, self.gloo_group, "Shard P2P bind_schedule failed")

        self.schedule = schedule
        logger.info(
            "Shard P2P bound schedule fp=%s direct=%d fallback=%d local_gib=%.2f remote_gib=%.2f",
            schedule.topology_fingerprint[:12],
            len(schedule.direct_logical_params),
            len(schedule.fallback_logical_params),
            schedule.total_local_bytes / 1024**3,
            schedule.total_remote_bytes / 1024**3,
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
