# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Colocate Shard P2P driver: preserves native TMS, wakes ZERO Megatron NCCL
groups."""

from __future__ import annotations

import base64
import json
import os
import time
import uuid
import zlib
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch
import torch.distributed as dist

from relax.backends.sglang.shard_p2p_loader import (
    compare_weight_fingerprints,
    deserialize_target_regions,
    encode_command,
    encode_src_dst_scatters_binary,
    pack_rank_dst_chunks,
    unpack_rank_dst_chunks,
)
from relax.utils.logging_utils import get_logger

from .common import endpoint_identity_dict
from .schedule import (
    DEFAULT_SLOT_BYTES,
    SlotSchedule,
    SourceRegionSpec,
    TargetRegionSpec,
    pack_source_slots,
    plan_global_writes,
)
from .staging import (
    ABORT_SLOT_ID,
    LocalIpcSignalChannel,
    StagingPool,
    make_shm_name,
    pack_notif,
    reap_dead_pid_shm_files,
    run_sender_slots_gpu,
)
from .topology import EndpointIdentity


logger = get_logger(__name__)


class ShardP2PRpcTimeoutError(TimeoutError):
    """Raised uniformly across Actor ranks when a Rollout control RPC times out
    and engine completion cannot be confirmed."""


_TIMEOUT_ERR_PREFIX = "[SHARD_P2P_RPC_TIMEOUT] "


def _is_timeout_exception(exc: BaseException) -> bool:
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, TimeoutError) or "timeout" in type(cur).__name__.lower():
            return True
        cur = getattr(cur, "cause", None) or cur.__cause__ or cur.__context__
    return False


def _format_rpc_error(exc: BaseException) -> str:
    msg = str(exc) or type(exc).__name__
    if msg.startswith(_TIMEOUT_ERR_PREFIX):
        return msg
    return f"{_TIMEOUT_ERR_PREFIX}{msg}" if _is_timeout_exception(exc) else msg


def _raise_if_any_rank_failed(error: str | None, group: Any, context: str) -> None:
    """Propagate a local failure across all Actor ranks so no peer hangs at a
    collective barrier."""
    if group is None or not dist.is_initialized():
        if error is not None:
            if error.startswith(_TIMEOUT_ERR_PREFIX):
                raise ShardP2PRpcTimeoutError(f"{context}: {error[len(_TIMEOUT_ERR_PREFIX) :]}")
            raise RuntimeError(f"{context}: {error}")
        return
    gathered: list[str | None] = [None] * dist.get_world_size(group=group)
    dist.all_gather_object(gathered, error, group=group)
    is_timeout = any(msg is not None and msg.startswith(_TIMEOUT_ERR_PREFIX) for msg in gathered)
    failures = [
        f"rank {rank}: {msg[len(_TIMEOUT_ERR_PREFIX) :] if msg.startswith(_TIMEOUT_ERR_PREFIX) else msg}"
        for rank, msg in enumerate(gathered)
        if msg is not None
    ]
    if failures:
        exc_cls = ShardP2PRpcTimeoutError if is_timeout else RuntimeError
        raise exc_cls(f"{context}: {'; '.join(failures)}")


def _sync_wave_barrier(error: str | None, group: Any) -> bool:
    """Synchronize all Actor ranks between grouped RX waves and return True if
    any rank hit an error (so callers can abort remaining waves cleanly)."""
    if group is None or not dist.is_initialized():
        return error is not None
    flag = torch.tensor([1 if error is not None else 0], dtype=torch.int32, device="cpu")
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group)
    return bool(flag.item())


def _bounded_ray_wait(
    futures: Sequence[Any],
    timeout_s: float | None,
    *,
    context: str,
) -> tuple[list[Any], str | None]:
    """Enforce bounded waiting on Ray ObjectRefs without silently falling back
    to unbounded `ray.get()` if `ray.wait()` itself fails."""
    pending = list(futures)
    if timeout_s is None or not pending:
        return pending, None
    try:
        import ray
    except Exception:
        return pending, None
    if not all(isinstance(fut, ray.ObjectRef) for fut in pending):
        return pending, None
    try:
        ready, timed_out = ray.wait(pending, num_returns=len(pending), timeout=max(0.0, float(timeout_s)))
    except Exception as exc:
        return [], f"{_TIMEOUT_ERR_PREFIX}{context} ray.wait failed ({type(exc).__name__}: {exc})"
    err: str | None = None
    if timed_out:
        err = (
            f"{_TIMEOUT_ERR_PREFIX}Timed out waiting for {len(timed_out)}/{len(futures)} "
            f"{context} after {timeout_s:.1f}s"
        )
    return list(ready), err


def _wait_all_futures(
    futures: Sequence[Any],
    rpc_waiter: Callable[[Sequence[Any]], list[Mapping[str, Any]]],
    *,
    parse_replies: bool = True,
    timeout_s: float | None = None,
) -> tuple[list[list[dict[str, Any]]], str | None]:
    """Await every submitted future individually so one failure never leaves
    sibling receivers un-awaited, preserving the first error and enforcing an
    optional bounded deadline for Ray ObjectRefs."""
    pending, first_error = _bounded_ray_wait(futures, timeout_s, context="Shard P2P control RPC(s)")
    replies: list[list[dict[str, Any]]] = []
    for fut in pending:
        try:
            res = rpc_waiter([fut])
            if parse_replies:
                for item in res:
                    replies.append(_parse_control_reply(item))
        except Exception as exc:
            err = _format_rpc_error(exc)
            if first_error is None or (
                err.startswith(_TIMEOUT_ERR_PREFIX) and not first_error.startswith(_TIMEOUT_ERR_PREFIX)
            ):
                first_error = err
    return replies, first_error


def _dispatch_control_rpcs(
    cmds: Sequence[tuple[Any, list[tuple[str, torch.Tensor]]]],
    *,
    rpc_caller: Callable[[Any, list[tuple[str, torch.Tensor]]], Mapping[str, Any]],
    async_rpc_launcher: Callable[[Any, list[tuple[str, torch.Tensor]]], Any] | None,
    rpc_waiter: Callable[[Sequence[Any]], list[Mapping[str, Any]]] | None,
    timeout_s: float | None = 300.0,
) -> tuple[list[list[dict[str, Any]]], str | None]:
    """Dispatch `(engine, cmd)` control RPCs concurrently (draining partial
    futures on launch error) or sequentially when no async launcher is
    supplied."""
    if async_rpc_launcher is not None and rpc_waiter is not None:
        futures: list[Any] = []
        try:
            for engine, cmd in cmds:
                futures.append(async_rpc_launcher(engine, cmd))
        except Exception as exc:
            _, drain_err = _wait_all_futures(
                futures, rpc_waiter, parse_replies=False, timeout_s=min(15.0, timeout_s or 15.0)
            )
            err = _format_rpc_error(exc)
            if (
                drain_err is not None
                and drain_err.startswith(_TIMEOUT_ERR_PREFIX)
                and not err.startswith(_TIMEOUT_ERR_PREFIX)
            ):
                err = f"{_TIMEOUT_ERR_PREFIX}{err}; {drain_err[len(_TIMEOUT_ERR_PREFIX) :]}"
            return [], err
        return _wait_all_futures(futures, rpc_waiter, parse_replies=True, timeout_s=timeout_s)
    try:
        return [_parse_control_reply(rpc_caller(engine, cmd)) for engine, cmd in cmds], None
    except Exception as exc:
        return [], _format_rpc_error(exc)


def retire_rollout_engines(
    engines: Sequence[Any],
    rpc_launcher: Callable[[Any, list[tuple[str, torch.Tensor]]], Any],
    rpc_waiter: Callable[[Sequence[Any]], Any],
    *,
    timeout_s: float = 15.0,
    expected_worker_counts: Sequence[int] | None = None,
) -> bool:
    """Bounded-timeout `retire` fan-out releasing Rollout `rx_buf`/SHM before
    native fallback.

    Returns ``True`` only when every engine was launched, returned before
    ``timeout_s``, and every worker explicitly acknowledged ``retired=True``
    (matching ``expected_worker_counts`` when supplied); returns ``False``
    otherwise (never raises).
    """
    if not engines:
        return True
    retire_cmd = encode_command("retire")
    refs: list[tuple[Any, int | None]] = []
    all_ok = True
    for idx, eng in enumerate(engines):
        exp_cnt = int(expected_worker_counts[idx]) if expected_worker_counts is not None else None
        try:
            refs.append((rpc_launcher(eng, retire_cmd), exp_cnt))
        except Exception:
            all_ok = False
    if not refs:
        return False
    raw_refs = [r for r, _ in refs]
    exp_by_id = {id(r): exp_cnt for r, exp_cnt in refs}
    ready_refs, wait_err = _bounded_ray_wait(raw_refs, timeout_s, context="Shard P2P retire RPC(s)")
    if wait_err is not None:
        all_ok = False
        logger.warning("%s; abandoning hung refs", wait_err[len(_TIMEOUT_ERR_PREFIX) :])
    for ref in ready_refs:
        try:
            res = rpc_waiter([ref])
            if not isinstance(res, Sequence) or not res:
                all_ok = False
                continue
            replies = _parse_control_reply(res[0])
            exp_cnt = exp_by_id.get(id(ref))
            if not replies or (exp_cnt is not None and len(replies) != exp_cnt):
                all_ok = False
                continue
            if not all(isinstance(rep, Mapping) and rep.get("retired") is True for rep in replies):
                all_ok = False
        except Exception:
            all_ok = False
    return all_ok


def validate_shard_p2p_server_infos(
    infos: Sequence[Mapping[str, Any]],
    *,
    require_loader: bool = True,
) -> str | None:
    """Validate live SGLang receiver server_info dicts uniformly across
    Colocate and Fully Async / Hybrid admission checks."""
    from relax.backends.sglang.shard_p2p_loader import SHARD_P2P_LOADER

    spec_algos = sorted(
        {
            str(cfg.get("speculative_algorithm") or cfg.get("speculative_draft_model_path"))
            for cfg in infos
            if cfg.get("speculative_algorithm") is not None or cfg.get("speculative_draft_model_path") is not None
        }
    )
    if spec_algos:
        return f"speculative decoding active on receiver ({', '.join(spec_algos)})"
    non_cuda = sorted({str(cfg.get("device")) for cfg in infos if cfg.get("device") not in (None, "cuda")})
    if non_cuda:
        return f"non-CUDA receiver device ({', '.join(non_cuda)})"
    dp_pp = sorted(
        {
            max(int(cfg.get("pp_size") or 1), int(cfg.get("pipeline_parallel_size") or 1))
            for cfg in infos
            if bool(cfg.get("enable_dp_attention", False))
            and max(int(cfg.get("pp_size") or 1), int(cfg.get("pipeline_parallel_size") or 1)) > 1
        }
    )
    if dp_pp:
        return f"DP attention with pipeline parallelism active on receiver (pp_size={', '.join(map(str, dp_pp))})"
    if any(
        (require_loader or "custom_weight_loader" in cfg)
        and SHARD_P2P_LOADER not in (cfg.get("custom_weight_loader") or ())
        for cfg in infos
    ):
        return f"receiver missing {SHARD_P2P_LOADER} in custom_weight_loader"
    return None


def handle_plan_and_bind_failure(
    exc: Exception,
    *,
    engines: Sequence[Any],
    gpu_counts: Sequence[int],
    rpc_launcher: Callable[[Any, list[tuple[str, torch.Tensor]]], Any],
    rpc_waiter: Callable[[Sequence[Any]], Any],
    rank: int,
    gloo_group: Any,
    label: str,
) -> None:
    """Coordinate `plan_and_bind` failure across all Actor ranks: fail hard on
    RPC timeout or unconfirmed Rollout retire; return cleanly only when every
    engine confirmed retire so caller may fall back to native sync."""
    if isinstance(exc, ShardP2PRpcTimeoutError):
        if rank == 0:
            logger.error(
                "[%s] plan_and_bind timed out (%s); aborting instead of falling back onto potentially hung engines",
                label,
                exc,
            )
        raise exc
    retired_ok = True
    if rank == 0:
        logger.warning(
            "[%s] plan_and_bind failed (%s); retiring Rollout Shard P2P state before native fallback",
            label,
            exc,
        )
        retired_ok = retire_rollout_engines(
            engines,
            rpc_launcher,
            rpc_waiter,
            timeout_s=15.0,
            expected_worker_counts=gpu_counts if len(gpu_counts) == len(engines) else None,
        )
    if dist.is_initialized() and gloo_group is not None:
        retire_box = [retired_ok]
        dist.broadcast_object_list(retire_box, src=0, group=gloo_group)
        retired_ok = bool(retire_box[0])
    if not retired_ok:
        raise RuntimeError(
            f"[{label}] plan_and_bind failed ({exc}) and Rollout retire did not confirm on all engines"
        ) from exc


def maybe_preload_frozen_ple(
    *,
    args: Any,
    run_consistency_audit: bool,
    param_filter: Any,
    consumers: Sequence[str],
    local_weights_fn: Callable[[], Iterable[tuple[str, torch.Tensor]]],
    parallel_coords: tuple[int, ...] | None,
    engines: Sequence[Any],
    gpu_counts: Sequence[int],
    rpc_launcher: Callable[[Any, list[tuple[str, torch.Tensor]]], Any],
    rpc_waiter: Callable[[Sequence[Any]], list[Mapping[str, Any]]],
    rank: int,
    gloo_group: Any,
    bridge_converter: Any = None,
    label: str = "Shard P2P",
) -> frozenset[str]:
    """Shared Colocate/Async orchestration for verified full-table frozen PLE
    HF preload (lazily enumerating local weights only when bootstrap is
    globally needed)."""
    if (
        run_consistency_audit
        or param_filter is None
        or not bool(getattr(param_filter, "patterns", ()))
        or not callable(getattr(param_filter, "needs_bootstrap", None))
        or getattr(args, "use_megatron_fsdp", False)
    ):
        return frozenset()

    from relax.backends.megatron.weight_update.qwen_ple_filter import try_preload_frozen_ple_on_rollout

    ple_timeout_s = float(os.environ.get("RELAX_SHARD_P2P_PLE_LOAD_TIMEOUT_S", "600"))

    def _call_ple_control_all(cmd: list[tuple[str, torch.Tensor]], context: str) -> list[list[dict[str, Any]]]:
        return dispatch_control_all(
            engines,
            cmd,
            rank=rank,
            gloo_group=gloo_group,
            rpc_launcher=rpc_launcher,
            rpc_waiter=rpc_waiter,
            context=context,
            timeout_s=ple_timeout_s,
        )

    coords = parallel_coords or (0, 0, 0, 0, 1, 0, 1, 0)
    rollout_tp_size = getattr(args, "sglang_tp_size", None) or getattr(args, "rollout_num_gpus_per_engine", None)
    preloaded_names: set[str] = set()
    if try_preload_frozen_ple_on_rollout(
        param_filter=param_filter,
        consumers=consumers,
        hf_checkpoint=getattr(args, "hf_checkpoint", None),
        local_weights=local_weights_fn,
        tp_rank=coords[3],
        tp_size=coords[4],
        rank=rank,
        gloo_group=gloo_group,
        dispatch_control=_call_ple_control_all,
        bridge_converter=bridge_converter,
        rollout_tp_size=rollout_tp_size,
        expected_engine_gpu_counts=gpu_counts if len(gpu_counts) == len(engines) else None,
        out_preloaded_names=preloaded_names,
        label=label,
    ):
        return frozenset(preloaded_names)
    return frozenset()


def _parse_control_reply(response: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not response or response.get("success") is not True:
        raise RuntimeError(f"SGLang Shard P2P control call failed: {response}")
    message = str(response.get("message", "")).strip()
    if not message.startswith("{"):
        return []
    decoder = json.JSONDecoder()
    decoded, _ = decoder.raw_decode(message)
    return list(decoded.get("replies", []))


def dispatch_control_all(
    engines: Sequence[Any],
    cmd: list[tuple[str, torch.Tensor]],
    *,
    rank: int,
    gloo_group: Any,
    rpc_launcher: Callable[[Any, list[tuple[str, torch.Tensor]]], Any],
    rpc_waiter: Callable[[Sequence[Any]], list[Mapping[str, Any]]],
    context: str,
    timeout_s: float | None = 300.0,
) -> list[list[dict[str, Any]]]:
    replies: list[list[dict[str, Any]]] = []
    ctrl_err: str | None = None
    if rank == 0:
        replies, ctrl_err = _dispatch_control_rpcs(
            [(eng, cmd) for eng in engines],
            rpc_caller=lambda eng, payload: rpc_waiter([rpc_launcher(eng, payload)])[0],
            async_rpc_launcher=rpc_launcher,
            rpc_waiter=rpc_waiter,
            timeout_s=timeout_s,
        )
    _raise_if_any_rank_failed(ctrl_err, gloo_group, context)
    return replies


def verify_consistency_fingerprints(
    native_fps: Sequence[Sequence[Mapping[str, Any]]],
    p2p_fps: Sequence[Sequence[Mapping[str, Any]]],
    *,
    rank: int,
    gloo_group: Any,
    label: str,
    audit_start_t: float,
) -> None:
    audit_err: str | None = None
    if rank == 0:
        try:
            checked, mismatches = compare_weight_fingerprints(native_fps, p2p_fps)
            if mismatches:
                audit_err = f"checked={checked} mismatches={len(mismatches)} sample={mismatches[:25]}"
                logger.error("[%s] consistency_check FAILED: %s", label, audit_err)
            else:
                logger.info(
                    "[%s] consistency_check PASSED: checked=%d mismatches=0 direct_triton_verify=PASS audit_s=%.2f",
                    label,
                    checked,
                    time.monotonic() - audit_start_t,
                )
        except Exception as exc:
            audit_err = str(exc) or type(exc).__name__
    _raise_if_any_rank_failed(audit_err, gloo_group, f"{label} weight consistency check failed")


class ColocateShardP2PDriver:
    """Actor-side Colocate / Async driver for Shard P2P.

    Hard invariants:
    1. Native TMS stays 100% enabled on both Actor and Rollout.
    2. `process_groups_for_update` is empty `()` so Actor skips `reload_process_groups()`
       and `destroy_process_groups()` during weight sync (0 Megatron NCCL groups woken).
    3. StagingPool (`2 x slot_bytes`) + `static_meta` are allocated ONCE inside
       `TMS.disable()` and reused across all steps with 0 per-step `ibv_reg_mr`.
       Rollout `rx_buf` + NIXL agents are allocated lazily ONLY on ranks that
       actually receive cross-host RDMA (saving 256 MiB/GPU on single-node ranks
       and multi-node relay followers).
    4. Reads directly from `weights_backuper.get("actor")` (flat pinned CPU tensors)
       or live GPU tensors (async mode) after Actor has released GPU weights.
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
        self._actor_identity = endpoint_identity_dict(self.device)
        self._local_channels: dict[int, LocalIpcSignalChannel] = {}
        self._session_tag = ""

    @property
    def process_groups_for_update(self) -> tuple:
        """Empty tuple tells `actor.py` to wake ZERO Megatron NCCL process
        groups."""
        return ()

    def ensure_pool(self, *, need_h2d: bool, need_tx: bool) -> StagingPool:
        if self.pool is not None:
            has_h2d = self.pool.h2d_buf is not None
            has_tx = bool(self.pool.tx_bufs)
            if not self.pool.tainted and (not need_h2d or has_h2d) and (not need_tx or has_tx):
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
        min_lane_bytes: int | None = None,
        async_rpc_launcher: Callable[[Any, list[tuple[str, torch.Tensor]]], Any] | None = None,
        rpc_waiter: Callable[[Sequence[Any]], list[Mapping[str, Any]]] | None = None,
        engine_gpu_counts: Sequence[int] | None = None,
        source_is_live_gpu: bool = False,
        replica_total_bytes: int | None = None,
    ) -> SlotSchedule:
        """Initialize Rollout endpoints lazily, compute two-stage static
        SlotSchedule, and bind once.

        Called on first sync or whenever Rollout topology changes; subsequent
        steps reuse `self.schedule` with zero control-plane re-planning.
        """
        if enable_replica_allgather:
            raise NotImplementedError("enable_replica_allgather is not implemented on the Shard P2P receiver")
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

        # 2. Rank 0 queries all Rollout engines concurrently for target regions & identities
        #    (`allocate_rx=False` defers 256 MiB rx_buf + NIXL agent allocation until Phase 1
        #    proves which Rollout ranks actually receive cross-host RDMA writes).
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
                    assert engine_gpu_counts is not None
                    init_cmds: list[tuple[Any, list[tuple[str, torch.Tensor]]]] = []
                    base_rank = 0
                    for replica_id, (engine, eng_gpus) in enumerate(
                        zip(rollout_engines, engine_gpu_counts, strict=True)
                    ):
                        init_cmds.append(
                            (
                                engine,
                                encode_command(
                                    "init_endpoint",
                                    {
                                        "slot_bytes": self.slot_bytes,
                                        "allocate_rx": False,
                                        "base_rollout_rank": base_rank,
                                        "replica_id": replica_id,
                                        "candidate_specs": merged_specs,
                                    },
                                ),
                            )
                        )
                        base_rank += int(eng_gpus)
                    per_engine_replies, init_error = _dispatch_control_rpcs(
                        init_cmds,
                        rpc_caller=rpc_caller,
                        async_rpc_launcher=async_rpc_launcher,
                        rpc_waiter=rpc_waiter,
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
                                "allocate_rx": False,
                                "base_rollout_rank": base_rank,
                                "replica_id": replica_id,
                                "candidate_specs": merged_specs,
                            },
                        )
                        replies = _parse_control_reply(rpc_caller(engine, payload))
                        rollout_replies.extend(replies)
                        base_rank += len(replies)
            except Exception as exc:
                init_error = _format_rpc_error(exc)

        _raise_if_any_rank_failed(init_error, self.gloo_group, "Shard P2P init_endpoint failed")

        # 2.5 Phase 1 (rank 0): deduplicated geometry matching, coverage proof, host-dedup relay
        #     election, adaptive/grouped wave planning, and fused lazy rx_buf + relay IPC prep.
        t_plan0 = time.monotonic()
        t_prep0 = t_plan0
        plan_error: str | None = None
        rollout_eps: list[EndpointIdentity] = []
        scatter_payloads: list[tuple[Any, ...]] | None = None
        common_meta: list[Any] = [None]
        relay_link_count = 0
        active_relay_leaders: set[int] = set()
        relay_ipc_handles_by_dst: dict[str, dict[str, Any]] = {}
        relay_in_signals_by_dst: dict[str, list[dict[str, Any]]] = {}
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
                builder = target_builder if target_builder is not None else deserialize_target_regions
                target_regions = builder(rollout_replies)
                rejected_logical_params = frozenset(
                    lp for r in rollout_replies for lp in (r.get("rejected_logical_params") or ())
                )
                eff_replica_total_bytes: int | None = (
                    int(replica_total_bytes) if replica_total_bytes is not None and replica_total_bytes > 0 else None
                )
                if eff_replica_total_bytes is None:
                    rep0_id = min((ep.replica_id for ep in rollout_eps), default=0)
                    rep0_param_bytes = sum(
                        int(p_meta.get("nbytes", 0))
                        for r in rollout_replies
                        if int(r.get("replica_id", 0)) == rep0_id
                        for p_meta in (r.get("params") or {}).values()
                    )
                    eff_replica_total_bytes = rep0_param_bytes if rep0_param_bytes > 0 else None
                if enable_host_ipc_relay is None:
                    env_relay = os.environ.get("RELAX_SHARD_P2P_HOST_IPC_RELAY")
                    if env_relay is not None and env_relay.strip() != "":
                        use_host_relay = env_relay.strip().lower() not in ("0", "false", "no", "off")
                    else:
                        use_host_relay = self.device.type == "cuda"
                else:
                    use_host_relay = enable_host_ipc_relay
                global_plan = plan_global_writes(
                    actor_eps,
                    rollout_eps,
                    all_source_regions,
                    target_regions,
                    slot_bytes=self.slot_bytes,
                    all_logical_params=sorted(set(all_logical_params) | set(merged_specs.keys())),
                    enable_replica_allgather=enable_replica_allgather,
                    enable_host_ipc_relay=use_host_relay,
                    rejected_logical_params=rejected_logical_params,
                    min_lane_bytes=min_lane_bytes,
                    replica_total_bytes=eff_replica_total_bytes,
                    source_is_live_gpu=source_is_live_gpu,
                )

                reply_endpoint_by_rank = {int(r["rollout_rank"]): r["endpoint"] for r in rollout_replies}
                replica_by_rank = {ep.rank: ep.replica_id for ep in rollout_eps}

                # Lazily allocate rx_buf + NIXL agent ONLY on Rollout ranks that receive cross-host RDMA,
                # fused with multiplexed per-(relay, follower) SHM + relay leader CUDA-IPC export in one
                # parallel RPC round-trip (0 RPCs on single-node; <= local_gpus-1 SHM files/GPU at any scale!).
                t_prep0 = time.monotonic()
                remote_rx_ranks = {relay_r for lanes in global_plan.peer_rx_lanes_by_src.values() for relay_r in lanes}
                ranks_needing_rx = {
                    r
                    for r in remote_rx_ranks
                    if len(reply_endpoint_by_rank[r].get("rx_ptrs") or ()) < 2
                    or (self.device.type == "cuda" and not reply_endpoint_by_rank[r].get("agent_metadata"))
                }
                relay_links = global_plan.relay_links
                relay_link_count = len(relay_links)
                reqs_by_replica: dict[int, dict[str, list[dict[str, Any]]]] = {}
                relay_srcs_by_pair: dict[tuple[int, int], list[int]] = defaultdict(list)
                if relay_links:
                    relay_tag = uuid.uuid4().hex[:6]
                    for src_r, relay_r, follower_r in relay_links:
                        relay_srcs_by_pair[(relay_r, follower_r)].append(src_r)
                    for (relay_r, follower_r), srcs in sorted(relay_srcs_by_pair.items()):
                        sorted_srcs = sorted(set(srcs))
                        rep_id = replica_by_rank[relay_r]
                        active_relay_leaders.add(relay_r)
                        reqs_by_replica.setdefault(rep_id, {}).setdefault(str(relay_r), []).append(
                            {"follower": follower_r, "src_ranks": sorted_srcs, "relay_tag": relay_tag}
                        )

                engines_to_prepare = sorted({replica_by_rank[r] for r in ranks_needing_rx} | set(reqs_by_replica))
                if engines_to_prepare:
                    prep_cmds: list[tuple[Any, list[tuple[str, torch.Tensor]]]] = []
                    for rep_id in engines_to_prepare:
                        payload: dict[str, Any] = {
                            "ensure_rx_ranks": sorted(r for r in ranks_needing_rx if replica_by_rank[r] == rep_id),
                        }
                        if rep_id in reqs_by_replica:
                            payload["relay_requests_by_rank"] = reqs_by_replica[rep_id]
                        prep_cmds.append((rollout_engines[rep_id], encode_command("prepare_rx_and_relay", payload)))

                    per_eng, prep_err = _dispatch_control_rpcs(
                        prep_cmds,
                        rpc_caller=rpc_caller,
                        async_rpc_launcher=async_rpc_launcher,
                        rpc_waiter=rpc_waiter,
                    )
                    if prep_err is not None:
                        if prep_err.startswith(_TIMEOUT_ERR_PREFIX):
                            raise ShardP2PRpcTimeoutError(
                                f"prepare_rx_and_relay failed: {prep_err[len(_TIMEOUT_ERR_PREFIX) :]}"
                            )
                        raise RuntimeError(f"prepare_rx_and_relay failed: {prep_err}")
                    prep_replies = [rep for rep_list in per_eng for rep in rep_list]
                    for rep in prep_replies:
                        rk_int = int(rep["rollout_rank"])
                        if "endpoint" in rep:
                            reply_endpoint_by_rank[rk_int] = rep["endpoint"]
                        relay_r_str = str(rk_int)
                        for follower_str, handle in (rep.get("relay_ipc_exports") or {}).items():
                            relay_ipc_handles_by_dst.setdefault(follower_str, {})[relay_r_str] = handle
                        for follower_str, shm_name in (rep.get("relay_shm_names") or {}).items():
                            follower_r = int(follower_str)
                            sorted_srcs = sorted(set(relay_srcs_by_pair[(rk_int, follower_r)]))
                            relay_in_signals_by_dst.setdefault(follower_str, []).append(
                                {"relay_rank": rk_int, "src_ranks": sorted_srcs, "shm_name": str(shm_name)}
                            )

                scatter_payloads = []
                for src_r in range(self.world_size):
                    src_ptab, writes_z, rx_lanes, d2r, rwave, porder = global_plan.encode_src_payload(src_r)
                    r_eps = {dst_r: reply_endpoint_by_rank[dst_r] for dst_r in sorted(rx_lanes)}
                    scatter_payloads.append((src_ptab, writes_z, rx_lanes, d2r, rwave, porder, r_eps))
                common_meta[0] = (
                    global_plan.topology_fingerprint,
                    global_plan.direct_logical_params,
                    global_plan.fallback_logical_params,
                    global_plan.dst_param_table,
                    global_plan.quant_table,
                    global_plan.host_allgather_groups,
                    global_plan.rank_to_leader,
                    global_plan.num_waves,
                    global_plan.direct_replica_bytes,
                    global_plan.total_replica_bytes,
                )
                del global_plan
            except Exception as exc:
                plan_error = _format_rpc_error(exc)

        _raise_if_any_rank_failed(plan_error, self.gloo_group, "Shard P2P schedule planning failed")

        if use_dist:
            dist.broadcast_object_list(common_meta, src=0, group=self.gloo_group)
            my_scatter_box: list[Any] = [None]
            dist.scatter_object_list(
                my_scatter_box, scatter_payloads if self.rank == 0 else None, src=0, group=self.gloo_group
            )
            my_payload = my_scatter_box[0]
        else:
            assert scatter_payloads is not None
            my_payload = scatter_payloads[0]
        scatter_payloads = None
        (
            my_src_param_table,
            my_writes_z,
            my_peer_rx_lane,
            my_dst_to_relay,
            my_relay_wave,
            my_peer_order,
            my_peer_endpoints,
        ) = my_payload

        (
            fp,
            direct_logical,
            fallback_logical,
            dst_param_table,
            quant_table,
            ag_groups,
            rank_to_leader,
            num_waves,
            direct_replica_bytes,
            total_replica_bytes,
        ) = common_meta[0]

        # 3. Phase 2 + Local setup (parallel across ALL Actor ranks):
        #    lane-aware + host-dedup bin-pack my_slots, setup NIXL/IPC, and binary-encode receiver slices.
        t_setup0 = time.monotonic()
        setup_error: str | None = None
        my_slots: tuple[Any, ...] = ()
        my_local_bytes = 0
        my_remote_bytes = 0
        my_bind_contrib: tuple[Any, ...] = (self.rank, {}, {}, {}, b"", (), 0, 0)
        try:
            my_slots, my_local_bytes, my_remote_bytes = pack_source_slots(
                self.rank,
                slot_bytes=self.slot_bytes,
                src_param_table=my_src_param_table,
                dst_param_table=dst_param_table,
                quant_table=quant_table,
                writes_data=my_writes_z,
                peer_rx_lane=my_peer_rx_lane,
                dst_to_relay=my_dst_to_relay,
                relay_wave=my_relay_wave,
                peer_order=my_peer_order,
            )
            has_local_ipc = any(bool(slot.local_ipc_scatters) for slot in my_slots)
            need_h2d = bool(my_slots) and (not source_is_live_gpu or has_local_ipc)
            need_tx = any(bool(slot.remote_writes) for slot in my_slots)
            pool = self.ensure_pool(need_h2d=need_h2d, need_tx=need_tx)
            pool.clear_live_pack_cache()

            # Connect remote Rollout peers (direct receivers / relay leaders only) safely across failover rank shifts
            my_remote_dsts_set = {pw.dst_rank for slot in my_slots for pw in slot.remote_writes}
            my_remote_dsts = tuple(sorted(my_remote_dsts_set))
            pool.sync_peers({dst_rank: my_peer_endpoints[dst_rank] for dst_rank in my_remote_dsts})

            # Export 1 fresh CUDA IPC handle + 32B POSIX shm signal ring per same-host Rollout consumer
            self._session_tag = uuid.uuid4().hex[:6]
            for ch in self._local_channels.values():
                ch.close()
            self._local_channels.clear()
            my_local_dsts = sorted({dst_rank for slot in my_slots for dst_rank in slot.local_ipc_scatters})
            my_ipc_exports = (
                {str(dst_rank): pool.export_h2d_ipc() for dst_rank in my_local_dsts}
                if self.device.type == "cuda" and my_local_dsts
                else {}
            )
            reap_dead_pid_shm_files()
            my_signal_names: dict[str, str] = {}
            if my_local_dsts:
                for dst_rank in my_local_dsts:
                    shm_name = make_shm_name("rsp_", self._session_tag, self.rank, dst_rank)
                    self._local_channels[dst_rank] = LocalIpcSignalChannel(shm_name, create=True)
                    my_signal_names[str(dst_rank)] = shm_name

            dst_param_index = {name: i for i, name in enumerate(dst_param_table)}
            my_dst_chunks_z = pack_rank_dst_chunks(encode_src_dst_scatters_binary(my_slots, dst_param_index))
            my_bind_contrib = (
                self.rank,
                pool.endpoint_metadata(),
                my_ipc_exports,
                my_signal_names,
                my_dst_chunks_z,
                my_remote_dsts,
                my_local_bytes,
                my_remote_bytes,
            )
        except Exception as exc:
            setup_error = str(exc) or type(exc).__name__

        _raise_if_any_rank_failed(setup_error, self.gloo_group, "Shard P2P local endpoint setup failed")

        all_contribs: list[Any] | None = [None] * self.world_size if self.rank == 0 else None
        if use_dist:
            dist.gather_object(my_bind_contrib, object_gather_list=all_contribs, dst=0, group=self.gloo_group)
        else:
            all_contribs = [my_bind_contrib]

        # 4. Rank 0 merges pre-packed binary scatter buffers per engine in parallel and pushes bind_schedule RPCs
        t_bind0 = time.monotonic()
        bind_error: str | None = None
        total_local_bytes = my_local_bytes
        total_remote_bytes = my_remote_bytes
        if self.rank == 0:
            try:
                assert all_contribs is not None
                actor_endpoints_meta: dict[str, Any] = {}
                ipc_handles_by_dst: dict[str, dict[str, Any]] = {}
                ipc_signal_names_by_dst: dict[str, dict[str, str]] = {}
                remote_srcs_by_dst: dict[int, list[int]] = defaultdict(list)
                chunks_by_dst: dict[int, list[bytes]] = defaultdict(list)
                total_local_bytes = 0
                total_remote_bytes = 0

                compressed_rank_blobs: list[bytes] = []
                for src_r, meta, exports, sig_names, dst_chunks_z, remote_dsts, loc_b, rem_b in all_contribs:
                    if meta.get("agent_metadata"):
                        actor_endpoints_meta[str(src_r)] = meta
                    for dst_key, handle in exports.items():
                        ipc_handles_by_dst.setdefault(dst_key, {})[str(src_r)] = handle
                    for dst_key, shm_name in sig_names.items():
                        ipc_signal_names_by_dst.setdefault(dst_key, {})[str(src_r)] = shm_name
                    for dst_r in remote_dsts:
                        remote_srcs_by_dst[dst_r].append(src_r)
                    if dst_chunks_z:
                        compressed_rank_blobs.append(dst_chunks_z)
                    total_local_bytes += int(loc_b)
                    total_remote_bytes += int(rem_b)

                max_workers = min(8, max(1, len(rollout_engines)))
                if len(compressed_rank_blobs) > 1 and max_workers > 1:
                    with ThreadPoolExecutor(max_workers=max_workers) as pool_exec:
                        unpacked_lists = list(pool_exec.map(unpack_rank_dst_chunks, compressed_rank_blobs))
                else:
                    unpacked_lists = [unpack_rank_dst_chunks(b) for b in compressed_rank_blobs]
                for items in unpacked_lists:
                    for dst_r, raw_chunk in items:
                        chunks_by_dst[dst_r].append(raw_chunk)

                # Group rollout ranks by replica_id so each engine only receives its own slots
                ranks_by_replica: dict[int, list[int]] = {}
                for ep in rollout_eps:
                    ranks_by_replica.setdefault(ep.replica_id, []).append(ep.rank)
                param_table_list = list(dst_param_table)
                clear_relay_out = relay_link_count == 0

                def _build_engine_bind_cmd(replica_id: int) -> tuple[Any, list[tuple[str, torch.Tensor]]]:
                    engine = rollout_engines[replica_id]
                    eng_ranks = [str(r) for r in ranks_by_replica.get(replica_id, ())]
                    eng_slots_bin: dict[str, str] = {}
                    eng_remote_srcs: dict[str, list[int]] = {}
                    eng_needed_actor_keys: set[str] = set()
                    for rk in eng_ranks:
                        rk_int = int(rk)
                        raw_parts = chunks_by_dst.get(rk_int)
                        if raw_parts:
                            merged = b"".join(raw_parts)
                            eng_slots_bin[rk] = base64.b64encode(zlib.compress(merged, level=1)).decode("ascii")
                        else:
                            eng_slots_bin[rk] = ""
                        r_srcs = sorted(remote_srcs_by_dst.get(rk_int, ()))
                        eng_remote_srcs[rk] = r_srcs
                        for src_r in r_srcs:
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
                    eng_leaders = {rk: rank_to_leader[int(rk)] for rk in eng_ranks if int(rk) in rank_to_leader}
                    eng_active_relay_leaders = sorted(int(rk) for rk in eng_ranks if int(rk) in active_relay_leaders)
                    # Inner slots_bin_by_dst entries are already zlib-compressed per dst_rank;
                    # skip outer re-compression so each SGLang worker decompresses only its own slice.
                    bind_cmd = encode_command(
                        "bind_schedule",
                        {
                            "topology_fingerprint": fp,
                            "actor_endpoints": eng_actor_endpoints,
                            "remote_srcs_by_dst": eng_remote_srcs,
                            "ipc_handles_by_dst": eng_ipc,
                            "ipc_signal_names_by_dst": eng_sig,
                            "relay_ipc_handles_by_dst": eng_relay_ipc,
                            "relay_in_signals_by_dst": eng_relay_sig,
                            "clear_relay_out": clear_relay_out,
                            "active_relay_leaders": eng_active_relay_leaders,
                            "param_table": param_table_list,
                            "slots_bin_by_dst": eng_slots_bin,
                            "rank_to_leader": eng_leaders,
                        },
                        compress=False,
                    )
                    return (engine, bind_cmd)

                if len(rollout_engines) > 1 and max_workers > 1:
                    with ThreadPoolExecutor(max_workers=max_workers) as pool_exec:
                        bind_cmds = list(pool_exec.map(_build_engine_bind_cmd, range(len(rollout_engines))))
                else:
                    bind_cmds = [_build_engine_bind_cmd(i) for i in range(len(rollout_engines))]

                _, bind_error = _dispatch_control_rpcs(
                    bind_cmds,
                    rpc_caller=rpc_caller,
                    async_rpc_launcher=async_rpc_launcher,
                    rpc_waiter=rpc_waiter,
                )
            except Exception as exc:
                bind_error = _format_rpc_error(exc)

        _raise_if_any_rank_failed(bind_error, self.gloo_group, "Shard P2P bind_schedule failed")

        schedule = SlotSchedule(
            topology_fingerprint=fp,
            slot_bytes=self.slot_bytes,
            slots_by_src={self.rank: my_slots} if my_slots else {},
            slots_by_dst={},
            direct_logical_params=direct_logical,
            fallback_logical_params=fallback_logical,
            host_allgather_groups=ag_groups,
            rank_to_leader=rank_to_leader,
            total_local_bytes=total_local_bytes,
            total_remote_bytes=total_remote_bytes,
            num_waves=num_waves,
            direct_replica_bytes=direct_replica_bytes,
            total_replica_bytes=total_replica_bytes,
        )
        self.schedule = schedule
        if self.rank == 0:
            direct_pct = (100.0 * direct_replica_bytes / total_replica_bytes) if total_replica_bytes > 0 else 0.0
            logger.info(
                "Shard P2P bound schedule fp=%s direct=%d fallback=%d direct_gib=%.2f direct_pct=%.2f%% "
                "local_gib=%.2f remote_gib=%.2f waves=%d relay_links=%d "
                "(init=%.1fs plan=%.1fs prep=%.1fs setup=%.1fs bind=%.1fs)",
                schedule.topology_fingerprint[:12],
                len(schedule.direct_logical_params),
                len(schedule.fallback_logical_params),
                direct_replica_bytes / 1024**3,
                direct_pct,
                schedule.total_local_bytes / 1024**3,
                schedule.total_remote_bytes / 1024**3,
                num_waves,
                relay_link_count,
                t_plan0 - t_init0,
                t_prep0 - t_plan0,
                t_setup0 - t_prep0,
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
        if self.pool.tainted:
            raise RuntimeError("StagingPool is tainted after prior aborted RDMA transfer; rebind required")

        local_channels = self._local_channels

        def broadcast_actor_abort(ver: int) -> None:
            if self.pool is not None and self.pool.agent is not None:
                payload = pack_notif(ver, ABORT_SLOT_ID)
                for peer_name in list(self.pool._peer_names.values()):
                    try:
                        self.pool.agent.send_notif(peer_name, payload)
                    except Exception:
                        pass
            for ch in local_channels.values():
                try:
                    ch.signal_ready(ver, ABORT_SLOT_ID)
                except Exception:
                    pass

        # 1. Rank 0 fires non-blocking `execute_sync` RPC to all Rollout engines concurrently.
        #    If launch fails partway through, coordinate ABORT across ALL Actor ranks BEFORE
        #    draining already-launched futures so started receivers exit in <1 ms instead of
        #    waiting for timeout_s.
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

        if _sync_wave_barrier(launch_error, self.gloo_group):
            broadcast_actor_abort(version)
            if self.rank == 0 and futures:
                _wait_all_futures(futures, rpc_waiter, parse_replies=False, timeout_s=min(15.0, timeout_s))
                futures = []
            _raise_if_any_rank_failed(launch_error, self.gloo_group, "Shard P2P execute_sync launch failed")

        # 2. All Actor ranks run their non-blocking Ping-Pong sender loop concurrently.
        #    A fast 1-int CPU Gloo check at wave boundaries (and after single-wave)
        #    drains Rollout rx_bufs between waves and broadcasts ABORT_SLOT_ID across
        #    every peer on any mid-sync failure so Rollout exits in <1 ms instead of
        #    waiting for timeout_s.
        sync_error: str | None = None
        my_slots = self.schedule.slots_by_src.get(self.rank, ())
        num_waves = max(1, getattr(self.schedule, "num_waves", 1))

        def send_local_signal(ver: int, slot_id: int, dst_ranks: Sequence[int]) -> None:
            for dst_r in dst_ranks:
                local_channels[dst_r].signal_ready(ver, slot_id)

        def poll_local_acks() -> list[tuple[int, int, int]]:
            acks: list[tuple[int, int, int]] = []
            for dst_r, ch in local_channels.items():
                for ver, slot_id in ch.poll_ack():
                    acks.append((dst_r, ver, slot_id))
            return acks

        def _run_wave(wave_slots: Sequence[Any] | None) -> bool:
            nonlocal sync_error
            if sync_error is None and wave_slots and self.device.type == "cuda":
                try:
                    run_sender_slots_gpu(
                        self.pool,
                        wave_slots,
                        source_tensors,
                        version=version,
                        local_signal_send=send_local_signal if local_channels else None,
                        local_ack_poll=poll_local_acks if local_channels else None,
                        abort_send=broadcast_actor_abort,
                        timeout_s=timeout_s,
                    )
                except Exception as exc:
                    sync_error = str(exc) or type(exc).__name__
                    broadcast_actor_abort(version)
            if _sync_wave_barrier(sync_error, self.gloo_group):
                broadcast_actor_abort(version)
                return True
            return False

        if num_waves <= 1:
            _run_wave(my_slots)
        else:
            slots_by_wave: dict[int, list[Any]] = defaultdict(list)
            for s in my_slots:
                slots_by_wave[getattr(s, "wave_id", 0)].append(s)
            for wave_id in range(num_waves):
                if _run_wave(slots_by_wave.get(wave_id)):
                    break

        # 3. Wait for every Rollout engine execute_sync RPC individually so sibling refs always drain
        if self.rank == 0 and futures:
            rpc_timeout = min(30.0, timeout_s) if sync_error is not None else max(300.0, timeout_s * num_waves + 60.0)
            _, wait_err = _wait_all_futures(futures, rpc_waiter, parse_replies=True, timeout_s=rpc_timeout)
            if wait_err is not None:
                if sync_error is None:
                    sync_error = wait_err
                elif wait_err.startswith(_TIMEOUT_ERR_PREFIX) and not sync_error.startswith(_TIMEOUT_ERR_PREFIX):
                    sync_error = f"{_TIMEOUT_ERR_PREFIX}{sync_error}; {wait_err[len(_TIMEOUT_ERR_PREFIX) :]}"
                else:
                    sync_error = f"{sync_error}; {wait_err}"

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
        for ch in list(self._local_channels.values()):
            try:
                ch.close()
            except Exception:
                pass
        self._local_channels.clear()
        if self.pool is not None:
            try:
                self.pool.close()
            except Exception:
                pass
            self.pool = None
        self.schedule = None
