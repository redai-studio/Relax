# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Acknowledged training-shard snapshots and verl sparse HF export.

The native FULL export defines the SGLang loader directory. In steady state
Bridge projects each contributor's local raw-bit changes to those slots.
Transport receives only final HF coordinates and does not interpret Megatron
layouts.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from relax.distributed.weight_sync.config import (
    RETAINED_DIRECTORY_BYTES,
    DeltaSyncConfig,
)
from relax.distributed.weight_sync.fusion import fusion_groups
from relax.utils.logging_utils import get_logger

from .shard_snapshot import (
    CudaShardBackup,
    CudaShardInputs,
    PinnedShardBank,
    preallocate_spare_bank,
    raw_shard,
    shard_bank_layout,
)


logger = get_logger(__name__)


def delta_sync_config(args: Any, quantization_config: Any) -> DeltaSyncConfig | None:
    path = getattr(args, "memory_weight_sync_config", None)
    if (
        not path
        or not getattr(args, "fully_async", False)
        or getattr(args, "hybrid", False)
        or getattr(args, "use_megatron_fsdp", False)
        or not getattr(args, "bf16", False)
        or getattr(args, "sglang_dtype", None) not in (None, "auto", "bfloat16", "bf16")
    ):
        return None
    config = DeltaSyncConfig.load(path)
    if getattr(args, "megatron_to_hf_mode", "bridge") != "bridge":
        logger.info("The selected converter uses its native FULL publication")
        return None
    if quantization_config:
        logger.info(
            "Native FULL fallback: unsupported checkpoint/receiver quantization method=%s format=%s",
            quantization_config.get("quant_method"),
            quantization_config.get("format"),
        )
        return None
    engine_size = getattr(args, "rollout_num_gpus_per_engine", 1)
    local_size = getattr(args, "num_gpus_per_node", 8)
    cross_node_broadcast = (
        not getattr(args, "offload_rollout", False)
        and getattr(args, "sglang_pp_size", 1) == 1
        and getattr(args, "sglang_dp_size", 1) == 1
        and config.transport == "nccl_socket"
        and local_size > 0
        and engine_size % local_size == 0
    )
    incompatible = bool(
        getattr(args, "use_lora", False)
        or getattr(args, "lora_rank", 0)
        or getattr(args, "sglang_speculative_algorithm", None)
        or getattr(args, "mtp_num_layers", 0)
        or getattr(args, "rollout_external", False)
        or getattr(args, "sglang_dp_size", 1) != 1
        or (engine_size > local_size and not cross_node_broadcast)
    )
    if incompatible:
        logger.info("Delta export retains original FULL for adapter, draft or external/multinode/inference-DP state")
        return None
    if getattr(args, "sglang_config", None):
        from relax.distributed.ray.rollout import _resolve_sglang_config

        # DCS publishes to all registered models. The delta handle lookup
        # addresses the first model, so keep native DCS for multi-model YAML.
        if len(_resolve_sglang_config(args).models) > 1:
            logger.info("Multi-model DCS publication retains original FULL transport")
            return None
    return config


def create_delta_exporter(args: Any, model: Any, *, model_name: str, quantization_config: Any) -> Any:
    config = delta_sync_config(args, quantization_config)
    if config is None:
        return None
    # Rank zero may hold two pipelined host slots or a CPU tensor and its
    # immutable bytes on the mixed NCCL/TCP fallback.
    # Leave bounded control metadata room as well; do not spend this same host
    # budget in full independently in snapshots and delivery.
    snapshots = config.host_budget_bytes - 2 * config.staging_budget_bytes - (16 << 20)
    if config.receive_overlap:
        snapshots -= RETAINED_DIRECTORY_BYTES
    if snapshots <= 0:
        raise ValueError("Delta host budget must cover snapshots, TCP staging copies and bounded control metadata")
    return ShardDeltaExporter.create(
        args,
        model,
        model_name=model_name,
        quantization_config=quantization_config,
        snapshot_budget_bytes=snapshots,
        config=config,
    )


@dataclass(frozen=True)
class DeltaWeight:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    positions: torch.Tensor | None
    values: torch.Tensor
    verify: bool = False
    atomic: bool = False

    @property
    def full(self) -> bool:
        return self.positions is None


class FrozenLookupReseed(RuntimeError):
    """The original pause found a different resident model before any staged
    frame was installed."""


class NativeFullRequired(RuntimeError):
    """Auto must return to the original DCS FULL before sending weight data."""


class ShardDeltaExporter:
    """Keep one pending local snapshot until every recipient acknowledges
    publication."""

    def __init__(
        self,
        current_iterator: Any,
        *,
        snapshot_budget_bytes: int,
        config: DeltaSyncConfig | None = None,
    ) -> None:
        if type(snapshot_budget_bytes) is not int or snapshot_budget_bytes <= 0:
            raise ValueError("The local shard snapshot budget must be a positive integer")
        from .sharded_source import BridgeShardSource

        self.sharded = BridgeShardSource(current_iterator)
        self._in_publication = False
        self.recipients_confirmed = True
        self.snapshot_budget_bytes = snapshot_budget_bytes
        self._acknowledged: dict[str, torch.Tensor] = {}
        self._pending: dict[str, torch.Tensor] | None = None
        self._ack_frozen: dict[str, tuple] = {}
        self._pending_frozen: dict[str, tuple] = {}
        self._live_inputs: CudaShardInputs | None = None
        self._backup: CudaShardBackup | None = None
        self._live_read_done: torch.cuda.Event | None = None
        self._ack_bank: PinnedShardBank | None = None
        self._spare_bank: PinnedShardBank | None = None
        self._supports_live_shards = False
        self._exported = False
        self._force_full = True
        self._attempt: object | None = None
        self._stream: Iterator | None = None
        self.config = config
        self.transfer: Any = None
        self.full_names: set[str] = set()
        self._version: str | None = None
        self._sequence = 0
        self._committed_deltas = 0
        self._pending_delta = False
        self._pending_version: str | None = None
        self._seed_after_commit = False
        self.failed = False

    @classmethod
    def create(cls, args: Any, model: Any, *, model_name: str, quantization_config: Any, **kwargs: Any) -> Any:
        from .hf_weight_iterator_base import HfWeightIteratorBase

        config = kwargs.get("config")
        if config is not None:
            args = copy(args)
            args.update_weight_buffer_size = min(args.update_weight_buffer_size, config.bucket_bytes)
        current = HfWeightIteratorBase.create(
            args, model, model_name=model_name, quantization_config=quantization_config
        )
        exporter = cls(current, **kwargs)
        exporter._supports_live_shards = (
            getattr(args, "fully_async", False)
            and not getattr(args, "hybrid", False)
            and args.megatron_to_hf_mode == "bridge"
        )
        return exporter

    @property
    def sender_pipeline_active(self) -> bool:
        return self._live_inputs is not None

    def _can_read_live(self, shards: Mapping[str, torch.Tensor]) -> bool:
        if not self._supports_live_shards or not shards:
            return False
        device = next(iter(shards.values())).device
        return (
            device.type == "cuda"
            and device.index == torch.cuda.current_device()
            and all(
                value.device == device and value.layout == torch.strided and not value.is_quantized
                for value in shards.values()
            )
        )

    def synchronize_lookups(self, weights_getter, *, lookup: dict, before_first_apply, **options) -> dict:
        """Replay once inside the caller's existing pause if a pre-received
        prefix lost its base."""
        try:
            return self.synchronize(weights_getter, lookup=lookup, before_first_apply=before_first_apply, **options)
        except FrozenLookupReseed:
            # The old transfer and its uncommitted bank have been retired on every rank.
            if self.config.auto_select:
                raise NativeFullRequired("Frozen lookup residency requires native FULL") from None
            lookup["attempt"] += ".seed"
            if lookup["publication"] is not None:
                lookup["publication"].update(
                    attempt=lookup["attempt"], seed=lookup["attempt"], base=None, lookups=lookup["names"]
                )
            options["force_full"] = True
            return self.synchronize(weights_getter, lookup=lookup, **options)

    def synchronize(
        self,
        weights_getter: Callable[[], Mapping[str, torch.Tensor]],
        *,
        engines: list | None,
        gpu_counts: list[int] | None,
        version: str,
        group: dist.ProcessGroup,
        force_full: bool = False,
        before_first_apply: Callable[[], None] | None = None,
        lookup: dict | None = None,
    ) -> dict:
        """Export/deliver under the original caller's update lock.

        Every training rank enters conversion. Only source group rank zero
        sends the global HF stream. In particular, DCS's actor_fwd/reference
        raw path remains in its existing owner and does not pass through this
        code. The caller commits only after its remaining lifecycle gates
        succeed. An optional owner barrier defers its pause until bounded
        immutable reception finishes; only that owner knows how to pause.
        """
        from relax.distributed.weight_sync.codec import WireBucket, encode, receiver_workspace_bytes
        from relax.distributed.weight_sync.transport import DeltaTransfer

        if self.config is None or self.failed:
            raise RuntimeError("Delta synchronization requires an active configured backend exporter")
        rank = dist.get_rank(group=group)
        world = dist.get_world_size(group=group)
        source_rank = dist.get_process_group_ranks(group)[0]
        allocation_base = None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            allocation_base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()

        def workspace_peak() -> int:
            return 0 if allocation_base is None else max(0, torch.cuda.max_memory_allocated() - allocation_base)

        def agree(error: Exception | None) -> None:
            errors = [None] * world
            dist.all_gather_object(errors, None if error is None else f"{type(error).__name__}: {error}", group=group)
            if any(errors):
                raise RuntimeError(f"Delta weight synchronization failed across source ranks: {errors}")

        # Both production callers pass their Gloo metadata group. Keep control
        # on the host there, even when the conversion itself runs on CUDA.
        control_device = "cuda" if world > 1 and dist.get_backend(group) == "nccl" else "cpu"

        def reduce_control(error: Exception | None, count: bool = False, pause: bool = False) -> tuple[int, bool]:
            failed, total, needs_pause = int(error is not None), int(count), int(pause)
            if world > 1:
                state = torch.tensor([failed, total, needs_pause], dtype=torch.int32, device=control_device)
                dist.all_reduce(state, op=dist.ReduceOp.SUM, group=group)
                failed, total, needs_pause = state.tolist()
            if failed:
                agree(error)
            return total, bool(needs_pause)

        warm_pool = warm_spare = None
        try:
            frozen = {}
            frozen_changed = False
            shards = None
            host_sources = getattr(self.sharded.iterator, "host_ple_sources", {})
            if host_sources:
                error = None
                try:
                    shards = weights_getter()
                    frozen = self.sharded.iterator.frozen_ple_inputs(shards)
                except Exception as exc:
                    error = exc
                agree(error)
                # A PP non-owner has no local entry. If *any* owner cannot prove its
                # selected input is the frozen buffer, keep the normal snapshot/scan.
                states = [None] * world
                dist.all_gather_object(
                    states, (frozen is not None, bool(self._ack_frozen), frozen != self._ack_frozen), group=group
                )
                eligible = all(ok for ok, _, _ in states)
                frozen_changed = any((changed if eligible else had_frozen) for _, had_frozen, changed in states)
                if not eligible:
                    frozen = {}
                self.sharded.frozen_rows = set(host_sources.values()) if eligible else set()
                if frozen_changed:
                    self.sharded.index = self.sharded.native_only_reason = None
            anchor_due = self.config.anchor_interval > 0 and self._sequence % self.config.anchor_interval == 0
            if before_first_apply is not None:
                # Seed/reconnect may allocate a communicator or a fresh arena.
                # Keep those allocations inside the original pause, rather
                # than admitting them against a transient generation trough.
                early_pause, error = [None], None
                if rank == 0:
                    try:
                        early_pause[0] = bool(
                            not self.config.receive_overlap
                            or force_full
                            or frozen_changed
                            or (lookup is not None and not lookup["same"])
                            or self._force_full
                            or self.config.full_only
                            or self.sharded.native_only_reason
                            or anchor_due
                            or self.transfer is None
                            or not self.transfer.can_reuse(engines, gpu_counts)
                        )
                    except Exception as exc:
                        error = exc
                agree(error)
                dist.broadcast_object_list(early_pause, src=source_rank, group=group)
                if early_pause[0]:
                    before_first_apply()
                    before_first_apply = None
            status = [None]
            error = None
            if rank == 0:
                try:
                    if self.transfer is None:
                        from relax.utils.device import make_current_torch_device

                        self.transfer = DeltaTransfer(self.config, make_current_torch_device())
                    restart = {"restarted": lookup["restarted"]} if lookup and lookup.get("restarted") else {}
                    changed = self.transfer.connect(engines, gpu_counts, reconnect=force_full, **restart)
                    if self._version is None:
                        reason = "initial_seed"
                    elif force_full:
                        reason = "requested_reseed"
                    elif lookup is not None and before_first_apply is None and not lookup["skip"]:
                        reason = "unconfirmed_frozen_lookup"
                    elif changed:
                        reason = "recipient_reconnected"
                    elif frozen_changed:
                        reason = "frozen_ple_source_changed"
                    elif self._force_full:
                        reason = "snapshot_invalidated"
                    elif self.config.full_only:
                        reason = "full_only"
                    elif self.sharded.native_only_reason:
                        reason = "unsupported_streamed_layout"
                    elif anchor_due:
                        reason = "periodic_anchor"
                    elif self.config.verify_every and (self._committed_deltas + 1) % self.config.verify_every == 0:
                        reason = "delta_verify"
                    else:
                        reason = "delta"
                    status[0] = reason
                except Exception as exc:
                    error = exc
            agree(error)
            dist.broadcast_object_list(status, src=source_rank, group=group)
            reason = status[0]
            verify = reason == "delta_verify"
            seed = reason not in ("delta", "delta_verify")
            if seed and self.config.auto_select:
                raise NativeFullRequired(reason)
            applying = before_first_apply is None
            overlap = bool(self.config.receive_overlap and not seed and not force_full and not applying)
            constraints = set()

            def enter_apply() -> None:
                nonlocal applying
                if applying:
                    return
                # Every source rank enters the owner's same original pause,
                # flush and session barrier exactly once. No converter is
                # suspended across the separate DCS raw-weight iteration.
                before_first_apply()
                if lookup is not None and not seed and not lookup["skip"]:
                    raise FrozenLookupReseed("Receiver lookup residency changed before activation")
                error = None
                if rank == 0:
                    try:
                        self.transfer.activate()
                        constraints.update(self.transfer.apply())
                    except Exception as exc:
                        error = exc
                agree(error)
                applying = True

            error = None
            try:
                if seed:
                    self.invalidate()
                if shards is None:
                    shards = weights_getter()
                mutable = {name: value for name, value in shards.items() if name not in frozen} if frozen else shards
                live = bool(getattr(self.config, "sender_pipeline", False)) and self._can_read_live(mutable)
            except Exception as exc:
                error = exc
            if getattr(self.config, "sender_pipeline", False):
                agree(error)
                eligible = [None] * world
                dist.all_gather_object(eligible, live, group=group)
                live = all(eligible)
            cold_banks = self._ack_bank is None and not self._acknowledged and self._spare_bank is None
            if error is None:
                try:
                    self.begin(shards, live_locked=live, frozen=frozen)
                    if self._force_full and not seed:
                        raise ValueError("Source shard schema changed during an acknowledged delta stream")
                except Exception as exc:
                    error = exc
            agree(error)
            first_live_seed = seed and live and self._sequence == 0
            cold_socket_seed = first_live_seed and self.config.transport == "nccl_socket"
            after_submit = [False]
            error = None
            if rank == 0:
                try:
                    options = {"verify": True} if verify else {}
                    if lookup is not None:
                        options["lookup_attempt"] = lookup["attempt"]
                    self.transfer.begin(
                        version=version, base=self._version, seed=seed, defer_apply=not applying, **options
                    )
                    if cold_socket_seed:
                        after_submit[0] = changed and self.transfer.pipelined_socket_install
                except Exception as exc:
                    error = exc
            agree(error)
            if cold_socket_seed:
                dist.broadcast_object_list(after_submit, src=source_rank, group=group)
            defer_spare = after_submit[0]

            def start_spare() -> None:
                nonlocal warm_pool, warm_spare
                error = None
                try:
                    size = self._backup.storage.nbytes
                    if cold_banks and 0 < size <= self.snapshot_budget_bytes // 2:
                        warm_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shard-spare")
                        warm_spare = warm_pool.submit(
                            preallocate_spare_bank, self._backup.storage.sizes, self._live_inputs.device
                        )
                except Exception as exc:
                    error = exc
                agree(error)

            if first_live_seed and not defer_spare:
                start_spare()
            if not overlap:
                enter_apply()

            stream = self.export(
                full=seed, full_names=frozenset(self.full_names), emit=rank == 0, _owner_group=group, verify=verify
            )
            pack = self.config.transport == "nccl_socket"
            bucket_options = dict(
                arena_bytes=self.config.staging_budget_bytes,
                coalesce=seed or verify or self.config.coalesce_delta_frames,
                workspace_budget_bytes=self.config.receiver_gpu_budget_bytes - self.config.staging_budget_bytes,
            )
            bucket = (
                WireBucket(
                    min(self.config.staging_budget_bytes, self.config.gpu_budget_bytes // 8),
                    **bucket_options,
                )
                if pack
                else None
            )
            while True:
                error, chunk = None, None
                try:
                    chunk = next(stream, None)
                    if workspace_peak() > self.config.gpu_budget_bytes:
                        raise ValueError("Measured source conversion workspace exceeds its configured GPU budget")
                except Exception as exc:
                    error = exc
                finished, _ = reduce_control(error, chunk is None)
                if finished:
                    if finished != world:
                        raise ValueError("Source converters disagree on the complete HF group directory")
                    if not pack:
                        break
                error, frame, needs_pause = None, None, False
                if rank == 0:
                    try:
                        if chunk is None:
                            frame = bucket.finish()
                        else:
                            compact_positions = (
                                pack
                                and self.config.compact_positions
                                and self.transfer.compact_positions_supported
                                and not chunk[0].verify
                            )
                            if compact_positions:
                                from relax.backends.sglang.delta_loader import workspace_bytes
                                from relax.distributed.weight_sync.bitmap_codec import candidate

                                # Admit every potentially compact slot before sorting. A duplicate
                                # may later fall back, so this only overestimates receiver scratch.
                                projected = [
                                    dict(
                                        shape=list(item.shape),
                                        dtype=str(item.dtype).removeprefix("torch."),
                                        count=item.values.numel(),
                                        full=item.positions is None,
                                        pos_width=4,
                                    )
                                    for item in chunk
                                ]
                                for entry in projected:
                                    if candidate(entry):
                                        entry["pos_width"] = 0
                                compact_positions = (
                                    any(e["pos_width"] == 0 for e in projected)
                                    and workspace_bytes(dict(tensors=projected))
                                    <= self.config.receiver_gpu_budget_bytes - self.config.staging_budget_bytes
                                )
                            encoding_options = {}
                            if compact_positions:
                                encoding_options = dict(
                                    compact_positions=True,
                                    scratch_budget_bytes=max(0, self.config.gpu_budget_bytes - workspace_peak()),
                                )
                            frame = encode(
                                ((item.name, item.shape, item.dtype, item.positions, item.values) for item in chunk),
                                max_bytes=self.config.staging_budget_bytes,
                                atomic=chunk[0].atomic,
                                **encoding_options,
                            )
                            if (
                                receiver_workspace_bytes(frame[0]["tensors"], flushes=frame[0]["flushes"])
                                > self.config.receiver_gpu_budget_bytes - self.config.staging_budget_bytes
                            ):
                                raise ValueError("Frame exceeds the receiver workspace budget")
                            if chunk[0].verify:
                                frame[0]["verify"] = True
                            if pack:
                                frame = bucket.offer(*frame)
                        if workspace_peak() > self.config.gpu_budget_bytes:
                            raise ValueError("Measured source conversion/encoding workspace exceeds its GPU budget")
                        if frame is not None:
                            metadata, raw = frame
                            metadata, raw = self.transfer.route_frame(metadata, raw)
                            if workspace_peak() > self.config.gpu_budget_bytes:
                                raise ValueError("Frame routing exceeds the source GPU budget")
                            if self.sender_pipeline_active:
                                self.transfer.prepare_frame(raw)
                                constraints.update(self.transfer.drain_frame())
                            if not applying:
                                needs_pause = not self.transfer.can_stage(metadata, raw)
                    except Exception as exc:
                        error = exc
                # Only the publisher encodes, drains the previous ACK, and checks admission.
                # Every rank learns the resulting frame/pause decision in the same collective.
                available, needs_pause = reduce_control(error, frame is not None, needs_pause)
                if not available:
                    if chunk is None:
                        break
                    continue
                if needs_pause:
                    enter_apply()
                error = None
                if rank == 0:
                    try:
                        if self.sender_pipeline_active:
                            constraints.update(self.transfer.submit_frame(metadata, raw, applying=applying))
                        elif applying:
                            constraints.update(self.transfer.send(metadata, raw))
                        else:
                            self.transfer.stage(metadata, raw)
                    except Exception as exc:
                        error = exc
                reduce_control(error)
                if defer_spare:
                    # The FULL bucket has fenced its broadcast and handed the
                    # ordinary receiver ACK to the install worker on rank zero.
                    start_spare()
                    defer_spare = False
                if rank == 0:
                    del raw, metadata
                if chunk is None:
                    break
                del frame, chunk
            if defer_spare:
                # A converter can finish without yielding any wire frame.
                start_spare()
            if self.sender_pipeline_active:
                # The final submitted frame must acknowledge before we pause or finalize.
                error = None
                if rank == 0:
                    try:
                        constraints.update(self.transfer.drain_frame())
                    except Exception as exc:
                        error = exc
                agree(error)
            enter_apply()
            if first_live_seed:
                try:
                    if warm_spare is not None:
                        self._spare_bank = warm_spare.result()
                except Exception as exc:
                    error = exc
                agree(error)
            if host_sources:
                self.sharded.metrics["frozen_ple_local_bytes"] = sum(shards[name].nbytes for name in frozen)
            source_peaks = [None] * world
            dist.all_gather_object(source_peaks, (workspace_peak(), self.sharded.metrics), group=group)
            status = [None]
            error = None
            if rank == 0:
                try:
                    result = self.transfer.finalize()
                    constraints.update(result.pop("final_full_names"))
                    status[0] = dict(
                        result,
                        full=seed,
                        publication_reason=reason,
                        verify_every=self.config.verify_every,
                        anchor_interval=self.config.anchor_interval,
                        steady_delta_count=self._committed_deltas + int(not seed),
                        version=version,
                        full_names=sorted(constraints),
                        force_full_seed=any(reply["force_full_seed"] for reply in result["receivers"]),
                        source_torch_workspace_peak_bytes=[peak for peak, _ in source_peaks],
                        source_coalescing_enabled=bucket is not None and bucket.coalesce,
                        source_coalesced_peak_bytes=bucket.peak_coalesced_bytes if bucket is not None else 0,
                        receive_overlap_requested=self.config.receive_overlap,
                        receive_overlap_eligible=overlap,
                        shard_gather=[metrics for _, metrics in source_peaks],
                    )
                except Exception as exc:
                    error = exc
            agree(error)
            dist.broadcast_object_list(status, src=source_rank, group=group)
            if seed:
                self.full_names.clear()
            self.full_names.update(status[0]["full_names"])
            self._pending_version = version
            self._pending_delta = not seed
            self._seed_after_commit = status[0]["force_full_seed"]
            if rank == 0:
                logger.info("Delta weight data delivery complete (pending lifecycle commit): %s", status[0])
            return status[0]
        except NativeFullRequired:
            self.abort()
            raise
        except FrozenLookupReseed:
            # No scheduler begin or install has happened. Retire only fenced, unexported proxy slabs.
            error = None
            if rank == 0:
                try:
                    self.transfer.drain_frame()
                    self.transfer.discard_prepared()
                    self.transfer.close(**({"restarted": lookup["restarted"]} if lookup.get("restarted") else {}))
                    self.transfer = None
                except Exception as exc:
                    error = exc
            try:
                agree(error)
                error = None
                try:
                    self.abort()
                except Exception as exc:
                    error = exc
                agree(error)
            except BaseException:
                self.failed = True
                raise
            raise
        except BaseException:
            self.failed = True
            if rank == 0 and self.sender_pipeline_active and self.transfer is not None:
                try:
                    self.transfer.drain_frame()
                except Exception:
                    logger.exception("Pending TCP frame also failed during delta cleanup")
                try:
                    self.transfer.discard_prepared()
                except Exception:
                    logger.exception("Unsubmitted TCP frame also failed during delta cleanup")
            self.abort()
            raise
        finally:
            if warm_pool is not None:
                warm_pool.shutdown(wait=True)

    def invalidate(self) -> None:
        """Recipient recreation or weight residency loss requires a FULL
        seed."""
        if self._pending is not None:
            raise RuntimeError("Cannot invalidate an in-flight delta export")
        self._force_full = True

    @property
    def acknowledged_version(self) -> str | None:
        return self._version

    @contextmanager
    def _native_phase(self, group: dist.ProcessGroup) -> Iterator[None]:
        error = None
        try:
            yield
        except Exception as exc:
            error = exc
        errors = [None] * dist.get_world_size(group)
        dist.all_gather_object(errors, f"{type(error).__name__}: {error}" if error is not None else None, group=group)
        if any(message is not None for message in errors):
            self.failed = True
            self.abort()
            raise RuntimeError(f"Native FULL delta baseline failed across source ranks: {errors}") from error

    def prepare_native(
        self,
        weights_getter: Callable[[], Mapping[str, torch.Tensor]],
        *,
        engines: list | None,
        gpu_counts: list[int] | None,
        version: str,
        group: dist.ProcessGroup,
        lookup: dict | None = None,
        receiver_baseline: bool = True,
    ) -> bool:
        """Capture raw shards and begin receiver coverage before native DCS
        sends."""
        from relax.distributed.weight_sync.transport import DeltaTransfer

        if self.failed:
            raise RuntimeError("A failed delta transport requires recipient retirement before reuse")
        with self._native_phase(group):
            shards = weights_getter()
            host_sources = getattr(self.sharded.iterator, "host_ple_sources", {})
            frozen = self.sharded.iterator.frozen_ple_inputs(shards) if host_sources else {}
        states = [None] * dist.get_world_size(group)
        dist.all_gather_object(states, frozen is not None, group=group)
        if not all(states):
            frozen = {}
        self.sharded.frozen_rows = set(host_sources.values()) if all(states) else set()
        live = self.config.sender_pipeline and self._can_read_live(
            {name: value for name, value in shards.items() if name not in frozen}
        )
        dist.all_gather_object(states, live, group=group)
        reconnected = [False]
        with self._native_phase(group):
            self.begin(shards, live_locked=all(states), frozen=frozen)
            if receiver_baseline and dist.get_rank(group) == 0:
                if self.transfer is None:
                    from relax.utils.device import make_current_torch_device

                    self.transfer = DeltaTransfer(self.config, make_current_torch_device())
                restart = {"restarted": lookup["restarted"]} if lookup and lookup.get("restarted") else {}
                reconnected[0] = self.transfer.connect(engines, gpu_counts, **restart)
                self.transfer.begin(
                    version=version,
                    base=None,
                    seed=True,
                    native_full=True,
                    **({"lookup_attempt": lookup["attempt"]} if lookup and lookup["publication"] else {}),
                )
        dist.broadcast_object_list(reconnected, src=dist.get_process_group_ranks(group)[0], group=group)
        dist.all_gather_object(states, self._force_full or self._pending_frozen != self._ack_frozen, group=group)
        return reconnected[0] or any(states)

    def complete_native(
        self,
        local_schema: dict | None,
        *,
        version: str,
        group: dist.ProcessGroup,
        preserve_names: Sequence[str] = (),
        receiver_baseline: bool = True,
    ) -> dict:
        """Adopt actual native bucket metadata without another conversion or
        weight send."""
        if not receiver_baseline:
            # Auto selected FULL permanently: retain the CPU snapshot without
            # maintaining a receiver baseline that will never consume deltas.
            with self._native_phase(group):
                if self._backup is not None:
                    self._finish_live_reads()
            self._pending_version = version
            self._pending_delta = False
            self._seed_after_commit = False
            self._exported = True
            return {}
        directories = [None] * dist.get_world_size(group)
        dist.all_gather_object(directories, local_schema, group=group)
        with self._native_phase(group):
            sent = {}
            for directory in directories:
                if sent.keys() & directory.keys():
                    raise ValueError("Native FULL has duplicate PP source slots")
                sent.update(directory)
            preserved = set(preserve_names)
            if preserved - self.sharded.schema.keys() or preserved & sent.keys():
                raise ValueError("Native FULL may preserve only omitted acknowledged frozen slots")
            schema = dict(sorted({**{n: self.sharded.schema[n] for n in preserved}, **sent}.items()))
            if not schema:
                raise ValueError("Native FULL did not publish any weight slots")
            self.sharded.adopt_schema(schema)
            if self._backup is not None:
                self._finish_live_reads()
        self.sharded.prepare(group)
        replies = [None]
        with self._native_phase(group):
            if dist.get_rank(group) == 0:
                wire = lambda directory: {
                    name: (shape, str(dtype).removeprefix("torch.")) for name, (shape, dtype) in directory.items()
                }
                replies[0] = self.transfer.adopt_native(wire(schema), wire(sent), sorted(preserved))
        dist.broadcast_object_list(replies, src=dist.get_process_group_ranks(group)[0], group=group)
        self.full_names.clear()
        self._pending_version = version
        self._pending_delta = False
        self._seed_after_commit = any(row["force_full_seed"] for row in replies[0]["receivers"])
        self._exported = True
        return replies[0]

    def disconnect(self, *, group: dist.ProcessGroup) -> None:
        """Join the original trainer sleep boundary after a completed
        update."""
        pending = self._pending is not None
        if pending and not (self._in_publication and self._exported and self._pending_version is not None):
            raise RuntimeError("Cannot disconnect an unacknowledged delta update")
        error = [None]
        if dist.get_rank(group=group) == 0:
            try:
                if self.transfer is not None:
                    self.transfer.close()
                    self.transfer = None
            except Exception as exc:
                error[0] = str(exc)
        dist.broadcast_object_list(error, src=dist.get_process_group_ranks(group)[0], group=group)
        if error[0] is not None:
            raise RuntimeError(f"Delta disconnect failed: {error[0]}")
        if pending:
            self._seed_after_commit = True
        else:
            self.invalidate()

    def begin(
        self,
        local_shards: Mapping[str, torch.Tensor],
        *,
        live_locked: bool = False,
        frozen: dict[str, tuple] | None = None,
    ) -> None:
        if self._pending is not None:
            raise RuntimeError("A delta snapshot is already pending acknowledgement")
        self._pending_frozen = frozen or {}
        mutable = (
            {key: tensor for key, tensor in local_shards.items() if key not in self._pending_frozen}
            if self._pending_frozen
            else local_shards
        )
        acknowledged_bytes = (
            self._ack_bank.nbytes
            if self._ack_bank is not None
            else sum(t.nbytes for key, t in self._acknowledged.items() if key not in self._ack_frozen)
        )
        available = self.snapshot_budget_bytes - acknowledged_bytes
        if live_locked:
            # The synchronous Actor publication owns the model through commit/abort.
            # Keep the converter's mutable temporaries separate from these inputs.
            entries, size = shard_bank_layout(mutable.items(), self.config.bucket_bytes)
            if self._spare_bank is not None and self._spare_bank.sizes != tuple(slab.capacity for slab in entries):
                self._spare_bank = None
            self._backup = CudaShardBackup(entries, size, self._spare_bank, available, self.config.bucket_bytes)
            self._spare_bank = None
            self._pending = self._backup.targets
            self._live_inputs = CudaShardInputs(local_shards, next(iter(mutable.values())).device)
        else:
            self._spare_bank = None
            if sum(t.nbytes for t in mutable.values()) > available:
                raise ValueError("Acknowledged and pending local shard snapshots exceed their host budget")
            self._pending = {
                name: raw_shard(tensor).to(device="cpu", copy=True).view(tensor.dtype)
                for name, tensor in mutable.items()
            }
        self._pending.update((key, local_shards[key]) for key in self._pending_frozen)
        self._attempt = object()
        self._stream = None
        self._exported = False
        if not self._force_full and self._schema(self._pending) != self._schema(self._acknowledged):
            self._force_full = True

    @staticmethod
    def _schema(shards: Mapping[str, torch.Tensor]) -> tuple:
        return tuple((name, tuple(value.shape), value.dtype) for name, value in shards.items())

    def export(
        self,
        *,
        full: bool = False,
        full_names: frozenset[str] = frozenset(),
        emit: bool = True,
        _owner_group=None,
        verify: bool = False,
    ) -> Iterator[list[DeltaWeight]]:
        if self._pending is None or self._exported or self._stream is not None:
            raise RuntimeError("Export requires a fresh pending snapshot")
        self._stream = self._export_pending(
            self._attempt, full=full, full_names=full_names, emit=emit, metadata_group=_owner_group, verify=verify
        )
        return self._stream

    def _native_chunks(self, entries, *, emit, metadata_group, verify=False):
        # Only the publisher may receive tensors from routed native exports.
        # Peers must still yield exactly as many wire chunks before advancing
        # the native iterator to its next collective.
        chunks, error = [], None
        if emit or not dist.is_initialized():
            try:
                chunks = list(self._dense_chunks(entries, verify=verify))
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        status = [(len(chunks), error)]
        if dist.is_initialized():
            dist.broadcast_object_list(
                status, src=dist.get_process_group_ranks(metadata_group)[0], group=metadata_group
            )
        count, error = status[0]
        if error is not None:
            raise RuntimeError(f"Native loader group preparation failed: {error}")
        for i in range(count):
            yield chunks[i] if emit else []

    def _dense_chunks(self, entries: list, *, verify: bool = False) -> Iterator[list[DeltaWeight]]:
        """Keep native loader dependencies atomic in seeds and FULL
        verification."""
        values = dict(entries)
        groups = fusion_groups(values, getattr(self.sharded.iterator, "_hf_weight_fusion_groups", ()))
        by_name = {name: group for group in groups for name in group}
        emitted = set()
        ordinary = []

        def weight(name, *, atomic=False):
            value = values[name]
            return DeltaWeight(
                name, tuple(value.shape), value.dtype, None, value.detach().contiguous().reshape(-1), verify, atomic
            )

        for name, _ in entries:
            if name in emitted:
                continue
            group = by_name.get(name)
            if group is None:
                ordinary.append(weight(name))
                continue
            if ordinary:
                yield ordinary
                ordinary = []
            if len({values[member].dtype for member in group}) != 1:
                raise ValueError(f"Native loader dependency group has mixed dtypes: {group}")
            yield [weight(member, atomic=True) for member in group]
            emitted.update(group)
        if ordinary:
            yield ordinary

    @torch.no_grad()
    def _export_pending(
        self,
        attempt: object,
        *,
        full: bool,
        full_names: frozenset[str],
        emit: bool,
        metadata_group: dist.ProcessGroup | None,
        verify: bool,
    ) -> Iterator[list[DeltaWeight]]:
        if self._attempt is not attempt:
            raise RuntimeError("The delta export attempt is no longer active")
        if metadata_group is None:
            raise RuntimeError("Sharded Bridge export requires the Actor metadata group")
        full = full or self._force_full or bool(self.sharded.native_only_reason)
        from relax.utils.device import make_current_torch_device

        current = self._live_inputs if self.sender_pipeline_active else self._pending
        previous = self._acknowledged
        if self.sender_pipeline_active and not full:
            limit = min(self.config.bucket_bytes, self.config.gpu_budget_bytes // 4)
            previous = CudaShardInputs(previous, self._live_inputs.device, limit, bank=self._ack_bank)
        stream = (
            self.sharded.seed(current)
            if full
            else self.sharded.chunks(
                current,
                previous,
                full_names=full_names,
                metadata_group=metadata_group,
                device=make_current_torch_device(),
                max_round_bytes=self.config.bucket_bytes,
                staging_budget_bytes=self.config.staging_budget_bytes,
                gpu_budget_bytes=self.config.gpu_budget_bytes,
                atomic_group_limit_bytes=(
                    min(self.config.staging_budget_bytes, self.config.gpu_budget_bytes // 8)
                    if self.config.transport == "nccl_socket"
                    else self.config.staging_budget_bytes
                ),
            )
        )
        try:
            for entries in stream:
                if full:
                    yield from self._native_chunks(entries, emit=emit, metadata_group=metadata_group)
                else:
                    yield entries if emit else []
            if full:
                self.sharded.prepare(metadata_group)
            elif verify:
                # The native converter reads the same locked version as the
                # delta. Preserve the sparse byte counters and the FULL schema.
                for entries in self.sharded.iterator.get_hf_weight_chunks(current):
                    yield from self._native_chunks(entries, emit=emit, metadata_group=metadata_group, verify=True)
        finally:
            stream.close()
            if self.sender_pipeline_active:
                compute = torch.cuda.current_stream(self._live_inputs.device)
                if isinstance(previous, CudaShardInputs):
                    previous.join_prefetch(compute)
                self._live_read_done = compute.record_event()
        if self._backup is not None:
            self._finish_live_reads()
        self._exported = True

    @contextmanager
    def publication(self, group: dist.ProcessGroup):
        """Keep the previous bank until the outer Actor call completes on every
        rank."""
        if self._in_publication:
            yield
            return
        self._in_publication = True
        self.recipients_confirmed = True
        try:
            error = None
            try:
                yield
            except Exception as exc:
                error = exc
            reports = [None] * dist.get_world_size(group)
            dist.all_gather_object(
                reports,
                (str(error) if error is not None else None, self._pending is not None, self.recipients_confirmed),
                group=group,
            )
            if error is not None:
                raise error
            if (
                any(message is not None for message, _, _ in reports)
                or len({pending for _, pending, _ in reports}) != 1
            ):
                raise RuntimeError(f"Delta Actor publication did not complete on all source ranks: {reports}")
            if self._pending is not None:
                if all(confirmed for _, _, confirmed in reports):
                    self.commit()
                else:
                    # The original Actor retries router registration on its next
                    # publication. A partially visible version needs a new seed.
                    self.abort()
        finally:
            self._in_publication = False
            if self._pending is not None:
                self.abort()

    def finish_delivery(self) -> None:
        """Standalone backends finish here; the Actor also owns later lifecycle
        steps."""
        if not self._in_publication:
            self.commit()

    def commit(self) -> None:
        """Called once after the final common receiver completion gate."""
        if self._pending is None or not self._exported:
            raise RuntimeError("Cannot commit an incomplete or absent delta export")
        if self._backup is not None:
            if self._ack_bank is not None:
                self._spare_bank = self._ack_bank
            self._ack_bank = self._backup.storage
        else:
            self._ack_bank = None
        self._backup = self._live_inputs = None
        self._acknowledged = self._pending
        self._ack_frozen, self._pending_frozen = self._pending_frozen, {}
        self._pending = None
        self._exported = False
        self._force_full = self._seed_after_commit
        self._attempt = None
        self._stream = None
        if self._pending_version is not None:
            self._version = self._pending_version
            self._pending_version = None
            self._sequence += 1
            self._committed_deltas += int(self._pending_delta)
        self._pending_delta = False
        self._seed_after_commit = False

    def _finish_live_reads(self) -> None:
        try:
            self._backup.finish()
        finally:
            if self._live_read_done is not None:
                self._live_read_done.synchronize()
                self._live_read_done = None

    def abort(self) -> None:
        """Discard the failed target; keep the last acknowledged baseline."""
        self._attempt = None
        try:
            try:
                if self._stream is not None:
                    self._stream.close()
            finally:
                if self._backup is not None:
                    self._finish_live_reads()
                    self._spare_bank = self._backup.storage
        finally:
            self._backup = self._live_inputs = self._live_read_done = None
            self._stream = None
            self._pending = None
            self._pending_frozen = {}
            self._exported = False
            self._force_full = True
            self._pending_version = None
            self._pending_delta = False
            self._seed_after_commit = False
