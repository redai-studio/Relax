# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from time import monotonic
from typing import Any

import ray
import torch
import torch.distributed as dist
from megatron.core import mpu
from ray import ObjectRef
from ray.actor import ActorHandle

from relax.backends.megatron.misc_utils import strip_param_name_prefix
from relax.backends.sglang.weight_loader import EXPERT_SLICE_LOADER, NATIVE_SYNC_FENCE_LOADER
from relax.utils import device as device_utils
from relax.utils import megatron_bridge_utils, tracing
from relax.utils.device import make_current_torch_device
from relax.utils.distributed_utils import get_gloo_group
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger
from relax.utils.megatron_peft_utils import (
    LORA_ADAPTER_NAME,
    is_lora_adapter_mode,
    is_lora_adapter_param,
    is_lora_enabled,
    is_lora_merge_mode,
)
from relax.utils.memory_utils import clear_memory
from relax.utils.quant_cast.routed_fp8 import is_routed_blockwise_fp8
from relax.utils.reloadable_process_group import destroy_process_groups, reload_process_groups, retain_process_groups

from ..sglang import FlattenedTensorBucket, FlattenedTensorMetadata, MultiprocessingSerializer
from .colocate_full import MixedFull
from .expert_layout import DirectExpertLayout, direct_expert_chunk, expert_slice_chunk
from .expert_routing import ExpertLayout, validate_native_server_layout, validate_server_layout
from .hf_weight_iterator_base import HfWeightIteratorBase
from .ipc import dispatch_typed_buckets
from .ipc_allocator import IpcBucketAllocator
from .lora_adapter_sync import LoraAdapterSync
from .update_weight_from_distributed import (
    connect_rollout_engines_from_distributed,
    disconnect_rollout_engines_from_distributed,
    post_process_weights,
    update_weights_from_distributed,
)
from .utils import (
    agree_actor_weight_retention,
    drain_ipc_refs,
    ipc_engines_are_local,
    raise_if_any_rank_failed,
    run_with_distributed_error_check,
    validate_colocate_ipc_completion,
    validate_sglang_weight_sync_support,
)


logger = get_logger(__name__)


class UpdateWeightFromTensor:
    """Update rollout engines from tensor dict:

    load(dict→GPU) → broadcast PP/EP(GPU NCCL) → gather TP(GPU NCCL) → convert HF(GPU) → send.
    Colocated: GPU→CPU serialize → gather_object(Gloo CPU, collects from rollout_num_gpus_per_engine ranks) → Ray IPC to engine.
    Distributed: GPU NCCL broadcast to remote engines.
    """

    def __init__(
        self,
        args: Namespace,
        model: Sequence[torch.nn.Module],
        weights_getter: Callable[[], Mapping[str, torch.Tensor]],
        *,
        model_name: str,
        quantization_config: dict[str, int | str | list[str]] | None,
    ) -> None:
        """Compute param buckets.

        IPC Gloo groups are created later in ``connect_rollout_engines`` once
        ``engine_gpu_counts`` is known.
        """
        self.args = args
        self.model = model
        self.weights_getter = weights_getter
        self.model_name = model_name
        self.quantization_config = quantization_config
        self.weight_version = 0
        self.lora_enabled = is_lora_enabled(args)
        self.lora_merge_mode = is_lora_merge_mode(args) if self.lora_enabled else False
        self.lora_adapter_mode = is_lora_adapter_mode(args) if self.lora_enabled else False

        shard_p2p_reject_reason: str | None = "disabled"
        if args.use_shard_p2p_weight_sync:
            from relax.distributed.checkpoint_service.backends.shard_p2p.common import shard_p2p_admission_reason

            shard_p2p_reject_reason = shard_p2p_admission_reason(
                args,
                lora_enabled=self.lora_enabled,
                quantization_config=quantization_config,
            )
            if dist.is_initialized():
                # Synchronize local admission across Actor ranks before deriving
                # `actor_weight_retention_requested`, `_route_experts`, and
                # `_auto_route_candidate` so per-rank probe differences never
                # diverge downstream collectives or retention checks.
                try:
                    gloo_group = get_gloo_group()
                except RuntimeError:
                    gloo_group = dist.group.WORLD
                reasons: list[str | None] = [None] * dist.get_world_size(gloo_group)
                dist.all_gather_object(reasons, shard_p2p_reject_reason, group=gloo_group)
                if any(r is not None for r in reasons):
                    shard_p2p_reject_reason = next(r for r in reasons if r is not None)
        self._use_shard_p2p = shard_p2p_reject_reason is None
        if args.use_shard_p2p_weight_sync and shard_p2p_reject_reason is not None:
            if not dist.is_initialized() or dist.get_rank() == 0:
                logger.warning(
                    "Shard P2P disabled by admission check (%s); falling back to native weight sync",
                    shard_p2p_reject_reason,
                )
        self._shard_p2p_driver: Any = None
        self._shard_p2p_source: Any = None
        self._shard_p2p_bound_engines: tuple[Any, ...] = ()
        self._shard_p2p_bound_gpu_counts: tuple[int, ...] = ()
        self._shard_p2p_receiver_layouts: tuple[dict[str, Any], ...] = ()
        self._shard_p2p_sync_seq: int = 0
        self._shard_p2p_parallel_coords: tuple[int, ...] | None = None
        self._shard_p2p_fallback_group_kinds: frozenset[str] = frozenset()
        if self._use_shard_p2p and mpu.model_parallel_is_initialized():
            from relax.distributed.checkpoint_service.backends.shard_p2p.unified_source import UnifiedMegatronSource

            self._shard_p2p_parallel_coords = UnifiedMegatronSource._parallel_coords()
        self._colocate_gpu_counts: tuple[int, ...] = ()

        # requested: a consumer needs GPU weights kept until sync completes.
        # enabled: all Actor ranks and SGLang receivers passed the checks.
        self.actor_weight_retention_requested = False if self._use_shard_p2p else args.use_direct_gpu_weight_sync
        self.actor_weight_retention_enabled = False
        self.actor_weight_retention_fallback_reason = "Actor GPU weight retention has not been validated"
        self._ipc_allocator_version: int | None = None
        self._ipc_bucket_allocator: IpcBucketAllocator | None = None
        self._colocate_ipc_reclaim = False

        # Adapter-mode incremental-sync state (base-once + adapter-delta protocol) lives in the
        # shared LoraAdapterSync helper; the backend keeps only its in-memory transport below.
        self._lora_sync = LoraAdapterSync(args, model) if self.lora_adapter_mode else None

        self._route_experts = False if self._use_shard_p2p else args.colocate_expert_weight_routing
        self._auto_expert_routing = False
        self._auto_route_candidate = (
            not self._use_shard_p2p
            and not self._route_experts
            and args.colocate
            and args.megatron_to_hf_mode == "bridge"
            and not self.lora_enabled
            and (not quantization_config or is_routed_blockwise_fp8(quantization_config))
            and not args.rollout_external
            and isinstance(getattr(args, "num_experts", None), int)
            and args.num_experts > 0
        )
        self._expert_routing_placement = None
        self._expert_routing_group = None
        self.process_groups_for_update = None
        self._sync_groups_configured = False
        if self._route_experts and (
            not args.colocate
            or args.megatron_to_hf_mode != "bridge"
            or "kimik3" not in model_name.lower().replace("_", "").replace("-", "")
            or self.lora_enabled
            or (quantization_config or {}).get("format") != "mxfp4-pack-quantized"
            or args.rollout_external
        ):
            raise ValueError("Expert routing supports only colocated Kimi K3 MXFP4 Bridge full-parameter training")

        self._hf_weight_iterator = HfWeightIteratorBase.create(
            args=args, model=model, model_name=model_name, quantization_config=quantization_config
        )

        self._direct_expert_layout: DirectExpertLayout | None = None

        self._ipc_gather_group = None
        self._ipc_placement = None
        self._ipc_gather_src = None
        self._ipc_engine = None
        self._model_update_groups = None
        self._colocate_remote_full = False
        self._uncertain_group_removal: str | None = None
        self.distributed_rollout_engines: list[ActorHandle] = []

    def retire_for_replay(self) -> None:
        """Drop updater-owned transports after the last weight push has drained."""
        if self._shard_p2p_driver is not None:
            self._shard_p2p_driver.close()
        for group in self.process_groups_for_update or ():
            group._keep_alive_for_weight_sync = False
        for group in (self._model_update_groups, self._expert_routing_group, self._ipc_gather_group):
            if group is not None and group is not dist.group.WORLD:
                dist.destroy_process_group(group)

    def prepare_for_recovery(
        self,
        rollout_engines: Sequence[ActorHandle],
        rollout_engine_lock: ActorHandle,
        engine_gpu_counts: Sequence[int],
        engine_gpu_offsets: Sequence[int],
    ) -> None:
        """Reconnect an idle transport for replay from the committed CPU
        snapshot."""
        if self.lora_enabled and self.lora_adapter_mode:
            raise NotImplementedError("Colocate recovery does not support LoRA adapter mode")
        self._hf_weight_iterator.param_filter.reset()
        if self._model_update_groups is not None:
            dist.destroy_process_group(self._model_update_groups)
            self._model_update_groups = None
        self._ipc_engine = None
        self.actor_weight_retention_enabled = False
        self._shard_p2p_bound_engines = ()
        self._shard_p2p_receiver_layouts = ()
        self.connect_rollout_engines(
            rollout_engines,
            rollout_engine_lock,
            engine_gpu_counts=engine_gpu_counts,
            engine_gpu_offsets=engine_gpu_offsets,
        )

    def connect_rollout_engines(
        self,
        rollout_engines: Sequence[ActorHandle],
        rollout_engine_lock: ActorHandle,
        engine_gpu_counts: Sequence[int] | None = None,
        engine_gpu_offsets: Sequence[int] | None = None,
        *,
        mixed_full: MixedFull | None = None,
    ) -> None:
        """Split colocated/distributed engines.

        Global source rank (DP=TP=PP=0) creates NCCL for distributed. Map ranks
        to colocated IPC engines.
        """
        self._colocate_ipc_reclaim = False
        if list(rollout_engines) != getattr(self, "rollout_engines", []):
            self._hf_weight_iterator.param_filter.reset()
        self.rollout_engines = rollout_engines
        explicit_placement = engine_gpu_counts is not None and engine_gpu_offsets is not None
        if getattr(self, "_auto_expert_routing", False):
            self._hf_weight_iterator.configure_expert_routing(None)
            self._route_experts = self._auto_expert_routing = False
        if self._route_experts and (engine_gpu_counts is None or engine_gpu_offsets is None):
            raise ValueError("Expert routing requires explicit engine GPU counts and offsets")

        if engine_gpu_counts is None:
            engine_gpu_counts = [self.args.rollout_num_gpus_per_engine] * len(rollout_engines)
        if engine_gpu_offsets is None:
            # Fallback: assume engines are densely packed (no placeholder gaps).
            engine_gpu_offsets = []
            offset = 0
            for c in engine_gpu_counts:
                engine_gpu_offsets.append(offset)
                offset += c

        # Route via CUDA IPC only for engines on the same Ray node as the actor;
        # cross-node IPC fails with cudaErrorMapBufferObjectFailed.
        group = get_gloo_group()
        receiver_layouts = None
        if mixed_full is None:
            node = ray.get_runtime_context().get_node_id()
            requested = self.actor_weight_retention_requested
            routed_fp8 = is_routed_blockwise_fp8(self.quantization_config or {})
            receiver_inputs = (
                (
                    requested,
                    engine_gpu_counts,
                    engine_gpu_offsets,
                    self.args.rollout_num_gpus_per_engine,
                    self.quantization_config,
                )
                if requested or routed_fp8
                else None
            )
            reason = self.actor_weight_retention_fallback_reason if requested else None
            if requested and (self._route_experts or (self.lora_enabled and self.lora_adapter_mode)):
                reason = "LoRA adapters or explicit expert routing requires the original lifecycle"
            status = (reason, self.actor_weight_retention_enabled)
            infos = [None] * dist.get_world_size(group)
            dist.all_gather_object(infos, (node, receiver_inputs, status), group=group)
            gathered_actor_node_ids, peer_inputs, statuses = zip(*infos, strict=True)
            if any(inputs != receiver_inputs for inputs in peer_inputs):
                raise RuntimeError("Actor ranks disagree on weight retention settings or routed FP8 layout")
            engine_node_ids = [
                info.get("node_id", "")
                for info in ray.get([engine.get_pid_and_node_id.remote() for engine in rollout_engines])
            ]
            if requested and all(reason is None for reason, _ in statuses):
                receiver_layouts, reason = _query_receiver_layouts(
                    rollout_engines,
                    group,
                    validate=lambda layouts: validate_sglang_weight_sync_support(
                        gathered_actor_node_ids,
                        engine_node_ids,
                        engine_gpu_counts,
                        engine_gpu_offsets,
                        layouts,
                        self.args.rollout_num_gpus_per_engine,
                        quantization_config=self.quantization_config,
                    ),
                )
                statuses = [(reason, was_enabled) for _, was_enabled in statuses]
            self.actor_weight_retention_enabled = agree_actor_weight_retention(requested, statuses, group)
            if requested and dist.get_rank(group) == 0:
                logger.info(
                    "Actor weight retention requested=%s enabled=%s overlap=%s",
                    requested,
                    self.actor_weight_retention_enabled,
                    self.args.use_direct_gpu_weight_sync,
                )

            # Separate GPU pools can share a Ray node. Only colocated engines
            # have GPU offsets that can be interpreted as actor ranks for IPC.
            colocate_engine_nums = 0
            if self.args.colocate:
                actor_node_id_set = {nid for nid in gathered_actor_node_ids if nid}
                for engine_node_id in engine_node_ids:
                    if not engine_node_id or engine_node_id not in actor_node_id_set:
                        break
                    colocate_engine_nums += 1
        else:
            # Engine ownership comes from their PG, even on the same Ray node.
            colocate_engine_nums = mixed_full.shared_count

        self.use_distribute = len(rollout_engines) > colocate_engine_nums
        self._colocate_remote_full = mixed_full is not None
        if self._route_experts and self.use_distribute:
            raise ValueError("Expert routing does not support mixed remote/colocated engines")

        self.rollout_engines = rollout_engines[:colocate_engine_nums]
        distributed_engines = rollout_engines[colocate_engine_nums:]
        if self.use_distribute:
            if mixed_full is None:
                self._is_distributed_src_rank = (
                    mpu.get_data_parallel_rank(with_context_parallel=True) == 0
                    and mpu.get_tensor_model_parallel_rank() == 0
                    and mpu.get_pipeline_model_parallel_rank() == 0
                )
                # Recovery may have replaced dead actors. Clean up through the live receivers.
                self.distributed_rollout_engines = distributed_engines
                self.disconnect_distributed_group()
                self._group_name = "slime"
            else:
                # The training rank that owns the FULL lease also owns the remote group.
                # Megatron's DP group can be unloaded during weight export.
                self._is_distributed_src_rank = dist.get_rank(group=get_gloo_group()) == 0
                if self._model_update_groups is not None and self._group_name != mixed_full.group_name:
                    raise RuntimeError("Old rollout weight-update group still connected")
                self._group_name = mixed_full.group_name

            error = None
            if self._is_distributed_src_rank and self._model_update_groups is None:
                connection_options = (
                    {
                        "max_retries": 1,
                        "timeout_secs": Envs.RELAX_COLOCATE_NCCL_TIMEOUT_SECS,
                        "remember_group": lambda group: setattr(self, "_model_update_groups", group),
                    }
                    if self._colocate_remote_full
                    else {}
                )
                try:
                    connected = connect_rollout_engines_from_distributed(
                        self.args,
                        self._group_name,
                        distributed_engines,
                        engine_gpu_counts=engine_gpu_counts[colocate_engine_nums:],
                        **connection_options,
                    )
                    if mixed_full is None:
                        self._model_update_groups = connected
                    elif self._model_update_groups is None:
                        # remember_group published the handle before the receiver ACKs.
                        # A late ACK must not put an aborted group back into service.
                        raise RuntimeError(f"Colocate group {self._group_name} was aborted during setup")
                except Exception as exc:
                    if mixed_full is None:
                        raise
                    error = str(exc)
            if mixed_full is not None:
                self._wait_for_ipc([], error=error, all_ranks=True)
        elif mixed_full is None:
            self.disconnect_distributed_group()
        self.distributed_rollout_engines = distributed_engines

        colocate_gpu_offsets = engine_gpu_offsets[:colocate_engine_nums]
        colocate_gpu_counts = engine_gpu_counts[:colocate_engine_nums]
        self._colocate_gpu_counts = tuple(colocate_gpu_counts)
        self._ipc_engines_local = mixed_full is None and ipc_engines_are_local(
            gathered_actor_node_ids, engine_node_ids[:colocate_engine_nums], colocate_gpu_counts, colocate_gpu_offsets
        )
        prev_sync_pgs = getattr(self, "process_groups_for_update", None)
        shard_p2p_disabled = False
        sp2p_layouts: list[dict] | None = None
        sp2p_err: str | None = None
        self._shard_p2p_receiver_layouts = ()
        if self.use_distribute and getattr(self, "_shard_p2p_driver", None) is not None:
            from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import (
                retire_rollout_engines,
            )

            rank = dist.get_rank(group=group)
            prev_engines = self._shard_p2p_bound_engines if rank == 0 else ()
            prev_counts = self._shard_p2p_bound_gpu_counts
            if rank == 0 and len(prev_counts) != len(prev_engines):
                prev_counts = (self.args.rollout_num_gpus_per_engine,) * len(prev_engines)
            launcher = (
                self._make_shard_p2p_rpc_launcher(prev_engines, prev_counts) if rank == 0 and prev_engines else None
            )
            retire_rollout_engines(
                prev_engines,
                launcher,
                ray.get,
                rank=rank,
                group=group,
                expected_gpu_counts=prev_counts if rank == 0 else (),
                timeout_s=15.0,
            )
            self._shard_p2p_driver.close()
            self._shard_p2p_driver = None
            self._shard_p2p_bound_engines = ()
            self._shard_p2p_bound_gpu_counts = ()
        if not self.use_distribute and self.rollout_engines:
            # Defensive cross-rank guard in case `_use_shard_p2p` diverged after
            # __init__ before conditional collectives (e.g. _query_receiver_layouts
            # or expert routing).
            sp2p_flags = [None] * dist.get_world_size(group)
            dist.all_gather_object(sp2p_flags, bool(getattr(self, "_use_shard_p2p", False)), group=group)
            if not all(sp2p_flags):
                if getattr(self, "_shard_p2p_driver", None) is not None:
                    self._shard_p2p_driver.close()
                    self._shard_p2p_driver = None
                    self._shard_p2p_bound_engines = ()
                    self._shard_p2p_bound_gpu_counts = ()
                if any(sp2p_flags):
                    self._auto_route_candidate = False
                    self._route_experts = False
                if getattr(self, "_use_shard_p2p", False):
                    self._use_shard_p2p = False
                    shard_p2p_disabled = True
        if getattr(self, "_use_shard_p2p", False) and not self.use_distribute and self.rollout_engines:
            from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import (
                retire_rollout_engines,
                validate_shard_p2p_server_infos,
            )

            # Query live receiver layouts so YAML --sglang-config overrides (e.g.
            # non-CUDA device, plain DP, DP-attention + PP > 1) cleanly disable
            # Shard P2P and fall back to native sync.
            sp2p_layouts, sp2p_err = _query_receiver_layouts(self.rollout_engines, group)
            sp2p_reject = (
                f"receiver layout query failed ({sp2p_err})"
                if sp2p_err is not None
                else validate_shard_p2p_server_infos(sp2p_layouts, require_loader=False)
            )
            if sp2p_reject is not None:
                if self._shard_p2p_driver is not None:
                    rank = dist.get_rank(group=group)
                    launcher = (
                        self._make_shard_p2p_rpc_launcher(self.rollout_engines, colocate_gpu_counts)
                        if rank == 0 and self.rollout_engines
                        else None
                    )
                    retire_rollout_engines(
                        self.rollout_engines if rank == 0 else (),
                        launcher,
                        ray.get,
                        rank=rank,
                        group=group,
                        expected_gpu_counts=colocate_gpu_counts if rank == 0 else (),
                        timeout_s=15.0,
                    )
                self._use_shard_p2p = False
                shard_p2p_disabled = True
                self._shard_p2p_bound_engines = ()
                self._shard_p2p_bound_gpu_counts = ()
                if self._shard_p2p_driver is not None:
                    try:
                        self._shard_p2p_driver.close()
                    except Exception as close_exc:
                        logger.warning("Failed to close Shard P2P driver during admission fallback: %s", close_exc)
                    self._shard_p2p_driver = None
                for pg in getattr(self, "process_groups_for_update", None) or ():
                    pg._keep_alive_for_weight_sync = False
                self.process_groups_for_update = None
                self._sync_groups_configured = False
                self._shard_p2p_fallback_group_kinds = frozenset()
                if dist.get_rank(group=group) == 0:
                    logger.warning("Shard P2P disabled: %s; falling back to native weight sync", sp2p_reject)
            else:
                self._shard_p2p_receiver_layouts = tuple(sp2p_layouts or ())
                if tuple(self.rollout_engines) != self._shard_p2p_bound_engines:
                    self._shard_p2p_bound_engines = ()
                    self._shard_p2p_bound_gpu_counts = ()
        placement = (tuple(colocate_gpu_offsets), tuple(colocate_gpu_counts))
        from relax.hot_tune.rollout import update_directory, uses_colocate_pool

        pool = update_directory(self.args) is not None and uses_colocate_pool(self.args)
        if pool:
            pool_width = self.args.rollout_num_gpus_per_engine

            world = len(gathered_actor_node_ids)
            if (
                self.use_distribute
                or not explicit_placement
                or not colocate_engine_nums
                or colocate_engine_nums * pool_width > world
                or any(
                    set(gathered_actor_node_ids[i * pool_width : (i + 1) * pool_width]) != {node_id}
                    for i, node_id in enumerate(engine_node_ids)
                )
                or placement
                != (
                    tuple(range(0, colocate_engine_nums * pool_width, pool_width)),
                    (pool_width,) * colocate_engine_nums,
                )
            ):
                raise ValueError("Colocate updates require a dense prefix of node-local rollout receivers")
        if not pool and self._ipc_placement not in (None, placement):
            raise ValueError("Weight sync cannot reconnect with changed IPC GPU placement")

        if shard_p2p_disabled and self.args.offload_train:
            # Reconnect can disable Shard P2P after a prior Shard P2P step destroyed
            # non-retained Megatron NCCL groups (e.g. EP/ETP); wake them before
            # recomputing native Bridge's communicator closure and running native sync.
            reload_process_groups(
                timeout_minutes=self.args.distributed_timeout_minutes,
                process_groups=None,
            )
        self._configure_sync_process_groups()
        if (
            not shard_p2p_disabled
            and self.args.offload_train
            and prev_sync_pgs is not None
            and self.process_groups_for_update is None
        ):
            reload_process_groups(
                timeout_minutes=self.args.distributed_timeout_minutes,
                process_groups=None,
            )
        cached_layouts = (
            receiver_layouts
            if not self.use_distribute and isinstance(receiver_layouts, list) and receiver_layouts
            else None
        )
        if cached_layouts is None and sp2p_err is None and isinstance(sp2p_layouts, list) and sp2p_layouts:
            cached_layouts = sp2p_layouts
        if getattr(self, "_auto_route_candidate", False) and explicit_placement:
            auto_layouts = self._configure_auto_expert_routing(
                colocate_gpu_counts, colocate_gpu_offsets, receiver_layouts=cached_layouts
            )
            if cached_layouts is None and isinstance(auto_layouts, list) and auto_layouts:
                cached_layouts = auto_layouts

        if self._route_experts and not getattr(self, "_auto_expert_routing", False):
            placement = (tuple(colocate_gpu_offsets), tuple(colocate_gpu_counts))
            if self._expert_routing_placement not in (None, placement):
                raise ValueError("Expert routing cannot reconnect with changed IPC GPU placement")
            # Query the resolved runtime layout once, not once per trainer rank.
            # Broadcast failures as data so peers do not hang after a rank-0 RPC error.
            layouts, error = _query_receiver_layouts(self.rollout_engines, group)
            if error is not None:
                raise RuntimeError(f"Expert routing layout query failed: {error}")
            for config, gpu_count in zip(layouts, colocate_gpu_counts, strict=True):
                validate_server_layout(config, gpu_count, self.args.sglang_ep_size, self.args.num_experts)
            layout = ExpertLayout(
                self.args.num_experts,
                self.args.sglang_ep_size,
                tuple(colocate_gpu_offsets),
                dist.get_world_size(get_gloo_group()),
            )
            if self._expert_routing_group is None:
                self._expert_routing_group = (
                    dist.group.WORLD
                    if self.process_groups_for_update is not None
                    else dist.new_group(ranks=list(range(layout.world_size)), backend=device_utils.get_dist_backend())
                )
            self._hf_weight_iterator.configure_expert_routing(
                layout, payload_group=self._expert_routing_group, metadata_group=get_gloo_group()
            )
            self._expert_routing_placement = placement

        if not getattr(self, "_use_shard_p2p", False):
            direct_layouts = self._configure_direct_experts(colocate_gpu_counts, receiver_layouts=cached_layouts)
            if cached_layouts is None and isinstance(direct_layouts, list) and direct_layouts:
                cached_layouts = direct_layouts

        # Create IPC Gloo gather groups (only on first call; partitioning is
        # fixed across reconnects).
        if self._ipc_placement is None:
            # Reserve one Gloo group per Rollout engine once, including future Rollout slots.
            offsets, counts = placement
            if pool:
                offsets, counts = range(0, world - pool_width + 1, pool_width), [pool_width] * (world // pool_width)
            for offset, count in zip(offsets, counts, strict=True):
                group_ranks = list(range(offset, offset + count))
                new_group = dist.new_group(ranks=group_ranks, backend="gloo")
                if dist.get_rank() in group_ranks:
                    self._ipc_gather_group = new_group
                    self._ipc_gather_src = offset
            # Nonmembers also record creation: every world rank must enter
            # new_group in the same order, including on engine reconnect.
        self._ipc_placement = placement

        # Map training ranks to colocated engine actors.
        self._ipc_engine = None
        for i, engine in enumerate(self.rollout_engines):
            start = colocate_gpu_offsets[i]
            end = start + colocate_gpu_counts[i]
            if start <= dist.get_rank() < end:
                self._ipc_engine = engine

        if mixed_full is None:
            self._configure_colocate_ipc_reclaim(
                gathered_actor_node_ids,
                engine_node_ids,
                colocate_gpu_counts,
                colocate_gpu_offsets,
                receiver_layouts=cached_layouts,
            )
        else:
            self._colocate_ipc_reclaim = False

    def _configure_colocate_ipc_reclaim(
        self,
        actor_nodes: Sequence[str],
        engine_nodes: Sequence[str],
        counts: Sequence[int],
        offsets: Sequence[int],
        *,
        receiver_layouts: list[dict] | None = None,
    ) -> None:
        """Agree on standard CUDA IPC completion support once per
        connection."""
        self._colocate_ipc_reclaim = False
        if (
            not self.args.colocate
            or self.use_distribute
            or getattr(self, "_use_shard_p2p", False)
            or self._route_experts
            or self.actor_weight_retention_enabled
            or (self.lora_enabled and self.lora_adapter_mode)
            or not self.rollout_engines
        ):
            return
        group = get_gloo_group()
        ready = torch.tensor(
            [
                int(
                    torch.cuda.is_available()
                    and device_utils.get_accelerator_type() == device_utils.AcceleratorType.CUDA
                )
            ],
            dtype=torch.int32,
            device="cpu",
        )
        # Placeholder ranks must take the same fence/error collectives as senders.
        dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=group)
        if not ready.item():
            return
        reason = None
        if not receiver_layouts:
            receiver_layouts, reason = _query_receiver_layouts(self.rollout_engines, group)
        if reason is None:
            reason = validate_colocate_ipc_completion(
                actor_nodes, engine_nodes, counts, offsets, receiver_layouts, self.args.rollout_num_gpus_per_engine
            )
        self._colocate_ipc_reclaim = reason is None
        if reason is not None and dist.get_rank(group=group) == 0:
            logger.info("Standard colocate IPC reclamation unavailable: %s", reason)

    def _retain_shard_p2p_fallback_groups(
        self, *, required_group_kinds: frozenset[str] = frozenset({"tp", "pp"})
    ) -> None:
        """Retain only the exact NCCL group kinds (`tp`, `pp`, `ep`, `etp`)
        required by Shard P2P native GPU fallback."""
        for group in getattr(self, "process_groups_for_update", None) or ():
            group._keep_alive_for_weight_sync = False
        metadata_group = get_gloo_group()
        groups: list[Any] = []
        ready = False

        def _maybe_add(kind: str, group_fn: Any, size_fn: Any) -> None:
            if kind not in required_group_kinds:
                return
            group = group_fn()
            if group is None:
                return
            if hasattr(group, "group") and group.group is None:
                size = len(group.group_info["ranks"])
            else:
                size = int(size_fn())
            if size > 1 and all(existing is not group for existing in groups):
                groups.append(group)

        try:
            ready = (
                torch.cuda.is_available()
                and torch.version.hip is None
                and dist.is_initialized()
                and dist.get_backend(group=dist.group.WORLD) == "nccl"
            )
            if ready and required_group_kinds:
                _maybe_add("tp", mpu.get_tensor_model_parallel_group, mpu.get_tensor_model_parallel_world_size)
                _maybe_add("pp", mpu.get_pipeline_model_parallel_group, mpu.get_pipeline_model_parallel_world_size)
                _maybe_add("ep", mpu.get_expert_model_parallel_group, mpu.get_expert_model_parallel_world_size)
                _maybe_add("etp", mpu.get_expert_tensor_parallel_group, mpu.get_expert_tensor_parallel_world_size)
        except (AttributeError, RuntimeError, TypeError):
            ready = False
        agreed = torch.tensor([int(ready)], dtype=torch.int32, device="cpu")
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=metadata_group)
        if agreed.item():
            self.process_groups_for_update = (
                retain_process_groups(groups, metadata_group=metadata_group) if groups else ()
            )
        else:
            self.process_groups_for_update = () if not required_group_kinds else None
        self._shard_p2p_fallback_group_kinds = frozenset(required_group_kinds) if agreed.item() else frozenset()
        if dist.get_rank(group=metadata_group) == 0:
            n_pgs = 0 if self.process_groups_for_update is None else len(self.process_groups_for_update)
            label = "/".join(sorted(required_group_kinds)) or "none"
            logger.info(
                "Weight sync communicator plan (Shard P2P): retain %d groups (requested=%s)",
                n_pgs,
                label,
            )

    def disconnect_distributed_group(
        self, group_name: str | None = None, *, failed_receiver_ids: set[str] | None = None
    ) -> None:
        if group_name is not None and getattr(self, "_uncertain_group_removal", None) == group_name:
            raise RuntimeError(f"Removal of weight-update group {group_name} failed without all acknowledgments")
        if self._model_update_groups is None or (group_name is not None and self._group_name != group_name):
            return
        # Remote acknowledgments can fail after the local handle has been destroyed.
        strict = group_name is not None
        cleanup = {"on_local_destroy": lambda: setattr(self, "_model_update_groups", None)} if strict else {}
        engines = self.distributed_rollout_engines
        if failed_receiver_ids:
            engines = [engine for engine in engines if engine._actor_id.hex() not in failed_receiver_ids]
        try:
            disconnect_rollout_engines_from_distributed(
                self.args,
                self._group_name,
                self._model_update_groups,
                engines,
                strict=strict,
                **cleanup,
            )
        except Exception:
            self._uncertain_group_removal = group_name
            raise
        self._model_update_groups = None

    def abort_colocate_group(self, group_name: str) -> None:
        group = self._model_update_groups
        if group is None and getattr(self, "_uncertain_group_removal", None) == group_name:
            return  # Local destroy completed before the remote ACK failed.
        if group is None or self._group_name != group_name:
            raise RuntimeError(f"Colocate group {group_name} is not connected, abort unconfirmed")
        # Abort can unblock the receiver ACK while setup is still waiting.
        self._model_update_groups = None
        group.abort()
        dist.destroy_process_group(group)

    def _configure_sync_process_groups(self) -> None:
        """Retain the audited iterator's communicator closure, independently of
        whether this receiver supports expert routing."""
        if getattr(self, "_use_shard_p2p", False) and not getattr(self, "use_distribute", False):
            if self.args.check_shard_p2p_weight_consistency and self.weight_version == 0:
                # Keep Megatron NCCL PGs active for v=1 ONLY so `--check-shard-p2p-weight-consistency`
                # can seed golden native Bridge weights once; switched to minimal TP/PP groups after v=1.
                for group in getattr(self, "process_groups_for_update", None) or ():
                    group._keep_alive_for_weight_sync = False
                self.process_groups_for_update = None
                self._sync_groups_configured = False
                return
            self._retain_shard_p2p_fallback_groups()
            self._sync_groups_configured = False
            return
        if (
            not self.args.offload_train
            or not self.args.colocate
            or not getattr(self.args, "num_experts", None)
            or self.args.megatron_to_hf_mode != "bridge"
            or self.args.rollout_external
            or self.use_distribute
            or self.lora_enabled
        ):
            for group in getattr(self, "process_groups_for_update", None) or ():
                group._keep_alive_for_weight_sync = False
            self.process_groups_for_update = None
            self._sync_groups_configured = False
            return
        if getattr(self, "_sync_groups_configured", False):
            return
        for group in getattr(self, "process_groups_for_update", None) or ():
            group._keep_alive_for_weight_sync = False
        self.process_groups_for_update = None
        metadata_group = get_gloo_group()
        groups = []
        ready = False
        try:
            configure = getattr(self._hf_weight_iterator, "weight_sync_process_groups", None)
            ready = (
                torch.cuda.is_available()
                and torch.version.hip is None
                and dist.get_backend(group=dist.group.WORLD) == "nccl"
                and configure is not None
            )
            if ready:
                groups = configure()
        except (AttributeError, RuntimeError, TypeError):
            ready = False
        agreed = torch.tensor([int(ready)], dtype=torch.int32, device="cpu")
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=metadata_group)
        if agreed.item():
            self.process_groups_for_update = retain_process_groups(groups, metadata_group=metadata_group)
        self._sync_groups_configured = True
        if dist.get_rank(group=metadata_group) == 0:
            logger.info(
                "Weight sync communicator plan: %s",
                "full reload"
                if self.process_groups_for_update is None
                else f"retain {len(self.process_groups_for_update)} PP/EP/TP/ETP groups",
            )

    def _configure_auto_expert_routing(
        self,
        gpu_counts: Sequence[int],
        gpu_offsets: Sequence[int],
        *,
        receiver_layouts: list[dict] | None = None,
    ) -> list[dict] | None:
        """Negotiate expert routing before updating receiver weights."""
        group = get_gloo_group()
        if self.use_distribute or (self.quantization_config and not self._ipc_engines_local):
            if dist.get_rank(group=group) == 0:
                reason = "remote rollout engines" if self.use_distribute else "an IPC engine spans multiple nodes"
                logger.info("Automatic expert routing disabled: %s. Falling back to standard weight sync.", reason)
            return None
        if self.actor_weight_retention_enabled:
            # Routed updates can resume generation before the Actor releases its GPU source.
            if dist.get_rank(group=group) == 0:
                logger.info("Automatic expert routing disabled for retained Actor weights")
            return None
        configure = getattr(self._hf_weight_iterator, "configure_expert_routing", None)
        ready = torch.tensor(
            [
                int(
                    configure is not None
                    # Routed EDP replicas elect one sender, but FSDP gathers
                    # require every shard owner to participate.
                    and not getattr(self.args, "use_megatron_fsdp", False)
                    and torch.cuda.is_available()
                    and torch.version.hip is None
                    and mpu.get_expert_tensor_parallel_world_size() == 1
                    and mpu.get_expert_model_parallel_world_size() > 1
                    and dist.get_backend(group=dist.group.WORLD) == "nccl"
                )
            ],
            dtype=torch.int32,
            device="cpu",
        )
        dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=group)
        if not ready.item():
            return None
        receivers, reason = (
            _query_receiver_layouts(self.rollout_engines, group) if not receiver_layouts else (receiver_layouts, None)
        )
        queried_layouts = receivers if reason is None and receivers else None
        layout = None
        try:
            if reason is not None or not receivers or len(receivers) != len(gpu_counts):
                raise ValueError(reason or "Missing receiver placement/layout")
            ep_size = receivers[0]["ep_size"]
            for config, count in zip(receivers, gpu_counts, strict=True):
                validate_native_server_layout(config, count, ep_size, self.args.num_experts, self.quantization_config)
            layout = ExpertLayout(
                self.args.num_experts,
                ep_size,
                tuple(gpu_offsets),
                dist.get_world_size(group=group),
                blockwise_fp8=bool(self.quantization_config),
            )
            configure(layout, payload_group=dist.group.WORLD, metadata_group=group, allow_replicas=True)
        except (ValueError, TypeError, KeyError, RuntimeError) as error:
            reason = str(error)
            layout = None
        agreed = torch.tensor([int(layout is not None)], dtype=torch.int32, device="cpu")
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
        if agreed.item():
            self._route_experts = self._auto_expert_routing = True
            self._expert_routing_placement = (tuple(gpu_offsets), tuple(gpu_counts))
        else:
            configure(None)
        if dist.get_rank(group=group) == 0:
            logger.info(
                "Weight sync %s expert routing: %s",
                "FP8" if self.quantization_config else "BF16",
                layout if self._auto_expert_routing else reason or "peer rejected",
            )
        return queried_layouts

    def _configure_direct_experts(
        self, gpu_counts: Sequence[int], *, receiver_layouts: list[dict] | None = None
    ) -> list[dict] | None:
        """Negotiate one fast path using actual training and receiver
        capabilities."""
        configure = getattr(self._hf_weight_iterator, "configure_direct_experts", None)
        self._direct_expert_layout = None
        if (
            not self.args.colocate
            or self.use_distribute
            or self._route_experts
            or self.lora_enabled
            or self.quantization_config
        ):
            if configure is not None:
                configure(None)
            return None
        group = get_gloo_group()
        ready = torch.tensor(
            [int(configure is not None and bool(getattr(self._hf_weight_iterator, "_bf16_expert_buckets", None)))],
            dtype=torch.int32,
            device="cpu",
        )
        dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=group)
        if not ready.item():
            if configure is not None:
                configure(None)
            return None
        receivers, reason = (
            _query_receiver_layouts(self.rollout_engines, group) if not receiver_layouts else (receiver_layouts, None)
        )
        queried_layouts = receivers if reason is None and receivers else None
        layout = None
        if reason is None:
            try:
                layouts = [DirectExpertLayout.from_receiver(config) for config in receivers]
                if (
                    not layouts
                    or len(layouts) != len(gpu_counts)
                    or any(item != layouts[0] for item in layouts)
                    or any(item.tp_size != count for item, count in zip(layouts, gpu_counts, strict=True))
                ):
                    raise ValueError("Direct experts require identical receiver geometry and matching TP placement")
                layout = layouts[0]
            except (ValueError, TypeError) as error:
                reason = str(error)
        try:
            enabled = configure(layout)
        except Exception as error:
            # Mapping/schema validation is local. Reject collectively before
            # any rank starts a packed gather with a different source plan.
            enabled = False
            reason = str(error)
            logger.warning("Direct expert source rejected: %s", reason)
        agreed = torch.tensor([int(enabled)], dtype=torch.int32, device="cpu")
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
        if agreed.item():
            self._direct_expert_layout = layout
        else:
            configure(None)
        if dist.get_rank(group=group) == 0:
            logger.info(
                "Weight sync selected %s: %s",
                "packed BF16 direct" if self._direct_expert_layout else "standard HF",
                self._direct_expert_layout or reason or "source expert mapping/geometry requires HF loading",
            )
        return queried_layouts

    @torch.no_grad()
    @tracing.traced(tracing.stages.actor_publish_weights)
    def update_weights(
        self, *, live_weights: dict[str, torch.Tensor] | None = None, backup_done: torch.cuda.Event | None = None
    ) -> None:
        """Version++, flush caches, process buckets with pipelining.

        Pipelining: overlap chunk N's IPC transfer with chunk N+1's HF
        conversion + serialization + Gloo gather.  At most two chunks'
        GPU tensors are alive simultaneously (bounded by
        ``update_weight_buffer_size``). Routed experts complete each IPC before
        advancing the iterator to agree on failures before the next collective.

        In LoRA merge mode the adapters are folded into the base weights during
        HF export so the rollout engine serves one merged model; otherwise all
        weights are sent as-is.
        """
        # LoRA adapter mode has its own base-once + adapter-delta sync protocol.
        if self.lora_enabled and self.lora_adapter_mode:
            self._update_weights_adapter_mode()
            return

        if getattr(self, "_use_shard_p2p", False) and not getattr(self, "use_distribute", False):
            self._update_weights_shard_p2p()
            return

        self.weight_version += 1
        self._hf_weight_iterator.param_filter.begin(("rollout",), get_gloo_group())
        retained = live_weights is not None
        pack_error_group = get_gloo_group() if retained else None
        if retained and self.quantization_config and self._ipc_engine is not None:
            self._ipc_bucket_allocator = run_with_distributed_error_check(
                lambda: IpcBucketAllocator(
                    make_current_torch_device(),
                    live_weights.values(),
                    reuse_singleton_min_bytes=(self.args.update_weight_buffer_size + 1) // 2,
                ),
                pack_error_group,
            )
            self._ipc_allocator_version = self.weight_version

        # Pause/flush must cover both IPC and distributed-broadcast engines,
        # otherwise NCCL-path engines see torn reads and stale radix-KV cache.
        all_engines = list(self.rollout_engines) + list(self.distributed_rollout_engines)
        remote_full = getattr(self, "_colocate_remote_full", False)

        rank = dist.get_rank(group=get_gloo_group())
        reclaim_ipc = not retained and not self._route_experts and self._colocate_ipc_reclaim

        def call_engines(method: str, **kwargs) -> None:
            if self._route_experts or retained or remote_full:
                self._call_engines_and_wait(all_engines, method, **kwargs)
            elif rank == 0:
                ray.get([getattr(engine, method).remote(**kwargs) for engine in all_engines])

        # Explicit expert routing uses post-processing instead of an update session.
        explicit_expert_routing = self._route_experts and not getattr(self, "_auto_expert_routing", False)
        postprocess_weights = explicit_expert_routing or (
            not self._route_experts
            and self.quantization_config
            and self.quantization_config["quant_method"] == "compressed-tensors"
        )
        call_engines("pause_generation")
        call_engines("flush_cache")
        if postprocess_weights:
            call_engines("post_process_weights", restore_weights_before_load=True, post_process_quantization=False)
        if not explicit_expert_routing:
            call_engines("begin_weight_update")
        dist.barrier(group=get_gloo_group())

        megatron_local_weights = live_weights if retained else self.weights_getter()

        if self.lora_enabled and self.lora_merge_mode:
            renamed = {strip_param_name_prefix(k): v for k, v in megatron_local_weights.items()}
            adapter_keys = [k for k in renamed if is_lora_adapter_param(k)]
            n_expert = sum(1 for k in adapter_keys if ".experts." in k)
            logger.info(
                "[lora-merge] colocate sync v=%d: %d/%d backup tensors are LoRA adapters "
                "(%d non-expert + %d expert) available for splicing",
                self.weight_version,
                len(adapter_keys),
                len(renamed),
                len(adapter_keys) - n_expert,
                n_expert,
            )
            n_adapter_backup = len(adapter_keys)
            if n_adapter_backup == 0:
                logger.error(
                    "[lora-merge] NO adapter tensors in backup dict — merge would degrade to "
                    "base-only. Check adapter naming / weights_getter output."
                )
            export_ctx = megatron_bridge_utils.splice_adapter_weights(renamed)
        else:
            export_ctx = nullcontext()

        # Pipeline: when chunk N's IPC refs are in-flight on the engine,
        # chunk N+1's HF conversion + serialize + gather can proceed in
        # parallel.  We defer ``ray.get`` to the *next* iteration so the
        # two stages overlap.
        prev_refs: list[ObjectRef] = []
        prev_long_lived_tensors = None
        current_refs: list[ObjectRef] = []
        long_lived_tensors = None
        hf_named_tensors = None
        try:
            with export_ctx:
                hf_chunks = (
                    self._hf_weight_iterator.get_hf_weight_chunks(megatron_local_weights, backup_done=backup_done)
                    if retained
                    else self._hf_weight_iterator.get_hf_weight_chunks(megatron_local_weights)
                )
                if remote_full:
                    self._send_hf_chunk_stream(hf_chunks)
                else:
                    for hf_named_tensors in hf_chunks:
                        dispatch_errors = []
                        current_refs, long_lived_tensors = self._send_hf_params(
                            hf_named_tensors, dispatch_errors=dispatch_errors, pack_error_group=pack_error_group
                        )
                        if self._route_experts:
                            self._wait_for_ipc(current_refs, error="; ".join(dispatch_errors) or None)
                            current_refs = []
                        else:
                            self._wait_for_ipc(
                                prev_refs,
                                error=("; ".join(dispatch_errors) or None) if retained else None,
                                all_ranks=retained,
                            )
                            prev_refs = []
                            if dispatch_errors and not retained:
                                self._wait_for_ipc(current_refs, error="; ".join(dispatch_errors))
                        prev_long_lived_tensors = long_lived_tensors
                        prev_refs, current_refs = current_refs, []
                        if self._route_experts:
                            prev_long_lived_tensors = long_lived_tensors = None
                        if self._route_experts or retained:
                            # The IPC payload keeps its backing storage alive until ACK.
                            del hf_named_tensors
                        device_utils.maybe_backend_barrier_on_weight_chunk(group=get_gloo_group())
                    self._wait_for_ipc(prev_refs, all_ranks=retained)
                    prev_refs = []
        finally:
            # Conversion or ACK failures must not release storage while an
            # already submitted receiver is still reading it. No additional
            # waits occur on the successful pipelined path.
            drain_ipc_refs(prev_refs + current_refs)
            del prev_long_lived_tensors, long_lived_tensors
        if reclaim_ipc:
            # The final exported chunk may otherwise survive until this method returns.
            del hf_named_tensors, hf_chunks

        # All ranks must finish sending before rank 0 triggers Marlin repack,
        # otherwise engines in slower gather groups may still be processing
        # weight chunks when their parameters get reshaped by post_process.
        dist.barrier(group=get_gloo_group())

        # int4/fp4 post_process
        defer_generation = (
            getattr(self.args, "inference_recovery", False) and self.args.colocate and not self.args.hybrid
        )
        if (retained and not self._route_experts) or reclaim_ipc:
            # Fence receiver reads before repacking or releasing the Actor GPU source.
            serialized_empty = [
                MultiprocessingSerializer.serialize([], output_str=True)
            ] * self.args.rollout_num_gpus_per_engine
            fence_kwargs = dict(
                serialized_named_tensors=serialized_empty,
                load_format=NATIVE_SYNC_FENCE_LOADER,
                flush_cache=False,
            )
            if reclaim_ipc:
                self._call_engines_and_wait(self.rollout_engines, "update_weights_from_tensor", **fence_kwargs)

                def reclaim_colocate_ipc() -> None:
                    if self._ipc_engine is not None:
                        torch.cuda.ipc_collect()

                run_with_distributed_error_check(reclaim_colocate_ipc, get_gloo_group())
            else:
                call_engines("update_weights_from_tensor", **fence_kwargs)
        if postprocess_weights:
            call_engines("post_process_weights", restore_weights_before_load=False, post_process_quantization=True)
        if not explicit_expert_routing:
            call_engines("end_weight_update")
        if self._route_experts or self._hf_weight_iterator.param_filter.active:
            call_engines("update_weight_version", weight_version=str(self.weight_version))
        if not defer_generation and (self._route_experts or not retained):
            call_engines("continue_generation")
        dist.barrier(group=get_gloo_group())
        self._hf_weight_iterator.param_filter.complete(("rollout",))

    @staticmethod
    def _make_shard_p2p_rpc_launcher(
        engines: Sequence[Any], gpu_counts: Sequence[int]
    ) -> Callable[[Any, list[tuple[str, torch.Tensor]]], ObjectRef]:
        from relax.distributed.checkpoint_service.backends.shard_p2p.common import SHARD_P2P_LOADER

        count_by_engine = {id(eng): cnt for eng, cnt in zip(engines, gpu_counts, strict=True)}

        def _launch(engine: Any, payload: list[tuple[str, torch.Tensor]]) -> ObjectRef:
            serialized = MultiprocessingSerializer.serialize(payload, output_str=True)
            return engine.update_weights_from_tensor.remote(
                serialized_named_tensors=[serialized] * count_by_engine[id(engine)],
                load_format=SHARD_P2P_LOADER,
                flush_cache=False,
                selector="target",
                disable_draft_model=True,
            )

        return _launch

    def _update_weights_shard_p2p(self) -> None:
        """Colocate Shard P2P sync: 0 Megatron NCCL PGs woken, fixed 2x128 MiB
        staging."""
        from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import (
            ConsistencyAuditSession,
            ShardP2PDriver,
            _raise_if_any_rank_failed,
            layout_uses_target_checkpoint_for_draft,
        )
        from relax.distributed.checkpoint_service.backends.shard_p2p.unified_source import (
            UnifiedMegatronSource,
        )

        t_start = monotonic()
        self.weight_version += 1
        gloo_group = get_gloo_group()
        rank = dist.get_rank(group=gloo_group)
        world_size = dist.get_world_size(group=gloo_group)
        self._hf_weight_iterator.param_filter.begin(("rollout",), gloo_group)

        all_engines = list(self.rollout_engines)
        is_compressed_tensors = bool(
            self.quantization_config and self.quantization_config.get("quant_method") == "compressed-tensors"
        )
        self._call_engines_and_wait(all_engines, "pause_generation")
        self._call_engines_and_wait(all_engines, "flush_cache")
        if is_compressed_tensors:
            self._call_engines_and_wait(
                all_engines,
                "post_process_weights",
                restore_weights_before_load=True,
                post_process_quantization=False,
            )
        self._call_engines_and_wait(all_engines, "begin_weight_update")
        dist.barrier(group=gloo_group)

        megatron_local_weights: Mapping[str, torch.Tensor] = {}
        getter_err: str | None = None
        try:
            megatron_local_weights = self.weights_getter()
        except Exception as exc:
            getter_err = f"{type(exc).__name__}: {exc}"
        _raise_if_any_rank_failed(getter_err, gloo_group, "Shard P2P weights_getter failed")
        cur_device = make_current_torch_device()
        gpu_counts = (
            self._colocate_gpu_counts
            if len(self._colocate_gpu_counts) == len(all_engines)
            else (self.args.rollout_num_gpus_per_engine,) * len(all_engines)
        )
        _launch_shard_p2p_rpc = self._make_shard_p2p_rpc_launcher(all_engines, gpu_counts)

        def _call_shard_p2p_rpc(engine: Any, payload: list[tuple[str, torch.Tensor]]) -> Mapping[str, Any]:
            return ray.get(_launch_shard_p2p_rpc(engine, payload))

        if self._shard_p2p_parallel_coords is None and mpu.model_parallel_is_initialized():
            self._shard_p2p_parallel_coords = UnifiedMegatronSource._parallel_coords(global_rank=rank)

        audit: ConsistencyAuditSession | None = None
        if self.args.check_shard_p2p_weight_consistency and self.weight_version == 1:
            # Run native golden baseline BEFORE plan_and_bind() allocates NIXL/staging/IPC contexts
            # so native's full-PG + TP all-gather peak never collides with Shard P2P VRAM.
            def _run_native_colocate() -> None:
                self._send_hf_chunk_stream(self._hf_weight_iterator.get_hf_weight_chunks(megatron_local_weights))
                dist.barrier(group=gloo_group)

            def _release_non_fallback_pgs() -> None:
                self._retain_shard_p2p_fallback_groups()
                if self.args.offload_train and not self.args.keep_train_process_groups:
                    destroy_process_groups(defer_delay=True)
                if cur_device.type == "cuda":
                    clear_memory()

            layouts = self._shard_p2p_receiver_layouts
            zero_draft: bool | list[bool] = (
                [layout_uses_target_checkpoint_for_draft(layout) for layout in layouts]
                if getattr(self.args, "enable_mtp_training", False) and len(layouts) == len(all_engines)
                else False
            )
            audit = ConsistencyAuditSession.capture_native_baseline(
                engines=all_engines,
                rank=rank,
                gloo_group=gloo_group,
                rpc_launcher=_launch_shard_p2p_rpc,
                rpc_waiter=ray.get,
                label="Shard P2P",
                run_native_sync=_run_native_colocate,
                post_baseline=_release_non_fallback_pgs,
                baseline_log_suffix="; released non-fallback NCCL PGs",
                zero_draft=zero_draft,
            )

        need_bind = self._shard_p2p_driver is None or self._shard_p2p_bound_engines != tuple(all_engines)
        if not need_bind and self._shard_p2p_driver is not None:
            need_bind = self._shard_p2p_driver.check_eplb_layout_changed(
                rollout_engines=all_engines,
                async_rpc_launcher=_launch_shard_p2p_rpc,
                rpc_waiter=ray.get,
            )
        if need_bind:
            # Invalidate prior bound state up-front so any failure during planning,
            # fallback finalization, or PG retention never leaves stale bound markers.
            self._shard_p2p_bound_engines = ()
            self._shard_p2p_bound_gpu_counts = ()
            slot_bytes = max(1, int(self.args.shard_p2p_staging_buffer_size)) * 1024 * 1024
            try:
                prep_err: str | None = None
                source_regions: list[Any] = []
                m2l: dict[str, set[str]] = {}
                candidate_specs: dict[str, dict[str, Any]] = {}
                source_tensors: dict[str, torch.Tensor] = {}
                try:
                    if self._shard_p2p_driver is None or self._shard_p2p_driver.slot_bytes != slot_bytes:
                        if self._shard_p2p_driver is not None:
                            self._shard_p2p_driver.close()
                        self._shard_p2p_driver = ShardP2PDriver(
                            rank=rank,
                            local_rank=cur_device.index or 0,
                            world_size=world_size,
                            gloo_group=gloo_group,
                            slot_bytes=slot_bytes,
                            device=cur_device,
                        )
                    self._shard_p2p_source = UnifiedMegatronSource(self._hf_weight_iterator, self.args)
                    source_regions, m2l, candidate_specs, source_tensors = (
                        self._shard_p2p_source.collect_local_sources(
                            rank, megatron_local_weights, parallel_coords=self._shard_p2p_parallel_coords
                        )
                    )
                except Exception as exc:
                    prep_err = str(exc) or type(exc).__name__
                _raise_if_any_rank_failed(prep_err, gloo_group, "Shard P2P local source preparation failed")

                logical_total_bytes = self._shard_p2p_source.logical_model_bytes(
                    parallel_coords=self._shard_p2p_parallel_coords, rank=rank
                )
                schedule = self._shard_p2p_driver.plan_and_bind(
                    rollout_engines=all_engines,
                    source_regions=source_regions,
                    all_logical_params=sorted(candidate_specs.keys()),
                    rpc_caller=_call_shard_p2p_rpc,
                    candidate_specs=candidate_specs,
                    async_rpc_launcher=_launch_shard_p2p_rpc,
                    rpc_waiter=ray.get,
                    engine_gpu_counts=gpu_counts,
                    replica_total_bytes=None
                    if self.quantization_config
                    else (logical_total_bytes if logical_total_bytes > 0 else None),
                )
                direct_megatron, fallback_bytes = self._shard_p2p_source.finalize_fallback_plan(
                    rank=rank,
                    world_size=world_size,
                    gloo_group=gloo_group,
                    local_megatron_to_logical=m2l,
                    direct_logical_params=schedule.direct_logical_params,
                    parallel_coords=self._shard_p2p_parallel_coords,
                )
                required_pg_kinds = self._shard_p2p_source.required_fallback_group_kinds
                if required_pg_kinds != self._shard_p2p_fallback_group_kinds:
                    self._retain_shard_p2p_fallback_groups(required_group_kinds=required_pg_kinds)
            except Exception:
                self._shard_p2p_bound_engines = ()
                self._shard_p2p_bound_gpu_counts = ()
                raise
            self._shard_p2p_bound_engines = tuple(all_engines)
            self._shard_p2p_bound_gpu_counts = tuple(gpu_counts)
            if rank == 0:
                total_model_bytes = self._shard_p2p_source.last_total_model_bytes
                if total_model_bytes > 0:
                    direct_pct = 100.0 * max(0, total_model_bytes - fallback_bytes) / total_model_bytes
                elif schedule.total_replica_bytes > 0:
                    direct_pct = 100.0 * schedule.direct_replica_bytes / schedule.total_replica_bytes
                else:
                    direct_pct = 0.0
                logger.info(
                    "[Shard P2P] bound fp=%s direct_hf=%d direct_megatron=%d direct_pct=%.2f%% "
                    "fallback_mib=%.2f local_gib=%.2f remote_gib=%.2f waves=%d fallback_pg_kinds=%s fallback_pgs=%d",
                    schedule.topology_fingerprint[:12],
                    len(schedule.direct_logical_params),
                    len(direct_megatron),
                    direct_pct,
                    fallback_bytes / 1024**2,
                    schedule.total_local_bytes / 1024**3,
                    schedule.total_remote_bytes / 1024**3,
                    schedule.num_waves,
                    "/".join(sorted(required_pg_kinds)) or "none",
                    len(self.process_groups_for_update or ()),
                )
        else:
            # Refresh zero-copy views from the latest committed CPU backup dict (~0.1 ms)
            vanilla_map = self._hf_weight_iterator._vanilla_key_map
            source_tensors = {
                m_name: megatron_local_weights[v_key].detach()
                for m_name, v_key in vanilla_map.items()
                if v_key in megatron_local_weights
            }

        def _reset_bound_engines() -> None:
            self._shard_p2p_bound_engines = ()
            self._shard_p2p_bound_gpu_counts = ()

        quant_recipes = getattr(self._shard_p2p_source, "quant_recipes", None) or None
        if audit is not None:
            # 3) Run Direct P2P in Triton VERIFY=True mode bit-for-bit against live native weights,
            # 4) then zero all SGLang parameters on GPU (~0.02s) so any unwritten param is caught loudly.
            self._shard_p2p_sync_seq += 1
            audit.run_pre_sync_verify(
                self._shard_p2p_driver,
                version=self._shard_p2p_sync_seq,
                source_tensors=source_tensors,
                sync_rpc_launcher=_launch_shard_p2p_rpc,
                on_error=_reset_bound_engines,
                quant_recipes=quant_recipes,
            )

        t_direct0 = monotonic()
        self._shard_p2p_sync_seq += 1
        try:
            self._shard_p2p_driver.sync_direct_weights(
                version=self._shard_p2p_sync_seq,
                source_tensors=source_tensors,
                rollout_engines=all_engines,
                async_rpc_launcher=_launch_shard_p2p_rpc,
                rpc_waiter=ray.get,
                quant_recipes=quant_recipes,
            )
        except Exception:
            self._shard_p2p_bound_engines = ()
            raise
        t_direct = monotonic() - t_direct0

        # Stream fallback params via native GPU Bridge collectives (waking EP/ETP
        # groups on demand only when `.experts.` actually fell back).
        t_fb0 = monotonic()
        fallback_chunk_bytes = min(128 * 1024 * 1024, self.args.update_weight_buffer_size)
        use_gpu_fallback = (
            cur_device.type == "cuda" and dist.is_initialized() and dist.get_backend(group=dist.group.WORLD) == "nccl"
        )
        if use_gpu_fallback:
            if self._shard_p2p_source.required_fallback_group_kinds and (
                self.process_groups_for_update is None
                or any(getattr(g, "group", object()) is None for g in self.process_groups_for_update)
            ):
                reload_process_groups(
                    timeout_minutes=self.args.distributed_timeout_minutes,
                    process_groups=self.process_groups_for_update,
                )
            fb_iter = self._shard_p2p_source.iter_fallback_hf_chunks_gpu(
                megatron_local_weights,
                chunk_bytes=fallback_chunk_bytes,
                device=cur_device,
            )
        else:
            fb_iter = self._shard_p2p_source.iter_fallback_hf_chunks(
                megatron_local_weights,
                gloo_group=gloo_group,
                chunk_bytes=fallback_chunk_bytes,
                device=cur_device,
            )
        self._send_hf_chunk_stream(fb_iter)
        t_fb = monotonic() - t_fb0

        dist.barrier(group=gloo_group)
        if audit is not None:
            audit.verify_final()

        defer_generation = (
            getattr(self.args, "inference_recovery", False) and self.args.colocate and not self.args.hybrid
        )
        if is_compressed_tensors:
            self._call_engines_and_wait(
                all_engines,
                "post_process_weights",
                restore_weights_before_load=False,
                post_process_quantization=True,
            )
        self._call_engines_and_wait(all_engines, "end_weight_update")
        self._call_engines_and_wait(all_engines, "update_weight_version", weight_version=str(self.weight_version))
        if not defer_generation:
            self._call_engines_and_wait(all_engines, "continue_generation")
        dist.barrier(group=gloo_group)
        self._hf_weight_iterator.param_filter.complete(("rollout",))
        if rank == 0:
            logger.info(
                "[Shard P2P] step v=%d direct=%.3fs fallback=%.3fs total=%.3fs",
                self.weight_version,
                t_direct,
                t_fb,
                monotonic() - t_start,
            )

    def _send_hf_chunk_stream(self, chunk_iter: Any) -> None:
        """Stream HF weight chunks to colocated engines with all-rank error
        propagation.

        ``pack_error_group`` is scoped to ``self._ipc_gather_group`` (not the
        world Gloo group) because partial-colocate / MOPD layouts (``actor_gpus
        > rollout_gpus``) have non-rollout Actor ranks with ``_ipc_engine is
        None`` that skip ``_send_to_colocated_engine``. Local pack/dispatch
        exceptions are caught and propagated across all world ranks via
        ``_wait_for_ipc(..., all_ranks=True)``.
        """
        prev_refs: list[ObjectRef] = []
        current_refs: list[ObjectRef] = []
        prev_long_lived = None
        long_lived = None
        try:
            for hf_named_tensors in chunk_iter:
                dispatch_errors: list[str] = []
                try:
                    current_refs, long_lived = self._send_hf_params(
                        hf_named_tensors,
                        dispatch_errors=dispatch_errors,
                        pack_error_group=self._ipc_gather_group,
                    )
                except Exception as exc:
                    dispatch_errors.append(str(exc) or type(exc).__name__)
                    current_refs, long_lived = [], None
                self._wait_for_ipc(prev_refs, error="; ".join(dispatch_errors) or None, all_ranks=True)
                prev_refs, current_refs = current_refs, []
                prev_long_lived, long_lived = long_lived, None
                del hf_named_tensors
            self._wait_for_ipc(prev_refs, all_ranks=True)
            prev_refs = []
        finally:
            drain_ipc_refs(prev_refs + current_refs)
            del prev_long_lived, long_lived

    def resume_generation_after_sync(self) -> None:
        """Resume SGLang after Actor weight release and rollout KV-cache
        reload.

        All Actor ranks call this; group rank 0 submits the resume RPCs.
        """
        self._call_engines_and_wait(self.rollout_engines, "continue_generation")

    def _call_engines_and_wait(self, engines: Sequence[ActorHandle], method: str, **kwargs) -> None:
        refs = []
        error = None
        if dist.get_rank(get_gloo_group()) == 0:
            try:
                for engine in engines:
                    refs.append(getattr(engine, method).remote(**kwargs))
            except Exception as exc:
                error = str(exc) or type(exc).__name__
                drain_ipc_refs(refs)
                refs = []
        self._wait_for_ipc(refs, error=error, all_ranks=True)

    def _wait_for_ipc(self, refs: list[ObjectRef], *, error: str | None = None, all_ranks: bool = False) -> None:
        """Wait for receiver ACKs before callers can reuse the transmitted
        storage.

        For expert routing or retained Actor weights, every rank calls this,
        including ranks with no refs, so receiver failures reach all senders.
        """
        if refs:
            try:
                for result in ray.get(refs):
                    if isinstance(result, Mapping) and result.get("success") is False:
                        raise RuntimeError(f"SGLang rejected weights: {result}")
            except Exception as exc:
                if error is None:
                    error = str(exc) or type(exc).__name__
                # A batched wait may fail before the other readers finish.
                drain_ipc_refs(refs)
        if not self._route_experts and not all_ranks:
            if error is not None:
                raise RuntimeError(f"Weight load failed: {error}")
            return
        # All ranks finish the same IPC rounds. Propagate a receiver failure
        # before anyone proceeds to another all-to-all or publishes a version.
        label = "Weight load" if getattr(self, "_colocate_remote_full", False) else "Routed weight load"
        raise_if_any_rank_failed(error, get_gloo_group(), f"{label} failed")

    def _update_weights_adapter_mode(self) -> None:
        """LoRA adapter mode: sync base once, then push only the adapter each
        step.

        Base is frozen in LoRA training (only adapter params get gradients) and
        SGLang restores it across colocate sleep/wake via
        enable_weights_cpu_backup, so it is synced exactly once at init; every
        subsequent step pushes only the adapter.
        """
        # Adapter push currently targets only colocated IPC engines (see _push_lora_adapter).
        # Distributed (NCCL) engines are not yet supported — fail loud rather than silently
        # leave their adapters stale.
        if self.use_distribute:
            raise NotImplementedError(
                "--lora-adapter-mode does not yet support distributed (non-colocated) rollout "
                "engines; the adapter is pushed only to colocated IPC engines. Use colocate mode "
                "or --lora-merge-mode for distributed rollout."
            )

        if not self._lora_sync.base_sync_done:
            self._sync_base_and_lora()
            self._lora_sync.base_sync_done = True
        else:
            self._sync_lora_delta_only()

    def _sync_base_and_lora(self) -> None:
        """First-time sync: push base-only weights, then register the LoRA
        adapter."""
        self.weight_version += 1

        rank = dist.get_rank()
        if rank == 0:
            ray.get([engine.pause_generation.remote() for engine in self.rollout_engines])
            ray.get([engine.flush_cache.remote() for engine in self.rollout_engines])
            if self.quantization_config and self.quantization_config["quant_method"] in ["compressed-tensors"]:
                post_process_weights(
                    restore_weights_before_load=True,
                    post_process_quantization=False,
                    rollout_engines=self.rollout_engines,
                )
            ray.get([engine.begin_weight_update.remote() for engine in self.rollout_engines])
        dist.barrier(group=get_gloo_group())

        # Weights include base + LoRA adapter params (adapters are ordinary parameters).
        megatron_local_weights = self.weights_getter()

        # Snapshot the current adapter state for delta computation in subsequent steps. Keys
        # use the CPU-backup format (vp_stages.N.xxx) consistent with what _sync_lora_delta_only
        # reads each step. Select adapter params via the shared predicate so this agrees with the
        # checkpoint path (both Megatron-Bridge adapter.linear_* and PEFT lora_* names).
        self._lora_sync.prev_state = {
            k: v.clone() for k, v in megatron_local_weights.items() if is_lora_adapter_param(k)
        }
        # A non-empty backup is what makes every subsequent delta sync work; an empty one means
        # the adapter is never refreshed on the engine (silent stale policy) — fail loud.
        if not self._lora_sync.prev_state:
            raise RuntimeError(
                "Adapter mode: no LoRA adapter parameters found in weights_getter() output; the live "
                "adapter would never be pushed to the rollout engine. Check adapter naming / "
                "weights_getter output."
            )

        logger.info("Adapter mode: first sync — pushing base weights, then registering LoRA adapter")

        # 1) Send BASE weights only. In adapter mode the HF iterator pulls adapter params OUT of
        #    the conversion buckets (collect_adapters=True) without merging, so only base weights
        #    flow through SGLang's base-model load_weights (which has no notion of lora_A/lora_B).
        prev_refs: list[ObjectRef] = []
        prev_long_lived_tensors = None
        for hf_named_tensors in self._hf_weight_iterator.get_hf_weight_chunks(megatron_local_weights):
            refs, long_lived_tensors = self._send_hf_params(hf_named_tensors)
            if prev_refs:
                ray.get(prev_refs)
            del prev_long_lived_tensors
            prev_refs = refs
            prev_long_lived_tensors = long_lived_tensors
        if prev_refs:
            ray.get(prev_refs)
        del prev_long_lived_tensors

        dist.barrier(group=get_gloo_group())

        if rank == 0:
            if self.quantization_config and self.quantization_config["quant_method"] in ["compressed-tensors"]:
                post_process_weights(
                    restore_weights_before_load=False,
                    post_process_quantization=True,
                    rollout_engines=self.rollout_engines,
                )
            ray.get([engine.end_weight_update.remote() for engine in self.rollout_engines])
        dist.barrier(group=get_gloo_group())

        # 2) Register the LoRA adapter on the engines via SGLang's LoRA API. first_sync gates the
        #    unload-before-load; kept as `not self._lora_sync.adapter_loaded` (rather than hardcoded
        #    True) so a re-entry after engine restart still unloads stale state first.
        push_error: Exception | None = None
        try:
            self._push_lora_adapter(megatron_local_weights, first_sync=not self._lora_sync.adapter_loaded)
        except Exception as e:  # re-raised by the resume helper, on every rank
            logger.exception("LoRA adapter push failed; resuming generation before aborting")
            push_error = e
        else:
            self._lora_sync.adapter_loaded = True

        dist.barrier(group=get_gloo_group())
        self._resume_generation_after_adapter_push(push_error)

    def _sync_lora_delta_only(self) -> None:
        """Subsequent syncs: refresh ONLY the LoRA adapter on the rollout
        engines.

        Base weights stay put on the engines (that is the point of adapter
        mode); the adapter is re-registered via SGLang's disk-based
        load_lora_adapter under a fixed name. The sync is skipped entirely when
        no adapter parameter changed beyond the delta threshold.
        """
        all_params = self.weights_getter()

        # The skip decision MUST be collective: each rank owns different adapter params, so a
        # per-rank early return would desync the world-collective gather inside _push_lora_adapter
        # and hang. Skip only when NO rank saw a change beyond threshold.
        unchanged, new_state = self._lora_sync.should_skip(all_params)
        if unchanged:
            logger.debug("LoRA adapter weights unchanged (below threshold) on all ranks, skipping sync")
            self._lora_sync.prev_state = new_state
            return

        logger.info("Adapter mode: refreshing LoRA adapter")

        rank = dist.get_rank()
        if rank == 0:
            ray.get([engine.pause_generation.remote() for engine in self.rollout_engines])
            ray.get([engine.flush_cache.remote() for engine in self.rollout_engines])
        dist.barrier(group=get_gloo_group())

        # The ordinal advances only for a sync that actually reaches the
        # engines, and only when every rank agrees the publish went through.
        # The adapter payload carries no version, so after the engines confirm
        # the load, rank 0 stamps this ordinal explicitly; advancing before
        # the push (or without the stamp) would make the consumption side read
        # a version newer than the one generation samples from. With multiple
        # engines each adapter load is issued by its own gather-src rank and
        # the stamp fans out to every engine, so both stages are confirmed
        # across the whole group first: the push verdict is all-reduced
        # (doubling as the load-completion barrier) before rank 0 stamps, the
        # stamp verdict is all-reduced next, and only when both are clean does
        # every rank adopt the new ordinal and ``adapter_loaded`` together.
        next_ordinal = self.weight_version + 1
        push_error: Exception | None = None
        stamp_error: Exception | None = None
        try:
            self._push_lora_adapter(all_params, first_sync=not self._lora_sync.adapter_loaded)
        except Exception as e:  # shared by the all-reduce below
            logger.exception("LoRA adapter push failed; resuming generation before aborting")
            push_error = e

        def _reduce_failed(error: Exception | None) -> bool:
            failed = torch.tensor([1 if error is not None else 0], dtype=torch.int32)
            dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=get_gloo_group())
            return bool(failed.item())

        any_push_failed = _reduce_failed(push_error)
        if not any_push_failed and rank == 0:
            try:
                ray.get([engine.update_weight_version.remote(str(next_ordinal)) for engine in self.rollout_engines])
            except Exception as e:  # shared by the all-reduce below
                logger.exception("Weight version stamp failed after a confirmed adapter push")
                stamp_error = e
        if _reduce_failed(stamp_error) or any_push_failed:
            push_error = push_error or stamp_error
        else:
            self._lora_sync.adapter_loaded = True
            self.weight_version = next_ordinal

        dist.barrier(group=get_gloo_group())
        self._resume_generation_after_adapter_push(push_error)
        self._lora_sync.prev_state = new_state

    def _resume_generation_after_adapter_push(self, push_error: Exception | None) -> None:
        """Resume rollout generation, then re-raise an adapter-push failure on
        every rank.

        Only the gather-src rank can fail inside ``_push_lora_adapter``, and generation is
        paused at that point. Raising there directly would leave the engines paused forever
        and every other rank blocked in the barrier below waiting for a rank that already
        unwound, so the verdict is shared first (MAX all-reduce), generation is resumed, and
        only then does everyone raise together.

        The failure is never swallowed: in adapter mode the engine's base weights are frozen,
        so a dropped adapter means the rollout policy silently stops tracking the trained one.
        """
        failed = torch.tensor([1 if push_error is not None else 0], dtype=torch.int32)
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=get_gloo_group())
        if dist.get_rank() == 0:
            ray.get([engine.continue_generation.remote() for engine in self.rollout_engines])
        dist.barrier(group=get_gloo_group())
        if failed.item():
            raise RuntimeError(
                "LoRA adapter push to the rollout engines failed; aborting the weight update "
                "instead of generating with a stale or missing adapter. Generation has been "
                "resumed so the engines are not left paused."
            ) from push_error

    def _push_lora_adapter(self, all_params: Mapping[str, torch.Tensor], *, first_sync: bool) -> None:
        """Export the trained LoRA adapter and (re)register it in-memory on
        every colocated rollout engine.

        The adapter is pushed to SGLang via ``load_lora_adapter_from_tensors``
        (SGLang >= 0.5.12) — no disk IO. It is exported on every rank, all-gathered across PP so
        each engine's gather-src rank holds the full adapter, then pushed once per engine.

        Collective contract: every world rank runs the export and the PP all-gather in lockstep
        (placeholder ranks contribute an empty shard); only each engine's gather-src rank issues
        the load.
        """
        t0 = monotonic()
        local_adapter = self._lora_sync.export_local_adapter(all_params)
        t_export = monotonic() - t0

        # Every engine's gather-src rank must hold the FULL adapter to push it, so all-gather across
        # PP (the only axis the adapter varies on — TP is bridge-gathered, DP is replicated). Cheap:
        # the adapter is small and this is a no-op for PP=1.
        t1 = monotonic()
        full_adapter = self._lora_sync.gather_full_adapter(local_adapter, all_gather=True)
        t_gather = monotonic() - t1

        # Only each engine's gather-src rank issues the load (one push per engine).
        if self._ipc_engine is None or dist.get_rank() != self._ipc_gather_src:
            return

        config_dict = self._lora_sync.config_dict()

        # Each TP worker loads the full CPU adapter and slices its own shard.
        # file_system storage handles survive the Ray -> HTTP hops; file descriptors do not.
        from torch.multiprocessing import get_sharing_strategy, set_sharing_strategy

        tensors = {name: t.contiguous() for name, t in full_adapter.items()}
        prev_strategy = get_sharing_strategy()
        set_sharing_strategy("file_system")
        try:
            # Serialize separately for each consumer to acquire its shared-storage reference.
            # Adapter engines enforce PP1/DP1 after YAML overrides, so this engine's GPU group is TP.
            tp_size = dist.get_world_size(self._ipc_gather_group)
            serialized = [MultiprocessingSerializer.serialize(tensors, output_str=True) for _ in range(tp_size)]
            t3 = monotonic()
            if not first_sync:
                # Tolerate "already gone". SGLang's unload raises when the name is not in its
                # registry, and a previous push that died between this unload and the load
                # below leaves exactly that state (the registry entry is dropped, nothing
                # replaces it). Failing here would make every retry die before reloading, so
                # one transient error would wedge the engine permanently. A genuine unload
                # failure still surfaces: the load right after reports "already loaded".
                try:
                    ray.get(self._ipc_engine.unload_lora_adapter.remote(LORA_ADAPTER_NAME))
                except Exception as e:  # see above; the load is the real gate
                    logger.warning(
                        "Unloading the previous LoRA adapter '%s' failed (%s); continuing to the "
                        "load, which will report 'already loaded' if a stale copy is still there.",
                        LORA_ADAPTER_NAME,
                        e,
                    )
            # Keep `tensors` alive across the synchronous load: file_system storages live only while
            # the producer holds them, and the server maps them during this call.
            ray.get(
                self._ipc_engine.load_lora_adapter_from_tensors.remote(
                    lora_name=LORA_ADAPTER_NAME,
                    serialized_tensors=serialized,
                    config_dict=config_dict,
                    load_format=None,
                    pinned=False,
                )
            )
            logger.info(
                "[lora-adapter] tensor push: export=%.2fs gather=%.2fs load=%.2fs (%d tensors, rank=%d)",
                t_export,
                t_gather,
                monotonic() - t3,
                len(tensors),
                dist.get_rank(),
            )
        finally:
            set_sharing_strategy(prev_strategy)

    def _send_hf_params(
        self,
        hf_named_tensors,
        *,
        dispatch_errors: list[str] | None = None,
        pack_error_group=None,
    ) -> tuple[list[ObjectRef], Any]:
        all_refs = []

        long_lived_tensors = None
        if self._ipc_engine is not None:
            if self._ipc_allocator_version != self.weight_version:
                self._ipc_bucket_allocator = IpcBucketAllocator(make_current_torch_device())
                self._ipc_allocator_version = self.weight_version
            refs_colocated, long_lived_tensors = _send_to_colocated_engine(
                hf_named_tensors,
                ipc_engine=self._ipc_engine,
                bucket_allocator=self._ipc_bucket_allocator,
                ipc_gather_src=self._ipc_gather_src,
                ipc_gather_group=self._ipc_gather_group,
                weight_version=None if self._route_experts else self.weight_version,
                dispatch_errors=dispatch_errors,
                direct_layout=getattr(self, "_direct_expert_layout", None),
                pack_error_group=pack_error_group,
            )
            all_refs.extend(refs_colocated)

        if self.use_distribute and self._is_distributed_src_rank:
            timeout_args = (
                {"timeout_secs": Envs.RELAX_COLOCATE_NCCL_TIMEOUT_SECS}
                if getattr(self, "_colocate_remote_full", False)
                else {}
            )
            try:
                group = self._model_update_groups
                if group is None:
                    raise RuntimeError("Weight-update group disconnected before broadcast")
                remote_refs = update_weights_from_distributed(
                    self._group_name,
                    group,
                    self.weight_version,
                    self.distributed_rollout_engines,
                    hf_named_tensors,
                    **timeout_args,
                )
            except Exception:
                # A failed broadcast can leave remote receivers waiting. Drain only local IPC readers.
                drain_ipc_refs(all_refs)
                raise
            all_refs.extend(remote_refs)

        return all_refs, long_lived_tensors


def _query_receiver_layouts(
    engines: Sequence[ActorHandle], group, *, validate: Callable[[list[dict]], str | None] | None = None
) -> tuple[list[dict], str | None]:
    status = [None]
    if dist.get_rank(group=group) == 0:
        try:
            layouts = ray.get([engine.get_expert_weight_sync_layout.remote() for engine in engines])
            status[0] = (layouts, validate(layouts) if validate is not None else None)
        except Exception as error:
            status[0] = ([], str(error))
    dist.broadcast_object_list(status, src=0, group=group)
    return status[0]


def _send_to_colocated_engine(
    hf_named_tensors: list[tuple[str, torch.Tensor]],
    *,
    ipc_engine,
    ipc_gather_src,
    ipc_gather_group,
    weight_version,
    bucket_allocator: IpcBucketAllocator | None = None,
    dispatch_errors: list[str] | None = None,
    direct_layout: DirectExpertLayout | None = None,
    pack_error_group=None,
) -> tuple[list[ObjectRef], Any]:
    # Placeholder ranks (GPU slots reserved but no engine) have no gather group.
    # gather_object is only collective among group members, so we skip entirely.
    if ipc_gather_group is None:
        return [], None

    def pack():
        # Bridge can yield CPU tensors. Copy synchronously before packing on GPU.
        cur_device = make_current_torch_device()
        local_tensors = [
            (name, tensor.to(cur_device) if tensor.device != cur_device else tensor)
            for name, tensor in hf_named_tensors
        ]

        direct_chunk = None
        direct_format = "direct"
        if direct_layout is not None:
            if dist.get_world_size(ipc_gather_group) != direct_layout.tp_size:
                raise ValueError("Expert layout does not match the receiver TP group")
            direct_chunk = direct_expert_chunk(local_tensors, direct_layout, dist.get_rank(group=ipc_gather_group))
            if direct_chunk is None and direct_layout.supports_expert_slices:
                direct_chunk = expert_slice_chunk(local_tensors, direct_layout, dist.get_rank(group=ipc_gather_group))
                direct_format = EXPERT_SLICE_LOADER
        if direct_chunk is not None:
            converted_named_tensors_by_dtypes = {"direct": direct_chunk}
        elif getattr(FlattenedTensorBucket, "supports_multi_dtypes", False):
            # An empty local chunk contributes no bucket; FlattenedTensorBucket
            # rejects an empty named_tensors list, so skip building one.
            converted_named_tensors_by_dtypes = {"dtype": local_tensors} if local_tensors else {}
        else:
            converted_named_tensors_by_dtypes = {}
            for name, tensor in local_tensors:
                dtype = tensor.dtype
                if dtype not in converted_named_tensors_by_dtypes:
                    converted_named_tensors_by_dtypes[dtype] = []
                converted_named_tensors_by_dtypes[dtype].append((name, tensor))

        allocator = bucket_allocator or IpcBucketAllocator(cur_device)
        serialized_tensors, long_live_tensors = [], []
        for _dtype, named_tensors in converted_named_tensors_by_dtypes.items():
            if direct_chunk is not None:
                payload, load_format = named_tensors, direct_format
            else:
                payload = _pack_native_bucket(named_tensors, allocator)
                load_format = "flattened_bucket"
            long_live_tensors.append(payload)
            serialized = MultiprocessingSerializer.serialize(payload, output_str=True)
            serialized_tensors.append((load_format, serialized))
        return serialized_tensors, long_live_tensors, cur_device

    serialized_tensors, long_live_tensors, cur_device = (
        pack() if pack_error_group is None else run_with_distributed_error_check(pack, pack_error_group)
    )

    serialized_named_tensors = (
        [None] * dist.get_world_size(ipc_gather_group) if ipc_gather_src == dist.get_rank() else None
    )
    dist.gather_object(
        serialized_tensors,
        object_gather_list=serialized_named_tensors,
        dst=ipc_gather_src,
        group=ipc_gather_group,
    )

    refs = []
    errors = dispatch_errors if dispatch_errors is not None else []
    if dist.get_rank(group=ipc_gather_group) == 0:
        refs = dispatch_typed_buckets(
            serialized_named_tensors,
            engine=ipc_engine,
            version=weight_version,
            serializer=MultiprocessingSerializer,
            empty_flattened=lambda: _empty_flattened_tensor_data(cur_device),
            held=long_live_tensors,
            dispatch_errors=errors,
        )
        if errors and dispatch_errors is None:
            drain_ipc_refs(refs)
            raise RuntimeError(f"Weight dispatch failed: {errors}")
    return refs, long_live_tensors


def _pack_native_bucket(named_tensors, bucket_allocator):
    reuse_singleton_min_bytes = bucket_allocator.reuse_singleton_min_bytes
    with bucket_allocator.allocation():
        if (
            reuse_singleton_min_bytes is not None
            and FlattenedTensorMetadata is not None
            and bucket_allocator.source_allocations_shareable
            and len(named_tensors) == 1
        ):
            name, tensor = named_tensors[0]
            if (
                tensor.dtype == torch.bfloat16
                and tensor.is_contiguous()
                and tensor.nbytes >= reuse_singleton_min_bytes
                # SGLang model loaders may modify IPC inputs in place.
                and tensor.untyped_storage().data_ptr() not in bucket_allocator.live_storage_ptrs
            ):
                # The native receiver still sees the same flattened format.
                # The retained sender keeps this view alive until the bucket ACK.
                return {
                    "flattened_tensor": tensor.reshape(-1).view(torch.uint8),
                    "metadata": [
                        FlattenedTensorMetadata(name, tensor.shape, tensor.dtype, 0, tensor.nbytes, tensor.nbytes)
                    ],
                }
        bucket = FlattenedTensorBucket(named_tensors=named_tensors)
    return {"flattened_tensor": bucket.get_flattened_tensor(), "metadata": bucket.get_metadata()}


def _empty_flattened_tensor_data(device):
    return {
        "flattened_tensor": torch.empty(0, dtype=torch.uint8, device=device),
        "metadata": [],
    }
