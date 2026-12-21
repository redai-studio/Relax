# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import logging
import os
import random
import socket
import sys
import time
from argparse import Namespace
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from threading import Event
from typing import Any, List

import ray
import torch
import torch.distributed as dist
from megatron.core import mpu
from tensordict import TensorDict
from transformers import AutoTokenizer

from relax.algorithms import algorithm_needs_critic
from relax.distributed.checkpoint_service.client.engine import create_client
from relax.distributed.ray.train_actor import TrainRayActor
from relax.distributed.replay_manager import replay_data_manager, rollout_kinds
from relax.distributed.replay_manager.backend.megatron import (
    RoutingReplay,
    fill_full_moe_replay,
    log_reference_replay_metrics,
    reference_execution,
)
from relax.engine.sft.eval.runner import run_sft_eval
from relax.engine.sft.image_prefetch import SFTImagePrefetch
from relax.engine.sft.predict.runner import run_sft_predict
from relax.engine.sft.runtime import (
    evaluation_step_for_rollout,
    is_dpo_mode,
    is_offline_mode,
    is_preference_mode,
    is_sft_mode,
    overlaps_sft_step_tail,
    resident_sft_param_overlap_enabled,
    sft_partition_id,
    sft_partition_ids,
    sft_task_name,
    sft_tq_num_shards,
    should_run_sft_eval,
    should_run_sft_predict,
    should_skip_sft_weight_management,
)
from relax.hot_tune import operators
from relax.models import load_training_hf_config
from relax.utils import device as device_utils
from relax.utils import tracing, tracking_utils
from relax.utils.agentic_obs.run_hooks import annotate_failure_stage
from relax.utils.async_utils import run
from relax.utils.data.micro_batch_ring import (
    PrefetchedSFTWindow,
    SFTWindowPrefetcher,
    is_sft_async_prepack_enabled,
)
from relax.utils.data.stream_dataloader import (
    MicroBatchListIterator,
    StreamingTQIterator,
    _prefetch_data_from_transfer_queue,
    create_stream_dataloader,
    fetch_data_from_transfer_queue,
    fetch_sft_shards,
    get_data_from_transfer_queue,
    post_process_rollout_data,
)
from relax.utils.device import device_module
from relax.utils.distributed_utils import get_gloo_group
from relax.utils.env import Envs
from relax.utils.megatron_peft_utils import (
    is_lora_adapter_mode,
    is_lora_adapter_param,
    is_lora_enabled,
    is_lora_merge_mode,
    summarize_lora_modules,
)
from relax.utils.memory_utils import clear_memory, manual_gc_eval, manual_gc_training, print_memory
from relax.utils.metrics.metric_utils import compute_rollout_step
from relax.utils.model_assets import get_model_assets
from relax.utils.model_source import is_model_source_alias
from relax.utils.opd.opd_utils import (
    append_managed_opd_teacher_offload_handle,
    append_managed_opd_teacher_onload_handle,
    has_managed_opd_teacher_manager,
)
from relax.utils.reloadable_process_group import destroy_process_groups, monkey_patch_torch_dist, reload_process_groups
from relax.utils.replay import capture_hooks
from relax.utils.rotate_ckpt import rotate_ckpt
from relax.utils.s3_model_loader import prepare_model_maybe_update_args
from relax.utils.score_centering import SCORE_CENTERING_TRAIN_FIELDS
from relax.utils.timer import Timer, inverse_timer, timer, with_defer
from relax.utils.tq.lifecycle import attach_tq_client, detach_tq_client
from relax.utils.tracing.train import trace_log_probs, trace_train_rank
from relax.utils.tracking_utils import init_tracking
from relax.utils.training import train_dump_utils
from relax.utils.training.data_fields import base_rollout_fields, build_async_train_data_fields, build_data_fields
from relax.utils.training.inline_log_probs import can_reuse_colocate_log_probs
from relax.utils.training.intervals import should_save_checkpoint
from relax.utils.types import RolloutBatch
from relax.utils.utils import (
    get_debug_data,
    merge_dict_list,
    process_args,
    record_batch_perf_metadata,
)

from ...utils.profile_utils import TrainProfiler
from ...utils.straggler import install_straggler_profiler
from ...utils.training.tensor_backuper import TensorBackuper
from . import legacy_repatch, telemetry, tracing_utils
from .async_checkpoint import is_installed as checkpoint_snapshot_installed
from .checkpoint import _checkpoint_iteration_dir, is_megatron_checkpoint, load_checkpoint
from .collective_utils import _agree_drained
from .cp_utils import (
    all_gather_with_cp,
    maybe_padded_total_lengths,
    needs_unsplit_forward,
    slice_with_cp,
    warmup_pipeline_process_group,
    warmup_static_cp_forward_neighbor_p2p,
)
from .data import (
    ROLLOUT_MINI_GLOBAL_SAMPLE_COUNTS_KEY,
    ROLLOUT_MINI_LOCAL_SAMPLE_COUNTS_KEY,
    DataIterator,
    PrepackedBatch,
    build_rollout_minibatch_plan,
    concat_rollout_batches,
    expand_preference_rollout_data,
    get_data_iterator,
    log_perf_data,
    log_perf_data_fwd,
    log_rollout_data,
    move_tensors_to_device,
    plan_sft_prepack,
    prepack_sft_micro_batch_cpu,
    record_tensors_on_stream,
)
from .fsdp_pp_patch import check_fsdp_pp_checkpoint_support
from .initialize import init, is_megatron_main_rank
from .loss import compute_advantages_and_returns, get_log_probs_and_entropy, get_values
from .model import flush_resident_sft_param_sync, forward_only, initialize_model_and_optimizer, save, train
from .reference_integrity import (
    DPOReferenceIdentity,
    canonical_tensor_sha256,
    read_reference_identity,
    reference_identity_path,
    write_reference_identity,
)
from .resident_shared_expert import verify_resident_shared_readiness
from .weight_update.common import named_params_and_buffers
from .weight_update.train_offload import MegatronTrainStateOffloader, configure_train_process_group_retention
from .weight_update.update_weight_from_distributed import UpdateWeightFromDistributed
from .weight_update.update_weight_from_tensor import UpdateWeightFromTensor


logging.getLogger("megatron").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


ROLLOUT_MINI_BATCH_METAS_KEY = "rollout_mini_batch_metas"


def _split_by_rollout_mini_counts(values: Any, counts: list[int]) -> list[Any]:
    if not counts or any((not isinstance(c, int)) or c <= 0 for c in counts):
        raise ValueError(f"rollout mini counts must be positive integers, got {counts}")
    total = sum(counts)
    if len(values) != total:
        raise ValueError(f"sum(rollout mini counts) must equal values length, got sum={total}, values={len(values)}")
    chunks = []
    start = 0
    for c in counts:
        chunks.append(values[start : start + c])
        start += c
    return chunks


def _rollout_mini_row_counts(
    sample_indices: list[int],
    identities_per_mini: int,
    num_rollout_minis: int,
) -> list[int]:
    identity_positions = {
        sample_index: position for position, sample_index in enumerate(dict.fromkeys(sample_indices))
    }
    expected_identity_count = identities_per_mini * num_rollout_minis
    if len(identity_positions) != expected_identity_count:
        raise RuntimeError(
            "debug rollout logical sample count does not match rollout mini plan: "
            f"expected={expected_identity_count}, got={len(identity_positions)}."
        )
    counts = [0 for _ in range(num_rollout_minis)]
    for sample_index in sample_indices:
        counts[identity_positions[sample_index] // identities_per_mini] += 1
    return counts


def _slice_rollout_batch(rollout_data: dict, start: int, end: int) -> dict:
    num_samples = len(rollout_data.get("total_lengths", []))
    if start < 0 or end < start or end > num_samples:
        raise ValueError(f"Invalid slice range: start={start}, end={end}, size={num_samples}")

    def _slice(value):
        if isinstance(value, (str, bytes)):
            return value
        if isinstance(value, (list, tuple)) and len(value) == num_samples:
            return value[start:end]
        ndim = getattr(value, "ndim", None)
        size = getattr(value, "size", None)
        if ndim and ndim > 0 and callable(size):
            try:
                if int(size(0)) == num_samples:
                    return value[start:end]
            except (TypeError, ValueError, IndexError):
                pass
        return value

    return {k: _slice(v) for k, v in rollout_data.items()}


def _select_rollout_samples(rollout_data: RolloutBatch, indices: list[int]) -> RolloutBatch:
    """Slice a rollout batch to the given per-sample indices."""
    num_samples = len(rollout_data["total_lengths"])

    def _select(value):
        if isinstance(value, list) and len(value) == num_samples:
            return [value[index] for index in indices]
        if isinstance(value, tuple) and len(value) == num_samples:
            return tuple(value[index] for index in indices)
        if isinstance(value, torch.Tensor) and value.ndim > 0 and value.size(0) == num_samples:
            return value[indices]
        return value

    return {key: _select(value) for key, value in rollout_data.items()}


def _prepack_sft_batches(
    args: Namespace, rollout_data: RolloutBatch, count: int | None = None
) -> list[tuple[PrepackedBatch, None]]:
    groups, dummy_offsets = plan_sft_prepack(args, rollout_data["total_lengths"], count)
    batches = []
    for offset, indices in enumerate(groups):
        batch = _select_rollout_samples(rollout_data, indices)
        if offset in dummy_offsets:
            batch["__is_dummy__"] = True
        batches.append((prepack_sft_micro_batch_cpu(args, batch), None))
    return batches


class _SFTPrefetchMiss(RuntimeError):
    """Background prefetch did not find data within its local retry budget."""


def _raise_if_sft_peer_error(
    local_error: BaseException | None,
    *,
    phase: str,
    device: torch.device,
    tp_group: Any,
    dp_group: Any,
) -> None:
    """Propagate a rank-local prepack failure across the TP x DP mesh."""
    error_flag = torch.tensor([1 if local_error is not None else 0], dtype=torch.int, device=device)
    dist.all_reduce(error_flag, op=dist.ReduceOp.MAX, group=tp_group)
    dist.all_reduce(error_flag, op=dist.ReduceOp.MAX, group=dp_group)
    if int(error_flag.item()) == 0:
        return
    if local_error is not None:
        raise local_error
    raise RuntimeError(f"SFT prepack {phase} failed on a peer rank; aborting to avoid a distributed hang.")


def _should_pause_sft_lookahead(args: Namespace, rollout_id: int) -> bool:
    """Avoid retaining the next prefetched window across memory-heavy step
    boundaries."""
    next_rollout_id = rollout_id + 1
    should_save_after_step = should_save_checkpoint(args, next_rollout_id)
    completed_steps = evaluation_step_for_rollout(args, rollout_id)
    return (
        should_run_sft_eval(args, completed_steps)
        or should_run_sft_predict(args, completed_steps)
        or should_save_after_step
    )


def _agree_sft_train_prefetch_result(
    prefetched_fetch: tuple[list, float] | None,
    local_error: BaseException | None,
    *,
    fatal: bool = False,
) -> tuple[list, float] | None:
    """Make one model-parallel replica agree on raw-prefetch fallback."""
    state = torch.tensor(
        [int(fatal), int(local_error is not None), int(prefetched_fetch is None), int(prefetched_fetch is not None)],
        dtype=torch.int32,
        device=device_utils.make_current_torch_device(),
    )
    groups = [mpu.get_tensor_and_context_parallel_group()]
    if mpu.get_pipeline_model_parallel_world_size() > 1:
        groups.append(mpu.get_pipeline_model_parallel_group())
    for group in groups:
        dist.all_reduce(state, op=dist.ReduceOp.MAX, group=group)

    peer_fatal, peer_error, peer_missing, peer_has_payload = (bool(value) for value in state.tolist())
    if peer_fatal:
        if fatal and local_error is not None:
            raise local_error
        raise RuntimeError("SFT train-data prefetch is stale on a peer rank; aborting to avoid concurrent TQ reads.")
    if peer_error or (peer_missing and peer_has_payload):
        return None
    return prefetched_fetch


class _SFTPrepackedDeviceIterator:
    """Two-slot H2D pipeline over fully packed pinned-CPU micro-batches.

    All H2D copies run on ``copy_stream``; the training thread waits on a per-
    batch ready event before consuming a batch, and calls ``record_stream`` so
    the caching allocator does not reclaim the pinned source before the
    consumer stream finishes.
    """

    def __init__(
        self,
        packed_cpu: list[tuple[PrepackedBatch, Any]],
        first_device_micro_batch: tuple[PrepackedBatch, Any],
        first_ready_event: Any,
        copy_stream: Any,
        device: torch.device,
    ) -> None:
        self._packed_cpu = packed_cpu
        self.first_lpt_dummy: int | None = None
        self._next_device_micro_batch: tuple[PrepackedBatch, Any] | None = first_device_micro_batch
        self._next_ready_event = first_ready_event
        self._copy_stream = copy_stream
        self._device = device
        self._offset = 0

    def __iter__(self) -> "_SFTPrepackedDeviceIterator":
        return self

    def __next__(self) -> tuple[PrepackedBatch, Any]:
        if self._offset >= len(self._packed_cpu):
            raise StopIteration

        assert self._next_device_micro_batch is not None
        current_batch, current_meta = self._next_device_micro_batch
        if self.first_lpt_dummy is not None and self._offset >= self.first_lpt_dummy:
            current_batch["packed_seq_params"].relax_moe_dummy = current_batch.get("__is_dummy__", False)
        train_stream = device_module.current_stream(self._device)
        train_stream.wait_event(self._next_ready_event)
        record_tensors_on_stream(current_batch, train_stream)

        self._offset += 1
        if self._offset < len(self._packed_cpu):
            next_cpu_batch, next_meta = self._packed_cpu[self._offset]
            with device_module.stream_context(self._copy_stream):
                next_device_batch = move_tensors_to_device(next_cpu_batch, self._device, non_blocking=True)
                next_ready_event = device_module.Event()
                next_ready_event.record(self._copy_stream)
            # move_tensors_to_device returns a plain dict; re-wrap so
            # get_batch() short-circuits on the PrepackedBatch marker.
            self._next_device_micro_batch = (PrepackedBatch(next_device_batch), next_meta)
            self._next_ready_event = next_ready_event

        return current_batch, current_meta

    def close(self) -> None:
        self._packed_cpu = []
        self._next_device_micro_batch = None
        self._next_ready_event = None


class MegatronTrainRayActor(TrainRayActor):
    def set_rollout_manager(self, rollout_manager: Any) -> None:
        super().set_rollout_manager(rollout_manager)
        # DCS resolves the driver's key on the ranks that actually contact engines.
        # Only standalone managers can own a key missing from the training args.
        if (
            self.args.fully_async
            and not self.args.hybrid
            and getattr(self.args, "_sglang_admin_key_ref", None) is None
            and not getattr(self.args, "sglang_admin_api_key", None)
        ):
            self.checkpoint_engine_client.backend.rollout_admin_headers = ray.get(
                rollout_manager.get_rollout_admin_headers.remote()
            )
        config = ray.get(rollout_manager.get_lora_training_config.remote())
        self._managed_lora_publication = config is not None
        if config is not None:
            if (
                not self.args.fully_async
                or self.args.hybrid
                or self.args.colocate
                or self.args.offload_rollout
                or not is_lora_adapter_mode(self.args)
            ):
                raise ValueError("managed training publication requires fully-async adapter mode")
            self.checkpoint_engine_client.backend.configure_lora_publication(config, rollout_manager)

    @property
    def _per_step_rollout(self) -> bool:
        """RL consumes weights every train step.

        Offline training keeps Megatron awake; SFT may sync weights for
        periodic prediction.
        """
        return not is_offline_mode(self.args)

    def __del__(self) -> None:
        # Best-effort detach on graceful teardown; ray.kill / fate-sharing
        # kills skip destructors, in which case the Mooncake master TTL
        # reclaims the segment.
        if getattr(self, "data_system_client", None) is None:
            return
        try:
            detach_tq_client()
            self.data_system_client = None
        except Exception:  # destructor must never raise (interpreter shutdown)
            return

    def init(
        self,
        args: Namespace,
        role: str,
        with_ref: bool = False,
        with_opd_teacher: bool = False,
    ) -> int | None:
        with timer("init_actor"):
            return self._init(args, role, with_ref, with_opd_teacher)

    @with_defer(lambda: Timer().start("train_wait"))
    def _init(
        self,
        args: Namespace,
        role: str,
        with_ref: bool = False,
        with_opd_teacher: bool = False,
    ) -> int | None:
        init_started = time.monotonic()
        args._sft_init_timings = {} if (getattr(args, "sft_updates", None) or {}).get("parallel_topology") else None
        if (
            role == "actor"
            and getattr(args, "use_megatron_fsdp", False)
            and args.num_distributed_optimizer_instances > 1
            and args.outer_dp_sharding_strategy == "optim"
            and args.data_parallel_sharding_strategy == "optim_grads_params"
        ):
            publishes_to_rollout = (
                not args.debug_train_only
                and not args.debug_rollout_only
                and "rollout" in (args.resource or {})
                and (not is_offline_mode(args) or args.sft_predict_interval is not None)
            )
            if publishes_to_rollout:
                raise ValueError(
                    "Megatron-FSDP rollout weight sync cannot gather two sharded DP dimensions. "
                    "Set --outer-dp-sharding-strategy no_shard to replicate the outer DP dimension."
                )
        if role == "reference" or role == "actor_fwd":
            process_args(args, role)
        monkey_patch_torch_dist(args)
        from relax.utils.checkpoint_write_patch import patch_checkpoint_write

        patch_checkpoint_write()
        if role == "actor_fwd":
            from relax.distributed.replay_manager.config import validate_reference_training

            validate_reference_training(args)
        super().init(args, role, with_ref, with_opd_teacher)

        # Materialize an S3 checkpoint on this node before Megatron init(args)
        # reads model metadata or weights.
        # Leaf actor with private args, safe to remap in place.
        prepare_model_maybe_update_args(args)

        self.genrm_manager = None

        if legacy_repatch is not None:
            legacy_repatch(args)
        init(args)
        if args._sft_init_timings is not None:
            args._sft_init_timings["groups_and_runtime"] = time.monotonic() - init_started
        try:
            if tracing.enabled():
                for key, value in tracing_utils.process_attributes(self._rank, self._world_size).items():
                    tracing.set_process_attribute(key, value)
        except Exception as error:
            logger.warning("Failed to record Megatron tracing attributes: %s", error)
        telemetry.initialize(args)
        self.data_system_client = attach_tq_client(
            args.tq_config,
            role=role,
        )
        replay_registration = os.environ.get("RELAX_REPLAY_REGISTRATION")
        if replay_registration is not None:
            replay_data_manager.initialize_worker(json.loads(replay_registration), engine="megatron")
        else:
            replay_data_manager.initialize(kinds=rollout_kinds(args), engine="megatron")
        self._sft_train_prefetch_executor: ThreadPoolExecutor | None = None
        self._sft_train_prefetch: Future[tuple[list, float]] | None = None
        self._sft_train_prefetch_rollout_id: int | None = None
        self._sft_train_prefetch_cancel: Event | None = None
        if is_offline_mode(self.args) and self.args.sft_train_data_prefetch:
            self._sft_train_prefetch_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="sft-tq-prefetch",
            )
        # --sft-image-preprocess-on-rank: vision ranks rebuild pixel tensors
        # from image references inside the prefetch above. The CPU pool is
        # created lazily (it needs the built model chunks for the vision check).
        self._sft_image_preprocess_on_rank = is_sft_mode(self.args) and getattr(
            self.args, "sft_image_preprocess_on_rank", False
        )
        fetch_sft_image_data = partial(fetch_data_from_transfer_queue, tq_client=self.data_system_client)
        image_warmup = getattr(self, "_sft_standby_image_workers", None)
        if image_warmup is not None:
            self._sft_image_prefetch.args = self.args
            self._sft_image_prefetch.fetch_data = fetch_sft_image_data
            del self._sft_standby_image_workers
        else:
            self._sft_image_prefetch = SFTImagePrefetch(self.args, fetch_sft_image_data)
            topology = (getattr(args, "sft_updates", None) or {}).get("parallel_topology") or {}
            if topology.get("prewarm_image_workers") and self._sft_image_preprocess_on_rank:
                image_warmup = self._sft_image_prefetch.prestart()

        if is_megatron_main_rank():
            init_tracking(args, primary=False)

        self.prof = TrainProfiler(args)
        # Must precede initialize_model_and_optimizer: the optimizer config takes its timers from the profiler.
        install_straggler_profiler(role, args)

        # read config and tokenizer serialized to prevent concurrent writing bug.
        for i in range(args.num_gpus_per_node):
            if i == dist.get_rank() % args.num_gpus_per_node:
                self.hf_config = load_training_hf_config(args.hf_checkpoint)
                self.tokenizer = AutoTokenizer.from_pretrained(self.args.hf_checkpoint, trust_remote_code=True)
            dist.barrier(group=get_gloo_group())

        from relax.utils.training.flops_counter import FlopsCounter

        self.flops_counter = FlopsCounter(self.hf_config)

        self.train_parallel_config = {
            "dp_size": mpu.get_data_parallel_world_size(with_context_parallel=False),
        }
        dist.barrier(group=get_gloo_group())

        if role == "critic":
            self.args.load = self.args.critic_load
            self.args.save = self.args.critic_save
            self.args.lr = self.args.critic_lr
            self.args.lr_warmup_iters = self.args.critic_lr_warmup_iters

        if role in ("actor", "critic") and args.save:
            check_fsdp_pp_checkpoint_support(args)
        self._resident_sft_params_pending = False
        if getattr(args, "moe_flex_dispatcher_backend", None) == "hybridep":
            from .hybridep_preflight import validate_hybridep_worker_group

            validate_hybridep_worker_group()
        if role == "actor":
            from relax.utils.autotune_logging import install_autotune_logging

            install_autotune_logging(get_gloo_group())
        resumed_from_megatron = not args.finetune and args.load is not None and is_megatron_checkpoint(args.load)
        restart_version = getattr(args, "_actor_weight_version", None)
        if restart_version is not None and not resumed_from_megatron:
            raise RuntimeError("Actor restart requires a native checkpoint, refusing an HF fallback")
        self.model, self.optimizer, self.opt_param_scheduler, loaded_rollout_id = initialize_model_and_optimizer(
            args, role
        )
        settings = (getattr(args, "sft_updates", None) or {}).get("parallel_topology") or {}
        if settings.get("retain_workers"):
            started = time.monotonic()
            for child in getattr(self.optimizer, "chained_optimizers", (self.optimizer,)):
                if reserve_cpu_grads := getattr(child.optimizer, "reserve_cpu_grad_storage", None):
                    reserve_cpu_grads()
            args._sft_init_timings["hdo_cpu_grad_reserve_s"] = time.monotonic() - started

            def parameters():
                for index, chunk in enumerate(self.model):
                    for name, parameter in chunk.named_parameters():
                        yield f"{index}.{name}", parameter

            self._sft_topology_weights = TensorBackuper.create(parameters, single_tag=None)
            self._sft_topology_weights.backup("initial")
            self._sft_topology_initial_steps = self.opt_param_scheduler.num_steps
            args._sft_retained_grad_sync_cold = True
            self._sft_topology_parameters = parameters
            self._sft_topology_release_standby_grads = bool(settings.get("release_standby_grad_buffers"))
            self._sft_topology_parked_grad_bytes = 0
            if self._sft_topology_release_standby_grads:
                self._validate_sft_standby_grad_buffers()
            self._sft_topology_storage = self._retained_sft_storage()
        if image_warmup:
            started = time.monotonic()
            for worker in image_warmup:
                worker.result()
            args._sft_init_timings["wait_image_workers"] = time.monotonic() - started
        self._sft_update_session = None
        if role == "actor" and getattr(args, "sft_updates", None) is not None:
            from relax.hot_tune.sft.megatron.session import SFTUpdateSession

            resident_cp = None
            if args.sft_updates.get("resident_context_parallel"):
                from relax.hot_tune.sft.megatron.parallel.resident_cp import ResidentContextParallel

                resident_cp = ResidentContextParallel(args, self.model, self.optimizer, self.opt_param_scheduler)
            resident_ep = None
            if args.sft_updates.get("resident_expert_parallel"):
                from relax.hot_tune.sft.megatron.parallel.resident_ep import ResidentExpertParallel

                resident_ep = ResidentExpertParallel(self)
            self._sft_update_session = SFTUpdateSession.from_args(
                args, self.model, get_gloo_group(), resident_cp=resident_cp, resident_ep=resident_ep
            )
        if role == "actor" and args.use_rollout_mm_embedding_replay:
            from relax.distributed.replay_manager.backend.mm_megatron import initialize_mm_replay_control_groups

            initialize_mm_replay_control_groups(self.model, get_gloo_group())
        if role == "actor":
            from relax.utils.record_function_tags import install_record_function_tags

            install_record_function_tags(args, self.model)
            if Envs.RELAX_QWEN38_RETAIN_QSA_ATTENTION:
                from relax.models.qwen3_8.qsa_attention_recompute import configure as configure_qsa_attention_retention

                configure_qsa_attention_retention(args, self.model)
            verify_resident_shared_readiness(args, self.model)
        self._dpo_reference_identity: DPOReferenceIdentity | None = None
        self._expected_dpo_reference_identity: DPOReferenceIdentity | None = None

        if is_lora_enabled(args) and dist.get_rank() == 0:
            self._log_lora_checkpoint_state()

        # MoE LoRA expert fold: forward-only reference models (actor_fwd / reference) receive each
        # grouped-expert weight ALREADY folded (base + delta) into its base slot via DCS (see
        # DeviceDirectBackend._update_expert_weight_from_distributed). This holds in BOTH rollout
        # paths: merge mode always folds, and adapter mode folds on the actor_fwd pass (the rollout
        # gets the pure adapter via SGLang instead). Their own grouped-expert LoRA adapters are never
        # re-synced, so they must contribute nothing — otherwise the effective weight would be
        # base + 2*delta. Zero them here, after the checkpoint load (a resume otherwise restores
        # trained adapters with linear_out != 0). Non-expert adapters are kept: those ARE re-synced
        # raw each step and carry the delta for the non-expert path. Colocate/hybrid keep the
        # reference in-process (role stays "actor"), so this never fires there.
        if (
            role in ("actor_fwd", "reference")
            and is_lora_enabled(args)
            and (is_lora_merge_mode(args) or is_lora_adapter_mode(args))
            and args.num_experts
        ):
            self._zero_expert_lora_adapters()

        # Train-state offload for colocate sleep/wake. Picks torch_memory_saver
        # (VMM pause) or manual selective CPU offload based on TMS availability;
        # both implementations live in the offloader. No-op when offload_train is off.
        self._train_state_offloader = MegatronTrainStateOffloader(self.model, self.optimizer, args)
        self._keep_train_process_groups = False
        if role == "actor":
            self._keep_train_process_groups = configure_train_process_group_retention(
                args, self._train_state_offloader, get_gloo_group()
            )
        # Set after training; blocks sleep until weight sync and CPU backup finish.
        self._actor_weights_pending_sync = False

        start_rollout_id = loaded_rollout_id + 1

        if role == "critic":
            if self.args.offload_train:
                self.sleep()
            return start_rollout_id

        if self.args.vocab_size is None:
            self.args.vocab_size = self.tokenizer.vocab_size
        text_config = getattr(self.hf_config, "text_config", self.hf_config)
        if self.args.advantage_estimator == "score_centering":
            self.args.score_centering_vocab_size = text_config.vocab_size
        if self.args.use_rollout_sampling_replay:
            self.args.sampling_replay_vocab_size = text_config.vocab_size
        self._init_weight_management(
            with_ref=with_ref,
            with_opd_teacher=with_opd_teacher,
            resumed_from_megatron=resumed_from_megatron,
            loaded_rollout_id=loaded_rollout_id,
        )
        if role in ("actor", "actor_fwd") and operators.enabled(args, role) and not is_offline_mode(args):
            from relax.hot_tune.grpo import create_session

            self._operator_session = create_session(self, get_gloo_group())
        # empty cache after initialization
        clear_memory()

        if getattr(self, "_use_dcs_hybrid_weight_sync", False) and self._active_model_tag != "actor":
            # LoRA export reads live tensors, so restore actor before the first DCS push.
            self._switch_model("actor")

        if self.args.offload_train:
            # recover to actor in the end.
            self._switch_model("actor")
            if self._per_step_rollout:
                self.sleep()

        self.rollout_engines = None

        self.rollout_data_postprocess = None
        if self.args.rollout_data_postprocess_path is not None:
            from relax.utils.misc import load_function

            self.rollout_data_postprocess = load_function(self.args.rollout_data_postprocess_path)

        self.prof.on_init_end()
        self.data_iterator = None
        self._sft_window_prefetcher = SFTWindowPrefetcher() if is_sft_async_prepack_enabled(self.args) else None
        self._sft_prefetch_stream = None
        self._sft_copy_stream = None
        self._sft_device = None
        if self._sft_window_prefetcher is not None:
            self._validate_sft_prepack_pipeline()
            self._sft_device = device_utils.make_current_torch_device()
            # Two streams, one owner each: _sft_prefetch_stream is written to
            # by the background prefetch worker for the first H2D of the next
            # window; _sft_copy_stream is written to by the training thread
            # for the overlapped H2D of the current window's later batches.
            # Sharing one stream would let both host threads race on the
            # enqueue order and let the next window's copy jump ahead of the
            # current step's remaining copies.
            self._sft_prefetch_stream = device_module.Stream(device=self._sft_device)
            self._sft_copy_stream = device_module.Stream(device=self._sft_device)

        if role == "actor":
            capture_hooks.maybe_enable_for_actor()

        if dist.get_rank() == 0:
            logger.info(
                "[per_rank_fetch] enabled=%s (effective when rollout_routed_experts not in data_fields)",
                self.args.per_rank_fetch,
            )

        if restart_version is not None:
            self._restart_weight_sender().weight_version = restart_version
        return start_rollout_id

    def _init_weight_management(
        self, *, with_ref: bool, with_opd_teacher: bool, resumed_from_megatron: bool, loaded_rollout_id: int
    ) -> None:
        """Initialize snapshots and choose their rollout publication path."""
        args, role = self.args, self.role
        if should_skip_sft_weight_management(args, with_ref=with_ref, with_opd_teacher=with_opd_teacher):
            logger.info("Offline SFT: skipping weight snapshots, rollout updater, and DCS client")
            return
        if args.fully_async and not args.hybrid:
            self.checkpoint_engine_client = self._create_checkpoint_engine_client(role)
            return

        # Hybrid switches live model roles; rollout pushes read the actor snapshot.
        shared_cpu_buffers = ()
        # TODO(NPU): Remove this platform guard once the NPU Megatron backend
        # supports the same PLE snapshot-sharing path.
        if args.enable_weights_backuper and not device_utils.is_npu_available:
            from megatron.core.transformer.per_layer_embedding import PinnedVocabParallelEmbedding

            # This host table is immutable during training, in every training mode.
            shared_cpu_buffers = tuple(
                module.weight
                for chunk in self.model
                for module in chunk.modules()
                if isinstance(module, PinnedVocabParallelEmbedding)
            )
        pack_host_tags: tuple[str, ...] = ()
        push_quant_config: dict | None = None
        push_quant_resolved = False
        if args.use_shard_p2p_weight_sync and (
            args.colocate or (args.hybrid and not args.hybrid_weights_backuper_on_gpu)
        ):
            from relax.distributed.checkpoint_service.backends.shard_p2p.common import shard_p2p_admission_reason

            push_quant_config = self._resolve_push_quantization_config()
            push_quant_resolved = True
            if shard_p2p_admission_reason(args, quantization_config=push_quant_config) is None:
                pack_host_tags = ("actor",)
        self.weights_backuper = TensorBackuper.create(
            source_getter=lambda: named_params_and_buffers(
                self.args,
                self.model,
                convert_to_global_name=args.megatron_to_hf_mode == "raw",
                # Retained CPU backups can be stale while the model is resident.
                translate_gpu_to_cpu=(
                    not self.args.enable_weights_backuper and getattr(self, "_training_state_parked", False)
                ),
                include_persistent_buffers=args.megatron_to_hf_mode == "bridge",
            ),
            single_tag=None if args.enable_weights_backuper else "actor",
            shared_cpu_buffers=shared_cpu_buffers,
            pack_host_tags=pack_host_tags,
        )
        self._active_model_tag: str | None = "actor"
        # Only the DCS actor snapshot may stay on device; other roles stay on host.
        self._use_dcs_hybrid_weight_sync = self.args.hybrid
        self._weights_backup_on_device = self._use_dcs_hybrid_weight_sync and self.args.hybrid_weights_backuper_on_gpu
        self.weights_backuper.backup("actor", on_device=self._weights_backup_on_device)
        if self.args.keep_old_actor:
            # Seed history from the loaded actor before loading another checkpoint.
            self.weights_backuper.backup("old_actor")
            if args.update_weights_interval == 1:
                self.weights_backuper.backup("rollout_actor")

        if with_ref:
            if is_dpo_mode(args):
                if resumed_from_megatron:
                    identity_path = reference_identity_path(args.load, loaded_rollout_id)
                    self._expected_dpo_reference_identity = read_reference_identity(identity_path)
                self._rebuild_dpo_reference(args.ref_load or args.hf_checkpoint)
            else:
                self.load_other_checkpoint("ref", args.ref_load)

        # Load teacher model for Megatron-based on-policy distillation
        if with_opd_teacher:
            self.load_other_checkpoint("teacher", args.opd_teacher_load)

        # External checkpoints overwrite the live model read by the first publication.
        self._switch_model("actor")

        if self._use_dcs_hybrid_weight_sync:
            self.checkpoint_engine_client = self._create_checkpoint_engine_client(
                role, weights_getter=lambda: self.weights_backuper.get("actor")
            )
            return

        hf_config = getattr(self, "hf_config", None)
        use_tensor_update = args.colocate or (
            args.megatron_to_hf_mode == "bridge"
            and hf_config is not None
            and getattr(get_model_assets(hf_config.model_type), "REQUIRES_BRIDGE_WEIGHT_SYNC", False)
        )
        update_weight_cls = UpdateWeightFromTensor if use_tensor_update else UpdateWeightFromDistributed
        # Push-side repack uses the effective rollout config: FP8 auto-routes
        # through quantize_params_fp8, a compressed-tensors release through
        # quantize_params_compressed_tensors, an unquantized BF16 dir is passed
        # through verbatim. The OPEN_TRAINING_INT4_FAKE_QAT_FLAG env var ONLY
        # controls the training-side forward STE in the megatron patch — it is
        # independent of push routing (matches slime/backends/megatron_utils/actor.py).
        # K2.6 INT4 release ships an ignore list that omits vision_tower /
        # mm_projector — without augment_compressed_tensors_ignore the bridge
        # would try to INT4-pack those BF16 tensors and SGLang would reject
        # them with "weight_packed not found in params_dict".
        if not push_quant_resolved:
            push_quant_config = self._resolve_push_quantization_config()
        self.weight_updater = update_weight_cls(
            self.args,
            self.model,
            weights_getter=lambda: self.weights_backuper.get("actor"),
            model_name=type(self.hf_config).__name__.lower() if self.args.model_name is None else self.args.model_name,
            quantization_config=push_quant_config,
        )
        if self.args.colocate and self.weight_updater.actor_weight_retention_requested:
            from .weight_update.utils import validate_actor_weight_retention

            reason = validate_actor_weight_retention(
                args,
                role=role,
                with_ref=with_ref,
                with_teacher=with_opd_teacher,
            )
            if reason is None:
                try:
                    reason = self._train_state_offloader.validate_actor_weight_retention()
                except (AttributeError, TypeError, ValueError) as error:
                    reason = f"Unsupported offloader capability: {error}"
            self.weight_updater.actor_weight_retention_fallback_reason = reason

    @torch.no_grad()
    def _log_lora_checkpoint_state(self) -> None:
        """Log (rank 0) the LoRA adapter state right after checkpoint load.

        Answers "which LoRA was loaded": counts adapter params by architectural
        role, and reports RESUMED (adapters non-zero -> loaded from a trained
        checkpoint) vs FRESH (all-zero -> newly initialized). Detection keys on
        ``linear_out``/``lora_B`` which init to zero; the ``.any()`` GPU sync
        runs once at init on rank 0 and short-circuits once a non-zero is
        found.
        """
        adapter_names: list[str] = []
        resumed = False
        for chunk in self.model:
            for name, param in chunk.named_parameters():
                if not is_lora_adapter_param(name):
                    continue
                adapter_names.append(name)
                if not resumed and ("linear_out" in name or ".lora_B." in name):
                    resumed = bool(param.detach().abs().any().item())
        logger.info(
            "LoRA checkpoint state (role=%s): %d adapter params, wrapped modules by role (rank0-local)=%s | %s",
            self.role,
            len(adapter_names),
            summarize_lora_modules(adapter_names),
            "RESUMED from checkpoint (adapters non-zero)" if resumed else "FRESH init (adapters zero)",
        )

    @torch.no_grad()
    def _zero_expert_lora_adapters(self) -> None:
        """Zero every grouped-expert LoRA adapter param on this (reference)
        model.

        Used for MoE on the actor_fwd / reference roles in BOTH rollout paths
        (merge mode always; adapter mode on the actor_fwd fold pass): their
        expert weights arrive pre-folded (base + delta) in the base slot and
        their expert adapters are never re-synced, so the adapters must stay at
        zero to avoid double-counting the delta. Covers both
        ``.adapter.linear_in``/``.adapter.linear_out`` (Megatron-Bridge) and
        the shared/per-expert packing (2D or 3D) transparently — a zero tensor
        of either shape yields a zero delta. Non-expert adapters are left
        untouched.
        """
        zeroed = 0
        for chunk in self.model:
            for name, param in chunk.named_parameters():
                if ".experts." in name and is_lora_adapter_param(name):
                    param.data.zero_()
                    zeroed += 1
        logger.info("[LoRA] zeroed %d grouped-expert adapter params on role=%s", zeroed, self.role)

    def _validate_sft_prepack_pipeline(self) -> None:
        unsupported = []
        if mpu.get_pipeline_model_parallel_world_size() != 1:
            unsupported.append("pipeline parallelism")
        if mpu.get_context_parallel_world_size() != 1:
            unsupported.append("context parallelism")
        if (mpu.get_virtual_pipeline_model_parallel_world_size() or 1) != 1:
            unsupported.append("virtual pipeline parallelism")
        if getattr(self.args, "dynamic_context_parallel", False):
            unsupported.append("dynamic context parallelism")
        if device_utils.get_device_name() != "cuda":
            unsupported.append(f"device={device_utils.get_device_name()}")
        if self.args.qkv_format != "thd":
            unsupported.append(f"qkv_format={self.args.qkv_format}")
        if unsupported:
            raise ValueError(
                "--sft-async-prepack currently supports THD with PP=1, CP=1 and VPP disabled; "
                f"unsupported: {', '.join(unsupported)}."
            )

    def _flush_resident_sft_parameters(self) -> None:
        if not getattr(self, "_resident_sft_params_pending", False):
            return
        flush_resident_sft_param_sync(self.model)
        if hasattr(self, "weights_backuper"):
            self.weights_backuper.backup("actor")
        self._resident_sft_params_pending = False

    def _resident_sft_overlap_enabled(self) -> bool:
        if not resident_sft_param_overlap_enabled(self.args):
            return False
        has_backuper = hasattr(self, "weights_backuper")
        tags = set(self.weights_backuper.backup_tags) if has_backuper else set()
        active_tag = getattr(self, "_active_model_tag", None)
        snapshot_actor = active_tag == "actor" and tags == {"actor"}
        live_actor = (
            not has_backuper
            and active_tag is None
            and should_skip_sft_weight_management(
                self.args,
                with_ref=getattr(self, "with_ref", False),
                with_opd_teacher=getattr(self, "with_opd_teacher", False),
            )
        )
        if (
            self.role != "actor"
            or self._per_step_rollout
            or getattr(self, "rollout_manager", None) is not None
            or getattr(self, "with_ref", False)
            or getattr(self, "with_opd_teacher", False)
            or not (snapshot_actor or live_actor)
        ):
            raise RuntimeError("Resident SFT overlap cannot coexist with rollout, reference/teacher or model swapping")
        self.args._relax_resident_sft_actor_verified = True
        return True

    @timer("actor_weight_backup")
    def _backup_actor_weights_after_train(self) -> None:
        if not hasattr(self, "weights_backuper") or self._resident_sft_params_pending:
            return
        if (
            getattr(getattr(self, "weight_updater", None), "actor_weight_retention_enabled", False)
            and getattr(self, "rollout_manager", None) is not None
        ):
            self.weights_backuper.mark_actor_backup_pending()
            self._actor_weights_pending_sync = True
            return
        # Resident SFT eval/checkpoint readers use self.model directly. Keep
        # initialization and explicit reader flushes intact, but avoid copying
        # every (including frozen/CPU-offloaded) parameter after each step when
        # no model swap or rollout consumer can read the snapshot.
        if (
            is_sft_mode(self.args)
            and self.role == "actor"
            and not self._per_step_rollout
            and getattr(self, "rollout_manager", None) is None
            and getattr(self, "_active_model_tag", None) == "actor"
            and set(self.weights_backuper.backup_tags) == {"actor"}
            and self.args.sft_predict_interval is None
            and not any(
                getattr(self.args, flag, False)
                for flag in (
                    "offload_train",
                    "fully_async",
                    "hybrid",
                    "keep_old_actor",
                    "use_critic",
                    "compute_advantages_and_returns",
                    "custom_megatron_before_train_step_hook_path",
                    "rollout_data_postprocess_path",
                )
            )
        ):
            return
        self.weights_backuper.backup("actor", on_device=getattr(self, "_weights_backup_on_device", False))

    def _consumed_weight_version(self) -> str | None:
        """Weight version the actor consumed, per weight-management mode.

        Colocate/hybrid track it on weight_updater. Pure fully-async reads the
        backend, but which counter matters: managed LoRA publication labels
        generation from its own version sequence (``session.lora_binding
        .version_id``) and only advances the engine default on the publications
        it confirms, so consumption must read the same publisher — a
        ``capacity_skipped`` step keeps serving the previous version. The
        traditional NCCL path uses the backend's published ordinal, which the
        rollout engine echoes back in ``meta_info``. Offline SFT publishes no
        weights.
        """
        updater = getattr(self, "weight_updater", None)
        if updater is not None:
            return str(updater.weight_version)
        engine_client = getattr(self, "checkpoint_engine_client", None)
        if engine_client is not None:
            # create_client() constructs the backend at startup, so it always
            # exists here; a ``None`` version means no publication is confirmed yet.
            version = engine_client.backend.published_weight_version
            return str(version) if version is not None else None
        return None

    @timer
    @tracing.traced("relax.actor.offload")
    def sleep(self, keep_process_groups: bool = False) -> None:
        assert self.args.offload_train
        if getattr(self, "_actor_weights_pending_sync", False):
            raise RuntimeError("Cannot sleep while weight sync owns the training parameters")
        self._flush_resident_sft_parameters()

        clear_memory(clear_host_memory=True)
        print_memory("before offload model")
        # In disaggregate PPO (use_critic + not colocate), the actor's NCCL
        # weight-sync groups to rollout engines do not survive a sleep, so we
        # must explicitly tear them down before destroy_process_groups() and
        # reconnect on wake_up()/update_weights().
        if (
            self.role == "actor"
            and self.args.use_critic
            and not self.args.colocate
            and hasattr(self, "weight_updater")
            and hasattr(self.weight_updater, "disconnect_rollout_engines")
        ):
            self.weight_updater.disconnect_rollout_engines()
        if getattr(self.args, "moe_megakernel_backend", None) == "mok":
            from megatron.core.transformer.moe.megakernel.mok.backend import MoKMegakernel
            from mok.functional import clear_workspace_cache

            # Symmetric workspaces belong to the live EP group. Release them
            # collectively before sleep destroys that group and recreates it on wake.
            clear_workspace_cache()
            for model_chunk in self.model:
                for module in model_chunk.modules():
                    if isinstance(module, MoKMegakernel):
                        module.invalidate_storage_cache()
        # UltraEP's symmetric replica buffers belong to the original EP group,
        # including across the initial sleep before the first rollout.
        if not keep_process_groups and not getattr(self.args, "moe_enable_ultraep", False):
            if getattr(getattr(self, "weight_updater", None), "_use_shard_p2p", False):
                destroy_process_groups(defer_delay=True)
            else:
                destroy_process_groups()

        self._train_state_offloader.offload()

        print_memory("after offload model")
        self._training_state_parked = True

    @timer
    @tracing.traced("relax.actor.onload")
    def wake_up(self) -> None:
        assert self.args.offload_train
        print_memory("before wake_up model")

        self._train_state_offloader.reload()

        clear_memory()
        reload_process_groups(timeout_minutes=self.args.distributed_timeout_minutes)
        if Envs.RELAX_DEBUG_DSV4_PP_GROUP_WARMUP:
            if getattr(self.hf_config, "model_type", None) != "deepseek_v4":
                raise RuntimeError("RELAX_DEBUG_DSV4_PP_GROUP_WARMUP is only supported for DeepSeek-V4")

            from megatron.core.utils import get_model_config

            config = get_model_config(self.model[0])
            if mpu.get_pipeline_model_parallel_world_size() <= 2:
                raise RuntimeError("RELAX_DEBUG_DSV4_PP_GROUP_WARMUP requires pipeline parallel size > 2")
            if not config.variable_seq_lengths or not config.batch_p2p_comm:
                raise RuntimeError(
                    "RELAX_DEBUG_DSV4_PP_GROUP_WARMUP requires variable sequence lengths and batched P2P"
                )
            # The first NCCL batch_isend_irecv on a process group requires
            # every group rank to participate. Variable-shape PP exchanges
            # otherwise let only the first adjacent stages enter that call.
            warmup_pipeline_process_group()
        if Envs.RELAX_DEBUG_DSV4_CP_P2P_WARMUP:
            if getattr(self.hf_config, "model_type", None) != "deepseek_v4":
                raise RuntimeError("RELAX_DEBUG_DSV4_CP_P2P_WARMUP is only supported for DeepSeek-V4")
            if getattr(self.args, "dynamic_context_parallel", False):
                raise RuntimeError("RELAX_DEBUG_DSV4_CP_P2P_WARMUP only supports static context parallelism")
            warmup_static_cp_forward_neighbor_p2p()
        print_memory("after wake_up model")
        self._training_state_parked = False

    def _switch_model(self, target_tag: str) -> None:
        self._flush_resident_sft_parameters()
        # Backend-specific bookkeeping is handled in device utils so this
        # framework path stays hardware-agnostic.
        device_utils.maybe_backend_process_on_model_switch()
        if target_tag not in self.weights_backuper.backup_tags:
            raise ValueError(f"Cannot switch to unknown model tag: {target_tag}")
        if self._active_model_tag == target_tag:
            # Same-tag restore would be a byte-identical copy: paths that
            # deliberately dirty the weights clear the tag first (see
            # _rebuild_dpo_reference), so skipping avoids a redundant
            # full-weight CPU->GPU copy per step after the ref forward.
            return
        self.weights_backuper.restore(target_tag)
        self._active_model_tag = target_tag

    def _is_standard_dpo(self) -> bool:
        return is_dpo_mode(self.args) and not self.args.dpo_reference_free

    def _assert_dp_reference_digest_equal(self, digest: str) -> None:
        digests = [None] * dist.get_world_size(group=get_gloo_group())
        dist.all_gather_object(digests, digest, group=get_gloo_group())
        if len(set(digests)) != 1:
            raise RuntimeError(f"DPO frozen-reference parameter digests differ across ranks: {digests}")

    def _assert_dpo_reference_identity(self, actual: DPOReferenceIdentity) -> None:
        expected = self._expected_dpo_reference_identity
        if expected is None:
            return
        if expected.parameter_sha256 != actual.parameter_sha256:
            raise RuntimeError(
                "DPO frozen-reference identity mismatch: "
                f"expected parameter_sha256={expected.parameter_sha256}, actual={actual.parameter_sha256}"
            )

    def _rebuild_dpo_reference(self, path: str) -> None:
        """Transactionally rebuild a frozen reference without touching
        optimizer state."""
        if self._active_model_tag != "actor" or "actor" not in self.weights_backuper.backup_tags:
            raise RuntimeError("DPO reference rebuild requires an active actor backup")
        if is_model_source_alias(self.args, path):
            path = self.args.hf_checkpoint
        if not os.path.isdir(path) or not (
            is_megatron_checkpoint(path) or os.path.isfile(os.path.join(path, "config.json"))
        ):
            raise ValueError(f"DPO reference must be an existing Hugging Face or Megatron checkpoint: {path}")
        reference_step = self.args.ref_ckpt_step
        if is_megatron_checkpoint(path):
            iteration_dir = _checkpoint_iteration_dir(path, reference_step)
            if not iteration_dir.is_dir() or not any(iteration_dir.iterdir()):
                raise ValueError(f"DPO reference checkpoint iteration is missing or empty: {iteration_dir}")
            # Megatron loads from the root plus a step, including when the user
            # supplied an iteration directory directly.
            path = str(iteration_dir.parent)
            reference_step = int(iteration_dir.name[5:]) if iteration_dir.name.startswith("iter_") else None
            tracker = iteration_dir.parent / "latest_checkpointed_iteration.txt"
            if not tracker.is_file():
                raise ValueError(f"DPO reference checkpoint root is missing its tracker: {tracker}")
            latest = tracker.read_text().strip()
            if (reference_step == 0 and latest != "0") or (
                latest == "release" and self.args.ref_ckpt_step is not None
            ):
                raise ValueError(
                    "Megatron cannot select this reference step from the current tracker; "
                    "use a checkpoint root whose tracker points to the requested reference step"
                )
        old_args = self.args.load, self.args.no_load_optim, self.args.no_load_rng, self.args.finetune
        old_ckpt_step = self.args.ckpt_step
        old_non_persistent_ckpt_type = self.args.non_persistent_ckpt_type
        try:
            self.args.load = path
            self.args.ckpt_step = reference_step
            self.args.non_persistent_ckpt_type = None
            self.args.no_load_optim = True
            self.args.no_load_rng = True
            self.args.finetune = True
            self.weights_backuper.materialize_shared_cpu_buffers()
            self._active_model_tag = None
            load_checkpoint(
                self.model,
                None,
                None,
                checkpointing_context={},
                skip_load_to_model_and_opt=False,
            )
            candidate_sha256 = canonical_tensor_sha256(
                named_params_and_buffers(
                    self.args,
                    self.model,
                    convert_to_global_name=self.args.megatron_to_hf_mode == "raw",
                )
            )
            self._assert_dp_reference_digest_equal(candidate_sha256)
            candidate = DPOReferenceIdentity(
                schema_version=2,
                parameter_sha256=candidate_sha256,
            )
            self._assert_dpo_reference_identity(candidate)
            self.weights_backuper.backup("ref")
            self._dpo_reference_identity = candidate
        finally:
            self.args.load, self.args.no_load_optim, self.args.no_load_rng, self.args.finetune = old_args
            self.args.ckpt_step = old_ckpt_step
            self.args.non_persistent_ckpt_type = old_non_persistent_ckpt_type
            self._switch_model("actor")

    def _resolve_push_quantization_config(self) -> dict | None:
        """Resolve one sender format for all engines receiving this
        publication."""
        from relax.utils.quant_cast import resolve_receiver_quantization_config

        args = self.args
        if args.debug_train_only:
            return None

        default_path = args.sglang_hf_checkpoint or args.hf_checkpoint
        global_overrides = getattr(args, "sglang_json_model_override_args", None)
        global_quantization = getattr(args, "sglang_quantization", None)
        recipients = [("default", default_path, global_overrides, global_quantization)]
        engine_overrides = {}
        if getattr(args, "sglang_config", None) is not None:
            from relax.distributed.ray.rollout import _resolve_sglang_config

            config = _resolve_sglang_config(args)
            # Tensor updates target the first model. DCS registers every YAML
            # model's engines under the shared rollout role.
            models = config.models if args.fully_async or args.hybrid else config.models[:1]
            recipients = []
            for model in models:
                model.resolve(args)
                for index, group in enumerate(model.engine_groups):
                    if group.worker_type == "placeholder":
                        continue
                    name = f"{model.name}/{index}:{group.worker_type}"
                    engine_overrides[name] = group.overrides
                    recipients.append(
                        (
                            name,
                            group.overrides["model_path"],
                            group.overrides.get("json_model_override_args", global_overrides),
                            group.overrides.get("quantization", global_quantization),
                        )
                    )

        return resolve_receiver_quantization_config(
            args, self.hf_config, recipients, engine_overrides=engine_overrides
        )

    def _create_checkpoint_engine_client(self, role, weights_getter=None):
        is_pp_src_rank = (
            mpu.get_data_parallel_rank(with_context_parallel=True) == 0 and mpu.get_tensor_model_parallel_rank() == 0
        )
        if is_pp_src_rank:
            master_address = ray._private.services.get_node_ip_address()
            with socket.socket() as sock:
                sock.bind(("", 0))
                master_port = sock.getsockname()[1]
        else:
            master_address = None
            master_port = None
        metadata = {
            "tp_size": mpu.get_tensor_model_parallel_world_size(),
            "dp_size": mpu.get_data_parallel_world_size(with_context_parallel=False),
            "pp_size": mpu.get_pipeline_model_parallel_world_size(),
            "ep_size": mpu.get_expert_model_parallel_world_size(),
            "cp_size": mpu.get_context_parallel_world_size(),
            "pp_rank": mpu.get_pipeline_model_parallel_rank(),
            "is_pp_src_rank": is_pp_src_rank,
            "master_address": master_address,
            "master_port": master_port,
        }
        if role == "actor" and getattr(self.args, "rollout_maintenance_id", None):
            metadata["actor_id"] = ray.get_runtime_context().get_actor_id()
        push_quant_config = self._resolve_push_quantization_config()
        return run(
            create_client(
                args=self.args,
                coordinator_url=self.args.coordinator_url,
                role=role,
                rank=dist.get_rank(),
                model=self.model,
                model_name=type(self.hf_config).__name__.lower()
                if self.args.model_name is None
                else self.args.model_name,
                quantization_config=push_quant_config,
                backend_type=self.args.checkpoint_engine_backend,
                metadata=metadata,
                lock=self.lock,
                weights_getter=weights_getter,
            )
        )

    def fill_routing_replay(self, data_iterator, num_microbatches, rollout_data):
        fill_full_moe_replay(self, data_iterator, num_microbatches, rollout_data)

    def fill_indexer_replay(self, data_iterator, num_microbatches, rollout_data):
        """Pack SGLang's logical C4 IDs into Megatron's local CP/PP layout."""
        from relax.utils.training.indexer_replay import IndexerReplay

        if "rollout_indexer_topk" not in rollout_data:
            raise ValueError(
                "rollout_indexer_topk is required in rollout_data when use_rollout_indexer_replay is set."
            )

        from megatron.core.transformer.transformer_block import get_num_layers_to_build
        from megatron.core.transformer.transformer_layer import get_transformer_layer_offset

        for iterator in data_iterator:
            iterator.reset()

        layer_to_ordinal: dict[int, int] = {}
        local_layer_numbers: list[int] = []
        indexer_topk = None
        for vp_stage, model in enumerate(self.model):
            config = model.module.config
            ratios_value = getattr(config, "csa_compress_ratios", None)
            if ratios_value is None or not hasattr(config, "dsa_indexer_topk"):
                raise RuntimeError("Rollout indexer replay requires a DeepSeek-V4 hybrid Megatron model")
            indexer_loss_coeff = getattr(config, "dsa_indexer_loss_coeff", 0.0) or 0.0
            if indexer_loss_coeff != 0.0:
                raise RuntimeError(
                    "Rollout indexer replay requires dsa_indexer_loss_coeff=0, "
                    f"got {indexer_loss_coeff} from the Megatron model config"
                )
            ratios = list(ratios_value)
            if len(ratios) < config.num_layers:
                raise RuntimeError(
                    f"DSV4 csa_compress_ratios has {len(ratios)} entries for {config.num_layers} layers"
                )
            c4_ordinal = 0
            for layer_id, ratio in enumerate(ratios[: config.num_layers]):
                if ratio == 4:
                    layer_to_ordinal[layer_id] = c4_ordinal
                    c4_ordinal += 1

            model_topk = int(config.dsa_indexer_topk)
            if indexer_topk is not None and indexer_topk != model_topk:
                raise RuntimeError(f"Inconsistent DSV4 indexer top-k widths: {indexer_topk} vs {model_topk}")
            indexer_topk = model_topk

            num_layers_to_build = get_num_layers_to_build(config, vp_stage=vp_stage)
            offset = get_transformer_layer_offset(config, vp_stage=vp_stage)
            local_layer_numbers.extend(
                layer_id + 1
                for layer_id in range(offset, offset + num_layers_to_build)
                if layer_id in layer_to_ordinal
            )

        if indexer_topk is None:
            raise RuntimeError("No Megatron model config was available for DSV4 indexer replay")
        if not layer_to_ordinal:
            raise RuntimeError("The Megatron model has no DeepSeek-V4 C4 indexer layers to replay")
        if len(local_layer_numbers) != len(set(local_layer_numbers)):
            raise RuntimeError(f"Duplicate local DSV4 indexer replay layers: {local_layer_numbers}")
        local_ordinals = [layer_to_ordinal[layer_number - 1] for layer_number in local_layer_numbers]
        IndexerReplay.begin_step(local_layer_numbers)
        for model in self.model:
            model.module.config.relax_use_indexer_replay = True

        def pad_rows(tensor: torch.Tensor, count: int, value: int | bool) -> torch.Tensor:
            if count == 0:
                return tensor
            padding = torch.full(
                (count, *tensor.shape[1:]),
                value,
                dtype=tensor.dtype,
                device=tensor.device,
            )
            return torch.cat((tensor, padding), dim=0)

        try:
            for _ in range(sum(num_microbatches)):
                batch = data_iterator[0].get_next(["rollout_indexer_topk", "tokens"])
                flat_indexer_topk = batch["rollout_indexer_topk"]
                tokens = batch["tokens"]
                if flat_indexer_topk is None or tokens is None:
                    raise RuntimeError("Missing indexer replay or tokens in a replay microbatch")
                if len(flat_indexer_topk) != len(tokens):
                    raise RuntimeError(
                        f"Indexer replay sample count {len(flat_indexer_topk)} != token sample count {len(tokens)}"
                    )

                per_sample_topk = []
                per_sample_valid = []
                for flat, sample_tokens in zip(flat_indexer_topk, tokens, strict=False):
                    if flat.dtype != torch.int32:
                        raise RuntimeError(f"SGLang indexer replay must use int32, got {flat.dtype}")
                    if flat.ndim != 2 or flat.shape[0] != sample_tokens.shape[0] - 1:
                        raise RuntimeError(
                            "SGLang indexer replay rows must equal token rows minus one, "
                            f"got replay={tuple(flat.shape)}, tokens={tuple(sample_tokens.shape)}"
                        )
                    if flat.shape[1] % indexer_topk != 0:
                        raise RuntimeError(
                            f"SGLang indexer replay width {flat.shape[1]} is not divisible by top-k {indexer_topk}"
                        )
                    num_slots = flat.shape[1] // indexer_topk
                    if num_slots != len(layer_to_ordinal):
                        raise RuntimeError(
                            f"SGLang returned {num_slots} C4 slots but Megatron expects {len(layer_to_ordinal)}"
                        )
                    reshaped = flat.reshape(flat.shape[0], num_slots, indexer_topk)
                    per_sample_topk.append(reshaped[:, local_ordinals, :])
                    per_sample_valid.append(torch.ones(flat.shape[0], dtype=torch.bool, device=flat.device))

                padded_total_lengths = maybe_padded_total_lengths(
                    [t.shape[0] for t in tokens],
                    self.args.qkv_format,
                    needs_unsplit_forward(self.args, "multimodal_train_inputs" in rollout_data),
                    args=self.args,
                )
                if padded_total_lengths is not None:
                    per_sample_topk = [
                        pad_rows(replay, padded_total_lengths[i] - replay.shape[0], -1)
                        for i, replay in enumerate(per_sample_topk)
                    ]
                    per_sample_valid = [
                        pad_rows(valid, padded_total_lengths[i] - valid.shape[0], False)
                        for i, valid in enumerate(per_sample_valid)
                    ]
                    packed_topk = torch.cat(
                        [
                            slice_with_cp(replay, lambda value, count: pad_rows(value, count, -1))
                            for replay in per_sample_topk
                        ],
                        dim=0,
                    )
                    packed_valid = torch.cat(
                        [
                            slice_with_cp(valid, lambda value, count: pad_rows(value, count, False))
                            for valid in per_sample_valid
                        ],
                        dim=0,
                    )
                else:
                    per_sample_topk = [pad_rows(replay, 1, -1) for replay in per_sample_topk]
                    per_sample_valid = [pad_rows(valid, 1, False) for valid in per_sample_valid]
                    pad_size = mpu.get_tensor_model_parallel_world_size() * self.args.data_pad_size_multiplier
                    cp_size = mpu.get_context_parallel_world_size()
                    if self.args.allgather_cp and cp_size > 1:
                        packed_topk = torch.cat(per_sample_topk, dim=0)
                        packed_valid = torch.cat(per_sample_valid, dim=0)
                        global_pad_size = cp_size * pad_size
                        pad = (global_pad_size - packed_topk.shape[0] % global_pad_size) % global_pad_size
                        packed_topk = pad_rows(packed_topk, pad, -1)
                        packed_valid = pad_rows(packed_valid, pad, False)
                        cp_rank = mpu.get_context_parallel_rank()
                        packed_topk = packed_topk.chunk(cp_size, dim=0)[cp_rank]
                        packed_valid = packed_valid.chunk(cp_size, dim=0)[cp_rank]
                    else:
                        packed_topk = torch.cat(
                            [
                                slice_with_cp(replay, lambda value, count: pad_rows(value, count, -1))
                                for replay in per_sample_topk
                            ],
                            dim=0,
                        )
                        packed_valid = torch.cat(
                            [
                                slice_with_cp(valid, lambda value, count: pad_rows(value, count, False))
                                for valid in per_sample_valid
                            ],
                            dim=0,
                        )
                        pad = (pad_size - packed_topk.shape[0] % pad_size) % pad_size
                        packed_topk = pad_rows(packed_topk, pad, -1)
                        packed_valid = pad_rows(packed_valid, pad, False)

                local_topk = packed_topk.contiguous()
                for column, layer_number in enumerate(local_layer_numbers):
                    IndexerReplay.record(layer_number, local_topk[:, column, :], packed_valid)
        except Exception:
            IndexerReplay.clear()
            raise
        finally:
            for iterator in data_iterator:
                iterator.reset()

        del rollout_data["rollout_indexer_topk"]

    @trace_log_probs(prefix_arg="store_prefix")
    def compute_log_prob(
        self,
        data_iterator: list[DataIterator],
        num_microbatches: list[int],
        store_prefix: str = "",
        collect_topk: bool = False,
    ) -> dict[str, list[torch.Tensor]]:
        vision = nullcontext()
        if store_prefix == "ref_" and self.args.use_rollout_mm_embedding_replay:
            from relax.distributed.replay_manager.backend.mm_megatron import native_vision_forward

            vision = native_vision_forward()
        with timer(f"{store_prefix}log_probs"), vision:
            log_prob_func = get_log_probs_and_entropy
            use_sampling_replay = self.args.use_rollout_sampling_replay and store_prefix == ""
            if use_sampling_replay and collect_topk:
                raise ValueError("Sampling Replay cannot be used with collect_topk.")
            if use_sampling_replay:
                log_prob_func = partial(log_prob_func, use_rollout_sampling_replay=True)
            elif collect_topk:
                log_prob_func = partial(log_prob_func, with_topk=True, topk_k=self.args.opd_log_prob_top_k)
            return forward_only(
                log_prob_func,
                self.args,
                self.model,
                data_iterator,
                num_microbatches,
                store_prefix=store_prefix,
            )

    def _run_step_evaluation(self, rollout_id: int) -> None:
        """Run backend-local offline evaluation and prediction on every
        rank."""
        has_rollout = getattr(self, "rollout_manager", None) is not None
        should_run_eval = should_run_sft_eval(self.args, rollout_id)
        should_run_predict = has_rollout and should_run_sft_predict(self.args, rollout_id)
        if should_run_eval or should_run_predict:
            self._flush_resident_sft_parameters()
        try:
            if should_run_eval:
                if rollout_id > 0 and dist.get_rank() == 0:
                    for partition_id in sft_partition_ids(self.args, rollout_id - 1):
                        run(
                            self.data_system_client.async_clear_partition(
                                partition_id=partition_id,
                            )
                        )
                dist.barrier(group=get_gloo_group())
                with manual_gc_eval(self.args):
                    run_sft_eval(self, rollout_id)

            if should_run_predict:
                with manual_gc_eval(self.args):
                    run_sft_predict(self, rollout_id)
        except Exception as e:
            logger.warning(f"Offline eval/predict at rollout_id {rollout_id} failed: {e}")
            raise

    @tracing.trace_iteration
    @trace_train_rank
    @manual_gc_training
    def train(self, rollout_id: int, *, trace_headers: dict[str, str] | None = None) -> None:
        if self.args.offload_rollout and dist.get_rank() == 0:
            pre_train_offload_handles = []
            if self.genrm_manager is not None:
                # A list of one or more GenRM manager handles (one per instance).
                pre_train_offload_handles.extend(m.offload.remote() for m in self.genrm_manager)
            append_managed_opd_teacher_offload_handle(pre_train_offload_handles, self)
            if pre_train_offload_handles:
                ray.get(pre_train_offload_handles)

        # Gate all ranks behind rank-0's GenRM/OPD-teacher offload: otherwise
        # other ranks wake_up() and reclaim GPU memory while colocated GenRM or
        # teacher still holds its static pool, causing cuMemCreate OOM (mirrors
        # the update_weights barrier).
        if self.args.offload_rollout and (self.genrm_manager is not None or has_managed_opd_teacher_manager(self)):
            dist.barrier(group=get_gloo_group())

        if self.args.offload_train and self._per_step_rollout:
            self.wake_up()

        if self.args.debug_train_only:
            logger.info(f"start to get rollout_id: {rollout_id} data from transfer queue for debug with mcore.")
            dp_size = mpu.get_data_parallel_world_size(with_context_parallel=False)
            if is_offline_mode(self.args):
                batch_size = self.args.global_batch_size // dp_size
                rollout_mini_local_sample_counts = None
            else:
                plan = build_rollout_minibatch_plan(self.args, dp_size)
                batch_size = plan.mini_local_sample_request * plan.num_rollout_minis
                rollout_mini_local_sample_counts = None
            rollout_data = get_debug_data(self.args, rollout_id, batch_size, dp_rank=mpu.get_data_parallel_rank())
            post_process_rollout_data(self.args, rollout_data)
            if not is_offline_mode(self.args):
                rollout_mini_local_sample_counts = _rollout_mini_row_counts(
                    rollout_data["sample_indices"],
                    plan.mini_local_sample_request,
                    plan.num_rollout_minis,
                )
                rollout_data[ROLLOUT_MINI_LOCAL_SAMPLE_COUNTS_KEY] = rollout_mini_local_sample_counts

            if self.role == "critic":
                return self.train_critic(rollout_id, rollout_data)
            return self.train_actor(rollout_id, rollout_data)

        logger.info(f"start to get rollout_id: {rollout_id} data from transfer queue for train with mcore.")
        if is_offline_mode(self.args):
            batch_size = self.args.global_batch_size // mpu.get_data_parallel_world_size(with_context_parallel=False)
            num_rollout_minis = 1
        else:
            dp_size = mpu.get_data_parallel_world_size(with_context_parallel=False)
            if self.args.partial_rollout and self.args.use_dynamic_global_batch_size:
                dynamic_size = ray.get(self.rollout_manager.get_dynamic_global_batch_size.remote())
                batch_size = dynamic_size // dp_size
                num_rollout_minis = 1
            else:
                plan = build_rollout_minibatch_plan(self.args, dp_size)
                batch_size = plan.mini_local_sample_request
                num_rollout_minis = plan.num_rollout_minis
        batch_index = 0
        # PPO shares the RL train path across actor and critic backends. If both
        # used the same TQ task_name, the first consumer (critic) would mark the
        # whole partition consumed and the actor would exit its fetch loop with
        # zero mini batches. Use a role-specific task_name so consumption is
        # tracked independently per consumer.
        base_task_name = sft_task_name(self.args, component="backend")
        if not is_offline_mode(self.args) and self.role == "critic":
            task_name = f"{base_task_name}_critic"
        else:
            task_name = base_task_name
        if is_sft_mode(self.args) and self._sft_window_prefetcher is not None:
            data_fields = build_data_fields(self.args, consumer="actor")
            rollout_data, prepared_iterator, num_microbatches = self._get_prefetched_sft_window(
                task_name,
                rollout_id,
                data_fields,
            )
            self.train_actor(
                rollout_id,
                rollout_data,
                prepared_data_iterator=[prepared_iterator],
                prepared_num_microbatches=[num_microbatches],
            )
            if overlaps_sft_step_tail(self.args):
                self.finish_training_metrics(rollout_id)
            return
        empty_poll_sleep_s = Envs.RELAX_EMPTY_POLL_SLEEP_MS / 1000.0
        rollout_mini_batches: list[RolloutBatch] = []
        rollout_mini_batch_metas: list = []
        rollout_mini_local_sample_counts: list[int] = []
        fetch_iter = 0
        while batch_index < num_rollout_minis:
            # ``get_meta`` marks a TQ partition consumed.  A CPU-prefetched
            # SFT batch therefore looks consumed before the main training
            # thread has finalized and trained it.  Keep the fetch loop
            # alive for that exact prefetched rollout; all other paths
            # retain the normal consumed-partition exit condition.
            has_prefetched_sft_batch = (
                is_offline_mode(self.args)
                and self._sft_train_prefetch is not None
                and self._sft_train_prefetch_rollout_id == rollout_id
            )
            from relax.utils.data.wholepack import all_ready
            from relax.utils.data.wholepack import enabled as wholepack_enabled

            drained = not has_prefetched_sft_batch and self.all_consumed(task_name, rollout_id)
            if wholepack_enabled(self.args):
                drained = all_ready(drained)
            if drained:
                break
            consumer = "critic" if self.role == "critic" else "actor"
            data_fields = build_data_fields(self.args, consumer=consumer)
            with timer("train_get_data"):
                prefetched_fetch = self._take_sft_train_prefetch(rollout_id)
                rollout_data, batch_meta = self._get_data_from_transfer_queue(
                    task_name,
                    rollout_id,
                    data_fields,
                    batch_size,
                    batch_index,
                    prefetched_fetch=prefetched_fetch,
                    wholepack_training=wholepack_enabled(self.args),
                )
            if rollout_data is None:
                if fetch_iter % 100 == 0:
                    logger.info(
                        f"[fetch loop] rollout_id={rollout_id} batch_index={batch_index}/"
                        f"{num_rollout_minis} iter={fetch_iter} task={task_name} "
                        f"fields={data_fields} — empty meta, retrying."
                    )
                fetch_iter += 1
                if empty_poll_sleep_s > 0:
                    time.sleep(empty_poll_sleep_s)
                continue
            batch_index += 1
            if is_offline_mode(self.args):
                # Start N+1 only after every rank has finalized N. A raw
                # prefetch can return empty on a subset of ranks while the
                # producer is publishing the partition; scheduling N+1
                # before _agree_on_fetch then makes those ranks discard it
                # as stale when they retry N. The current step's compute is
                # much longer than finalization, so this still hides the TQ
                # RPC without consuming partitions out of order.
                self._start_sft_train_prefetch(rollout_id, task_name, data_fields, batch_size)
                if self.args.sft_dp_balance_strategy == "lpt":
                    # One SFT partition is one optimizer step even when local counts exceed GBS / DP.
                    rollout_data[ROLLOUT_MINI_LOCAL_SAMPLE_COUNTS_KEY] = [len(rollout_data["total_lengths"])]
                if self.role == "critic":
                    return self.train_critic(rollout_id, rollout_data)
                return self.train_actor(rollout_id, rollout_data)
            rollout_mini_batches.append(rollout_data)
            rollout_mini_batch_metas.append(batch_meta)
            rollout_mini_local_sample_counts.append(len(rollout_data["total_lengths"]))

        if not is_offline_mode(self.args):
            if len(rollout_mini_batches) != num_rollout_minis:
                raise RuntimeError(
                    f"Expected {num_rollout_minis} rollout mini batches for rollout_id={rollout_id}, "
                    f"got {len(rollout_mini_batches)}."
                )
            rollout_data = concat_rollout_batches(rollout_mini_batches)
            if self.args.use_rollout_indexer_replay:
                for mini_batch in rollout_mini_batches:
                    mini_batch.pop("rollout_indexer_topk", None)
            rollout_data[ROLLOUT_MINI_LOCAL_SAMPLE_COUNTS_KEY] = rollout_mini_local_sample_counts
            rollout_data[ROLLOUT_MINI_BATCH_METAS_KEY] = rollout_mini_batch_metas
            if self.args.partial_rollout and self.args.use_dynamic_global_batch_size:
                rollout_data[ROLLOUT_MINI_GLOBAL_SAMPLE_COUNTS_KEY] = [dynamic_size]
            if self.role == "critic":
                return self.train_critic(rollout_id, rollout_data)
            return self.train_actor(rollout_id, rollout_data)

    def _get_prefetched_sft_window(
        self,
        task_name: str,
        rollout_id: int,
        data_fields: list[str],
    ) -> tuple[RolloutBatch, _SFTPrepackedDeviceIterator, int]:
        assert self._sft_window_prefetcher is not None
        identity = (task_name, tuple(data_fields))
        self._sft_window_prefetcher.prefetch(
            rollout_id,
            partial(self._fetch_and_prepack_sft_window, task_name, rollout_id, data_fields),
            identity=identity,
        )
        # Capture prefetch failure locally so all ranks can synchronize on
        # error status before touching any collective. A background TQ /
        # packing / pin failure on one rank must not leave peer ranks stuck
        # in the first all_reduce below.
        device = device_utils.make_current_torch_device()
        tp_group = mpu.get_tensor_model_parallel_group()
        dp_group = mpu.get_data_parallel_group(with_context_parallel=False)
        local_error: BaseException | None = None
        window = None
        with timer("sft_prefetch_wait"):
            try:
                window = self._sft_window_prefetcher.get(rollout_id)
            except _SFTPrefetchMiss:
                window = None
            except BaseException as exc:  # noqa: BLE001
                local_error = exc

        # TP=1 has no intra-TP agreement to perform. Fold shape and readiness
        # checks into one unconditional DP collective in the common ready case.
        same_microbatch_count = False
        lpt_moe = self.args.sft_dp_balance_strategy == "lpt" and getattr(self.args, "num_experts", None)
        fast_ready = False
        if mpu.get_tensor_model_parallel_world_size() == 1:
            ready = window is not None and local_error is None
            k = len(window.packed_micro_batches) if ready else 0
            values = [k, -k, int(not ready)]
            if lpt_moe:
                values.append(-len(window.rollout_data["total_lengths"]) if ready else 0)
            bounds = torch.tensor(values, dtype=torch.int, device="cpu")
            dp_host_group = mpu.get_data_parallel_group_gloo(with_context_parallel=False)
            dist.all_reduce(bounds, op=dist.ReduceOp.MAX, group=dp_host_group)
            max_k, neg_min_k, missing, *row_bound = bounds.tolist()
            fast_ready = not missing
            same_microbatch_count = max_k == -neg_min_k
        if fast_ready:
            assert window is not None
            local_k = len(window.packed_micro_batches)
        else:
            window = self._agree_sft_prefetch_window(task_name, rollout_id, data_fields, window, local_error)

            local_k = len(window.packed_micro_batches)
            local_samples = len(window.rollout_data["total_lengths"])

            # Run every collective unconditionally, aggregate failure into a
            # single global bit, then raise together. Raising between collectives
            # would leave peers stuck in the next all_reduce.
            # tp_bounds: [max_k, -min_k, max_samples, -min_samples] MAX-reduced
            # across TP replicas. Only tp_max_k / TP sample-count agreement are
            # used downstream; tp_min_k folds into DP-wide MAX below.
            tp_bounds = torch.tensor(
                [local_k, -local_k, local_samples, -local_samples], dtype=torch.int, device=device
            )
            dist.all_reduce(tp_bounds, op=dist.ReduceOp.MAX, group=tp_group)
            tp_max_k = int(tp_bounds[0].item())
            tp_max_samples, tp_min_samples = int(tp_bounds[2].item()), -int(tp_bounds[3].item())

            values = [tp_max_k, -tp_min_samples] if lpt_moe else [tp_max_k]
            dp_k_bounds = torch.tensor(values, dtype=torch.int, device=device)
            dist.all_reduce(dp_k_bounds, op=dist.ReduceOp.MAX, group=dp_group)
            max_k, *row_bound = dp_k_bounds.tolist()

            global_samples = torch.tensor([local_samples], dtype=torch.int, device=device)
            dist.all_reduce(global_samples, op=dist.ReduceOp.SUM, group=dp_group)
            total_samples = int(global_samples.item())

            errors: list[str] = []
            if tp_max_samples != tp_min_samples:
                errors.append(
                    f"real sample count differs across TP ranks (min={tp_min_samples}, max={tp_max_samples})"
                )
            if total_samples != self.args.global_batch_size:
                errors.append(
                    f"sample count mismatch (expected global_batch_size={self.args.global_batch_size}, got {total_samples})"
                )
            validation_error = None
            if errors:
                validation_error = RuntimeError(
                    f"SFT prefetch validation failed for rollout_id={rollout_id}: " + "; ".join(errors) + "."
                )
            _raise_if_sft_peer_error(
                validation_error,
                phase=f"validation for rollout_id={rollout_id}",
                device=device,
                tp_group=tp_group,
                dp_group=dp_group,
            )

        packed_micro_batches = window.packed_micro_batches
        first_device_micro_batch = window.first_device_micro_batch
        first_ready_event = window.first_ready_event

        # Repartition to the DP maximum, padding only after exhausting real rows.
        repack_error: BaseException | None = None
        if local_k < max_k:
            try:
                first_ready_event.synchronize()
                packed_micro_batches = _prepack_sft_batches(self.args, window.rollout_data, max_k)

                assert self._sft_copy_stream is not None
                assert self._sft_device is not None
                with device_module.stream_context(self._sft_copy_stream):
                    first_cpu_batch, first_meta = packed_micro_batches[0]
                    first_device_batch = PrepackedBatch(
                        move_tensors_to_device(first_cpu_batch, self._sft_device, non_blocking=True)
                    )
                    first_ready_event = device_module.Event()
                    first_ready_event.record(self._sft_copy_stream)
                first_device_micro_batch = (first_device_batch, first_meta)
            except BaseException as exc:  # noqa: BLE001
                repack_error = exc
        if not (fast_ready and same_microbatch_count):
            _raise_if_sft_peer_error(
                repack_error,
                phase=f"repack for rollout_id={rollout_id}",
                device=device,
                tp_group=tp_group,
                dp_group=dp_group,
            )
        local_k = max_k

        next_rollout_id = rollout_id + 1
        should_pause_lookahead = _should_pause_sft_lookahead(self.args, rollout_id)
        if next_rollout_id < self.args.num_rollout and self.args.max_staleness >= 1 and not should_pause_lookahead:
            self._sft_window_prefetcher.prefetch(
                next_rollout_id,
                partial(self._fetch_and_prepack_sft_window, task_name, next_rollout_id, data_fields),
                identity=(task_name, tuple(data_fields)),
            )

        assert self._sft_copy_stream is not None
        assert self._sft_device is not None
        iterator = _SFTPrepackedDeviceIterator(
            packed_micro_batches,
            first_device_micro_batch,
            first_ready_event,
            self._sft_copy_stream,
            self._sft_device,
        )
        if lpt_moe and -row_bound[0] < max_k:
            iterator.first_lpt_dummy = -row_bound[0]
        return window.rollout_data, iterator, local_k

    def _sft_prepack_local_batch_size(self) -> int:
        dp_size = mpu.get_data_parallel_world_size(with_context_parallel=False)
        if self.args.global_batch_size % dp_size != 0:
            raise ValueError(
                "--sft-async-prepack requires global_batch_size divisible by data parallel size, "
                f"got global_batch_size={self.args.global_batch_size}, dp_size={dp_size}."
            )
        return self.args.global_batch_size // dp_size

    def _fetch_sft_prepack_rollout_once(
        self,
        task_name: str,
        rollout_id: int,
        data_fields: list[str],
    ) -> RolloutBatch | None:
        # The producer writes exactly one global SFT batch per partition. Use
        # the regular seqlen-balanced sampler to fetch the complete local shard
        # in one request, just like the stable non-prepack path. Streaming
        # token-budget rounds wait on straggling tail samples and their polling
        # backoff can turn a small producer skew into multi-second stalls.
        dp_rank = mpu.get_data_parallel_rank(with_context_parallel=False)
        batch_size = self._sft_prepack_local_batch_size()
        partition_ids = sft_partition_ids(self.args, rollout_id)
        num_shards = sft_tq_num_shards(self.args)
        if len(partition_ids) != num_shards:
            raise RuntimeError(
                f"SFT shard partition mismatch for rollout_id={rollout_id}: "
                f"partition_ids={partition_ids}, num_shards={num_shards}."
            )

        if num_shards <= 1:
            partition_id = partition_ids[0]
            sampling_config = {"dp_rank": dp_rank, "task_name": task_name}
            rollout_data, _batch_meta = get_data_from_transfer_queue(
                args=self.args,
                tq_client=self.data_system_client,
                data_fields=data_fields,
                batch_size=batch_size,
                partition_id=partition_id,
                task_name=task_name,
                sampling_config=sampling_config,
                batch_index=0,
                broadcast_pp=False,
                per_rank_fetch=True,
                post_process=False,
                synchronize_per_rank_fetch=False,
            )
            return rollout_data

        if batch_size % num_shards != 0:
            raise ValueError(
                "RELAX_SFT_TQ_SHARDS requires each DP local SFT batch to be divisible by shard count, "
                f"got local_batch_size={batch_size}, num_shards={num_shards}."
            )

        # Avoid partially consuming shard 0 while shard N is not produced yet.
        partitions = run(self.data_system_client.async_get_partition_list())
        if partitions is None or any(partition_id not in partitions for partition_id in partition_ids):
            return None

        started = time.perf_counter()
        raw_batches = run(
            fetch_sft_shards(
                self.data_system_client,
                task_name,
                data_fields,
                partition_ids,
                batch_size // num_shards,
                dp_rank,
                variable_rows=self.args.sft_dp_balance_strategy == "lpt",
            )
        )
        if raw_batches is None:
            return None
        fetch_time = time.perf_counter() - started
        rollout_batches = []
        for raw_data in raw_batches:
            batch_meta = raw_data[1]
            rollout_data, _ = get_data_from_transfer_queue(
                args=self.args,
                tq_client=self.data_system_client,
                data_fields=data_fields,
                batch_size=batch_meta.size,
                partition_id=batch_meta.partition_ids[0],
                task_name=task_name,
                sampling_config={"dp_rank": dp_rank, "task_name": task_name},
                batch_index=0,
                broadcast_pp=False,
                per_rank_fetch=True,
                post_process=False,
                synchronize_per_rank_fetch=False,
                prefetched_rollout_data=raw_data,
                prefetched_fetch_time_s=fetch_time,
            )
            rollout_batches.append(rollout_data)
            fetch_time = None
        if len(rollout_batches) == 1:
            return rollout_batches[0]
        return concat_rollout_batches(rollout_batches)

    def _pack_sft_prepack_window(
        self,
        rollout_id: int,
        rollout_data: RolloutBatch,
        prefetch_started: float,
        drain_finished: float,
    ) -> PrefetchedSFTWindow:
        batch_size = self._sft_prepack_local_batch_size()
        dp_rank = mpu.get_data_parallel_rank(with_context_parallel=False)
        local_rows = len(rollout_data["total_lengths"])
        if not local_rows or (self.args.sft_dp_balance_strategy != "lpt" and local_rows != batch_size):
            raise RuntimeError(
                f"SFT prefetch local shard size mismatch for rollout_id={rollout_id}: "
                f"expected {batch_size}, got {len(rollout_data['total_lengths'])}."
            )

        # K_local is speculative so CPU packing can stay in the background.
        # The training thread performs the DP-wide MAX and only short ranks
        # repack their real samples to K_global.
        packed_cpu = _prepack_sft_batches(self.args, rollout_data)
        packing_finished = time.monotonic()

        assert self._sft_prefetch_stream is not None
        assert self._sft_device is not None
        device_module.set_device(self._sft_device)
        # First H2D goes on the prefetch-owned stream so the training thread's
        # _sft_copy_stream (used by _SFTPrepackedDeviceIterator) never has
        # background enqueues racing in front of the current step's copies.
        with device_module.stream_context(self._sft_prefetch_stream):
            first_cpu_batch, first_meta = packed_cpu[0]
            first_device_batch = PrepackedBatch(
                move_tensors_to_device(first_cpu_batch, self._sft_device, non_blocking=True)
            )
            first_ready_event = device_module.Event()
            first_ready_event.record(self._sft_prefetch_stream)

        logger.info(
            "[sft-prepack] rollout=%d dp=%d real_samples=%d micro_batches=%d "
            "tq_drain=%.3fs cpu_pack_pin=%.3fs first_h2d_enqueue=%.3fs",
            rollout_id,
            dp_rank,
            len(rollout_data["total_lengths"]),
            len(packed_cpu),
            drain_finished - prefetch_started,
            packing_finished - drain_finished,
            time.monotonic() - packing_finished,
        )

        return PrefetchedSFTWindow(
            rollout_id=rollout_id,
            rollout_data=rollout_data,
            packed_micro_batches=packed_cpu,
            first_device_micro_batch=(first_device_batch, first_meta),
            first_ready_event=first_ready_event,
        )

    def _fetch_sft_prepack_window_once(
        self,
        task_name: str,
        rollout_id: int,
        data_fields: list[str],
    ) -> PrefetchedSFTWindow | None:
        fetch_started = time.monotonic()
        rollout_data = self._fetch_sft_prepack_rollout_once(task_name, rollout_id, data_fields)
        if rollout_data is None:
            return None
        return self._pack_sft_prepack_window(rollout_id, rollout_data, fetch_started, time.monotonic())

    def _agree_sft_prefetch_window(
        self,
        task_name: str,
        rollout_id: int,
        data_fields: list[str],
        window: PrefetchedSFTWindow | None,
        local_error: BaseException | None,
    ) -> PrefetchedSFTWindow:
        device = device_utils.make_current_torch_device()
        tp_group = mpu.get_tensor_model_parallel_group()
        dp_group = mpu.get_data_parallel_group(with_context_parallel=False)

        error_flag = torch.tensor([1 if local_error is not None else 0], dtype=torch.int, device=device)
        dist.all_reduce(error_flag, op=dist.ReduceOp.MAX, group=tp_group)
        dist.all_reduce(error_flag, op=dist.ReduceOp.MAX, group=dp_group)
        if int(error_flag.item()) != 0:
            if local_error is not None:
                raise local_error
            raise RuntimeError(
                f"SFT prefetch failed on a peer rank for rollout_id={rollout_id}; "
                "aborting to avoid a distributed hang."
            )

        # Any recovery collectives run in the training thread. The background
        # worker is deliberately limited to rank-local TQ RPC, CPU packing, and
        # H2D enqueue so it cannot interleave NCCL with model fwd/bwd collectives.
        max_retries = Envs.RELAX_FETCH_SPLIT_MAX_RETRIES
        split_attempt = 0
        empty_attempt = 0
        recovery_error: BaseException | None = None
        while True:
            has_window = window is not None
            status = torch.tensor(
                [1 if has_window else 0, 0 if has_window else 1, 1 if recovery_error is not None else 0],
                dtype=torch.int,
                device=device,
            )
            dist.all_reduce(status, op=dist.ReduceOp.SUM, group=tp_group)
            got, missing, failed = status.tolist()

            if failed:
                if recovery_error is None:
                    recovery_error = RuntimeError(
                        f"SFT prefetch recovery failed on a peer TP rank for rollout_id={rollout_id}."
                    )
                break
            if missing == 0:
                break

            if got:
                split_attempt += 1
                if split_attempt > max_retries:
                    recovery_error = RuntimeError(
                        f"[sft-prepack] rollout={rollout_id}: TP ranks still split after {max_retries} "
                        f"foreground retries ({got}/{got + missing} ranks have data)."
                    )
                    continue
                if not has_window:
                    logger.warning(
                        "[sft-prepack] rollout=%d: %d/%d TP ranks have data, foreground re-fetch attempt %d",
                        rollout_id,
                        got,
                        got + missing,
                        split_attempt,
                    )
                retry_sleep_s = 0.25
            else:
                empty_attempt += 1
                if empty_attempt % 100 == 0 and not has_window:
                    logger.info(
                        "[sft-prepack] rollout=%d waiting for complete balanced shard; attempts=%d",
                        rollout_id,
                        empty_attempt,
                    )
                retry_sleep_s = Envs.RELAX_EMPTY_POLL_SLEEP_MS / 1000.0

            if not has_window:
                time.sleep(retry_sleep_s)
                try:
                    window = self._fetch_sft_prepack_window_once(task_name, rollout_id, data_fields)
                except BaseException as exc:  # noqa: BLE001
                    recovery_error = exc

        recovery_error_flag = torch.tensor([1 if recovery_error is not None else 0], dtype=torch.int, device=device)
        dist.all_reduce(recovery_error_flag, op=dist.ReduceOp.MAX, group=dp_group)
        if int(recovery_error_flag.item()) != 0:
            if recovery_error is not None:
                raise recovery_error
            raise RuntimeError(
                f"SFT prefetch recovery failed on a peer DP rank for rollout_id={rollout_id}; "
                "aborting to avoid a distributed hang."
            )

        assert window is not None
        return window

    def _fetch_and_prepack_sft_window(
        self,
        task_name: str,
        rollout_id: int,
        data_fields: list[str],
    ) -> PrefetchedSFTWindow:
        """Fetch, fully pack, pin, and enqueue H2D for one SFT window."""
        dp_rank = mpu.get_data_parallel_rank(with_context_parallel=False)
        window = None
        fetch_attempt = 0
        while window is None and fetch_attempt <= Envs.RELAX_FETCH_SPLIT_MAX_RETRIES:
            window = self._fetch_sft_prepack_window_once(task_name, rollout_id, data_fields)
            if window is None:
                fetch_attempt += 1
                time.sleep(Envs.RELAX_EMPTY_POLL_SLEEP_MS / 1000.0)
        if window is None:
            raise _SFTPrefetchMiss(
                f"SFT prefetch rollout={rollout_id} dp={dp_rank} found no data after "
                f"{fetch_attempt} rank-local attempts."
            )
        return window

    def train_critic(self, rollout_id: int, rollout_data: RolloutBatch) -> None:
        # Create data iterator for log_probs and train.
        data_iterator, num_microbatches = get_data_iterator(self.args, self.model, rollout_data)
        rollout_data.update(
            forward_only(
                get_values,
                self.args,
                self.model,
                data_iterator,
                num_microbatches,
            )
        )
        # Ship values to TransferQueue before we sleep — CP all-gather needs
        # live NCCL groups and .cpu() needs live GPU memory.
        self._put_critic_values_to_transfer_queue(rollout_data)

        compute_advantages_and_returns(self.args, rollout_data)

        self.args.loss_type = "value_loss"
        train(
            rollout_id,
            self.model,
            self.optimizer,
            self.opt_param_scheduler,
            data_iterator,
            num_microbatches,
        )
        tracking_utils.flush_metrics(self.args, compute_rollout_step(self.args, rollout_id))
        # Save critic ckpt while still awake — the outer critic loop used to
        # call save_model after train_critic returned, which meant save_model
        # ran with tms.paused and hit `CUDA error: invalid argument` on the
        # first cudaMalloc (e.g. all_gather_object's byte tensor).
        is_train_done = (rollout_id + 1) == self.args.num_rollout
        if should_save_checkpoint(self.args, rollout_id + 1):
            self.save_model(rollout_id, force_sync=is_train_done)
        # Mirror train_actor's post-train sleep so critic frees GPU before the
        # next rollout's SGLang resume tries to alloc KV pages.
        if self._per_step_rollout and self.args.offload_train:
            self.sleep()

    @reference_execution
    def train_actor(
        self,
        rollout_id: int,
        rollout_data: RolloutBatch,
        prepared_data_iterator: list[_SFTPrepackedDeviceIterator] | None = None,
        prepared_num_microbatches: list[int] | None = None,
    ) -> None:
        # Verify the candidate while training storage and process groups are still live.
        self._train_actor_step(rollout_id, rollout_data, prepared_data_iterator, prepared_num_microbatches)
        if (
            self._per_step_rollout
            and self.args.offload_train
            and not getattr(self, "_actor_weights_pending_sync", False)
        ):
            self.sleep(keep_process_groups=self._keep_train_process_groups)

    @operators.operator_boundary
    def _train_actor_step(
        self,
        rollout_id: int,
        rollout_data: RolloutBatch,
        prepared_data_iterator: list[_SFTPrepackedDeviceIterator] | None,
        prepared_num_microbatches: list[int] | None,
    ) -> None:
        resident_overlap = self._resident_sft_overlap_enabled()
        if is_preference_mode(self.args):
            rollout_data = expand_preference_rollout_data(rollout_data)

        use_indexer_replay = self.args.use_rollout_indexer_replay
        if use_indexer_replay:
            from relax.utils.training.indexer_replay import IndexerReplay

        # PPO colocate: ``values`` and ``loss_masks`` reach us via TransferQueue
        # and land on CPU (critic ``.cpu()`` s ``values`` before PUT). Inline
        # GAE + normalize_advantages need GPU tensors — dispatch here so the
        # rest of the pipeline can assume same-device inputs.
        if algorithm_needs_critic(self.args):
            cur_device = torch.cuda.current_device()
            for key in ("values", "loss_masks"):
                tensors = rollout_data.get(key)
                if tensors is None:
                    continue
                rollout_data[key] = [
                    t.to(cur_device) if isinstance(t, torch.Tensor) and t.device.type != "cuda" else t for t in tensors
                ]

        # Create data iterator for actor forward + routing replay + train.
        update_session = getattr(self, "_sft_update_session", None)
        if getattr(self.args, "_sft_executor_generation", None) is not None:
            self.args._sft_topology_metrics = None
            self.args._sft_step_optimizer_ok = True
        if getattr(self.args, "_sft_resident_cp_size", None) is not None:
            self.args._sft_resident_cp_microbatches = 0
            self.args._sft_step_optimizer_ok = True
        if getattr(self.args, "_sft_resident_ep_size", None) is not None:
            self.args._sft_step_optimizer_ok = True
        if update_session is not None:
            update_session.before_step(rollout_id)
        uses_prepared_sft_window = prepared_data_iterator is not None and prepared_num_microbatches is not None
        if not uses_prepared_sft_window:
            options = update_session.packing.iterator_options() if update_session is not None else {}
            data_iterator, num_microbatches = get_data_iterator(self.args, self.model, rollout_data, **options)
        else:
            data_iterator, num_microbatches = prepared_data_iterator, prepared_num_microbatches
        inline_old_log_probs = hasattr(self, "weights_backuper") and can_reuse_colocate_log_probs(
            self.args,
            num_microbatches,
            backup_tags=self.weights_backuper.backup_tags,
            rollout_data_postprocess=self.rollout_data_postprocess,
        )
        # Create a separate iterator with a larger token budget for ref/teacher log-probs
        if (
            not is_offline_mode(self.args)
            and self.args.use_dynamic_batch_size
            and self.args.log_probs_max_tokens_per_gpu != self.args.max_tokens_per_gpu
        ):
            data_iterator_logprobs, num_microbatches_logprobs = get_data_iterator(
                self.args,
                self.model,
                rollout_data,
                max_tokens_per_gpu=self.args.log_probs_max_tokens_per_gpu,
            )
        else:
            data_iterator_logprobs, num_microbatches_logprobs = data_iterator, num_microbatches

        replay_cache = None
        if kinds := rollout_kinds(self.args):
            replay_cache = replay_data_manager.register_consumer(kinds).prepare(
                self,
                data_iterator,
                num_microbatches,
                rollout_data,
                region=replay_data_manager.region(sft_partition_id(self.args, rollout_id)),
            )
        if use_indexer_replay:
            self.fill_indexer_replay(data_iterator, num_microbatches, rollout_data)

        with inverse_timer("train_wait"), timer("train"):
            # All RL algorithms need ref/teacher/actor inline forwards to produce old_log_probs.
            standard_dpo = self._is_standard_dpo()
            should_compute_old_log_probs = self.args.compute_advantages_and_returns or standard_dpo
            # PPO fully_async has a standalone Advantages service that produces
            # advantages/returns via TransferQueue; every other path (including
            # PPO colocate) computes GAE inline from critic's ``values``.
            should_compute_gae_in_actor = self.args.compute_advantages_and_returns and not (
                algorithm_needs_critic(self.args) and self.args.fully_async and not self.args.hybrid
            )

            if should_compute_old_log_probs:
                if "ref" in self.weights_backuper.backup_tags:
                    if self.args.use_routing_replay:
                        os.environ["ROUTING_REPLAY_STAGE"] = "fallthrough"
                    if use_indexer_replay:
                        IndexerReplay.set_stage("fallthrough")
                    try:
                        self._switch_model("ref")
                        rollout_data.update(
                            self.compute_log_prob(
                                data_iterator_logprobs,
                                num_microbatches_logprobs,
                                store_prefix="ref_",
                            )
                        )
                    finally:
                        self._switch_model("old_actor" if self.args.keep_old_actor else "actor")

                # Forward teacher model to get teacher_log_probs for Megatron-based OPD
                if "teacher" in self.weights_backuper.backup_tags:
                    if self.args.use_routing_replay:
                        os.environ["ROUTING_REPLAY_STAGE"] = "fallthrough"
                    if use_indexer_replay:
                        IndexerReplay.set_stage("fallthrough")
                    self._switch_model("teacher")
                    rollout_data.update(
                        self.compute_log_prob(
                            data_iterator_logprobs,
                            num_microbatches_logprobs,
                            store_prefix="teacher_",
                            collect_topk=self.args.use_opd and self.args.opd_log_prob_top_k > 0,
                        )
                    )

                self._switch_model("old_actor" if self.args.keep_old_actor else "actor")
                if (
                    not standard_dpo
                    and not inline_old_log_probs
                    and (not self.args.use_rollout_logprobs or self.args.get_mismatch_metrics)
                ):
                    if self.args.use_routing_replay:
                        if self.args.use_rollout_routing_replay:
                            os.environ["ROUTING_REPLAY_STAGE"] = "replay_forward"
                        else:
                            os.environ["ROUTING_REPLAY_STAGE"] = "record"
                    if use_indexer_replay:
                        IndexerReplay.set_stage("replay_forward")
                    rollout_data.update(
                        self.compute_log_prob(
                            data_iterator,
                            num_microbatches,
                            store_prefix="",
                            collect_topk=self.args.use_opd and self.args.opd_log_prob_top_k > 0,
                        )
                    )
                    if self.args.use_rollout_routing_replay:
                        RoutingReplay.clear_all_forward()
                    if use_indexer_replay:
                        IndexerReplay.reset_forward()

                # Restore model tag before train (keep_old_actor may have switched to old_actor).
                if self._active_model_tag != "actor":
                    self._switch_model("actor")

            if should_compute_gae_in_actor:
                if self.args.use_critic and "values" not in rollout_data:
                    raise RuntimeError("Actor training with critic requires 'values' in rollout data.")
                # Calculate adv and returns. Need to performed before training (instead of on the fly),
                # because we may need normalize the whole rollout.
                capture_hooks.begin_rollout_for(self.args, rollout_id)
                try:
                    compute_advantages_and_returns(self.args, rollout_data, inline_log_probs=inline_old_log_probs)
                    capture_hooks.capture_rollout_advantage(rollout_data=rollout_data, args=self.args)
                finally:
                    capture_hooks.end_rollout_for()

            if self.rollout_data_postprocess is not None:
                self.rollout_data_postprocess(self.args)

            log_rollout_data(rollout_id, self.args, rollout_data)

            # Train
            if self.args.use_routing_replay:
                os.environ["ROUTING_REPLAY_STAGE"] = "replay_backward"
            if use_indexer_replay:
                IndexerReplay.set_stage("replay_backward")
            try:
                train_args = (
                    rollout_id,
                    self.model,
                    self.optimizer,
                    self.opt_param_scheduler,
                    data_iterator,
                    num_microbatches,
                )
                if update_session is not None:
                    update_session.train_step(
                        self.args,
                        self.optimizer,
                        partial(train, *train_args, consumed_weight_version=self._consumed_weight_version()),
                        step=rollout_id,
                        single_update=len(num_microbatches) == 1,
                        rewindable=len(num_microbatches) == 1 and not uses_prepared_sft_window,
                        total_lengths=rollout_data["total_lengths"],
                        profiler_active=self.prof.is_collecting(),
                    )
                else:
                    with timer("actor_train"):
                        train(
                            *train_args,
                            consumed_weight_version=self._consumed_weight_version(),
                            **operators.train_options(self),
                        )
                if getattr(self.args, "_sft_retained_grad_sync_cold", False):
                    self.args._sft_retained_grad_sync_cold = False
                self._resident_sft_params_pending = resident_overlap and rollout_id + 1 < self.args.num_rollout
            finally:
                for iterator in data_iterator:
                    close = getattr(iterator, "close", None)
                    if close is not None:
                        close()

            self.prof.step(rollout_id=rollout_id)

        train_dump_utils.save_debug_train_data(
            self.args, rollout_id=rollout_id, rollout_data=rollout_data, tokenizer=self.tokenizer
        )

        if self.args.use_routing_replay:
            RoutingReplay.clear_all()
        if use_indexer_replay:
            IndexerReplay.finish_step(expect_backward=self.args.recompute_granularity == "full")

        # update the cpu actor weight to the latest model
        self._backup_actor_weights_after_train()

        # Update ref model if needed
        if (
            self.args.ref_update_interval is not None
            and (rollout_id + 1) % self.args.ref_update_interval == 0
            and hasattr(self, "weights_backuper")
            and "ref" in self.weights_backuper.backup_tags
        ):
            with timer("ref_model_update"):
                if is_megatron_main_rank():
                    logger.info(f"Updating ref model at rollout_id {rollout_id}")
                self.weights_backuper.backup("ref")

        record_batch_perf_metadata(
            rollout_data, mpu.get_data_parallel_group(with_context_parallel=False), include_response_lens=True
        )
        if kinds:
            log_reference_replay_metrics(replay_cache, self.args, rollout_id)
        log_perf_data(rollout_id, self.args, flops_counter=self.flops_counter)

        is_train_done = (rollout_id + 1) == self.args.num_rollout
        if should_save_checkpoint(self.args, rollout_id + 1):
            self.save_model(rollout_id, force_sync=is_train_done)

    @tracing.trace_iteration
    def compute_ref_log_prob(self, rollout_id: int) -> None:
        if self.args.use_routing_replay:
            os.environ["ROUTING_REPLAY_STAGE"] = "fallthrough"

        logger.info(f"start to get rollout_id: {rollout_id} data from transfer queue for compute_ref_log_prob.")
        data_fields = ["tokens", "total_lengths", "response_lengths", "loss_masks", "rollout_log_probs"]
        if self.args.multimodal_keys is not None:
            data_fields.append("multimodal_train_inputs")

        self._compute_log_probs_from_queue(rollout_id, "ref_log_probs", "ref_", data_fields)
        self.prof.step(rollout_id=rollout_id)

    @tracing.trace_iteration
    @reference_execution
    @operators.operator_boundary
    def compute_actor_log_prob(self, rollout_id: int) -> None:
        if self.args.use_routing_replay:
            if self.args.use_rollout_routing_replay:
                os.environ["ROUTING_REPLAY_STAGE"] = "replay_forward"
            else:
                os.environ["ROUTING_REPLAY_STAGE"] = "record"
        logger.info(f"start to get rollout_id: {rollout_id} data from transfer queue for compute_actor_log_prob.")
        data_fields = ["tokens", "total_lengths", "response_lengths", "loss_masks", "rollout_log_probs"]
        if self.args.multimodal_keys is not None:
            data_fields.append("multimodal_train_inputs")
        if kinds := rollout_kinds(self.args) & {"moe", "sampling"}:
            data_fields = replay_data_manager.register_consumer(kinds).fields(data_fields)

        self._compute_log_probs_from_queue(
            rollout_id, "actor_log_probs", "", data_fields, routing_replay=self.args.use_rollout_routing_replay
        )
        self.prof.step(rollout_id=rollout_id)

    def _compute_log_probs_from_queue(
        self,
        rollout_id: int,
        task_name: str,
        store_prefix: str,
        data_fields: list[str],
        *,
        routing_replay: bool = False,
    ) -> None:
        if self._use_streaming_fwd():
            self._streaming_fwd_putback(
                rollout_id, task_name, store_prefix, data_fields, routing_replay=routing_replay
            )
            return

        batch_size = (
            self.args.global_batch_size
            // mpu.get_data_parallel_world_size(with_context_parallel=False)
            // self.args.num_iters_per_train_update
        )
        batch_index = 0
        while not self.all_consumed(task_name, rollout_id):
            data, batch_meta = self._get_data_from_transfer_queue(
                task_name, rollout_id, data_fields, batch_size, batch_index
            )
            if data is None:
                continue
            batch_index += 1
            logger.info(f"Successfully got rollout_id: {rollout_id} data from transfer queue for task {task_name}")
            data_iterator, num_microbatches = get_data_iterator(
                self.args, self.model, data, max_tokens_per_gpu=self.args.log_probs_max_tokens_per_gpu
            )
            if routing_replay:
                replay_data_manager.register_consumer({"moe"}).prepare(
                    self,
                    data_iterator,
                    num_microbatches,
                    data,
                    region=replay_data_manager.region(f"train_{rollout_id}"),
                )
            output_dict = self.compute_log_prob(data_iterator, num_microbatches, store_prefix=store_prefix)
            self._put_data_to_transfer_queue(output_dict, batch_meta, data)
            if routing_replay:
                RoutingReplay.clear_all()

    def finish_forward_metrics(self, rollout_id: int) -> None:
        log_perf_data_fwd(self.args, rollout_id)

    def _hybrid_forward_subbatch(self, sub_batch: RolloutBatch, *, replay_region=None, replay_cache=None) -> None:
        """Run the ref/teacher/actor forward passes for a single hybrid sub-
        batch in place.

        Shared by the streaming and debug_train_only paths so both compute
        identical log-probs before advantages are merged.
        """
        data_iterator, num_microbatches = get_data_iterator(self.args, self.model, sub_batch)
        # Separate iterator with larger token budget for ref/teacher log-probs (fallthrough mode).
        if self.args.use_dynamic_batch_size and self.args.log_probs_max_tokens_per_gpu != self.args.max_tokens_per_gpu:
            data_iterator_logprobs, num_microbatches_logprobs = get_data_iterator(
                self.args,
                self.model,
                sub_batch,
                max_tokens_per_gpu=self.args.log_probs_max_tokens_per_gpu,
            )
        else:
            data_iterator_logprobs, num_microbatches_logprobs = data_iterator, num_microbatches

        if rollout_kinds(self.args):
            replay_data_manager.register_consumer(rollout_kinds(self.args)).prepare(
                self, data_iterator, num_microbatches, sub_batch, region=replay_region, cache=replay_cache
            )

        if self.args.compute_advantages_and_returns:
            # Ref forward
            if "ref" in self.weights_backuper.backup_tags:
                if self.args.use_routing_replay:
                    os.environ["ROUTING_REPLAY_STAGE"] = "fallthrough"
                self._switch_model("ref")
                sub_batch.update(
                    self.compute_log_prob(data_iterator_logprobs, num_microbatches_logprobs, store_prefix="ref_")
                )

            # Teacher forward for Megatron-based OPD
            if "teacher" in self.weights_backuper.backup_tags:
                if self.args.use_routing_replay:
                    os.environ["ROUTING_REPLAY_STAGE"] = "fallthrough"
                self._switch_model("teacher")
                sub_batch.update(
                    self.compute_log_prob(data_iterator_logprobs, num_microbatches_logprobs, store_prefix="teacher_")
                )

            # Actor forward
            self._switch_model("old_actor" if self.args.keep_old_actor else "actor")
            if not self.args.use_rollout_logprobs or self.args.get_mismatch_metrics:
                if self.args.use_routing_replay:
                    if self.args.use_rollout_routing_replay:
                        os.environ["ROUTING_REPLAY_STAGE"] = "replay_forward"
                    else:
                        os.environ["ROUTING_REPLAY_STAGE"] = "record"
                sub_batch.update(self.compute_log_prob(data_iterator, num_microbatches, store_prefix=""))

    @staticmethod
    def _split_rollout_batch(rollout_data: RolloutBatch, sample_counts: list[int]) -> List[RolloutBatch]:
        """Split a merged rollout batch along explicit sample boundaries.

        Keys whose value is not a per-sample list are copied into every chunk
        unchanged. Used by the debug_train_only path to feed the collected-
        sub-batch forward loop (one global batch per chunk).
        """
        num_samples = len(rollout_data["tokens"])
        chunks: List[RolloutBatch] = []
        start = 0
        for sample_count in sample_counts:
            end = start + sample_count
            chunk: RolloutBatch = {}
            for key, value in rollout_data.items():
                if isinstance(value, list) and len(value) == num_samples:
                    chunk[key] = value[start:end]
                else:
                    chunk[key] = value
            chunks.append(chunk)
            start = end
        return chunks

    def _use_streaming_fwd(self) -> bool:
        """Whether ref / actor_fwd forward should stream via token-budget
        fetches.

        Mirrors ``train_async``'s auto-selection of the streaming path: only
        the fully-async + dynamic-batch combination benefits, and we currently
        only support PP=1 (VPP implies PP>1) because the forward+putback loop
        has no pipelined meta tracking across stages.
        """
        return (
            self.args.fully_async
            and self.args.use_dynamic_batch_size
            and mpu.get_pipeline_model_parallel_world_size() == 1
            and (mpu.get_virtual_pipeline_model_parallel_world_size() or 1) == 1
        )

    def _streaming_fwd_putback(
        self,
        rollout_id: int,
        task_name: str,
        store_prefix: str,
        data_fields: list,
        routing_replay: bool = False,
    ) -> None:
        """Stream token-budget micro-batches, run forward-only, put log_probs
        back.

        Forward has no backward / gradient all-reduce, so each DP rank drains
        its own per-DP bucket independently (no cross-DP ``num_microbatches``
        MAX alignment, unlike ``get_data_iterator``).  Each streamed chunk is
        already bounded by ``token_budget`` (~one micro-batch), so it is
        forwarded as a single micro-batch.  ``forward_only`` reorders outputs
        by ``micro_batch_indices`` when ``use_dynamic_batch_size`` is set, so
        we build the iterator with an identity index list.
        """
        dp_rank = mpu.get_data_parallel_rank()
        dp_size = mpu.get_data_parallel_world_size(with_context_parallel=False)
        cp_size = mpu.get_context_parallel_world_size()
        token_budget = self.args.max_tokens_per_gpu * cp_size

        streaming_iter = StreamingTQIterator(
            args=self.args,
            tq_client=self.data_system_client,
            data_fields=data_fields,
            rollout_id=rollout_id,
            token_budget=token_budget,
            max_stream_stall_s=self.args.streaming_tq_stall_timeout_s,
            loss_scale=1.0,  # forward-only: __loss_scale__ is unused
            # streaming=True drained predicate; PP=1 here (see _use_streaming_fwd) so
            # all_consumed's PP reduction is harmless.
            all_consumed_fn=lambda: self.all_consumed(
                task_name, rollout_id, partition_id=f"train_{rollout_id}", streaming=True
            ),
            dp_rank=dp_rank,
            dp_size=dp_size,
            task_name=task_name,
        )
        if routing_replay:
            region = replay_data_manager.region(f"train_{rollout_id}")
            consumer = replay_data_manager.register_consumer({"moe"})
        for data, batch_meta in streaming_iter:
            n = len(data["total_lengths"])
            data_iterator = [DataIterator(data, micro_batch_indices=[list(range(n))])]
            num_microbatches = [1]
            if routing_replay:
                consumer.prepare(self, data_iterator, num_microbatches, data, region=region)
            output_dict = self.compute_log_prob(
                data_iterator,
                num_microbatches,
                store_prefix=store_prefix,
            )
            if not data.get("__is_dummy__", False):
                self._put_data_to_transfer_queue(output_dict, batch_meta, data)
            if routing_replay:
                RoutingReplay.clear_all()

    @tracing.trace_iteration
    @trace_train_rank
    @manual_gc_training
    @reference_execution
    @operators.operator_boundary
    def train_hybrid(self, rollout_id: int, *, trace_headers: dict[str, str] | None = None) -> None:
        """Hybrid mode: actor internally handles ref/actor_fwd/advantages
        computation via _switch_model, then trains, while using the async data
        pipeline (transfer queue with max-staleness).

        This combines colocate's weight-sharing (TensorBackuper + _switch_model) with
        fully-async's streaming data pipeline. Actor and rollout run on separate GPUs,
        but actor/ref/actor_fwd share the same GPUs via role switching.

        Data is processed in sub-batches (controlled by num_iters_per_train_update) to
        reduce peak GPU memory during forward passes, matching fully-async behavior.
        Advantages are computed after all sub-batches are collected to ensure correct
        global normalization across the full batch and DP group.
        """
        if self.args.offload_train:
            self.wake_up()
        logger.info(f"start to get rollout_id: {rollout_id} data from transfer queue for train_hybrid.")
        dp_size = mpu.get_data_parallel_world_size(with_context_parallel=False)
        plan = build_rollout_minibatch_plan(self.args, dp_size)
        batch_size = plan.mini_local_sample_request

        # ── Phase 1: Collect sub-batches and compute ref/actor forward in small chunks ──
        collected_batches: list[RolloutBatch] = []
        rollout_mini_local_sample_counts: list[int] = []

        def mark_rollout_mini_boundary(sub_batch: RolloutBatch) -> None:
            sub_batch[ROLLOUT_MINI_LOCAL_SAMPLE_COUNTS_KEY] = [len(sub_batch["total_lengths"])]

        kinds = rollout_kinds(self.args)
        consumer = replay_data_manager.register_consumer(kinds) if kinds else None
        if self.args.debug_train_only:
            # Bypass the transfer queue and load the offline debug rollout dump
            # directly (mirrors `train`'s debug_train_only path). The dump holds
            # the full rollout (rollout_batch_size * n_samples_per_prompt) for
            # this step, so load the whole per-rank slice and split it into
            # rollout mini windows.
            logger.info(f"start to get rollout_id: {rollout_id} data from debug rollout data for train_hybrid.")
            full_batch_size = plan.mini_local_sample_request * plan.num_rollout_minis
            debug_data = get_debug_data(self.args, rollout_id, full_batch_size, dp_rank=mpu.get_data_parallel_rank())
            post_process_rollout_data(self.args, debug_data)
            debug_mini_row_counts = _rollout_mini_row_counts(
                debug_data["sample_indices"],
                plan.mini_local_sample_request,
                plan.num_rollout_minis,
            )
            for sub_batch in self._split_rollout_batch(debug_data, debug_mini_row_counts):
                mark_rollout_mini_boundary(sub_batch)
                self._hybrid_forward_subbatch(sub_batch)
                collected_batches.append(sub_batch)
                rollout_mini_local_sample_counts.append(len(sub_batch["total_lengths"]))
        else:
            data_fields = base_rollout_fields(self.args)
            if self.args.advantage_estimator == "score_centering":
                data_fields.extend(SCORE_CENTERING_TRAIN_FIELDS)
            if self.args.use_opd and self.args.opd_type == "sglang":
                data_fields.append("teacher_log_probs")
            if consumer is not None:
                data_fields = consumer.fields(data_fields)
            replay_options = {}
            if consumer is not None and replay_data_manager.uses_references:
                from relax.distributed.replay_manager.consumer import ConsumerTensorCache

                replay_options = {
                    "replay_region": replay_data_manager.region(f"train_{rollout_id}"),
                    "replay_cache": ConsumerTensorCache(replay_data_manager.config.materialization_bytes),
                }
            batch_index = 0
            # Surface stuck-loop conditions: when the partition can never reach the
            # requested batch_size (e.g. rollout dropped samples without refilling),
            # `get_meta` keeps returning size=0 while `all_consumed` stays False,
            # producing a silent infinite spin. Warn periodically so the failure mode
            # is visible in logs instead of presenting as a totally silent hang.
            loop_start = time.monotonic()
            last_progress = loop_start
            last_warn = loop_start
            while batch_index < plan.num_rollout_minis and not self.all_consumed("train", rollout_id, streaming=True):
                with timer("train_get_data"):
                    sub_batch, batch_meta = self._get_data_from_transfer_queue(
                        "train", rollout_id, data_fields, batch_size, batch_index
                    )
                if sub_batch is None:
                    now = time.monotonic()
                    stalled = now - last_progress
                    if now - last_warn >= 60.0 and stalled >= 60.0:
                        logger.warning(
                            f"train_hybrid({rollout_id}) batch_index={batch_index} stalled for {stalled:.0f}s: "
                            f"partition train_{rollout_id} has no data of size={batch_size} available but "
                            f"all_consumed=False. Likely the rollout under-filled this partition."
                        )
                        last_warn = now
                    # Throttle the spin so the controller is not hammered with metadata
                    # polls while we wait for upstream data.
                    time.sleep(0.1)
                    continue
                last_progress = time.monotonic()
                last_warn = last_progress
                batch_index += 1

                # Forward passes on this sub-batch (small memory footprint)
                mark_rollout_mini_boundary(sub_batch)
                self._hybrid_forward_subbatch(sub_batch, **replay_options)
                collected_batches.append(sub_batch)
                rollout_mini_local_sample_counts.append(len(sub_batch["total_lengths"]))

        if len(collected_batches) != plan.num_rollout_minis:
            raise RuntimeError(
                f"Expected {plan.num_rollout_minis} rollout mini batches for train_hybrid({rollout_id}), "
                f"got {len(collected_batches)}."
            )

        if self._active_model_tag != "actor":
            self._switch_model("actor")

        # ── Phase 2: Merge sub-batches and compute advantages with correct global normalization ──
        # Merge all sub-batch dicts: each value is a list, so we concatenate them.
        rollout_data: RolloutBatch = {}
        for sb in collected_batches:
            for key, value in sb.items():
                if key not in rollout_data:
                    rollout_data[key] = []
                if isinstance(value, (list, tuple)) and not isinstance(value, (str, bytes)):
                    rollout_data[key].extend(value)
                else:
                    rollout_data[key].append(value)
        rollout_data[ROLLOUT_MINI_LOCAL_SAMPLE_COUNTS_KEY] = rollout_mini_local_sample_counts

        with inverse_timer("train_wait"), timer("train"):
            if self.args.compute_advantages_and_returns:
                compute_advantages_and_returns(self.args, rollout_data)

            if self.rollout_data_postprocess is not None:
                self.rollout_data_postprocess(self.args)

            log_rollout_data(rollout_id, self.args, rollout_data)

            # ── Phase 3: Train on the full merged batch ──
            data_iterator, num_microbatches = get_data_iterator(self.args, self.model, rollout_data)
            if consumer is not None:
                consumer.bind_batch_inputs(self.model, rollout_data, replay_data_manager.region(f"train_{rollout_id}"))
            if self.args.use_rollout_routing_replay:
                RoutingReplay.clear_all_forward()
            if self.args.use_routing_replay:
                os.environ["ROUTING_REPLAY_STAGE"] = "replay_backward"
            train_args = (
                rollout_id,
                self.model,
                self.optimizer,
                self.opt_param_scheduler,
                data_iterator,
                num_microbatches,
            )
            session = getattr(self, "_operator_session", None)
            if session is not None and session.runtime_artifacts:
                if session.packing:
                    session.packing.calls += 1
                session.train_step(
                    self.args,
                    self.optimizer,
                    partial(
                        session.fusions.run,
                        partial(train, *train_args, consumed_weight_version=self._consumed_weight_version()),
                    ),
                    step=rollout_id,
                    single_update=len(num_microbatches) == 1,
                    rewindable=len(num_microbatches) == 1 and consumer is None,
                    total_lengths=rollout_data["total_lengths"],
                    profiler_active=self.prof.is_collecting(),
                )
            else:
                with timer("actor_train"):
                    train(
                        *train_args,
                        consumed_weight_version=self._consumed_weight_version(),
                        **operators.train_options(self),
                    )

            self.prof.step(rollout_id=rollout_id)

        train_dump_utils.save_debug_train_data(
            self.args, rollout_id=rollout_id, rollout_data=rollout_data, tokenizer=self.tokenizer
        )

        if self.args.use_routing_replay:
            RoutingReplay.clear_all()

        # Update CPU actor weight backup
        self.weights_backuper.backup("actor", on_device=self._weights_backup_on_device)

        # Update ref model if needed
        if (
            self.args.ref_update_interval is not None
            and (rollout_id + 1) % self.args.ref_update_interval == 0
            and "ref" in self.weights_backuper.backup_tags
        ):
            with timer("ref_model_update"):
                if is_megatron_main_rank():
                    logger.info(f"Updating ref model at rollout_id {rollout_id}")
                self.weights_backuper.backup("ref")

        record_batch_perf_metadata(
            rollout_data, mpu.get_data_parallel_group(with_context_parallel=False), include_response_lens=False
        )
        log_perf_data(rollout_id, self.args, flops_counter=self.flops_counter)

        is_train_done = (rollout_id + 1) == self.args.num_rollout
        if should_save_checkpoint(self.args, rollout_id + 1):
            self.save_model(rollout_id, force_sync=is_train_done)

        if self.args.offload_train:
            self.sleep()

    @tracing.trace_iteration
    @trace_train_rank
    @manual_gc_training
    @reference_execution
    @operators.operator_boundary
    def train_async(self, rollout_id: int, *, trace_headers: dict[str, str] | None = None) -> None:
        if self.args.use_routing_replay:
            os.environ["ROUTING_REPLAY_STAGE"] = "replay_backward"

        logger.info(f"start to get rollout_id: {rollout_id} data from transfer queue for train step.")
        data_fields = build_async_train_data_fields(self.args)
        if self.args.use_dynamic_batch_size:
            # Fully-async + dynamic-batch path: drain this DP's bucket from TQ
            # using token-budget fetches, align num_microbatches across DPs
            # via all-reduce(MAX) + dummy mb padding, then run a single
            # train_one_step.  See docs/draft/dynamic_batch_size_fully_async.md.
            self.data_iterator, self.num_microbatches = self._drain_dynamic_batch_rollout(rollout_id, data_fields)
        elif self.data_iterator is None:
            self.data_iterator, self.num_microbatches = create_stream_dataloader(
                self.args,
                rollout_id=rollout_id,
                task_name="actor_train",
                data_fields=data_fields,
                dp_rank=mpu.get_data_parallel_rank(),
            )
        else:
            for data_iterator in self.data_iterator:
                data_iterator.step(f"train_{rollout_id}")
        with inverse_timer("train_wait"), timer("train"):
            with timer("actor_train"):
                train(
                    rollout_id,
                    self.model,
                    self.optimizer,
                    self.opt_param_scheduler,
                    self.data_iterator,
                    self.num_microbatches,
                    **operators.train_options(self),
                    consumed_weight_version=self._consumed_weight_version(),
                )
            self.prof.step(rollout_id=rollout_id)
            # [perf] Time actor spent waiting for TQ data (starvation).
            # Unlike tgd_fetch (per-RPC duration), this is the full wait window per mb.
            _stream_iters = [it for it in self.data_iterator if isinstance(it, StreamingTQIterator)]
            if _stream_iters:
                Timer().add("actor_train_stream_wait", sum(sum(it.tq_wait_times) for it in _stream_iters))
            if len(self.data_iterator) > 1 and all(
                isinstance(iterator, StreamingTQIterator) for iterator in self.data_iterator
            ):
                data_for_log = []
                for data_iterator in self.data_iterator:
                    data_for_log.extend(data_iterator.get_buffer())
            else:
                data_for_log = self.data_iterator[0].get_buffer()
            rollout_data = merge_dict_list(data_for_log)
            log_rollout_data(rollout_id, self.args, rollout_data)
            train_dump_utils.save_debug_train_data(
                self.args, rollout_id=rollout_id, rollout_data=rollout_data, tokenizer=self.tokenizer
            )

            if self.args.use_routing_replay:
                RoutingReplay.clear_all()

        self._pending_training_metrics = rollout_data

    def _log_async_training_perf(self, rollout_id: int, rollout_data: dict) -> None:
        record_batch_perf_metadata(
            rollout_data, mpu.get_data_parallel_group(with_context_parallel=False), include_response_lens=True
        )
        log_perf_data(rollout_id, self.args, flops_counter=self.flops_counter)

    def prestart_sft_image_workers(self, args: Namespace) -> None:
        if getattr(args, "sft_image_preprocess_on_rank", False):
            self._sft_image_prefetch = SFTImagePrefetch(args, fetch_data_from_transfer_queue)
            self._sft_standby_image_workers = self._sft_image_prefetch.prestart()

    def _validate_sft_standby_grad_buffers(self) -> None:
        from relax.hot_tune.sft.megatron.targets import outer_artifact_level

        if not self.args.bf16 or outer_artifact_level(self.model):
            raise ValueError("Releasing standby gradient buffers requires eager BF16 SFT")
        for chunk in self.model:
            if (
                not callable(getattr(chunk, "offload_grad_buffers", None))
                or not callable(getattr(chunk, "restore_grad_buffers", None))
                or getattr(chunk.ddp_config, "nccl_ub", False)
            ):
                raise ValueError("Releasing standby gradient buffers requires unregistered Megatron DDP buffers")
            for buffer in (*chunk.buffers, *chunk.expert_parallel_buffers):
                grad_storage = buffer.grad_data.untyped_storage()
                if (
                    buffer.param_data is None
                    or grad_storage._cdata == buffer.param_data.untyped_storage()._cdata
                    or not grad_storage.resizable()
                    or getattr(buffer, "extra_main_grads", ())
                ):
                    raise ValueError("Releasing standby gradients requires separate resizable DDP gradient buffers")

    def _retained_sft_storage(self) -> tuple:
        return (
            tuple((name, param.data_ptr()) for name, param in self._sft_topology_parameters()),
            tuple(
                (
                    buffer.param_data.data_ptr(),
                    buffer.grad_data.untyped_storage()._cdata
                    if self._sft_topology_release_standby_grads
                    else buffer.grad_data.data_ptr(),
                )
                for chunk in self.model
                for buffer in (*chunk.buffers, *chunk.expert_parallel_buffers)
            ),
            id(self.optimizer),
        )

    def park_sft_topology(self, release_gradients: bool = True) -> dict:
        if not hasattr(self, "_sft_topology_weights"):
            raise RuntimeError("The worker does not own retained topology state")
        started = time.monotonic()
        future = self._sft_train_prefetch
        if future is not None:
            if self._sft_train_prefetch_cancel is not None:
                self._sft_train_prefetch_cancel.set()
            future.cancel()
            try:
                future.result(timeout=10)
            except Exception:
                if not future.done():
                    raise
            self._sft_image_prefetch.discard(self._sft_train_prefetch_rollout_id)
            self._sft_train_prefetch = None
            self._sft_train_prefetch_cancel = None
            self._sft_train_prefetch_rollout_id = None
        prefetched = time.monotonic()
        torch.cuda.synchronize()
        device_drained = time.monotonic()
        if release_gradients and self._sft_topology_release_standby_grads and not self._sft_topology_parked_grad_bytes:
            self._sft_topology_parked_grad_bytes = sum(
                buffer.grad_data.untyped_storage().nbytes()
                for chunk in self.model
                for buffer in (*chunk.buffers, *chunk.expert_parallel_buffers)
            )
            for chunk in self.model:
                chunk.offload_grad_buffers(synchronize=False, empty_cache=False)
        gradients_released = time.monotonic()
        torch.cuda.empty_cache()
        cache_cleared = time.monotonic()
        history_cleared = cache_cleared
        if self.args.optimizer_cpu_offload:
            for child in getattr(self.optimizer, "chained_optimizers", (self.optimizer,)):
                inner = child.optimizer
                for cpu_optimizer in getattr(inner, "cpu_optimizers", ()):
                    if cpu_optimizer.state:
                        self._sft_retained_history_reset = True
                    cpu_optimizer.state.clear()
                if getattr(inner, "cpu_optimizers", ()):
                    inner.state.clear()
            history_cleared = time.monotonic()
            torch._C._host_emptyCache()
        timings = {
            "prefetch_drain": prefetched - started,
            "cuda_drain": device_drained - prefetched,
            "gradient_release": gradients_released - device_drained,
            "cuda_empty_cache": cache_cleared - gradients_released,
            "optimizer_history_clear": history_cleared - cache_cleared,
            "host_empty_cache": time.monotonic() - history_cleared,
        }
        logger.info(
            "SFT topology park rank=%s grad_bytes=%s timings_s=%s",
            self.args.rank,
            self._sft_topology_parked_grad_bytes,
            timings,
        )
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        return {
            "rank": self.args.rank,
            "timings_s": timings,
            "parked_gradient_bytes": self._sft_topology_parked_grad_bytes,
            "free_bytes": free_bytes,
            "total_bytes": total_bytes,
            "allocated_bytes": torch.cuda.memory_allocated(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        }

    @torch.no_grad()
    def resume_sft_topology(self, revision: int, generation: str) -> dict:
        started = time.monotonic()
        self._sft_topology_weights.restore("initial")
        weights_restored = time.monotonic()
        self.optimizer.reload_model_params()
        master_refreshed = time.monotonic()
        restored_grad_bytes = self._sft_topology_parked_grad_bytes
        if restored_grad_bytes:
            for chunk in self.model:
                chunk.restore_grad_buffers(synchronize=False)
            self._sft_topology_parked_grad_bytes = 0
        gradients_restored = time.monotonic()
        self.opt_param_scheduler.num_steps = self._sft_topology_initial_steps
        self.opt_param_scheduler.step(0)
        torch.cuda.synchronize()
        device_drained = time.monotonic()
        if self._sft_topology_storage != self._retained_sft_storage():
            raise RuntimeError("Retained topology parameter or DDP storage changed")
        self.args._sft_executor_generation = generation
        self.args._sft_topology_metrics = None
        self.args._sft_step_optimizer_ok = False
        torch.cuda.reset_peak_memory_stats()
        self._sft_update_session.rejoin_topology(revision)
        return dict(
            self.sft_topology_snapshot(),
            parameter_storage_reused=True,
            optimizer_reused=True,
            restored_gradient_bytes=restored_grad_bytes,
            resume_timings_s={
                "weight_restore": weights_restored - started,
                "optimizer_master_refresh": master_refreshed - weights_restored,
                "gradient_restore_enqueue": gradients_restored - master_refreshed,
                "scheduler_and_cuda_drain": device_drained - gradients_restored,
            },
            optimizer_history_reset=getattr(self, "_sft_retained_history_reset", False),
        )

    def sft_topology_snapshot(self) -> dict:
        dynamo = sys.modules.get("torch._dynamo.utils")
        counters = getattr(dynamo, "counters", {})
        inductor = counters.get("inductor", {})
        return {
            "rank": self.args.rank,
            "pid": os.getpid(),
            "node": ray.get_runtime_context().get_node_id(),
            "device": torch.cuda.current_device(),
            "tp": mpu.get_tensor_model_parallel_rank(),
            "dp": mpu.get_data_parallel_rank(with_context_parallel=False),
            "tp_size": mpu.get_tensor_model_parallel_world_size(),
            "dp_size": mpu.get_data_parallel_world_size(with_context_parallel=False),
            "pp": mpu.get_pipeline_model_parallel_rank(),
            "pp_size": mpu.get_pipeline_model_parallel_world_size(),
            "cp": mpu.get_context_parallel_rank(),
            "cp_size": mpu.get_context_parallel_world_size(),
            "ep": mpu.get_expert_model_parallel_rank(),
            "ep_size": mpu.get_expert_model_parallel_world_size(),
            "etp": mpu.get_expert_tensor_parallel_rank(),
            "etp_size": mpu.get_expert_tensor_parallel_world_size(),
            "expert_dp": mpu.get_expert_data_parallel_rank(),
            "expert_dp_size": mpu.get_expert_data_parallel_world_size(),
            "metrics": getattr(self.args, "_sft_topology_metrics", None),
            "optimizer_updated": getattr(self.args, "_sft_step_optimizer_ok", False),
            "init": getattr(self.args, "_sft_init_timings", None),
            "torch_compile": {
                "graphs": counters.get("stats", {}).get("unique_graphs", 0),
                "inductor_hits": inductor.get("fxgraph_cache_hit", 0),
                "inductor_misses": inductor.get("fxgraph_cache_miss", 0),
            },
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }

    def finish_training_after_skipped_sync(self, rollout_id: int) -> None:
        """Park retained weights before recovery can rebuild Rollout on the
        same GPUs."""
        if self._actor_weights_pending_sync:
            from .weight_update.utils import run_with_distributed_error_check

            # Admission was denied before any receiver could read these weights.
            # Every rank needs a current CPU snapshot before entering sleep().
            run_with_distributed_error_check(lambda: self.weights_backuper.backup("actor"), get_gloo_group())
            self._actor_weights_pending_sync = False
            self.sleep()
        self.finish_training_metrics(rollout_id)

    def finish_training_metrics(self, rollout_id: int) -> None:
        if self.args.fully_async and not self.args.hybrid:
            # Only a completed inference tail is attributed to training.
            Timer().end("train_wait", record_as="train")
            Timer().start("train_wait")
            self._log_async_training_perf(rollout_id, self._pending_training_metrics)
            del self._pending_training_metrics
        if not self.args.fully_async and not self.args.hybrid:
            with timer("train_metrics_flush"):
                tracking_utils.flush_metrics(
                    self.args,
                    compute_rollout_step(self.args, rollout_id),
                    wait=rollout_id + 1 == self.args.num_rollout,
                )
        else:
            tracking_utils.flush_metrics(self.args, compute_rollout_step(self.args, rollout_id))

    def record_inference_wait(self, elapsed_seconds: float) -> None:
        Timer().add("wait update_weights_fully_async", elapsed_seconds)

    def _restart_weight_sender(self) -> Any:
        from relax.hot_tune.rollout import shares_rollout_gpus

        return self.weight_updater if shares_rollout_gpus(self.args) else self.checkpoint_engine_client.backend

    def save_for_restart(self, directory: str, step: int) -> int:
        """Write a private, complete checkpoint without rotating the user's
        training checkpoints."""
        from pathlib import Path

        from relax.backends.megatron.checkpoint_metadata import validate_native_checkpoint

        if getattr(self, "_training_state_parked", False):
            self.wake_up()

        if self.args.async_save:
            from megatron.training.async_utils import maybe_finalize_async_save

            maybe_finalize_async_save(blocking=True)
        overrides = dict(
            save=directory,
            save_hf=None,
            no_save_optim=False,
            no_save_rng=False,
            save_lora_only=False,
            save_tokenizer_assets=False,
            inference_recovery_state=None,
        )
        previous = {key: getattr(self.args, key, None) for key in overrides}
        # The checkpoint records the last completed rollout, not the next admission.
        iteration = step - 1
        try:
            vars(self.args).update(overrides)
            self.save_model(iteration, force_sync=True)
        finally:
            vars(self.args).update(previous)
        if dist.get_rank(group=get_gloo_group()) == 0:
            tracker = Path(directory) / "latest_checkpointed_iteration.txt"
            if int(tracker.read_text().strip()) != iteration:
                raise RuntimeError("Actor restart checkpoint tracker did not advance to the drained step")
            validate_native_checkpoint(Path(directory) / f"iter_{iteration:07d}")
        return self._restart_weight_sender().weight_version

    def disconnect_actor(self) -> None:
        run(self.checkpoint_engine_client.disconnect_actor())

    @timer
    @annotate_failure_stage("checkpoint")
    def save_model(self, rollout_id: int, force_sync: bool = False) -> None:
        if self.args.debug_rollout_only:
            return
        self._flush_resident_sft_parameters()

        # torch dist may trigger nccl communication during saving; resume the
        # paused model (process groups + tms) so save can issue collectives and
        # touch GPU tensors.
        if self.args.offload_train and self._per_step_rollout:
            reload_process_groups()

        if self.args.async_save:
            from megatron.training.async_utils import maybe_finalize_async_save

            maybe_finalize_async_save(blocking=True)
            if not self._is_standard_dpo() and dist.get_rank(group=get_gloo_group()) == 0:
                # Only Megatron's successful finalizer advances this tracker.
                tracker_path = os.path.join(self.args.save, "latest_checkpointed_iteration.txt")
                if os.path.isfile(tracker_path):
                    with open(tracker_path, encoding="utf-8") as tracker:
                        completed_step = tracker.read().strip()
                    if completed_step.isdigit() and int(completed_step) < rollout_id:
                        rotate_ckpt(self.args, global_step=int(completed_step))

        dist.barrier(group=get_gloo_group())

        checkpointing_context = None
        if (
            self.args.async_save
            and getattr(self.args, "ckpt_assume_constant_structure", False)
            and checkpoint_snapshot_installed()
        ):
            if not hasattr(self, "_checkpoint_save_context"):
                self._checkpoint_save_context: dict[str, Any] = {}
            checkpointing_context = self._checkpoint_save_context
        save(
            rollout_id,
            self.model,
            self.optimizer,
            self.opt_param_scheduler,
            lora_only=self.role == "actor" and self.args.save_lora_only,
            checkpointing_context=checkpointing_context,
        )

        if (force_sync or self._is_standard_dpo()) and self.args.async_save:
            maybe_finalize_async_save(blocking=True)

        if self._is_standard_dpo():
            identity = self._dpo_reference_identity
            if identity is None:
                raise RuntimeError("cannot save standard DPO without a validated reference identity")
            if dist.get_rank(group=get_gloo_group()) == 0:
                write_reference_identity(reference_identity_path(self.args.save, rollout_id), identity)
            # Functional barrier (not debugging): peers must not proceed past
            # the checkpoint before rank 0's identity sidecar is durable,
            # otherwise a concurrent resume could miss the file.
            dist.barrier(group=get_gloo_group())
        # Async saves commit at finalization, not when save() returns. Keep
        # the previous recovery point until then, including DPO's sidecar.
        if not self.args.async_save or force_sync or self._is_standard_dpo():
            if dist.get_rank(group=get_gloo_group()) == 0:
                rotate_ckpt(self.args, global_step=rollout_id)

        if self.args.save_hf is not None and self.role == "actor":
            from relax.backends.megatron.model import save_hf_model

            save_hf_model(self.args, rollout_id, self.model, force_sync=force_sync)

        if self.args.offload_train and self._per_step_rollout and not getattr(self.args, "moe_enable_ultraep", False):
            destroy_process_groups()

    def _advance_keep_old_actor_queue(self) -> None:
        # Advance after either push backend so old_actor does not stay at initialization.
        if not self.args.keep_old_actor:
            return
        if self.args.update_weights_interval == 1:
            logger.info("updating model queue: rollout_actor -> old_actor, actor -> rollout_actor")
            # Queue-style update: rollout_actor params -> old_actor, actor params -> rollout_actor
            # First copy rollout_actor to old_actor
            self.weights_backuper.copy(src_tag="rollout_actor", dst_tag="old_actor")
            # Then copy current actor to rollout_actor
            self.weights_backuper.backup("rollout_actor")
        else:
            self.weights_backuper.backup("old_actor")

    def evaluate_after_training(self, rollout_id: int) -> None:
        """Evaluate the admitted model version using the backend's local
        state."""
        dist.barrier(group=get_gloo_group())
        self._run_step_evaluation(evaluation_step_for_rollout(self.args, rollout_id))

    def reset_inference_transport(self, role: str) -> None:
        """Called on every idle original Actor rank under a recovery
        reservation."""
        run(self.checkpoint_engine_client.reset_inference_transport(role))

    def unregister_inference_transport(self) -> None:
        """Strictly unregister an idle old ActorFwd worker before replacing
        it."""
        run(self.checkpoint_engine_client.unregister_for_recovery())

    def recovery_update_weights_colocate(
        self, engines: list, engine_lock: Any, engine_gpu_counts: list[int], engine_gpu_offsets: list[int]
    ) -> None:
        """Push the existing CPU Actor backup without waking or rotating
        training state."""
        if (
            self.role != "actor"
            or not self.args.colocate
            or self.args.fully_async
            or not self.args.offload_train
            or not self.args.enable_weights_backuper
            or not getattr(self, "_training_state_parked", False)
            or not isinstance(self.weight_updater, UpdateWeightFromTensor)
        ):
            raise RuntimeError("Colocate recovery requires the sleeping Actor and its CPU weight backup")
        weights = self.weights_backuper.get("actor")
        if not weights or any(tensor.device.type != "cpu" for tensor in weights.values()):
            raise RuntimeError("Colocate recovery requires a nonempty CPU Actor backup")
        reload_process_groups(timeout_minutes=self.args.distributed_timeout_minutes, max_retries=1, retry_delay=0)
        try:
            self.weight_updater.prepare_for_recovery(engines, engine_lock, engine_gpu_counts, engine_gpu_offsets)
            with self._train_state_offloader.disable_during_update():
                try:
                    self.weight_updater.update_weights()
                    device_module.synchronize()
                finally:
                    clear_memory()
        finally:
            if not getattr(self.args, "moe_enable_ultraep", False):
                destroy_process_groups()

    @timer
    @tracing.traced(tracing.stages.weight_sync, step="trace_step", parent_headers="trace_headers")
    def update_weights(self, *, trace_step: int | None = None, trace_headers: dict[str, str] | None = None) -> None:
        if self.args.debug_train_only or self.args.debug_rollout_only:
            return
        self._flush_resident_sft_parameters()
        retain_actor_weights = getattr(self, "_actor_weights_pending_sync", False)
        if retain_actor_weights:
            from .weight_update.utils import run_rank0_rpc_calls, run_with_distributed_error_check

            def prepare_actor_weights_for_sync():
                if self._active_model_tag != "actor" or set(self.weights_backuper.backup_tags) != {"actor"}:
                    raise RuntimeError("Source weight sync requires the live actor version")
                weights = dict(
                    named_params_and_buffers(
                        self.args, self.model, convert_to_global_name=False, include_persistent_buffers=True
                    )
                )
                # Finish optimizer/parameter-gather writes before the CPU backup
                # and weight sender read the same GPU parameters.
                device_module.synchronize()
                backup_done = self._train_state_offloader.begin_weight_sync(
                    weights, overlap=self.args.use_direct_gpu_weight_sync
                )
                return weights, backup_done

            weights, backup_done = run_with_distributed_error_check(prepare_actor_weights_for_sync, get_gloo_group())

        if getattr(self, "_use_dcs_hybrid_weight_sync", False):
            if self.args.offload_train:
                self.wake_up()
            try:
                if self.args.offload_rollout:
                    dist.barrier(group=get_gloo_group())
                    self._onload_rollout_weights(include_kv=True)
                with self._train_state_offloader.disable_during_update():
                    self.update_weights_fully_async(0, rollout_only=True)
                    self._advance_keep_old_actor_queue()
            finally:
                if self.args.offload_train:
                    self.sleep()
            if self.args.offload_rollout:
                dist.barrier(group=get_gloo_group())
                self._onload_rollout_kv(include_kv=False)
            return

        if self.args.offload_train and not retain_actor_weights:
            # Wait for sleep() on all ranks before allocating Rollout weights.
            # prepare_actor_weights_for_sync already agrees across ranks after
            # gradient release and optimizer offload on the retention path.
            dist.barrier(group=get_gloo_group())

        from relax.hot_tune.rollout import update_directory, uses_colocate_pool

        if update_directory(self.args) is not None and uses_colocate_pool(self.args) and self.genrm_manager:
            group = get_gloo_group()
            update_error = [None]
            if dist.get_rank(group) == 0:
                try:
                    ray.get(self.rollout_manager.prepare_colocate_update.remote(self.genrm_manager))
                except Exception as exc:
                    update_error[0] = str(exc)
            dist.broadcast_object_list(update_error, src=0, group=group)
            if update_error[0] is not None:
                raise RuntimeError(f"Colocate update failed: {update_error[0]}")

        if retain_actor_weights:
            run_rank0_rpc_calls([self.rollout_manager.onload_weights.remote], get_gloo_group())
        elif self.args.offload_rollout:
            # Onload rollout weights. genRM (no NCCL weight sync — the reward
            # model is static) is deferred to after the weight all-gather: in
            # colocate mode its static pool would collide with the all-gather's
            # temp buffers and OOM. See onload_kv below (post_sync_handles).
            self._onload_rollout_weights()

        if self.args.use_fault_tolerance:
            process_group = get_gloo_group()
            recovery_error = [None]
            if dist.get_rank(process_group) == 0:
                try:
                    ray.get(self.rollout_manager.recover_rollout_engines.remote())
                except Exception as error:
                    recovery_error[0] = f"{type(error).__name__}: {error}"
            # Propagate failure before any rank starts weight sync. A rank-0
            # exception must not leave its peers waiting at a barrier.
            dist.broadcast_object_list(recovery_error, src=0, group=process_group)
            if recovery_error[0] is not None:
                raise RuntimeError(f"Rollout engine recovery failed: {recovery_error[0]}")

        rollout_engines, rollout_engine_lock, num_new_engines, engine_gpu_counts, engine_gpu_offsets = ray.get(
            self.rollout_manager.get_rollout_engines_and_lock.remote()
        )

        # Disaggregate PPO tears down the actor↔rollout NCCL groups on sleep(),
        # so we must wake_up() fully (not just reload_process_groups) and force
        # a reconnect here, then sleep() at the end.
        reconnect_rollout_engines = self.args.offload_train and self.args.use_critic and not self.args.colocate

        if reconnect_rollout_engines:
            self.wake_up()
        elif self.args.offload_train:
            reload_process_groups(
                timeout_minutes=self.args.distributed_timeout_minutes,
                process_groups=getattr(self.weight_updater, "process_groups_for_update", None),
            )

        if num_new_engines > 0 or reconnect_rollout_engines:
            self.weight_updater.connect_rollout_engines(
                rollout_engines,
                rollout_engine_lock,
                engine_gpu_counts=engine_gpu_counts,
                engine_gpu_offsets=engine_gpu_offsets,
            )
            dist.barrier(group=get_gloo_group())
            if dist.get_rank() == 0:
                ray.get(self.rollout_manager.clear_num_new_engines.remote())

        with self._train_state_offloader.disable_during_update():
            print_memory("before update_weights")
            if retain_actor_weights:
                self.weight_updater.update_weights(live_weights=weights, backup_done=backup_done)

                # Receiver ACKs cover CUDA completion and closing source mappings.
                def release_actor_weights_after_sync():
                    snapshot = self._train_state_offloader.finish_weight_sync()
                    self.weights_backuper.reuse_actor_cpu_backup(snapshot)

                run_with_distributed_error_check(release_actor_weights_after_sync, get_gloo_group())
                self._actor_weights_pending_sync = False
            else:
                self.weight_updater.update_weights()
            light_cleanup = retain_actor_weights and self.args.use_direct_gpu_weight_sync
            if light_cleanup:
                # finish_weight_sync already frees parameters and empties the
                # allocator cache. Wait for GPU completion, but skip the extra
                # GC/cache cleanup normally performed by print_memory.
                device_module.synchronize()
            print_memory(
                "after update_weights",
                clear_before_print=(
                    not light_cleanup
                    and not device_utils.is_npu_available
                    and not self._train_state_offloader.uses_tms
                ),
            )

            if self.args.ci_test and len(rollout_engines) > 0:
                engine = random.choice(rollout_engines)
                engine_version = ray.get(engine.get_weight_version.remote())
                if str(engine_version) != str(self.weight_updater.weight_version):
                    raise RuntimeError(
                        f"Weight version mismatch! Engine: {engine_version}, Updater: {self.weight_updater.weight_version}"
                    )

            self._advance_keep_old_actor_queue()
        if reconnect_rollout_engines:
            self.sleep()
        elif self.args.offload_train and not self._keep_train_process_groups:
            if getattr(getattr(self, "weight_updater", None), "_use_shard_p2p", False):
                destroy_process_groups(defer_delay=True)
            else:
                destroy_process_groups()
        if retain_actor_weights:
            # Retention replaces sleep(): the committed CPU snapshot is now
            # safe for local rollout recovery without waking the Actor.
            self._training_state_parked = True

        if self.args.offload_rollout:
            # Weight-update scratch buffers stay in the training allocator's cache
            # after update_weights(). SGLang's resume_memory_occupation remaps its
            # whole KV pool with aclrtMallocPhysical, so cached blocks can leave it
            # just short at high --sglang-mem-fraction-static. The TMS path owns its
            # allocations in a dedicated pool; only the NPU selective path needs
            # this. CUDA already clears in print_memory(clear_before_print=...).
            if device_utils.is_npu_available and not self._train_state_offloader.uses_tms:
                clear_memory()
            # Wait for every trainer to release update buffers before restoring KV/GenRM.
            dist.barrier(group=get_gloo_group())

        # RL warms KV here for the next per-step generate. SFT's /predict
        # calls onload_kv itself. genRM (deferred from before the weight
        # all-gather) is onloaded here too, in parallel.
        # When --defer-reward-to-post-process is set the userland
        # custom_reward_post_process function owns GenRM lifecycle, so skip
        # onloading GenRM here (it must stay offloaded for rollout to have
        # all GPUs during generate in shared-bundles mode).
        if retain_actor_weights:
            calls = [self.rollout_manager.onload_kv.remote]
            if self.genrm_manager and not self.args.defer_reward_to_post_process:
                calls.extend(manager.onload.remote for manager in self.genrm_manager)
            run_rank0_rpc_calls(calls, get_gloo_group())
        elif self.args.offload_rollout:
            self._onload_rollout_kv()
        if retain_actor_weights and not getattr(self.args, "inference_recovery", False):
            self.weight_updater.resume_generation_after_sync()

    def _onload_rollout_weights(self, *, include_kv: bool = False) -> None:
        if dist.get_rank() != 0:
            return
        # DCS health probes generate a token, so Hybrid must restore KV too.
        onload = self.rollout_manager.onload if include_kv else self.rollout_manager.onload_weights
        handles = [onload.remote()]
        append_managed_opd_teacher_onload_handle(handles, self)
        ray.get(handles)

    def _onload_rollout_kv(self, *, include_kv: bool = True) -> None:
        if dist.get_rank() != 0:
            return
        handles = [self.rollout_manager.onload_kv.remote()] if include_kv and self._per_step_rollout else []
        if self.genrm_manager is not None and not self.args.defer_reward_to_post_process:
            handles.extend(manager.onload.remote() for manager in self.genrm_manager)
        if handles:
            ray.get(handles)

    @timer
    @tracing.traced(
        partial(tracing.stages.weight_sync, collapse_same_name=True), step="rollout_id", parent_headers="trace_headers"
    )
    def update_weights_fully_async(
        self,
        rollout_id,
        rollout_only=False,
        actor_fwd_only=False,
        expected_rollout_actor_ids: list[str] | None = None,
        *,
        trace_headers: dict[str, str] | None = None,
    ) -> None:
        """Fully async version of update_weights, which will be called by actor
        train engine after it train update.

        This sends weights to both rollout and actor_fwd nodes using pipelined
        design.
        """
        from relax.hot_tune.rollout import update_directory

        if rollout_only and actor_fwd_only:
            logger.warning("Both rollout_only and actor_fwd_only are True, skipping async weight update.")
            return

        dist.barrier(group=get_gloo_group())
        print_memory("before update_weights")

        managed = getattr(self, "_managed_lora_publication", False)
        if managed:
            from relax.engine.lora_versions.training import run_on_training_rank_zero

            def acquire_topology_lease() -> None:
                if not ray.get(self.rollout_manager.set_weight_updating.remote(True)):
                    raise RuntimeError("the managed engine pool is being changed")

            run_on_training_rank_zero(acquire_topology_lease, phase="LoRA topology lease")

        weight_sync_lock = getattr(self, "_weight_sync_lock", None)

        def acquire_sync_lock() -> None:
            if weight_sync_lock is not None:
                while not ray.get(weight_sync_lock.acquire.remote()):
                    time.sleep(1)

        lock_acquired = False
        try:
            if managed:
                run_on_training_rank_zero(acquire_sync_lock, phase="LoRA weight-sync lock")
            elif dist.get_rank() == 0:
                acquire_sync_lock()
            lock_acquired = True
            # Every PP source must select recipients after rank 0 owns the sync lock.
            dist.barrier(group=get_gloo_group())
            session = getattr(self, "_operator_session", None)
            state_name = getattr(self.args, "_genrm_rollout_state_name", None)
            judge_epoch = None
            judge_state = None
            judge_recipients = set()
            if state_name is not None and not actor_fwd_only:
                from relax.distributed.ray.judge_weight_state import get_judge_weight_state
                from relax.engine.lora_versions.training import run_on_training_rank_zero

                def begin_judge_publication() -> int:
                    nonlocal judge_state, judge_recipients
                    judge_state = get_judge_weight_state(state_name)
                    timeout = self.args.rollout_http_timeout
                    epoch = ray.get(judge_state.begin_update.remote(), timeout=timeout)
                    engines, *_ = ray.get(
                        self.rollout_manager.get_rollout_engines_and_lock.remote(),
                        timeout=timeout,
                    )
                    if not engines or any(engine is None for engine in engines):
                        raise RuntimeError("Rollout Judge requires a complete policy engine set")
                    judge_recipients = {engine._actor_id.hex() for engine in engines}
                    return epoch

                judge_epoch = run_on_training_rank_zero(begin_judge_publication, phase="Rollout Judge pause")
            if not rollout_only:
                if session is not None:
                    session.begin_transfer()
                run(self.checkpoint_engine_client.init_process_groups_for_actor_fwd_ref(rollout_id))
            sync_options = {}
            if expected_rollout_actor_ids is not None:
                sync_options["expected_rollout_actor_ids"] = expected_rollout_actor_ids
            if update_directory(self.args) is not None and not actor_fwd_only and expected_rollout_actor_ids is None:
                synced_actor_ids = self._sync_rollout_update(rollout_only)
            else:
                synced_actor_ids = run(
                    self.checkpoint_engine_client.update_weights_for_rollout(
                        rollout_only, actor_fwd_only, **sync_options
                    )
                )
            if not rollout_only and session is not None:
                session.finish_transfer(rollout_id)
            if (
                judge_epoch is None
                and not actor_fwd_only
                and dist.get_rank(group=get_gloo_group()) == 0
                and synced_actor_ids
            ):
                try:
                    ray.get(
                        self.rollout_manager.register_recovered_engines.remote(synced_actor_ids),
                        timeout=self.args.rollout_http_timeout,
                    )
                except Exception:
                    # Publication is unconfirmed; retry after the next successful
                    # sync without stranding other ranks at their barrier.
                    logger.exception("Recovered engine Router publication failed; will retry after weight sync")
            if judge_epoch is not None:

                def finish_judge_publication() -> None:
                    timeout = self.args.rollout_http_timeout
                    if synced_actor_ids:
                        ray.get(
                            self.rollout_manager.register_recovered_engines.remote(synced_actor_ids), timeout=timeout
                        )
                    version = self.checkpoint_engine_client.rollout_weight_version
                    ray.get(
                        judge_state.publish.remote(judge_epoch, version, judge_recipients, synced_actor_ids),
                        timeout=timeout,
                    )

                run_on_training_rank_zero(finish_judge_publication, phase="Rollout Judge weight publication")
        finally:
            if managed:

                def release_managed_locks() -> None:
                    try:
                        if lock_acquired and weight_sync_lock is not None:
                            ray.get(weight_sync_lock.release.remote())
                    finally:
                        ray.get(self.rollout_manager.set_weight_updating.remote(False))

                run_on_training_rank_zero(release_managed_locks, phase="LoRA weight-sync cleanup")
            elif lock_acquired and weight_sync_lock is not None and dist.get_rank() == 0:
                ray.get(weight_sync_lock.release.remote())

    def _sync_rollout_update(self, rollout_only: bool) -> list[str]:
        from relax.engine.lora_versions.training import run_on_training_rank_zero

        def publish(recipients: list[str]) -> bool:
            weight = str(self.checkpoint_engine_client.backend.weight_version)
            return ray.get(self.rollout_manager.publish_rollout_update.remote(weight, recipients))

        try:
            prepared = run_on_training_rank_zero(
                lambda: ray.get(self.rollout_manager.prepare_rollout_update.remote()),
                phase="Rollout update preparation",
            )
            recipients = run(self.checkpoint_engine_client.update_weights_for_rollout(rollout_only, False))
            if not prepared or run_on_training_rank_zero(
                lambda: publish(recipients), phase="Rollout update publication"
            ):
                return recipients
            recipients = run(self.checkpoint_engine_client.update_weights_for_rollout(True, False))
            if not run_on_training_rank_zero(lambda: publish(recipients), phase="Rollout update restoration"):
                raise RuntimeError("Rollout update restoration did not complete")
            return recipients
        except Exception as error:
            if dist.get_rank(group=get_gloo_group()) == 0:
                ray.get(self.rollout_manager.fail_rollout_update.remote(str(error)))
            raise

    @timer
    def recv_weight_fully_async(self, rollout_id) -> None:
        """Receive weights from actor (called by actor_fwd side)."""
        dist.barrier(group=get_gloo_group())
        print_memory("before update_weights")
        run(self.checkpoint_engine_client.init_process_groups_for_actor_fwd_ref(rollout_id))
        run(self.checkpoint_engine_client.recv_weight_fully_async())
        if session := getattr(self, "_operator_session", None):
            session.finish_transfer(rollout_id)
        print_memory("after update_weights", clear_before_print=not device_utils.is_npu_available)

    def load_other_checkpoint(self, model_tag: str, path: str) -> None:
        old_args = self.args.load, self.args.no_load_optim, self.args.no_load_rng, self.args.finetune
        old_ckpt_step = None
        try:
            self.args.load = path
            self.args.no_load_optim = True
            self.args.no_load_rng = True
            self.args.finetune = True

            if model_tag == "ref" and self.args.ref_ckpt_step is not None:
                old_ckpt_step = self.args.ckpt_step
                self.args.ckpt_step = self.args.ref_ckpt_step
            elif model_tag == "teacher" and self.args.opd_teacher_ckpt_step is not None:
                old_ckpt_step = self.args.ckpt_step
                self.args.ckpt_step = self.args.opd_teacher_ckpt_step

            self.weights_backuper.materialize_shared_cpu_buffers()
            _, _ = load_checkpoint(
                self.model,
                None,
                None,
                checkpointing_context={},
                skip_load_to_model_and_opt=False,
            )
        finally:
            self.args.load, self.args.no_load_optim, self.args.no_load_rng, self.args.finetune = old_args
            if old_ckpt_step is not None:
                self.args.ckpt_step = old_ckpt_step

        self.weights_backuper.backup(model_tag)
        self._active_model_tag = model_tag

    def all_consumed(self, task_name, rollout_id, partition_id: str | None = None, streaming: bool = False):
        # Only (TP=0, PP=0, CP=0) queries the transfer queue; otherwise different cp_ranks
        # may observe different consumption status due to concurrent fetches and diverge,
        # leaving some ranks idle while others enter the next collective and hang.
        #
        # streaming=True uses the producer-driven drained predicate (check_stream_drained)
        # instead of the tensor-wide .all() check, which is unreliable without a preset
        # partition size. This is the lockstep-across-PP drain path, so including the PP
        # group below is safe (unlike the 1F1B schedule — see all_consumed_streaming).
        if partition_id is None:
            partition_id = sft_partition_id(self.args, rollout_id)
        if (
            mpu.get_tensor_model_parallel_rank() == 0
            and mpu.get_pipeline_model_parallel_rank() == 0
            and mpu.get_context_parallel_rank() == 0
        ):
            if streaming:
                status = run(self.data_system_client.async_check_stream_drained(task_name, partition_id))
            else:
                status = run(self.data_system_client.async_check_consumption_status(task_name, partition_id))
        else:
            status = True

        return _agree_drained(status, include_pipeline=True)

    def all_consumed_streaming(self, task_name, rollout_id, window_id=None, window_quota=None):
        """End-of-stream check for the streaming PP schedule — NO pipeline-
        group collective.

        ``all_consumed`` reduces the consumption flag across the PP group.
        That is FATAL for the streaming iterator: each PP stage pulls from its
        own ``StreamingTQIterator`` at different points in the 1F1B schedule
        (warmup / steady / cooldown), so stage A may call this check (because its
        sampler returned empty) while stage B is busy in fwd/bwd compute and not
        calling it.  A PP-group collective then blocks stage A forever waiting for
        the others to join → the hang observed at long sequences (PP>1, any DP).

        The sampler result cache guarantees every PP stage sees the SAME data
        sequence per ``batch_index``, so each stage independently reaches
        end-of-stream at the same micro-batch count.  We therefore query the
        controller WITHOUT any PP collective.  Within a PP stage the TP ranks
        are in lockstep (only tp_rank==0 fetches; the get_data TP broadcast keeps
        them aligned on the "data is None" branch), so we reduce the flag over
        the tensor-and-context-parallel group ONLY to give tp_rank>0 / cp_rank>0
        the same answer — those ranks are in lockstep within a stage.

        When ``window_id`` is given (multi-mini train path) the check is PER
        WINDOW: the sampler reports drained once it has globally dispatched
        ``window_quota`` (``mini_global_samples``) for this rollout-mini window,
        or the whole partition is drained (under-produced final window).
        Otherwise it falls back to the partition-level stream-drained check.
        """
        if mpu.get_tensor_model_parallel_rank() == 0 and mpu.get_context_parallel_rank() == 0:
            # Streaming end-of-stream predicate (no preset global batch): the producer
            # marks production_completed and we require every actually-inserted sample
            # to be consumed, rather than a tensor-wide .all() over (possibly dynamic)
            # rows. See TransferQueue check_stream_drained / check_window_drained.
            if window_id is not None:
                status = run(
                    self.data_system_client.async_check_window_drained(
                        task_name, f"train_{rollout_id}", window_id, window_quota
                    )
                )
            else:
                status = run(self.data_system_client.async_check_stream_drained(task_name, f"train_{rollout_id}"))
        else:
            status = True

        # Intra-PP-stage group only (TP x CP in a single collective). Crucially NO
        # pipeline-group reduction: PP stages are NOT in lockstep during 1F1B, so a
        # PP collective here would deadlock.
        return _agree_drained(status, include_pipeline=False)

    def _drain_dynamic_batch_rollout(self, rollout_id, data_fields):
        """Build data iterators for the fully-async + dynamic-batch train path.

        Streaming mode (default when ``use_dynamic_batch_size`` + ``fully_async``):
            Returns one ``StreamingTQIterator`` per rollout-mini window.  Each
            iterator pulls token-budget micro-batches from the same TQ partition
            until its local sample target is reached, and the training loop runs
            one optimizer step per iterator.  All PP stages independently build
            their own iterators; the sampler result cache ensures they all see
            the same data sequence and raise ``StopIteration`` at the same
            micro-batch count.

        Legacy mode (VPP or explicit opt-out):
            Pre-drains the full bucket, cross-DP MAX-aligns ``num_microbatches``,
            pads shorter DPs with dummy mbs, and returns a ``MicroBatchListIterator``.
            This is the only supported mode when VPP is active (interleaved schedule
            requires a fixed ``num_microbatches``).
        """
        dp_rank = mpu.get_data_parallel_rank()
        dp_size = mpu.get_data_parallel_world_size(with_context_parallel=False)
        cp_size = mpu.get_context_parallel_world_size()
        vpp_size = mpu.get_virtual_pipeline_model_parallel_world_size() or 1

        task_name = "actor_train"
        token_budget = self.args.max_tokens_per_gpu * cp_size
        plan = build_rollout_minibatch_plan(self.args, dp_size)
        # loss_scale: each sample in one optimizer step is weighted equally.
        # dp_world_size_with_cp compensates for the later DP allreduce average.
        loss_scale = 1.0 / plan.mini_global_samples * mpu.get_data_parallel_world_size(with_context_parallel=True)

        # Use streaming iterator when VPP is inactive (streaming schedule handles PP>1).
        use_streaming = vpp_size == 1

        if use_streaming:
            batch_index_stride = 1_000_000
            data_iterator = [
                StreamingTQIterator(
                    args=self.args,
                    tq_client=self.data_system_client,
                    data_fields=data_fields,
                    rollout_id=rollout_id,
                    token_budget=token_budget,
                    max_stream_stall_s=self.args.streaming_tq_stall_timeout_s,
                    loss_scale=loss_scale,
                    # PP-collective-free PER-WINDOW end-of-stream check: the
                    # streaming PP schedule pulls per-stage at different schedule
                    # points, so a PP-group broadcast inside __next__ would
                    # deadlock.  window_id + window_quota make it query per-window
                    # drained (sampler dispatched mini_global_samples for this
                    # window, or partition drained).  Default-arg binds mini_idx
                    # to avoid the late-binding closure bug.  See
                    # all_consumed_streaming for the full rationale.
                    all_consumed_fn=(
                        lambda mi=mini_idx: self.all_consumed_streaming(
                            task_name, rollout_id, window_id=mi, window_quota=plan.mini_global_samples
                        )
                    ),
                    # Train path: sampler-driven per-round dummy alignment. On an
                    # empty fetch the iterator reads the DUMMY-round flag from the
                    # fetched meta and emits a zero-grad dummy so all DPs run equal
                    # micro-batch counts (MoE EP all-to-all matches by call order).
                    per_round_dummy=True,
                    dp_rank=dp_rank,
                    dp_size=dp_size,
                    task_name=task_name,
                    # Global per-window quota (mini_global_samples): the sampler
                    # stops dispatching this window once the quota is met across
                    # all DPs.  Per-DP counts stay uneven (token-budget driven);
                    # the dummy-pad aligns cross-DP mb counts.  No per-DP hard
                    # count target on the consumer — termination is the per-window
                    # drained signal above.
                    window_quota=plan.mini_global_samples,
                    rollout_mini_index=mini_idx,
                    start_batch_index=mini_idx * batch_index_stride,
                )
                for mini_idx in range(plan.num_rollout_minis)
            ]
            num_microbatches = [1 for _ in range(plan.num_rollout_minis)]  # streaming schedule ignores this value
            logger.info(
                "[dynamic-batch] rollout=%s split into %d rollout-mini windows "
                "(mini_global_samples=%d mini_local_samples=%d)",
                rollout_id,
                plan.num_rollout_minis,
                plan.mini_global_samples,
                plan.mini_local_sample_request,
            )
            return data_iterator, num_microbatches

        # ── Legacy drain path (VPP only) ────────────────────────────────────
        if plan.num_rollout_minis != 1:
            raise NotImplementedError(
                "fully_async + dynamic-batch rollout-mini updates are only supported without virtual pipeline "
                f"parallelism. Got vpp_size={vpp_size}, num_rollout_minis={plan.num_rollout_minis}."
            )
        dp_group = mpu.get_data_parallel_group()
        partition_id = f"train_{rollout_id}"
        sampling_config = {
            "dp_rank": dp_rank,
            "dp_size": dp_size,
            "task_name": task_name,
        }

        mbs: List[tuple] = []
        batch_index = 0
        empty_streak = 0
        while not self.all_consumed(task_name, rollout_id, partition_id=partition_id, streaming=True):
            rollout_data, batch_meta = get_data_from_transfer_queue(
                self.args,
                self.data_system_client,
                data_fields,
                batch_size=None,
                partition_id=partition_id,
                task_name=task_name,
                sampling_config=sampling_config,
                batch_index=batch_index,
                broadcast_pp=False,
                token_budget=token_budget,
                allow_underfill=True,
            )
            if rollout_data is None:
                empty_streak += 1
                time.sleep(min(0.2 * empty_streak, 2.0))
                continue
            empty_streak = 0
            mbs.append((rollout_data, batch_meta))
            batch_index += 1

        k_local = len(mbs)

        device = device_utils.make_current_torch_device()
        k_tensor = torch.tensor([k_local], dtype=torch.int, device=device)
        dist.all_reduce(k_tensor, op=dist.ReduceOp.MAX, group=dp_group)
        k_global = int(k_tensor.item())
        logger.debug(
            f"[dynamic-batch] rollout={rollout_id} dp_rank={dp_rank} "
            f"k_local={k_local} k_global={k_global} "
            f"sample_counts={[len(m[0].get('total_lengths', [])) for m in mbs]} "
            f"token_totals={[sum(m[0].get('total_lengths', [0])) for m in mbs]}"
        )

        from megatron.core.utils import get_model_config

        config = get_model_config(self.model[0])
        vp_group_size = config.microbatch_group_size_per_vp_stage
        k_global = max(
            ((k_global + vp_group_size - 1) // vp_group_size) * vp_group_size,
            vp_group_size,
        )

        if k_local == 0 and k_global > 0:
            raise RuntimeError(
                f"DP rank {dp_rank} drained 0 micro-batches but K_global={k_global} "
                f"for rollout {rollout_id}. Check sampler balance / rollout production."
            )

        if k_local < k_global:
            shortest_idx = min(
                range(k_local),
                key=lambda i: sum(mbs[i][0].get("total_lengths", [0])),
            )
            template_batch, template_meta = mbs[shortest_idx]
            for _ in range(k_global - k_local):
                mbs.append((template_batch, template_meta))

        vpp_loss_scale = (
            k_global / plan.mini_global_samples * mpu.get_data_parallel_world_size(with_context_parallel=True)
        )
        data_iterator = [
            MicroBatchListIterator(mbs, dummy_after=k_local, loss_scale=vpp_loss_scale) for _ in range(vpp_size)
        ]
        num_microbatches = [k_global]
        return data_iterator, num_microbatches

    def _start_sft_train_prefetch(
        self, rollout_id: int, task_name: str, data_fields: list[str], batch_size: int
    ) -> None:
        """Start a CPU-only TQ read for the next SFT step while this one
        trains."""
        if self._sft_train_prefetch_executor is None:
            return
        if rollout_id + 1 >= self.args.num_rollout:
            self._shutdown_sft_train_prefetch()
            return
        if _should_pause_sft_lookahead(self.args, rollout_id):
            return
        if self._sft_train_prefetch is not None:
            raise RuntimeError("SFT train-data prefetch was not consumed before scheduling the next step.")

        next_rollout_id = rollout_id + 1
        partition_id = sft_partition_id(self.args, next_rollout_id)
        sampling_config = {
            "dp_rank": mpu.get_data_parallel_rank(with_context_parallel=False),
            "task_name": task_name,
        }
        cancel_event = Event()
        self._sft_train_prefetch_cancel = cancel_event
        self._sft_train_prefetch_rollout_id = next_rollout_id
        if getattr(self, "_sft_image_preprocess_on_rank", False):
            # The TQ payload carries image references instead of pixels; the
            # same background worker continues with the file read + pixel
            # rebuild so the CPU tensors are ready before step N+1 starts.
            self._sft_train_prefetch = self._sft_train_prefetch_executor.submit(
                self._sft_image_prefetch.fetch,
                next_rollout_id,
                model=self.model,
                data_fields=data_fields,
                batch_size=batch_size,
                partition_id=partition_id,
                task_name=task_name,
                sampling_config=sampling_config,
                cancel_event=cancel_event,
            )
        else:
            self._sft_train_prefetch = self._sft_train_prefetch_executor.submit(
                _prefetch_data_from_transfer_queue,
                tq_client=self.data_system_client,
                data_fields=data_fields,
                batch_size=batch_size,
                partition_id=partition_id,
                task_name=task_name,
                sampling_config=sampling_config,
                cancel_event=cancel_event,
                batch_index=0,
            )
        if is_megatron_main_rank():
            logger.info("Started CPU-only TQ prefetch for SFT rollout_id=%d", next_rollout_id)

    def _take_sft_train_prefetch(self, rollout_id: int) -> tuple[list, float] | None:
        """Return the matching raw payload after replica-wide status
        agreement."""
        if self._sft_train_prefetch_executor is None:
            return None
        future = self._sft_train_prefetch
        prefetched_rollout_id = self._sft_train_prefetch_rollout_id
        cancel_event = self._sft_train_prefetch_cancel
        self._sft_train_prefetch_cancel = None
        self._sft_train_prefetch = None
        self._sft_train_prefetch_rollout_id = None
        prefetched_fetch = None
        local_error: BaseException | None = None
        fatal = False

        if future is not None and prefetched_rollout_id != rollout_id:
            if cancel_event is not None:
                cancel_event.set()
            logger.warning(
                "Discarding stale SFT train-data prefetch: prefetched rollout_id=%s, requested=%s.",
                prefetched_rollout_id,
                rollout_id,
            )
            if future.done():
                try:
                    future.result()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Discarded SFT train-data prefetch also failed: %s", exc)
                if getattr(self, "_sft_image_prefetch", None) is not None:
                    self._sft_image_prefetch.discard(prefetched_rollout_id)
            elif not future.cancel():
                fatal = True
                local_error = RuntimeError(
                    f"Cannot cancel stale SFT train-data prefetch for rollout_id={prefetched_rollout_id}; "
                    f"requested rollout_id={rollout_id}."
                )
        elif future is not None:
            with timer("sft_train_prefetch_wait"):
                try:
                    prefetched_fetch = future.result()
                except Exception as exc:  # noqa: BLE001
                    local_error = exc

        agreed_fetch = _agree_sft_train_prefetch_result(prefetched_fetch, local_error, fatal=fatal)
        if agreed_fetch is None and local_error is not None and not fatal:
            logger.warning("SFT train-data prefetch failed for rollout_id=%d: %s", rollout_id, local_error)
        return agreed_fetch

    def _shutdown_sft_train_prefetch(self) -> None:
        """Release the optional raw-prefetch slot, image worker and executor
        once."""
        future = self._sft_train_prefetch
        executor = self._sft_train_prefetch_executor
        image_prefetch = getattr(self, "_sft_image_prefetch", None)
        cancel_event = self._sft_train_prefetch_cancel
        self._sft_train_prefetch_cancel = None
        self._sft_train_prefetch = None
        self._sft_train_prefetch_rollout_id = None
        self._sft_train_prefetch_executor = None
        if cancel_event is not None:
            cancel_event.set()
        if future is not None:
            future.cancel()
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        if image_prefetch is not None:
            image_prefetch.close()

    def _get_data_from_transfer_queue(
        self,
        task_name,
        rollout_id,
        data_fields,
        batch_size,
        batch_index,
        partition_id: str | None = None,
        prefetched_fetch: tuple[list, float] | None = None,
        wholepack_training: bool = False,
    ):
        # Fetch data through ray on CPU, not sure if this will be performance bottleneck.
        # Both first pp stage and the last pp stage will recieve the data.
        if partition_id is None:
            partition_id = sft_partition_id(self.args, rollout_id)
        sampling_config = {
            # CP partners share one logical DP slot: they must present the same
            # dp_rank to the TQ sampler so its (partition_id, task_name, dp_rank,
            # batch_index) cache deduplicates their fetches. Otherwise CP=2 turns
            # 4 logical shards into 8 competing consumers and one of them gets
            # starved at the producer→consumer boundary (e.g. after sft-predict).
            "dp_rank": mpu.get_data_parallel_rank(with_context_parallel=False),
            "task_name": task_name,
        }
        if getattr(self.args, "_actor_weight_version", None) is not None:
            sampling_config["training_dp_size"] = mpu.get_data_parallel_world_size(with_context_parallel=False)
        # Skip the PP broadcast when PP world size is 1: it's a self-broadcast
        # but still pays the full pickle cost on every TP rank-0 fetcher
        # (multimodal pixel_values can be hundreds of MB → seconds per call).
        broadcast_pp = mpu.get_pipeline_model_parallel_world_size() > 1
        # Per-rank fetch (opt-in via --per-rank-fetch) lets every TP/PP
        # rank pull its own copy from TQ in parallel instead of paying one
        # rank-0 pickle + one TP/PP broadcast.  Cross-rank consistency relies
        # on every model-parallel rank presenting the same logical
        # ``dp_rank``/``batch_index`` to the TQ sampler, so sampler replay
        # returns byte-identical sample ids regardless of PP/TP world size.
        # replay tensors rely on the NestedTensor jagged broadcast path
        # that per-rank fetch bypasses.
        replay_consumer = replay_data_manager.register_consumer()
        data_fields = replay_consumer.fields(data_fields)
        per_rank_fetch = (
            self.args.per_rank_fetch
            and "rollout_indexer_topk" not in data_fields
            and replay_consumer.allows_per_rank_fetch(data_fields)
        )
        prefetched_rollout_data = None
        prefetched_fetch_time_s = None
        if prefetched_fetch is not None:
            if not per_rank_fetch:
                raise RuntimeError("SFT train-data prefetch requires an active per-rank fetch path.")
            prefetched_rollout_data, prefetched_fetch_time_s = prefetched_fetch
        replay_region = replay_data_manager.region(partition_id)
        rollout_data, batch_meta = get_data_from_transfer_queue(
            self.args,
            self.data_system_client,
            data_fields,
            batch_size,
            partition_id,
            task_name,
            sampling_config,
            batch_index,
            broadcast_pp=broadcast_pp,
            per_rank_fetch=per_rank_fetch,
            prefetched_rollout_data=prefetched_rollout_data,
            prefetched_fetch_time_s=prefetched_fetch_time_s,
        )
        if wholepack_training:
            from relax.utils.data.wholepack import agree, await_batch, restore_checked

            def retry_fetch():
                return get_data_from_transfer_queue(
                    self.args,
                    self.data_system_client,
                    data_fields,
                    batch_size,
                    partition_id,
                    task_name,
                    sampling_config,
                    batch_index,
                    broadcast_pp=broadcast_pp,
                    per_rank_fetch=per_rank_fetch,
                )

            rollout_data, batch_meta = await_batch(
                (rollout_data, batch_meta),
                retry_fetch,
                agree,
                timeout_seconds=self.args.sft_tq_timeout_minutes * 60,
                poll_seconds=Envs.RELAX_EMPTY_POLL_SLEEP_MS / 1000.0,
            )
            if rollout_data is not None:
                restore_checked(self.args, batch_meta, rollout_data, agree)
        replay_consumer.accept_batch(rollout_data, data_fields=data_fields, region=replay_region)
        if self._sft_image_preprocess_on_rank:
            # Swap image-ref descriptors for the CPU pixel tensors rebuilt by
            # the prefetch worker (or synchronously on paused/eval steps),
            # keeping the get_batch entry format identical to the pixel path.
            # ``resolve`` logs only when it actually attached pixels, i.e. on the
            # vision ranks — ``is_megatron_main_rank`` is the last PP stage and
            # never owns vision, so it would hide the rebuild entirely.
            if not self._sft_image_prefetch.resolve_across_ranks(rollout_data, rollout_id, model=self.model, log=True):
                rollout_data = None

        return rollout_data, batch_meta

    def _gather_cp_output_for_transfer_queue(self, output_dict, rollout_data):
        token_fields = {
            "log_probs",
            "ref_log_probs",
            "rollout_log_probs",
            "teacher_log_probs",
            "values",
            "advantages",
            "returns",
            "opd_reverse_kl",
        }
        if getattr(self.args, "dynamic_context_parallel", False):
            # forward_only already restored these responses in their original sample order.
            token_fields -= {"log_probs", "ref_log_probs"}
        fields_to_gather = [
            key for key, value in output_dict.items() if key in token_fields and isinstance(value, List)
        ]
        if mpu.get_context_parallel_world_size() == 1 or not fields_to_gather:
            return output_dict
        if rollout_data is None:
            raise ValueError("rollout_data is required to gather CP-sharded outputs before putting to TransferQueue")

        total_lengths = [int(length) for length in rollout_data["total_lengths"]]
        response_lengths = [int(length) for length in rollout_data["response_lengths"]]
        max_seq_lens = rollout_data.get("max_seq_lens")
        if max_seq_lens is None:
            max_seq_lens = [None] * len(total_lengths)
        padded_total_lengths = maybe_padded_total_lengths(
            total_lengths,
            self.args.qkv_format,
            needs_unsplit_forward(self.args, "multimodal_train_inputs" in rollout_data),
            args=self.args,
        )
        if padded_total_lengths is None:
            padded_total_lengths = [None] * len(total_lengths)

        gathered_output = dict(output_dict)
        for key in fields_to_gather:
            values = output_dict[key]
            if len(values) != len(total_lengths):
                raise ValueError(
                    f"Cannot gather field '{key}' with {len(values)} values for {len(total_lengths)} samples"
                )
            gathered_output[key] = [
                all_gather_with_cp(
                    value,
                    total_length,
                    response_length,
                    padded_total_length=padded_total_length,
                    qkv_format=self.args.qkv_format,
                    max_seq_len=max_seq_len,
                )
                for value, total_length, response_length, max_seq_len, padded_total_length in zip(
                    values,
                    total_lengths,
                    response_lengths,
                    max_seq_lens,
                    padded_total_lengths,
                    strict=False,
                )
            ]

        return gathered_output

    def _put_data_to_transfer_queue(self, output_dict=None, batch_meta=None, rollout_data=None):
        if mpu.get_tensor_model_parallel_rank() == 0 and mpu.is_pipeline_last_stage():
            output_dict = self._gather_cp_output_for_transfer_queue(output_dict, rollout_data)
            if mpu.get_context_parallel_rank() != 0:
                return
            output_dict = {
                key: value.cpu()
                if not isinstance(value, List)
                else torch.nested.as_nested_tensor([item.cpu() for item in value], layout=torch.jagged)
                for key, value in output_dict.items()
            }
            output_dict = TensorDict(output_dict, batch_size=[len(batch_meta.samples)])
            run(self.data_system_client.async_put(data=output_dict, metadata=batch_meta))

    def _put_critic_values_to_transfer_queue(self, rollout_data: RolloutBatch) -> None:
        if not algorithm_needs_critic(self.args):
            return

        values = rollout_data.get("values")
        batch_metas = rollout_data.get(ROLLOUT_MINI_BATCH_METAS_KEY)
        counts = rollout_data.get(ROLLOUT_MINI_LOCAL_SAMPLE_COUNTS_KEY)
        if values is None or batch_metas is None or counts is None:
            return
        if len(batch_metas) != len(counts):
            raise ValueError(
                f"{ROLLOUT_MINI_BATCH_METAS_KEY} length must match {ROLLOUT_MINI_LOCAL_SAMPLE_COUNTS_KEY}, "
                f"got metas={len(batch_metas)}, counts={len(counts)}"
            )

        value_chunks = _split_by_rollout_mini_counts(values, counts)
        start = 0
        for value_chunk, batch_meta, count in zip(value_chunks, batch_metas, counts, strict=False):
            end = start + count
            mini_rollout_data = _slice_rollout_batch(rollout_data, start, end)
            self._put_data_to_transfer_queue({"values": value_chunk}, batch_meta, mini_rollout_data)
            start = end
