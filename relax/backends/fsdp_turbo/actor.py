# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""FSDPTurbo actor for colocate synchronous GRPO and SFT.

GRPO synchronizes HF weights to colocated SGLang engines; SFT consumes
TransferQueue batches and eval chunks. Both regimes use HF-native checkpoints.
"""

from __future__ import annotations

import asyncio
import math
import os
import re
import time
from collections import defaultdict
from typing import TYPE_CHECKING, Any

import ray
import torch
import torch.distributed as dist
import transfer_queue as tq

from relax.algorithms.advantages import compute_advantages_and_returns
from relax.backends.fsdp_turbo.checkpoint import load_checkpoint, save_checkpoint, validate_checkpoint_publisher
from relax.backends.fsdp_turbo.checkpoint_publication import checkpoint_saving_enabled
from relax.backends.fsdp_turbo.data_parallel import build_microbatches
from relax.backends.fsdp_turbo.lr_scheduler import MegatronParityWarmupCosineScheduler
from relax.backends.fsdp_turbo.model_utils import (
    _resolved_mtp_estimation_state,
    build_turbo_model,
    compute_rollout_log_probs,
    consistency_reference_stats,
    finalize_consistency_metrics,
    grpo_microbatch_loss,
    resolve_flops_config,
    sft_microbatch_loss,
    sft_microbatch_nll_stats,
    sft_step_supervised_tokens,
)
from relax.backends.fsdp_turbo.optimizer import build_megatron_decay_param_groups
from relax.backends.fsdp_turbo.packed_sft import indexer_compress_ratio
from relax.backends.fsdp_turbo.sft_options import get_sft_model_options
from relax.backends.fsdp_turbo.train_offload import HostBackups, model_storages, optimizer_storages
from relax.backends.fsdp_turbo.turbo_config_utils import get_turbo_dp_size, load_turbo_config
from relax.distributed.ray.train_actor import TrainRayActor
from relax.engine.sft.runtime import (
    evaluation_step_for_rollout,
    is_sft_mode,
    sft_partition_id,
    sft_partition_ids,
    sft_task_name,
    should_run_sft_eval,
)
from relax.utils.async_utils import run
from relax.utils.data.stream_dataloader import (
    get_data_from_transfer_queue,
    post_process_rollout_data,
)
from relax.utils.device import get_torch_device_module, make_current_torch_device
from relax.utils.distributed_utils import get_gloo_group
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger
from relax.utils.memory_utils import collect_manual_gc, manual_gc_eval, manual_gc_training, print_memory
from relax.utils.s3_model_loader import prepare_model_maybe_update_args
from relax.utils.timer import Timer, timer
from relax.utils.training.data_fields import build_data_fields
from relax.utils.training.intervals import should_save_checkpoint
from relax.utils.utils import get_debug_data, record_batch_perf_metadata


if TYPE_CHECKING:
    from argparse import Namespace


logger = get_logger(__name__)


def _summarize_chrome_trace(path: str, top_k: int = 50, max_bytes: int = 512 * 1024 * 1024) -> str:
    """Summarize an exported chrome trace in process.

    Aggregate trace JSON directly because this torch_npu stack exposes no
    ``key_averages``/``events`` API.
    """
    import json
    from collections import Counter

    if os.path.getsize(path) > max_bytes:
        raise RuntimeError(f"trace is {os.path.getsize(path)} bytes (> {max_bytes}); analyze it offline instead")
    with open(path, encoding="utf-8") as f:
        trace = json.load(f)
    cat_tot = Counter()
    agg = defaultdict(lambda: [0, 0, 0])
    for e in trace.get("traceEvents", []):
        if e.get("ph") != "X" or not e.get("dur"):
            continue
        cat = e.get("cat", "?")
        cat_tot[cat] += e["dur"]
        rec = agg[(cat, e.get("name", "?"))]
        rec[0] += e["dur"]
        rec[1] += 1
        rec[2] = max(rec[2], e["dur"])
    lines = ["-- total time by category (s) --"]
    lines.extend(f"  {tot / 1e6:12.2f}  {cat}" for cat, tot in cat_tot.most_common(8))
    lines.append(f"-- top {top_k} events by total time --")
    ranked = sorted(agg.items(), key=lambda kv: -kv[1][0])[:top_k]
    lines.extend(
        f"  {tot / 1e6:10.2f}s {cnt:7d}x avg {tot / cnt / 1e3:9.3f}ms max {mx / 1e3:9.2f}ms [{cat}] {name[:90]}"
        for (cat, name), (tot, cnt, mx) in ranked
    )
    return "\n".join(lines)


_FETCH_SPLIT_MAX_RETRIES = 50


def _concat_rollout_batches(batches: list[dict]) -> dict:
    """Merge per-fetch dicts, concatenating per-sample lists."""
    merged: dict[str, Any] = {}
    for key, first_value in batches[0].items():
        values = [batch[key] for batch in batches]
        if isinstance(first_value, list):
            merged[key] = [item for value in values for item in value]
        else:
            merged[key] = values[-1]
    return merged


def _device_timing_event(device: torch.device) -> Any | None:
    """Create an accelerator timing event, or None on CPU / without an Event API.

    Same usage as the straggler integration (relax/utils/straggler/
    relax_integration.py): the events record on the current stream and are only
    read after the step's existing host sync points drained it.
    """
    if device.type == "cpu":
        return None
    device_module = getattr(torch, device.type, None)
    event = getattr(device_module, "Event", None)
    return None if event is None else event(enable_timing=True)


class FSDPTurboTrainRayActor(TrainRayActor):
    """Synchronous SFT/GRPO trainer over an FSDPTurbo-wrapped HF model."""

    # Pending device span of the async old-log-prob recompute as
    # (rollout_id, start_event, end_event, host_sec), set in _train_rl and
    # reconciled once actor_train closed; None unless a recompute ran on an
    # accelerator. The rollout_id ties the span to its own step: one left over
    # from a failed step must not be reconciled against the next one.
    _log_probs_device_span: tuple | None = None

    def init(
        self,
        args: Namespace,
        role: str,
        with_ref: bool = False,
        with_opd_teacher: bool = False,
    ) -> int:
        super().init(args, role, with_ref=with_ref, with_opd_teacher=with_opd_teacher)
        if checkpoint_saving_enabled(args):
            validate_checkpoint_publisher(args)
        if role != "actor":
            raise ValueError(f"fsdp_turbo backend only supports the 'actor' role, got {role!r}")
        if with_ref or with_opd_teacher:
            raise ValueError("fsdp_turbo backend does not support reference/teacher models (keep --kl-coef 0).")

        # SFT has no rollout service to install a manager.
        self.rollout_manager = None
        # None until the controller calls set_genrm_manager (TrainRayActor);
        # genrm offload/onload coordination is skipped when it stays None.
        self.genrm_manager = None

        # Heavy optional dependency: imported inside the actor process only.
        from transformers import AutoTokenizer

        from relax.models import load_training_hf_config

        prepare_model_maybe_update_args(args)
        turbo_config = load_turbo_config(args.turbo_config)
        self.hf_config = load_training_hf_config(args.hf_checkpoint)

        tq.init(args.tq_config)
        self.data_system_client = tq.get_client()

        self.tokenizer = AutoTokenizer.from_pretrained(args.hf_checkpoint, trust_remote_code=True)

        self.turbo = build_turbo_model(args, turbo_config, self.hf_config, tokenizer=self.tokenizer)
        self._sft_options = get_sft_model_options(self.turbo.model)
        self._use_document_packing = turbo_config.relax_performance.use_packing
        if self._use_document_packing:
            if not is_sft_mode(args) and args.rollout_temperature != 1.0:
                import inspect

                if "temperature" not in inspect.signature(self.turbo.model.lm_head.forward).parameters:
                    raise ValueError("Packed RL with non-unit temperature requires the temperature-aware Turbo head")
            from .packed_model import install_packing

            install_packing(self.turbo, args)
        self._has_trainable_visual = any(
            param.requires_grad and "visual" in name.split(".") for name, param in self.turbo.named_parameters()
        )

        # Rollout routing replay: SGLang records MoE top-k ids during rollout,
        # and the replay-aware FP32 router reuses them in every training
        # forward (including the old-log-prob recompute and activation
        # recomputation). None when the feature is off.
        self._routing_replay = None
        if getattr(args, "use_rollout_routing_replay", False):
            from .routing_replay import install_router_replay

            self._routing_replay = install_router_replay(self.turbo, args)

        if getattr(args, "use_rollout_entropy", False):
            # RL entropy metric: bind the chunked LM head to stash per-token
            # policy entropy while the GRPO loss forwards run.
            from .model_utils import install_entropy_head_capture

            install_entropy_head_capture(self.turbo.model)

        # MTP (Qwen3.8/qwen4_exp multi-token prediction): scaling applied to
        # the MTP loss stashed by the patched forward; None disables it.
        mtp_depth = int(getattr(turbo_config.model, "mtp_num_layers", 0) or 0)
        self._mtp_loss_scaling = (
            float(getattr(turbo_config.model, "mtp_loss_scaling_factor", 0.0) or 0.0) / mtp_depth
            if mtp_depth > 0
            else None
        )
        self._prepare_model_for_training()
        self._phase_offload = (
            args.offload_train and not is_sft_mode(args) and not turbo_config.distributed.fsdp_plan.cpu_offload
        )
        self._model_backup = HostBackups()
        self._optimizer_backup = HostBackups()
        scheduler_steps, warmup_steps = self._init_optimizer(args, turbo_config)
        from .memory_snapshot import TurboTrainMemorySnapshot
        from .profiling import TurboTrainProfiler

        self._turbo_profiler = TurboTrainProfiler(turbo_config.run.profile)
        self._manual_gc = None
        interval = turbo_config.run.manual_gc_interval
        # Explicit Relax GC already controls collection and restoration for the whole rollout.
        if interval and not args.manual_gc:
            from fsdp_turbo.training.manual_gc import ManualGarbageCollection

            self._manual_gc = ManualGarbageCollection(interval)

        from fsdp_turbo.distributed.parallel_state import get_parallel_state

        self.parallel_state = get_parallel_state()
        self._dp_size = int(self.parallel_state.get_group_size("data"))
        self._dp_rank = int(self.parallel_state.get_rank("data"))
        expected_dp_size = get_turbo_dp_size(args)
        if self._dp_size != expected_dp_size:
            raise ValueError(
                f"Turbo data mesh size {self._dp_size} does not match Controller sampler DP size {expected_dp_size}"
            )
        self._fsdp_size = int(self.parallel_state.get_group_size("fsdp"))
        self._tp_size = int(self.parallel_state.get_group_size("tp"))
        self._rl_train_packing = None
        from .turbo_config_utils import turbo_packing_options

        self._packing_plan, self._update_rounds = turbo_packing_options(args)
        if (self._packing_plan is not None) != bool(getattr(args, "greedy_fill", False)):
            raise ValueError("Packing strategy differs between controller and actor")
        if self._use_document_packing and not is_sft_mode(args):
            cp = int(turbo_config.distributed.ulysses_parallel_size)
            ep = int(self.parallel_state.get_group_size("ep"))
            self._rl_train_packing = dict(
                ep_width=max(ep // (cp * self._tp_size), 1),
                mbs=1,
                limit=args.max_tokens_per_gpu,
                cp=cp,
                ratio=int(self.turbo.model.config.text_config.indexer_compress_ratio),
            )
            if not args.max_tokens_per_gpu or args.max_tokens_per_gpu <= 0:
                raise ValueError("RL document packing requires a positive max_tokens_per_gpu")
            if self._packing_plan is not None:
                from dataclasses import asdict

                self._rl_train_packing.update(
                    plan=asdict(self._packing_plan),
                    rows=args.rollout_batch_size * args.n_samples_per_prompt,
                    group_size=args.n_samples_per_prompt,
                    rounds=self._update_rounds,
                )
        if args.global_batch_size % self._dp_size:
            raise ValueError("global_batch_size must be divisible by the Turbo data group size")
        self._build_same_data_group()

        # Offline SFT never exports weights to an inference engine.
        self.weight_updater = None
        if not is_sft_mode(args):
            from relax.backends.fsdp_turbo.weight_update import FSDPTurboUpdateWeight

            self.weight_updater = FSDPTurboUpdateWeight(args, self.turbo)

        from relax.utils.training.flops_counter import FlopsCounter

        self.flops_counter = FlopsCounter(resolve_flops_config(self.turbo.model, self.hf_config))
        vision_freeze_state = getattr(self.turbo.model, "vision_freeze_state", None)
        if vision_freeze_state is not None:
            # Certify vision freezes for the MFU estimator from the actual
            # post-freeze requires_grad state resolved by build_turbo_model.
            self.flops_counter.vision_freeze_state = vision_freeze_state
        ple_freeze_state = getattr(self.turbo.model, "ple_freeze_state", None)
        if ple_freeze_state is not None:
            # Same for PLE: the non-VP build force-freezes the n-gram lookup
            # table, which the freeze regexes do not describe.
            self.flops_counter.ple_freeze_state = ple_freeze_state
        # SFT and packed GRPO training pass labels to the configured MTP head.
        self.flops_counter.mtp_state = _resolved_mtp_estimation_state(
            self.turbo.model, is_sft_mode(args), self._mtp_loss_scaling, packed_rl=self._rl_train_packing is not None
        )

        # Initialize the metrics adapter on the primary rank.
        if (not dist.is_initialized()) or dist.get_rank() == 0:
            from relax.utils.tracking_utils import init_tracking

            init_tracking(args, primary=False)

        self.train_parallel_config = {
            "train_backend": "fsdp_turbo",
            "dp_size": self._dp_size,
            "tp_size": self._tp_size,
            "pp_size": 1,
        }

        resumed_rollout_id = 0
        if args.load is not None:
            resumed_rollout_id = load_checkpoint(
                args, self.turbo, self.optimizer, self.hf_config, self.tokenizer, self.lr_scheduler
            )
        # A resumed run may have already passed the absolute snapshot boundary.
        first_step = (
            args.start_rollout_id if getattr(args, "_start_rollout_id_explicit", False) else resumed_rollout_id
        )
        self._turbo_memory_snapshot = TurboTrainMemorySnapshot(
            turbo_config.run.memory_snapshot, turbo_config.checkpoint.output_dir, args=args, first_step=first_step
        )
        if self._rank == 0:
            from .runtime_config import log_runtime_config

            log_runtime_config(self, scheduler_steps, warmup_steps)

        logger.info(
            f"[fsdp_turbo] actor initialized: dp={self._dp_size} fsdp={self._fsdp_size} tp={self._tp_size} "
            f"role={self.role} resume_rollout_id={resumed_rollout_id}"
        )
        # Start inter-step train_wait; _train_actor brackets full-step train and compute-only actor_train.
        Timer().start("train_wait")
        return resumed_rollout_id

    def _prepare_model_for_training(self) -> None:
        # Enable HF activation checkpointing unless the model builder relies on FSDPTurbo's own recompute plan.
        if self._sft_options.enable_hf_checkpointing and hasattr(self.turbo.model, "gradient_checkpointing_enable"):
            self.turbo.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self._set_train_mode()

    def _set_train_mode(self) -> None:
        self.turbo.train()
        if self._sft_options.frozen_visual_eval and not self._has_trainable_visual:
            visual = getattr(getattr(self.turbo.model, "model", None), "visual", None)
            if visual is not None:
                visual.eval()

    def _init_optimizer(self, args: Namespace, turbo_config) -> tuple[int, float]:
        """Initialize the optimizer and its learning-rate schedule."""
        from fsdp_turbo.quantization.cache import hook_optimizer_step
        from fsdp_turbo.training.factories import OptimizerFactory, SchedulerFactory

        optimizer_config = turbo_config.optimizer
        from .performance_config import optimizer_options

        if self._sft_options.configured_swap:
            from fsdp_turbo.training.factories.optimizer_factory import create_optimizer

            # The config-aware factory owns swap budgets, state placement and the fused kernel.
            optimizer_options(turbo_config)  # Reject AdamW-only overrides.
            if optimizer_config.prefetch_states_at_backward:
                raise ValueError("Configured AdamWSwap requires prefetch_states_at_backward: null")
            self.optimizer = create_optimizer(
                self.turbo,
                config=optimizer_config,
                ep_size=turbo_config.distributed.expert_parallel_size,
                dram_pool=turbo_config.dram_pool,
            )
        else:
            if self._sft_options.megatron_weight_decay:
                optimizer_params, group_stats = build_megatron_decay_param_groups(
                    self.turbo,
                    weight_decay=optimizer_config.weight_decay,
                )
                logger.info(
                    "[fsdp_turbo] Megatron-aligned optimizer param groups: "
                    f"decay={group_stats['decay']} (wd={optimizer_config.weight_decay}) "
                    f"no_decay={group_stats['no_decay']} (wd=0.0) "
                    f"excluded_frozen={group_stats['excluded_frozen']}"
                )
            elif optimizer_config.optimizer_type == "AdamWSwap":
                # AdamWSwap allocates state eagerly, including for frozen CPU embeddings.
                optimizer_params = [param for param in self.turbo.parameters() if param.requires_grad]
            else:
                optimizer_params = self.turbo.parameters()

            self.optimizer = OptimizerFactory.create(
                optimizer_config.optimizer_type,
                optimizer_params,
                lr=optimizer_config.lr,
                weight_decay=optimizer_config.weight_decay,
                betas=(optimizer_config.adam_beta1, optimizer_config.adam_beta2),
                eps=optimizer_config.adam_epsilon,
                **optimizer_options(turbo_config),
            )
        self._prefetch_window = None
        self._prefetch_module = None
        pattern = getattr(optimizer_config, "prefetch_states_at_backward", None)
        if pattern and callable(getattr(self.optimizer, "prefetch_states_to_device", None)):
            from fsdp_turbo.utils.str_match import module_name_match

            for name, module in self.turbo.model.named_modules():
                if not module_name_match(pattern, name):
                    continue
                if self._prefetch_module is not None:
                    logger.warning(
                        f"Optimizer prefetch pattern {pattern!r} matches multiple modules. "
                        f"Only {self._prefetch_module!r} will trigger prefetch. "
                        "Use a unique module name to control backward overlap."
                    )
                    break
                module.register_full_backward_pre_hook(self._prefetch_optimizer_states)
                self._prefetch_module = name
            if self._prefetch_module is None:
                logger.warning(f"Optimizer state prefetch trigger did not match {pattern!r}")
        hook_optimizer_step(self.turbo, self.optimizer)
        total_steps = (
            int(turbo_config.run.max_steps) if int(turbo_config.run.max_steps) > 0 else max(int(args.num_rollout), 1)
        )
        self.lr_scheduler = SchedulerFactory.create(
            optimizer_config.lr_scheduler_type,
            self.optimizer,
            T_max=total_steps,
            eta_min=optimizer_config.min_lr,
        )
        # The factory has no warmup, so match Megatron: linear warmup, then cosine over
        # total_steps - warmup_span. Keep warmup_span fractional and step after optimizer.step().
        warmup_span = float(getattr(optimizer_config, "warmup_steps", 0) or 0)
        if not hasattr(optimizer_config, "warmup_steps"):
            warmup_ratio = float(getattr(optimizer_config, "warmup_ratio", 0.0) or 0.0)
            if warmup_ratio > 0:
                warmup_span = warmup_ratio * total_steps
        if warmup_span > 0:
            if optimizer_config.lr_scheduler_type != "CosineAnnealingLR":
                raise ValueError(
                    "[fsdp_turbo] optimizer.warmup_ratio/warmup_steps is set but warmup is only "
                    f"implemented for CosineAnnealingLR, got '{optimizer_config.lr_scheduler_type}'"
                )
            base_lr = float(optimizer_config.lr)
            min_lr = float(optimizer_config.min_lr)
            decay_span = max(float(total_steps) - warmup_span, 1.0)

            def _warmup_cosine_lr(step_idx: int) -> float:
                if step_idx < warmup_span:
                    # megatron warmup: init_lr + (max_lr - init_lr) * step / warmup_steps.
                    return base_lr * step_idx / warmup_span
                progress = step_idx - warmup_span
                if progress >= decay_span:
                    # Clamp beyond the decay span instead of letting the cosine rise again.
                    return min_lr
                # megatron cosine: min_lr + (max_lr - min_lr) * (1 + cos(pi * progress / decay)) / 2.
                return min_lr + (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress / decay_span)) / 2.0

            self.lr_scheduler = MegatronParityWarmupCosineScheduler(self.optimizer, _warmup_cosine_lr)
            logger.info(
                f"[fsdp_turbo] lr warmup enabled: {warmup_span:g} step(s) ramping from 0, then cosine decay "
                f"to {optimizer_config.min_lr} over {decay_span:g} steps (megatron WarmupDecayLR parity)"
            )

        return total_steps, warmup_span

    def _build_same_data_group(self) -> None:
        """Build a Gloo group for ranks sharing one logical DP slot.

        FSDP shards participate in data parallelism. Fetch agreement only
        couples TP/CP partners sharing the same data coordinate.
        """
        # FSDP ranks consume different samples. Only ranks with the same
        # data coordinate (TP/CP partners) replay one input batch.
        coordinates = [None] * dist.get_world_size()
        dist.all_gather_object(coordinates, self._dp_rank, group=get_gloo_group())
        self._same_data_group = None
        self._same_data_ranks = []
        for data_rank in range(self._dp_size):
            ranks = [rank for rank, coordinate in enumerate(coordinates) if coordinate == data_rank]
            group = dist.new_group(ranks=ranks, backend="gloo")
            if data_rank == self._dp_rank:
                self._same_data_group = group
                self._same_data_ranks = ranks

    # ------------------------------------------------------------------
    # Data plane
    # ------------------------------------------------------------------

    def all_consumed(
        self, task_name: str, rollout_id: int, partition_id: str | None = None, *, all_data: bool = False
    ) -> bool:
        """Unanimous drain check over the ranks sharing this DP slot."""
        if partition_id is None:
            partition_id = sft_partition_id(self.args, rollout_id)
        status = run(self.data_system_client.async_check_consumption_status(task_name, partition_id))
        flag = torch.tensor([1 if status else 0], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=get_gloo_group() if all_data else self._same_data_group)
        return bool(flag.item())

    def _fetch_batch_with_agreement(
        self,
        task_name: str,
        partition_id: str,
        data_fields: list[str],
        batch_size: int,
        batch_index: int,
        *,
        all_data: bool = False,
    ) -> dict | None:
        """Fetch one TQ batch after DP-slot ranks agree on empty versus data.

        Ranks use identical ``dp_rank``/``batch_index`` sampling keys, so a re-
        fetch replays the same samples.
        """
        from .data_parallel import fetch_with_agreement

        sampling_config = {"dp_rank": self._dp_rank, "task_name": task_name}
        if task_name == "train" and self._rl_train_packing is not None:
            sampling_config["rl_train_packing"] = self._rl_train_packing
            if "plan" in self._rl_train_packing:
                sampling_config["rl_train_packing"] = dict(self._rl_train_packing, update_id=self._sealed_update)
        agreement_group = get_gloo_group() if all_data else self._same_data_group

        def fetch() -> dict | None:
            rollout_data, batch_meta = get_data_from_transfer_queue(
                self.args,
                self.data_system_client,
                data_fields,
                batch_size,
                partition_id,
                task_name,
                sampling_config,
                batch_index,
                broadcast_pp=False,
                per_rank_fetch=True,
                post_process=self._sft_options.post_process,
                synchronize_per_rank_fetch=False,
            )
            if (
                rollout_data is not None
                and self._use_document_packing
                and (
                    self.turbo.config.relax_performance.uses_global_sft_plan
                    or "rl_train_packing" in sampling_config
                    or (task_name == "sft_train" and getattr(self, "_packing_plan", None) is not None)
                )
            ):
                from relax.utils.data.packed_length_rounds import PLAN_KEY

                try:
                    metadata = batch_meta.get_all_custom_meta()
                    ids = list(batch_meta.global_indexes)
                    if task_name == "sft_train" and getattr(self, "_packing_plan", None) is not None:
                        ids = [m["sealed_id"] for m in metadata]
                    envelope = {"ids": ids, "metadata": metadata}
                except Exception as error:
                    envelope = {"error": str(error)}
                rollout_data[PLAN_KEY] = [envelope]
            return rollout_data

        def readiness(ready: bool, error: str | None) -> tuple[int, int]:
            status = [int(ready), int(not ready and error is None), int(error is not None)]
            tally = torch.tensor(status, dtype=torch.int32, device="cpu")
            dist.all_reduce(tally, op=dist.ReduceOp.SUM, group=agreement_group)
            ready_count, missing_count, failed_count = tally.tolist()
            if failed_count:
                errors = [None] * dist.get_world_size(agreement_group)
                dist.all_gather_object(errors, error, group=agreement_group)
                details = "; ".join(f"group rank {rank}: {message}" for rank, message in enumerate(errors) if message)
                raise RuntimeError(f"Data fetch partition={partition_id} batch_index={batch_index} failed: {details}")
            return ready_count, missing_count

        return fetch_with_agreement(
            fetch,
            readiness,
            attempts=_FETCH_SPLIT_MAX_RETRIES,
            pause=time.sleep,
            context=f"partition={partition_id} batch_index={batch_index}",
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    @manual_gc_training
    def train(self, rollout_id: int, **_: Any) -> None:
        completed = False
        try:
            if self._manual_gc is not None:
                self._manual_gc.start()
            self._train_rollout(rollout_id)
            self._turbo_memory_snapshot.finish_rollout(rollout_id)
            completed = True
        except BaseException as error:
            # DCP's CheckpointException derives directly from BaseException.
            if not isinstance(error, (KeyboardInterrupt, SystemExit)):
                self._turbo_memory_snapshot.on_error(rollout_id, error)
            raise
        finally:
            if not completed or rollout_id + 1 == self.args.num_rollout:
                try:
                    if self._manual_gc is not None:
                        self._manual_gc.close()
                finally:
                    try:
                        self._turbo_memory_snapshot.close()
                    finally:
                        self._turbo_profiler.close()

    def _train_rollout(self, rollout_id: int) -> None:
        if self.args.offload_rollout and self.genrm_manager is not None:
            # Offload is idempotent (MultiEngineManager skips when already
            # offloaded), so this also covers the deferred-reward flow where a
            # userland scorer may have re-onloaded GenRM mid-phase. Broadcast
            # rank 0's outcome instead of a bare barrier: if the RPC raises,
            # the other ranks would otherwise sit in the collective — or march
            # into the training phase — without rank 0; they raise the same
            # error instead.
            offload_error: list[str | None] = [None]
            if dist.get_rank() == 0:
                try:
                    ray.get([manager.offload.remote() for manager in self.genrm_manager])
                except Exception as error:
                    offload_error[0] = f"GenRM offload failed before training: {type(error).__name__}: {error}"
            dist.broadcast_object_list(offload_error, src=0, group=get_gloo_group())
            if offload_error[0] is not None:
                raise RuntimeError(offload_error[0])
        if self.args.debug_train_only:
            logger.info(f"[fsdp_turbo] debug train only: rollout_id={rollout_id}")
            rollout_data = get_debug_data(
                self.args,
                rollout_id,
                self.args.global_batch_size // self._dp_size,
                dp_rank=self._dp_rank,
                rl_packing=self._rl_train_packing,
                dp_size=self._dp_size,
            )
            if self._sft_options.post_process:
                post_process_rollout_data(self.args, rollout_data)
            else:
                # Debug samples bypass the queue's tensor conversion. Keep ragged rows on CPU.
                for key, dtype in (("tokens", torch.long), ("loss_masks", torch.int)):
                    rollout_data[key] = [torch.as_tensor(row, dtype=dtype, device="cpu") for row in rollout_data[key]]
            self._train_actor(rollout_id, rollout_data)
            return

        task_name = sft_task_name(self.args, component="backend")
        partition_id = sft_partition_id(self.args, rollout_id)
        data_fields = build_data_fields(self.args, consumer="actor")
        batch_size = max(self.args.global_batch_size // self._dp_size, 1)

        logger.info(f"[fsdp_turbo] fetching rollout_id={rollout_id} data (task={task_name}, fields={data_fields})")
        fetched: list[dict] = []
        batch_index = 0
        empty_poll_sleep_s = Envs.RELAX_EMPTY_POLL_SLEEP_MS / 1000.0
        sealed = getattr(self, "_packing_plan", None) is not None
        if sealed:
            self._sealed_update = rollout_id
            # TQ's batch_size is a readiness hint. The sampler returns every real row for this rank.
            batch_size = 1
            deadline = time.monotonic() + float(getattr(self.args, "sft_tq_timeout_minutes", 30) or 30) * 60
        while sealed or not self.all_consumed(task_name, rollout_id, partition_id):
            rollout_data = self._fetch_batch_with_agreement(
                task_name, partition_id, data_fields, batch_size, batch_index, all_data=sealed
            )
            if rollout_data is None:
                if sealed:
                    expired = torch.tensor([int(time.monotonic() >= deadline)], dtype=torch.int32)
                    dist.all_reduce(expired, op=dist.ReduceOp.MAX, group=get_gloo_group())
                    if expired.item():
                        raise TimeoutError(f"Timed out waiting for a complete sealed update in {partition_id}")
                if empty_poll_sleep_s > 0:
                    time.sleep(empty_poll_sleep_s)
                continue
            fetched.append(rollout_data)
            if sealed:
                break
            batch_index += 1

        counts = [None] * dist.get_world_size()
        dist.all_gather_object(counts, sum(len(batch["total_lengths"]) for batch in fetched), group=get_gloo_group())
        if any(count == 0 for count in counts) and any(count > 0 for count in counts):
            raise RuntimeError(f"Uneven Turbo data slots cannot enter FSDP training safely: {counts}")
        if not fetched:
            if rollout_id + 1 == self.args.num_rollout:
                collect_manual_gc(self.args, final=True)
            logger.warning(f"[fsdp_turbo] no training data for rollout_id={rollout_id}; skipping step")
            return
        rollout_data = _concat_rollout_batches(fetched) if len(fetched) > 1 else fetched[0]
        self._train_actor(rollout_id, rollout_data)

    def _aligned_microbatches(
        self,
        lengths: list[int],
        max_tokens: int | None,
        *,
        local_batch_size: int | None = None,
        packed_metadata: list[dict] | None = None,
    ) -> list[list[int]]:
        from .data_parallel import align_microbatches

        micro_batch_size = self.args.micro_batch_size if is_sft_mode(self.args) or not max_tokens else None
        # A native scalar NLL cannot recover per-sample means. Split before
        # alignment so no rank rejects a multi-sample batch after the forward pass.
        native_head = self._sft_options.native_nll
        if native_head is not None and self.turbo.training and not self.args.calculate_per_token_loss:
            micro_batch_size = 1
        # KV partners each receive complete rows, then process one sequence shard.
        # Apply the same padded widths and token allowance to both grouping modes.
        multiple = self._sft_options.pad_multiple
        widths = lengths
        microbatch_token_budget = max_tokens
        packing_error = None
        if multiple is not None:
            # Check unpadded rows. Report through the existing count exchange so all ranks stop before forward.
            limit = self.turbo.config.data.max_seq_length
            longest = max(lengths, default=0)
            if longest > limit:
                packing_error = f"Sample length {longest} exceeds data.max_seq_length={limit}"
            widths = [math.ceil(length / multiple) * multiple for length in lengths]
            if max_tokens:
                microbatch_token_budget = max_tokens * self.turbo.config.distributed.kv_allgather_parallel_size
        group = get_gloo_group()
        use_packing = self.turbo.config.relax_performance.use_packing
        sealed = getattr(self, "_packing_plan", None) is not None and local_batch_size is None
        if self._rl_train_packing is not None:
            micro_batch_size = self._rl_train_packing["mbs"]
        if use_packing and (
            sealed or self._rl_train_packing is not None or self.turbo.config.relax_performance.uses_global_sft_plan
        ):
            from relax.utils.data.packed_length_rounds import packed_microbatches, restore_packed_plans

            plans, error = [], None
            try:
                cp = int(self.turbo.config.distributed.ulysses_parallel_size)
                plans = restore_packed_plans(
                    lengths,
                    packed_metadata or [],
                    self._dp_rank,
                    micro_batch_size,
                    max_tokens,
                    cp,
                    indexer_compress_ratio(
                        self.turbo.model.config.text_config, allow_missing=(is_sft_mode(self.args) and cp == 1)
                    ),
                )
                if self._rl_train_packing is not None and len(plans) != 1:
                    raise ValueError("Turbo RL requires one optimizer batch per rollout")
                if sealed:
                    if len(plans) != 1 or "sealed" not in plans[0]:
                        raise ValueError("Missing sealed optimizer update")
                    if self._update_rounds is not None and len(plans[0]["groups"]) != self._update_rounds:
                        raise ValueError("Unexpected number of sealed rounds")
                    if (
                        self._rl_train_packing is not None
                        and plans[0]["global_count"] != self._rl_train_packing["rows"]
                    ):
                        raise ValueError("Incomplete sealed rollout")
                elif local_batch_size is None and any(p["global_count"] != self.args.global_batch_size for p in plans):
                    raise ValueError("Packed plan does not match configured GBS")
            except Exception as exc:
                error = str(exc)
            gathered = [None] * dist.get_world_size(group)
            dist.all_gather_object(gathered, {"plans": plans, "error": error}, group=group)
            if any(p["error"] is not None for p in gathered):
                raise ValueError(f"Invalid packed length-round plan: {[p['error'] for p in gathered]}")
            microbatches = packed_microbatches([p["plans"] for p in gathered], micro_batch_size, self._dp_size)[
                self._rank
            ]
        elif use_packing:
            from relax.utils.data.document_packing import document_packs

            try:
                if not max_tokens:
                    raise ValueError("Document packing requires a positive token budget")
                cp = int(self.turbo.config.distributed.ulysses_parallel_size)
                ratio = indexer_compress_ratio(
                    self.turbo.model.config.text_config, allow_missing=(is_sft_mode(self.args) and cp == 1)
                )
                microbatches = document_packs(lengths, max_tokens, cp, ratio)
            except ValueError as error:
                packing_error = str(error)
                microbatches = []
        elif self.turbo.config.relax_performance.sft_length_sorted_rounds:
            from relax.utils.data.length_sorted_rounds import round_microbatches

            rank_lengths = [None] * dist.get_world_size(group)
            dist.all_gather_object(rank_lengths, widths, group=group)
            microbatches = round_microbatches(
                rank_lengths,
                micro_batch_size,
                local_batch_size or self.args.global_batch_size // self._dp_size,
                microbatch_token_budget,
                rank=dist.get_rank(group) if multiple is not None else None,
            )
        elif multiple is not None:
            # Local KV batches process similar widths together to limit expert wait time.
            order = sorted(range(len(lengths)), key=lengths.__getitem__)
            groups = build_microbatches([widths[i] for i in order], microbatch_token_budget, micro_batch_size)
            microbatches = [[order[i] for i in batch] for batch in groups]
        else:
            microbatches = build_microbatches(lengths, max_tokens, micro_batch_size)
        counts = [None] * dist.get_world_size(group)
        dist.all_gather_object(counts, packing_error or (len(microbatches), len(lengths)), group=group)
        if use_packing or multiple is not None:
            for rank, result in enumerate(counts):
                if isinstance(result, str):
                    operation = "Document packing" if use_packing else "SFT batching"
                    raise ValueError(f"{operation} failed on rank {rank}: {result}")
        aligned = align_microbatches(microbatches, counts)
        if self.turbo.config.relax_performance.sft_length_sorted_rounds:
            logger.info(
                "[sft_length_rounds] rank=%s data_rank=%s document_lengths=%s groups=%s",
                self._rank,
                self._dp_rank,
                lengths,
                aligned,
            )
        if use_packing or self.turbo.config.relax_performance.sft_length_sorted_rounds:
            plan = (tuple(lengths), tuple(tuple(batch) for batch in aligned))
            plans = [None] * len(self._same_data_ranks)
            dist.all_gather_object(plans, plan, group=self._same_data_group)
            mismatch = torch.tensor([int(any(other != plan for other in plans))], dtype=torch.int32)
            dist.all_reduce(mismatch, op=dist.ReduceOp.MAX, group=group)
            if mismatch.item():
                raise ValueError("Microbatch plans differ between ranks sharing a CP/TP data slot")
        if use_packing:
            logger.info(
                f"[doc_packing] rank={self._rank} samples={len(lengths)} microbatches={len(aligned)} "
                f"packed_microbatches={sum(len(batch) > 1 for batch in aligned)} groups={aligned} "
                f"document_lengths={lengths}"
            )
        return aligned

    def _mean_data_count(self, local_count: float, device: torch.device) -> float:
        """Use a global count / data_size to offset FSDP gradient averaging."""
        count = torch.tensor(float(local_count), dtype=torch.float32, device=device)
        dist.all_reduce(count, group=self.parallel_state.get_group("data"))
        return float(count.item()) / self._dp_size

    def _validate_visual_microbatches(self, rollout_data: dict, microbatches: list[list[int]]) -> None:
        if not (self._has_trainable_visual or self._sft_options.requires_visual_alignment):
            return
        inputs = rollout_data.get("multimodal_train_inputs") or []
        schedule = [
            tuple(
                any(inputs[index] is not None and inputs[index].get(key) is not None for index in batch)
                if inputs
                else False
                for key in ("pixel_values", "pixel_values_videos")
            )
            for batch in microbatches
        ]
        group = get_gloo_group()
        schedules = [None] * dist.get_world_size(group=group)
        dist.all_gather_object(schedules, schedule, group=group)
        if any(other != schedule for other in schedules):
            raise ValueError("fsdp_turbo requires matching visual forward participation across ranks per microbatch")

    def _train_actor(self, rollout_id: int, rollout_data: dict) -> None:
        self.wake_up()
        # Close stale half-open intervals before starting full-step train so a prior exception cannot
        # leave timer state that masks the next error.
        if "train" in Timer().start_time:
            Timer().end("train")
        if "train_wait" in Timer().start_time:
            Timer().end("train_wait")
        Timer().start("train")
        # A failed step bypasses the perf logger's read-and-reset, so its
        # completed log_probs interval and actor_train segment survive into
        # this step; drop the stale accumulations (reset keeps every other
        # timer) so a recompute-less step does not report the failed step's
        # recompute or train segment as its own. No-op after a clean step:
        # the perf logger already cleared them. The actor_train reset runs
        # before the half-open guard below: a step that failed inside the
        # recompute already closed its first segment into the accumulator.
        Timer().reset("log_probs")
        Timer().reset("actor_train")

        # actor_train covers only fwd/bwd/optimizer, excluding checkpoint, weight sync, and eval;
        # close it before the perf logger snapshots and resets timers.
        if "actor_train" in Timer().start_time:
            Timer().end("actor_train")
        Timer().start("actor_train")
        self._turbo_profiler.start_step()
        self._turbo_memory_snapshot.start_step(rollout_id)
        collect_manual_gc(self.args)

        device = make_current_torch_device()
        from relax.utils.data.packed_length_rounds import PLAN_KEY

        max_tokens = self.args.max_tokens_per_gpu
        microbatches = self._aligned_microbatches(
            rollout_data["total_lengths"], max_tokens, packed_metadata=rollout_data.get(PLAN_KEY)
        )
        # Token counts for the perf logger (perf/actor_train_tokens, tok_per_s).
        Timer().seq_lens = [int(length) for length in rollout_data["total_lengths"]]

        mean_step_samples = self._mean_data_count(len(rollout_data["total_lengths"]), device)
        if (
            not is_sft_mode(self.args)
            and getattr(self, "_packing_plan", None) is None
            and round(mean_step_samples * self._dp_size) > self.args.global_batch_size
        ):
            raise ValueError("fsdp_turbo RL supports only one global optimizer batch per rollout")
        skip_optimizer_step = False
        if is_sft_mode(self.args):
            metrics, skip_optimizer_step = self._train_sft(
                rollout_id, rollout_data, microbatches, device, mean_step_samples
            )
        else:
            mean_tokens = self._mean_data_count(sum(float(mask.sum()) for mask in rollout_data["loss_masks"]), device)
            skip_optimizer_step = mean_tokens <= 0
            metrics = (
                {}
                if skip_optimizer_step
                else self._train_rl(rollout_id, rollout_data, microbatches, device, mean_step_samples, mean_tokens)
            )

        if skip_optimizer_step:
            # Clear stale gradients and leave optimizer and LR state untouched.
            self.optimizer.zero_grad()
            metrics["grad_norm"] = 0.0
            metrics["optimizer_step_skipped"] = 1.0
        else:
            from fsdp_turbo.training.clip_grads import clip_grad_norm

            clip_options = {}
            if self._sft_options.configured_swap:
                clip_options["keep_on_device"] = self.turbo.config.optimizer.clip_grad_keep_on_device
            grad_norm = clip_grad_norm(
                self.turbo,
                max_norm=self.turbo.config.optimizer.clip_grad or None,
                norm_type=self.turbo.config.optimizer.clip_grad_norm_type,
                group=None,
                **clip_options,
            )
            grad_norm_value = float(grad_norm) if grad_norm is not None else 0.0
            finite = torch.tensor([int(math.isfinite(grad_norm_value))], dtype=torch.int32)
            dist.all_reduce(finite, op=dist.ReduceOp.MIN, group=get_gloo_group())
            if bool(finite.item()):
                self.optimizer.step()
                if self.lr_scheduler is not None:
                    self.lr_scheduler.step()
            else:
                logger.warning(f"[fsdp_turbo] rollout={rollout_id}: non-finite gradient; skipping optimizer and LR")
            self.optimizer.zero_grad()
            metrics["grad_norm"] = grad_norm_value
            metrics["optimizer_step_skipped"] = float(not bool(finite.item()))
        turbo = getattr(self, "turbo", None)
        on_step_end = getattr(turbo, "on_step_end", None)
        if callable(on_step_end):
            on_step_end()
        elif (swap_manager := getattr(turbo, "swap_manager", None)) is not None:
            swap_manager.step_end()
        metrics["lr"] = float(self.optimizer.param_groups[0]["lr"])
        if getattr(self, "_packing_plan", None) is not None and metrics["optimizer_step_skipped"]:
            raise RuntimeError("Optimizer skipped a sealed update; refusing to acknowledge or checkpoint it")

        # Include the final collection in the last training step's throughput.
        is_train_done = rollout_id + 1 == self.args.num_rollout
        if is_train_done:
            collect_manual_gc(self.args, final=True)

        # Exclude checkpoint, weight sync, and eval from actor_train.
        actor_train_sec = Timer().end("actor_train")
        self._reconcile_log_probs_device_span(rollout_id, actor_train_sec)

        self._turbo_profiler.finish_step(last_step=is_train_done)

        # Token-mean SFT loss has already been reduced across unique data ranks.
        is_primary = (not dist.is_initialized()) or dist.get_rank() == 0
        if is_primary:
            from relax.utils import tracking_utils

            log_dict = {f"train/{key}": value for key, value in metrics.items()}
            log_dict["train/global_batch_size"] = float(mean_step_samples * self._dp_size)
            if getattr(self, "_packing_plan", None) is not None:
                log_dict["train/packing_documents"] = float(mean_step_samples * self._dp_size)
                log_dict["train/packing_packs"] = len(microbatches) * self._dp_size
                if is_sft_mode(self.args):
                    log_dict["train/global_batch_size"] = self.args.global_batch_size
            for param_group_id, param_group in enumerate(self.optimizer.param_groups):
                log_dict[f"train/lr-pg_{param_group_id}"] = float(param_group["lr"])
            log_dict["train/step"] = rollout_id
            num_per_epoch = getattr(self.args, "num_rollout_per_epoch", None)
            if num_per_epoch:
                log_dict["train/cur_epoch"] = (rollout_id + 1) / num_per_epoch
            tracking_utils.log(self.args, log_dict, step_key="train/step")
            logger.info(f"step {rollout_id}: {log_dict}")

        if should_save_checkpoint(self.args, rollout_id + 1):
            self.save_model(rollout_id, force_sync=is_train_done)

        if self.rollout_manager is not None and not self.args.debug_train_only:
            with timer("update_weights"):
                self.update_weights()

        # Keep synchronous checkpoint and weight-sync OOMs inside the snapshot window.
        self._turbo_memory_snapshot.finish_step(rollout_id)
        evaluation_step = evaluation_step_for_rollout(self.args, rollout_id)
        if is_sft_mode(self.args) and should_run_sft_eval(self.args, evaluation_step):
            with manual_gc_eval(self.args):
                self._run_sft_eval(rollout_id, evaluation_step)
        if not is_sft_mode(self.args):
            self._run_step_evaluation(rollout_id)

        if self._manual_gc is not None:
            self._manual_gc.step(rollout_id + 1)

        # Close full-step train before the perf logger resets timers, then reopen train_wait.
        Timer().end("train")
        Timer().start("train_wait")

        self._log_rollout_and_perf(rollout_id, rollout_data, is_primary)
        # Rank 0 waits for the final eval only after every rank finished the
        # perf collectives above: the final generation can outlive
        # --distributed-timeout-minutes, and the other ranks must not block
        # in the Gloo gather while it runs.
        self._await_final_evaluation(rollout_id)

    def _reconcile_log_probs_device_span(self, rollout_id: int, actor_train_sec: float) -> None:
        """Move async device time the wall-clock log_probs timer missed.

        The recompute forward keeps executing on the device after the
        wall-clock interval closed; the pending tail is drained by the first
        sync inside the restarted actor_train interval (consistency all-reduce,
        float(grad_norm)), which inflates actor_train and deflates
        log_probs_time. Device events around the recompute measure the true
        span; the overflow beyond the host interval is moved back, capped at
        what the closed actor_train interval can give up. This runs without a
        hot-path sync: end_event.synchronize() returns immediately here because
        actor_train already closed after the step's own sync points.
        """
        span = self._log_probs_device_span
        self._log_probs_device_span = None
        if span is None:
            return
        span_rollout_id, start_event, end_event, host_sec = span
        if span_rollout_id != rollout_id:
            # A span left over from a failed step (worker reuse after the
            # external Actor.train already reported success=False) must not
            # be reconciled against this step's actor_train interval.
            return
        end_event.synchronize()
        device_sec = start_event.elapsed_time(end_event) / 1000.0
        overflow = min(max(0.0, device_sec - host_sec), actor_train_sec)
        if overflow <= 0.0:
            return
        Timer().add("log_probs", overflow)
        Timer().add("actor_train", -overflow)

    def _prefetch_optimizer_states(self, module, grad_output) -> None:
        window = self._prefetch_window
        if window is None:
            return
        self._prefetch_window = None
        self.optimizer.prefetch_states_to_device()
        if self._rank == 0:
            step, index, total = window
            logger.info(f"AdamWSwap backward prefetch rollout={step} microbatch={index}/{total}")

    def _backward_microbatch(self, loss, rollout_id: int, mb_idx: int, total: int) -> None:
        if self._prefetch_module is None or mb_idx + 1 != total:
            loss.backward()
            return
        self._prefetch_window = (rollout_id, mb_idx + 1, total)
        try:
            loss.backward()
        finally:
            self._prefetch_window = None

    def _train_sft(
        self,
        rollout_id: int,
        rollout_data: dict,
        microbatches: list[list[int]],
        device: torch.device,
        mean_step_samples: float,
    ) -> tuple[dict[str, float], bool]:
        """Accumulate SFT gradients and metrics for one optimizer batch."""
        metrics: dict[str, float] = defaultdict(float)
        skip_optimizer_step = False
        # Masked next-token NLL; loss_masks mark supervised tokens
        # (response_lengths == total_lengths on the SFT data plane).
        num_local_samples = mean_step_samples
        # Optionally match Megatron's token-mean NLL instead of the sample-mean default.
        per_token_loss = bool(self.args.calculate_per_token_loss)
        step_token_count = sft_step_supervised_tokens(rollout_data) if per_token_loss else None
        if per_token_loss:
            # Average complete step counts over the actual data group. Its size already
            # excludes CP replicas; dp * fsdp includes them and would shrink the denominator
            # by CP-size. The CP loss's backward compensation remains separate and unchanged.
            data_group = self.parallel_state.get_group("data")
            data_size = dist.get_world_size(group=data_group)
            if data_size < 1:
                raise RuntimeError(f"SFT token normalization requires membership in the data group, got {data_size}")
            if data_size > 1:
                token_t = torch.tensor(float(step_token_count), dtype=torch.float32, device=device)
                dist.all_reduce(token_t, op=dist.ReduceOp.SUM, group=data_group)
                step_token_count = float(token_t.item()) / data_size
            if (step_token_count or 0) <= 0:
                # A global zero-token step skips optimizer and LR updates;
                # sample-mean mode retains its zero-grad step behavior.
                logger.warning(
                    f"[fsdp_turbo] rollout={rollout_id}: zero supervised tokens in the whole "
                    "step; skipping fwd/bwd and optimizer + LR updates"
                )
                skip_optimizer_step = True
                metrics["loss"] = 0.0
        if not skip_optimizer_step:
            self._validate_visual_microbatches(rollout_data, microbatches)
        for mb_idx, microbatch in enumerate(microbatches):
            if skip_optimizer_step:
                break
            loss, micro_metrics = sft_microbatch_loss(
                self.turbo,
                rollout_data,
                microbatch,
                device,
                num_local_samples,
                self._mtp_loss_scaling,
                per_token_loss=per_token_loss,
                step_token_count=step_token_count,
            )
            self._backward_microbatch(loss, rollout_id, mb_idx, len(microbatches))
            del loss
            for key, value in micro_metrics.items():
                if key in ("nll_sum", "token_count", "mtp_numerator", "mtp_denominator"):
                    # Preserve raw sums for the exact step token-mean below.
                    metrics[key] += value
                else:
                    metrics[key] += value * len(microbatch) / num_local_samples
        if per_token_loss and not skip_optimizer_step:
            totals = torch.tensor(
                [metrics.pop("nll_sum", 0.0), metrics.pop("token_count", 0.0)],
                dtype=torch.float32,
                device=device,
            )
            dist.all_reduce(totals, group=self.parallel_state.get_group("data"))
            metrics["loss"] = float((totals[0] / totals[1].clamp(min=1)).item())
        elif not per_token_loss:
            loss_metric = torch.tensor(metrics["loss"], dtype=torch.float32, device=device)
            dist.all_reduce(loss_metric, group=self.parallel_state.get_group("data"))
            metrics["loss"] = float(loss_metric.item()) / self._dp_size
        if self._mtp_loss_scaling:
            mtp_stats = torch.tensor(
                [metrics.pop("mtp_numerator", 0.0), metrics.pop("mtp_denominator", 0.0)],
                dtype=torch.float32,
                device=device,
            )
            dist.all_reduce(mtp_stats, group=self.parallel_state.get_group("data"))
            metrics["mtp_loss"] = float((mtp_stats[0] / mtp_stats[1].clamp(min=1)).item())

        return metrics, skip_optimizer_step

    def _train_rl(
        self,
        rollout_id: int,
        rollout_data: dict,
        microbatches: list[list[int]],
        device: torch.device,
        mean_step_samples: float,
        mean_step_tokens: float,
    ) -> dict[str, float]:
        """Accumulate GRPO gradients and metrics for one optimizer batch."""
        metrics: dict[str, float] = defaultdict(float)
        report_mtp = self._rl_train_packing is not None and self._mtp_loss_scaling
        if report_mtp:
            # Keep the reduction order identical even for empty responses.
            metrics.update(mtp_numerator=0.0, mtp_denominator=0.0)
        if self._routing_replay is not None:
            self._routing_replay.clear()
        # Without vision balancing the packed visual forward skips text-only
        # ranks; with a trainable visual tower that desynchronizes the FSDP
        # collectives and hangs. Vision balancing redistributes the vision
        # frames so every rank participates (SFT parity: _train_sft validates
        # unconditionally).
        if not self.turbo.config.relax_performance.vision_load_balance:
            self._validate_visual_microbatches(rollout_data, microbatches)
        from relax.algorithms import get_algorithm

        token_global = get_algorithm(self.args.advantage_estimator).advantage_normalization == "token_global"
        # Recompute old-policy log-probs unless rollout log-probs are trusted.
        # Mismatch metrics need both sides on hand before the microbatch loop to
        # center the Pearson accumulators on the data-group means.
        if not self.args.use_rollout_logprobs or self.args.get_mismatch_metrics:
            logger.info(
                f"[fsdp_turbo] rollout={rollout_id}: recomputing old log-probs ({len(microbatches)} microbatches)"
            )
            # The recompute is forward-only inference, not training: split it out of
            # actor_train into its own "log_probs" interval (Megatron parity) so
            # perf/actor_train_tflops/mfu stay compute-only; the full-step "train"
            # window still covers it, so perf/step_time is unchanged. The forward
            # is enqueued asynchronously, so the wall-clock interval stops at
            # enqueue while the tail still executes on the device; device events
            # measure the true span and the overflow is moved back from
            # actor_train once it closes (_reconcile_log_probs_device_span).
            Timer().end("actor_train")
            start_event = _device_timing_event(device)
            if start_event is not None:
                start_event.record()
            host_started = time.time()
            with timer("log_probs"):
                rollout_data["log_probs"] = compute_rollout_log_probs(
                    self.turbo,
                    rollout_data,
                    microbatches,
                    device,
                    temperature=self.args.rollout_temperature,
                    routing_replay=self._routing_replay,
                    rollout_id=rollout_id,
                )
            host_sec = time.time() - host_started
            end_event = _device_timing_event(device)
            if end_event is not None:
                end_event.record()
            self._log_probs_device_span = (
                None if start_event is None else (rollout_id, start_event, end_event, host_sec)
            )
            Timer().start("actor_train")
            logger.info(f"[fsdp_turbo] rollout={rollout_id}: old log-probs done")

        consistency_shifts = None
        if self.args.get_mismatch_metrics:
            consistency_shifts = consistency_reference_stats(
                rollout_data, device, self.parallel_state.get_group("data")
            )

        # KL is zero because this backend requires kl_coef == 0.
        kl = [
            torch.zeros(int(length), dtype=torch.float32, device=device) for length in rollout_data["response_lengths"]
        ]
        advantages, returns = compute_advantages_and_returns(
            self.args,
            rewards=rollout_data["rewards"],
            kl=kl,
            loss_masks=rollout_data["loss_masks"],
            response_lengths=rollout_data["response_lengths"],
            total_lengths=rollout_data["total_lengths"],
        )
        rollout_data["advantages"] = advantages
        rollout_data["returns"] = returns

        # RELAX_PROFILE_MB=N profiles the first N GRPO microbatches on the primary rank.
        profile_mb_count = 0
        if not self._turbo_profiler.enabled:
            profile_mb_count = int(os.environ.get("RELAX_PROFILE_MB", "0") or 0)
        profile_is_primary = (not dist.is_initialized()) or dist.get_rank() == 0
        log_micro_metrics = os.environ.get("RELAX_LOG_MICRO_METRICS", "1") == "1"
        for mb_idx, microbatch in enumerate(microbatches):
            use_prof = profile_mb_count and mb_idx < profile_mb_count and profile_is_primary
            if use_prof:
                from torch_npu import profiler

                # Level0 avoids the default Level1's per-aten-op events and oversized traces.
                experimental_config = profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level0)
                prof = profiler.profile(
                    activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                    experimental_config=experimental_config,
                )
                prof.__enter__()
            loss, micro_metrics = grpo_microbatch_loss(
                self.turbo,
                self.args,
                rollout_data,
                microbatch,
                device,
                step_sample_count=mean_step_samples,
                step_token_count=mean_step_tokens,
                mtp_loss_scaling=self._mtp_loss_scaling if self._rl_train_packing is not None else None,
                routing_replay=self._routing_replay,
                rollout_id=rollout_id,
                consistency_shifts=consistency_shifts,
            )
            self._backward_microbatch(loss, rollout_id, mb_idx, len(microbatches))
            if self._routing_replay is not None:
                # Replay rows must stay installed through backward so Turbo's
                # activation recomputation sees the same expert ids.
                self._routing_replay.clear()
            if use_prof:
                prof.__exit__(None, None, None)
                trace_path = f"/tmp/relax_npu_prof_rollout{rollout_id}_mb{mb_idx}.json"
                prof.export_chrome_trace(trace_path)
                try:
                    summary = _summarize_chrome_trace(trace_path)
                    logger.info(f"[fsdp_turbo] NPU kernel top summary (rollout={rollout_id} mb={mb_idx}):\n{summary}")
                except Exception as e:  # summary is best-effort
                    logger.warning(f"[fsdp_turbo] kernel summary unavailable: {e}")
                try:
                    import gzip
                    import shutil

                    with open(trace_path, "rb") as f_in, gzip.open(trace_path + ".gz", "wb") as f_out:
                        shutil.copyfileobj(f_in, f_out)
                    os.remove(trace_path)
                    trace_path += ".gz"
                except Exception as e:  # compression is best-effort
                    logger.warning(f"[fsdp_turbo] trace gzip failed, kept raw json: {e}")
                logger.info(f"[fsdp_turbo] NPU op-level profile exported to {trace_path}")
            if log_micro_metrics and profile_is_primary:
                logger.info(
                    "[fsdp_turbo] micro rollout=%s mb=%d metrics=%s",
                    rollout_id,
                    mb_idx,
                    {key: float(value) for key, value in micro_metrics.items()},
                )
            for key, value in micro_metrics.items():
                if key.endswith(("_abs_max", "_abs_p99")):
                    current = metrics.get(key)
                    metrics[key] = value if current is None else max(current, value)
                elif key == "train_rollout_prob_count" or key.startswith(
                    (
                        "train_rollout_prob_sum_",
                        "train_rollout_logprob_sum_",
                        "train_rollout_prob_abs_sum_",
                        "train_rollout_logprob_abs_sum_",
                        "train_rollout_bucket_count_",
                    )
                ):
                    # Centered sums/counts feed Pearson and bucket ratios; keep
                    # them unscaled so the ratio and the n >= 2 check stay valid.
                    metrics[key] += value
                else:
                    if key in ("pg_loss", "mtp_numerator", "mtp_denominator") or (
                        key == "entropy_loss" and (token_global or self.args.calculate_per_token_loss)
                    ):
                        # Per-token aggregates already carry their share of the
                        # global token count; sample-mean metrics are weighted
                        # by this microbatch's sample share instead.
                        weight = 1.0
                    else:
                        weight = len(microbatch) / mean_step_samples
                    metrics[key] += value * weight
        # Global max keys and the max-over-microbatches p99 keys use MAX; the
        # rest are sums scaled by metric_scale and averaged over the data group.
        max_keys = [key for key in metrics if key.endswith(("_abs_max", "_abs_p99"))]
        sum_keys = [key for key in metrics if key not in max_keys]
        if sum_keys:
            reduced = torch.tensor([metrics[key] for key in sum_keys], dtype=torch.float32, device=device)
            dist.all_reduce(reduced, group=self.parallel_state.get_group("data"))
            for key, value in zip(sum_keys, reduced.tolist()):
                metrics[key] = value / self._dp_size
        if max_keys:
            reduced_max = torch.tensor([metrics[key] for key in max_keys], dtype=torch.float32, device=device)
            dist.all_reduce(
                reduced_max,
                op=dist.ReduceOp.MAX,
                group=self.parallel_state.get_group("data"),
            )
            for key, value in zip(max_keys, reduced_max.tolist()):
                metrics[key] = value
        if report_mtp:
            # Both sums share the same DP divisor, which cancels in the ratio.
            numerator = metrics.pop("mtp_numerator")
            denominator = metrics.pop("mtp_denominator")
            metrics["mtp_loss"] = numerator / denominator if denominator > 0 else 0.0
        finalize_consistency_metrics(metrics)
        metrics.update(self._advantage_return_metrics(rollout_data, advantages, returns, device))

        return metrics

    def _advantage_return_metrics(
        self,
        rollout_data: dict,
        advantages: list[torch.Tensor],
        returns: list[torch.Tensor],
        device: torch.device,
    ) -> dict[str, float]:
        """Masked advantage/return/reward statistics for the step log.

        Reduces over the data group so the printed values describe the whole
        optimizer batch instead of this rank's shard.
        """
        masks = rollout_data.get("loss_masks") or []
        group = self.parallel_state.get_group("data")

        def _masked_cat(values: list[torch.Tensor]) -> torch.Tensor | None:
            parts = []
            for index, value in enumerate(values):
                value = value.detach().float().reshape(-1)
                if index < len(masks):
                    mask = masks[index].to(device=value.device, dtype=torch.bool).reshape(-1)
                    if mask.numel() == value.numel():
                        # An all-zero mask contributes an empty slice, not the
                        # full sample: padded/aborted samples must not inflate
                        # count or change mean/zero_frac.
                        parts.append(value[mask])
                        continue
                parts.append(value)
            return torch.cat(parts) if parts else None

        def _stats(name: str, values: torch.Tensor | None) -> dict[str, float]:
            # Every data-group rank must enter both collectives, including ranks
            # whose local shard has no supervised token: an early return here
            # would leave the others waiting in all_reduce.
            has_values = values is not None and values.numel() > 0
            if has_values:
                values = values.to(device=device)
                total = torch.stack(
                    [
                        torch.tensor(float(values.numel()), dtype=torch.float32, device=device),
                        values.sum(),
                        (values * values).sum(),
                        (values > 0).sum().to(dtype=torch.float32),
                        (values == 0).sum().to(dtype=torch.float32),
                    ]
                )
                extremes = torch.tensor([values.max(), -values.min()], dtype=torch.float32, device=device)
            else:
                total = torch.zeros(5, dtype=torch.float32, device=device)
                extremes = torch.full((2,), float("-inf"), dtype=torch.float32, device=device)
            dist.all_reduce(total, group=group)
            dist.all_reduce(extremes, op=dist.ReduceOp.MAX, group=group)
            if float(total[0].item()) <= 0.0:
                return {}
            count = total[0].clamp(min=1.0)
            mean = total[1] / count
            variance = (total[2] / count - mean * mean).clamp(min=0.0)
            return {
                f"{name}/count": float(count.item()),
                f"{name}/mean": float(mean.item()),
                f"{name}/std": float(variance.sqrt().item()),
                f"{name}/max": float(extremes[0].item()),
                f"{name}/min": float(-extremes[1].item()),
                f"{name}/positive_frac": float((total[3] / count).item()),
                f"{name}/zero_frac": float((total[4] / count).item()),
            }

        metrics: dict[str, float] = {}
        metrics.update(_stats("advantages", _masked_cat(advantages)))
        metrics.update(_stats("returns", _masked_cat(returns)))

        reward_values = []
        for reward in rollout_data.get("rewards") or []:
            if isinstance(reward, torch.Tensor):
                reward = reward.detach().float().reshape(-1)
                if reward.numel():
                    reward_values.append(float(reward.mean().item()))
            else:
                reward_values.append(float(reward))
        reward_tensor = torch.tensor(reward_values, dtype=torch.float32, device=device) if reward_values else None
        metrics.update(_stats("rewards", reward_tensor))
        return metrics

    def _log_rollout_and_perf(self, rollout_id: int, rollout_data: dict, is_primary: bool) -> None:
        """Log rollout statistics and performance timing.

        Gather unique data-rank sample lengths for global throughput. Every
        rank resets timers; only the primary rank emits logs.
        """
        from relax.utils import tracking_utils
        from relax.utils.metrics.metric_utils import compute_rollout_step
        from relax.utils.training.train_metric_utils import log_perf_data_raw

        # Shared per-batch metadata gather (Megatron parity): supervised-token
        # counts stack and move to the host in one transfer, and the modality
        # stats land on the same Timer fields. Only TP/CP partners replay
        # identical shards, so each same-data group's leader contributes
        # while every rank joins the single Gloo gather.
        record_batch_perf_metadata(
            rollout_data,
            get_gloo_group(),
            include_response_lens=True,
            unique_data=dist.get_rank() == self._same_data_ranks[0],
        )
        total_lengths = Timer().seq_lens
        if total_lengths and is_primary:
            rollout_log = {
                "total_lengths/max": float(max(total_lengths)),
                "total_lengths/min": float(min(total_lengths)),
                "total_lengths/mean": sum(total_lengths) / len(total_lengths),
            }
            prefixed = {f"rollout/{key}": value for key, value in rollout_log.items()}
            prefixed["rollout/step"] = compute_rollout_step(self.args, rollout_id)
            tracking_utils.log(self.args, prefixed, step_key="rollout/step")
            logger.info(f"rollout {rollout_id}: {rollout_log}")

        log_perf_data_raw(
            rollout_id=rollout_id,
            args=self.args,
            is_primary_rank=is_primary,
            flops_counter=self.flops_counter,
            world_size=dist.get_world_size() if dist.is_initialized() else 1,
        )
        if is_primary:
            # One flush after the perf log covers both the train and perf
            # scalars for this step. The shared perf helper must not flush:
            # Megatron/FSDP own their step-end reporting lifecycle.
            with timer("metrics_flush"):
                tracking_utils.flush_metrics(self.args, rollout_id)

    # ------------------------------------------------------------------
    # SFT eval (PPL over the producer's eval chunks)
    # ------------------------------------------------------------------

    def _wait_for_sft_eval_partition(self, pattern: re.Pattern, *, timeout_seconds: float | None = None) -> str:
        if timeout_seconds is None:
            timeout_seconds = float(getattr(self.args, "sft_eval_chunk_drain_timeout_sec", 600.0))
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("SFT eval partition timeout must be finite and positive")

        async def query_partitions() -> list[str] | None:
            try:
                return await self.data_system_client.async_get_partition_list()
            except TimeoutError as exc:
                raise RuntimeError(f"TransferQueue partition query timed out: {exc}") from exc

        deadline = time.monotonic() + timeout_seconds
        while True:
            result = [None, None]
            if dist.get_rank() == 0:
                try:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError
                    partitions = run(asyncio.wait_for(query_partitions(), timeout=remaining)) or []
                    result[0] = next((partition for partition in partitions if pattern.fullmatch(partition)), None)
                    if result[0] is None and time.monotonic() >= deadline:
                        raise TimeoutError
                except TimeoutError:
                    result[1] = f"SFT eval partition {pattern.pattern} was not published within {timeout_seconds}s"
                except Exception as exc:
                    result[1] = f"SFT eval partition lookup failed: {exc}"
            dist.broadcast_object_list(result, src=0, group=get_gloo_group())
            if result[1] is not None:
                raise RuntimeError(result[1])
            if result[0] is not None:
                return result[0]
            time.sleep(min(1, max(0, deadline - time.monotonic())))

    def _run_sft_eval(self, rollout_id: int, evaluation_step: int) -> None:
        """Consume SFT eval chunks and log PPL.

        All-reduce sufficient statistics over Gloo, then divide out TP/CP
        duplicate fetches so supervised tokens are counted once.
        """
        from relax.engine.sft.eval.ppl import compute_ppl_metrics

        args = self.args
        task_name = "sft_eval"
        data_fields = ["tokens", "loss_masks", "total_lengths", "response_lengths"]
        if args.multimodal_keys is not None:
            data_fields.append("multimodal_train_inputs")
        batch_size = max(args.global_batch_size // self._dp_size, 1)
        device = make_current_torch_device()

        # The producer waits for partition removal, not consumption; clear training partitions here
        # because the Actor component would otherwise clear them only after train() returns.
        if dist.get_rank() == 0:
            for partition_id in sft_partition_ids(args, rollout_id):
                run(self.data_system_client.async_clear_partition(partition_id=partition_id))
        dist.barrier(group=get_gloo_group())

        pattern = re.compile(rf"^sft_eval_{evaluation_step}_n(\d+)_\d+$")
        first_partition = self._wait_for_sft_eval_partition(
            pattern, timeout_seconds=float(args.sft_tq_timeout_minutes) * 60
        )
        n_chunks = int(pattern.fullmatch(first_partition).group(1))

        max_tokens = args.max_tokens_per_gpu
        local_neg_log_prob = 0.0
        local_num_tokens = 0
        self.turbo.eval()
        try:
            for chunk_idx in range(n_chunks):
                partition_id = f"sft_eval_{evaluation_step}_n{n_chunks}_{chunk_idx}"
                self._wait_for_sft_eval_partition(re.compile(re.escape(partition_id)))
                batch_index = 0
                deadline = time.monotonic() + float(getattr(args, "sft_eval_chunk_drain_timeout_sec", 600.0))
                while not self.all_consumed(task_name, evaluation_step, partition_id=partition_id, all_data=True):
                    expired = [time.monotonic() >= deadline if dist.get_rank() == 0 else None]
                    dist.broadcast_object_list(expired, src=0, group=get_gloo_group())
                    if expired[0]:
                        raise RuntimeError(f"SFT eval consumption timed out: {partition_id}")
                    eval_data = self._fetch_batch_with_agreement(
                        task_name, partition_id, data_fields, batch_size, batch_index, all_data=True
                    )
                    if eval_data is None:
                        time.sleep(0.25)
                        continue
                    batch_index += 1
                    from relax.utils.data.packed_length_rounds import PLAN_KEY

                    microbatches = self._aligned_microbatches(
                        eval_data["total_lengths"],
                        max_tokens,
                        local_batch_size=batch_size,
                        packed_metadata=eval_data.get(PLAN_KEY),
                    )
                    self._validate_visual_microbatches(eval_data, microbatches)
                    for microbatch in microbatches:
                        nll, count = sft_microbatch_nll_stats(self.turbo, eval_data, microbatch, device)
                        local_neg_log_prob += nll
                        local_num_tokens += count
                # TQ does not auto-clean consumed partitions; free this chunk for the producer.
                dist.barrier(group=get_gloo_group())
                if dist.get_rank() == 0:
                    run(self.data_system_client.async_clear_partition(partition_id=partition_id))
        finally:
            self._set_train_mode()

        # gloo all_reduce requires CPU tensors (mirrors all_consumed above).
        stats = torch.tensor([local_neg_log_prob, float(local_num_tokens)], dtype=torch.float64)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=get_gloo_group())
        # Only TP/CP ranks replay identical data; FSDP samples are distinct.
        stats /= len(self._same_data_ranks)
        metrics = compute_ppl_metrics(float(stats[0].item()), int(stats[1].item()))
        logger.info(f"[fsdp_turbo] SFT eval @ step={evaluation_step}: {metrics}")

    # ------------------------------------------------------------------
    # RL generative eval (triggered on the Rollout side via /evaluate)
    # ------------------------------------------------------------------

    def _run_step_evaluation(self, rollout_id: int) -> None:
        """Trigger the RolloutManager's held-out eval pass (rank 0, best-
        effort).

        Mirrors ``backends/fsdp/actor.py::_run_step_evaluation`` for the RL
        path: the actor only pokes ``GET /evaluate``; the rollout side decides
        whether this step is an eval step (``--eval-interval`` /
        ``--eval-prompt-data``). The endpoint only queues the pass — real
        generation runs in the background — so the request carries a short
        HTTP timeout. Failures are logged, never fatal; the final-step
        completion wait lives in ``_await_final_evaluation`` and runs after
        the perf collectives.
        """
        if (not dist.is_initialized()) or dist.get_rank() != 0:
            return
        if self.rollout_manager is None:
            return
        if self.args.eval_interval is None:
            return
        try:
            import requests

            from relax.utils.utils import get_serve_url

            rollout_serve_url = get_serve_url("rollout")
            # The endpoint only schedules the pass (generation runs in the
            # background), so a short HTTP timeout is enough.
            response = requests.get(f"{rollout_serve_url}/evaluate", params={"train_step": rollout_id}, timeout=60)
            response.raise_for_status()
            payload = response.json()
            if payload.get("status") == "error":
                # Scheduling failed: the endpoint reports application-level
                # errors in a HTTP-200 body.
                raise RuntimeError(payload.get("message") or payload)
        except Exception as e:
            logger.warning(f"[train {rollout_id}] post-train evaluation failed: {e}")

    def _await_final_evaluation(self, rollout_id: int) -> None:
        """Keep the final eval alive after the last training collectives.

        Runs after ``_log_rollout_and_perf`` so every rank has finished the
        perf gather: the final generation can outlive ``--distributed-timeout-
        minutes``, and the other ranks must not block in the Gloo collective
        while rank 0 polls for completion. Only rank 0 waits, and only when it
        scheduled eval passes at all.
        """
        if (not dist.is_initialized()) or dist.get_rank() != 0:
            return
        if self.rollout_manager is None or self.args.eval_interval is None:
            return
        if rollout_id + 1 < self.args.num_rollout:
            return
        try:
            from relax.utils.utils import get_serve_url

            self._wait_for_final_evaluation(get_serve_url("rollout"))
        except Exception as e:
            logger.warning(f"[train {rollout_id}] final evaluation wait failed: {e}")

    def _wait_for_final_evaluation(self, rollout_serve_url: str) -> None:
        """Keep the final eval alive before Ray tears down Serve.

        Periodic evals run asynchronously while the next rollout is produced.
        On the final step there is no next rollout, so the job can otherwise
        exit immediately after scheduling ``/evaluate`` and lose the final
        metric. Transient poll failures (Serve restarts, 5xx blips, read
        timeouts) retry inside the wait budget; the wait only gives up when the
        budget is exhausted.
        """
        import requests

        timeout_arg = getattr(self.args, "final_eval_wait_timeout", None)
        poll_arg = getattr(self.args, "final_eval_poll_interval", None)
        timeout_s = float(1800.0 if timeout_arg is None else timeout_arg)
        poll_s = float(10.0 if poll_arg is None else poll_arg)
        start = time.monotonic()
        while True:
            try:
                response = requests.get(f"{rollout_serve_url}/is_eval_done", timeout=10)
                response.raise_for_status()
                if response.json()["done"]:
                    return
            except Exception as e:
                # Ray tears Serve down once training exits, so abandoning the
                # wait on the first blip would drop the final metric with it.
                if time.monotonic() - start >= timeout_s:
                    logger.warning(f"Final evaluation poll failed after {time.monotonic() - start:.1f}s: {e}")
                    return
                logger.info(f"Final evaluation poll failed ({e}); retrying...")
            elapsed = time.monotonic() - start
            if elapsed >= timeout_s:
                logger.warning(f"Timed out waiting for final evaluation after {elapsed:.1f}s; proceeding.")
                return
            logger.info("Waiting for final evaluation to finish before completing training...")
            time.sleep(poll_s)

    # ------------------------------------------------------------------
    # Weight sync / checkpointing / lifecycle
    # ------------------------------------------------------------------

    @torch.no_grad()
    def update_weights(self) -> None:
        if self.weight_updater is None and self.rollout_manager is not None:
            from relax.backends.fsdp_turbo.weight_update import FSDPTurboUpdateWeight

            self.weight_updater = FSDPTurboUpdateWeight(self.args, self.turbo)
        if self.weight_updater is None or self.args.debug_train_only or self.args.debug_rollout_only:
            return
        if self._phase_offload:
            self._model_backup.restore()
            self._offload_optimizer()
            dist.barrier(group=get_gloo_group())
        if self.args.offload_rollout:
            # Colocate: return idle training segments to the device before the
            # engine onloads rollout weights. The caching allocator otherwise
            # keeps the training peak (~20 GiB reserved vs ~3 GiB allocated)
            # cached through the sync window, and the engine's expert NZ
            # format cast during weight load can run out of device memory.
            get_torch_device_module().empty_cache()
        if self.args.offload_rollout or self.args.use_fault_tolerance:
            recovery_error = [None]
            if dist.get_rank() == 0:
                try:
                    # Recovery restores new engines' weights itself; wake existing engines first.
                    if self.args.offload_rollout:
                        ray.get(self.rollout_manager.onload_weights.remote())
                    if self.args.use_fault_tolerance:
                        ray.get(self.rollout_manager.recover_rollout_engines.remote())
                except Exception as error:
                    recovery_error[0] = f"{type(error).__name__}: {error}"
            dist.broadcast_object_list(recovery_error, src=0, group=get_gloo_group())
            if recovery_error[0] is not None:
                raise RuntimeError(f"Rollout engine recovery failed: {recovery_error[0]}")
        dist.barrier(group=get_gloo_group())
        rollout_engines, rollout_engine_lock, num_new_engines, engine_gpu_counts, engine_gpu_offsets = ray.get(
            self.rollout_manager.get_rollout_engines_and_lock.remote()
        )
        if num_new_engines > 0:
            self.weight_updater.connect_rollout_engines(
                rollout_engines,
                rollout_engine_lock,
                engine_gpu_counts=engine_gpu_counts,
                engine_gpu_offsets=engine_gpu_offsets,
            )
            dist.barrier(group=get_gloo_group())
            if dist.get_rank() == 0:
                ray.get(self.rollout_manager.clear_num_new_engines.remote())
        with timer("weight_sync"):
            self.weight_updater.update_weights()
        if self._phase_offload:
            self.sleep()
            dist.barrier(group=get_gloo_group())
        # Warm KV and graph regions for the next generate round.
        if self.args.offload_rollout:
            # The KV onload itself stays fire-and-forget: it drains in the
            # rollout actor while this rank moves on, and generate/eval join it
            # via _begin_generation (SFT predict joins via onload_kv). Only
            # the registration RPC is awaited: Ray does not order calls across
            # senders, so a generate/eval entering _begin_generation before
            # this call is delivered would see no task and run against
            # un-restored engines. A registration failure must still reach
            # every rank before the next Gloo collective, or they would hang
            # waiting for the rank that already died - rank 0 broadcasts the
            # outcome, and any rank raises the same error.
            kv_error = [None]
            if dist.get_rank() == 0:
                try:
                    ray.get(self.rollout_manager.start_kv_onload.remote())
                except Exception as error:
                    kv_error[0] = f"Rollout KV onload registration failed: {type(error).__name__}: {error}"
                # GenRM wakes with the rollout engines (megatron's update_weights
                # tail): managers offload engines at deployment and
                # release_memory_occupation pauses scheduler admission for the
                # whole offloaded window, so judge requests against an un-woken
                # engine queue forever instead of failing. Unlike the KV onload
                # (draining in the background and joined through
                # _begin_generation) the GenRM engines must be back before this
                # returns, and a failure must reach every rank too, so rank 0
                # awaits the onload and folds it into the same broadcast. With
                # --defer-reward-to-post-process the userland scorer owns the
                # GenRM lifecycle and it must stay offloaded while rollout owns
                # the GPUs during generate in shared-bundles mode.
                if (
                    kv_error[0] is None
                    and self.genrm_manager is not None
                    and not self.args.defer_reward_to_post_process
                ):
                    try:
                        ray.get([manager.onload.remote() for manager in self.genrm_manager])
                    except Exception as error:
                        kv_error[0] = f"GenRM onload failed: {type(error).__name__}: {error}"
            dist.broadcast_object_list(kv_error, src=0, group=get_gloo_group())
            if kv_error[0] is not None:
                raise RuntimeError(kv_error[0])
        if os.getenv("RELAX_FSDPTURBO_WEIGHT_SWITCH_MEMORY") == "1":
            # Steady-state residency after the switch: what each train rank keeps
            # on the device during the engine generate phase. The peak log only
            # covers the sync; this catches the resident remainder.
            print_memory(f"fsdp_turbo weight-switch v{self.weight_updater.weight_version} post-switch")

    def save_model(self, rollout_id: int, force_sync: bool = False) -> None:
        if self.args.debug_rollout_only or self.role != "actor":
            return
        if self._model_backup.copies or self._optimizer_backup.copies:
            raise RuntimeError("Save Turbo checkpoints during the training phase, before rollout offload")
        save_checkpoint(
            self.args, rollout_id, self.turbo, self.optimizer, self.hf_config, self.tokenizer, self.lr_scheduler
        )

    def _offload_optimizer(self) -> None:
        device = get_torch_device_module()
        device.synchronize()
        # A shared allocation must stay readable until the weight push completes.
        self._optimizer_backup.offload(optimizer_storages(self.optimizer) - model_storages(self.turbo))
        device.empty_cache()

    def sleep(self, tags=None) -> None:
        if self._phase_offload:
            self._offload_optimizer()
            self._model_backup.offload(model_storages(self.turbo))
            get_torch_device_module().empty_cache()

    def wake_up(self, tags=None) -> None:
        if self._phase_offload:
            self._model_backup.restore()
            self._optimizer_backup.restore()

    def _get_parallel_config(self) -> dict:
        return self.train_parallel_config

    # ------------------------------------------------------------------
    # Unsupported service entry points (colocate GRPO only)
    # ------------------------------------------------------------------

    def train_async(self, rollout_id: int) -> None:
        raise NotImplementedError("fsdp_turbo backend does not support fully-async training")

    def train_hybrid(self, rollout_id: int) -> None:
        raise NotImplementedError("fsdp_turbo backend does not support hybrid training")

    def train_critic(self, rollout_id: int, rollout_data: dict | None = None) -> None:
        raise NotImplementedError("fsdp_turbo backend does not support critic training")

    def compute_ref_log_prob(self, rollout_id: int) -> None:
        raise NotImplementedError("fsdp_turbo backend does not support reference log-probs (keep --kl-coef 0)")

    def compute_actor_log_prob(self, rollout_id: int) -> None:
        raise NotImplementedError("fsdp_turbo backend does not support standalone actor log-probs")

    def update_weights_fully_async(
        self, rollout_id: int, rollout_only: bool = False, actor_fwd_only: bool = False
    ) -> None:
        raise NotImplementedError("fsdp_turbo backend does not support fully-async weight updates")

    def recv_weight_fully_async(self, rollout_id: int) -> None:
        raise NotImplementedError("fsdp_turbo backend does not support fully-async weight updates")
