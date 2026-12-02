# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Supervised image training delegated to by the common FSDP Ray actor.

Owns the SFT data cursor, scheduler and update. Model math and image processing
belong to the adapter; initialization, FSDP and DCP belong to the common actor.
"""

from __future__ import annotations

import os
import random
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from relax.backends.fsdp import checkpoint
from relax.engine.sft.image import ImageBatchSampler, ImageEditDataset, assign_image_batch
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
TASK = "i2i_sft"


def _report_sft_metrics(args: Any, values: dict[str, Any]) -> None:
    from relax.utils.tracking_utils import flush_metrics, log

    try:
        log(args, values, step_key="train/step")
    finally:
        # MetricsService buffers until this exact completed-step is reported.
        # Keep telemetry failures from turning a valid optimizer update into a
        # failed training step, consistent with the generative FSDP path.
        try:
            flush_metrics(args, values["train/step"])
        except Exception as exc:
            logger.warning("Image SFT metric flush skipped: %s", exc)


def seed_training(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def restore_rng(directory: Path, rank: int) -> None:
    """Strict restoration for trusted, locally produced training
    checkpoints."""
    state = torch.load(directory / f"rng_rank{rank}.pt", map_location="cpu", weights_only=False)
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if torch.cuda.is_available():
        if state["cuda"] is None:
            raise ValueError("GPU checkpoint is missing CUDA RNG state")
        torch.cuda.set_rng_state_all(state["cuda"])


def clip_sharded_gradients(parameters: list[torch.nn.Parameter], max_norm: float, group: Any) -> torch.Tensor:
    """Global L2 norm of disjoint FSDP2 shards, with no scalar host
    transfers."""
    grads = [p.grad.to_local() for p in parameters if p.grad is not None]
    squares = torch.zeros((), device=parameters[0].device, dtype=torch.float32)
    for grad in grads:
        squares.add_(grad.float().square().sum())
    dist.all_reduce(squares, group=group)
    norm = squares.sqrt()
    torch._assert_async(torch.isfinite(norm), "Non-finite gradient norm")
    if max_norm > 0 and grads:
        scale = (max_norm / (norm + 1e-6)).clamp(max=1.0)
        torch._foreach_mul_(grads, scale)
    return norm


class FSDPSFTTrainer:
    def __init__(self, actor: Any) -> None:
        from relax.backends.fsdp.actor import _collect_rank_objects, _collect_weight_sync_errors

        self.actor, self.args = actor, actor.args
        self.group = actor._device_group()
        self.world, self.rank = dist.get_world_size(self.group), dist.get_rank(self.group)
        if self.args.global_batch_size % self.world:
            raise ValueError("Image SFT global batch size must be divisible by the FSDP world size")
        config = self.args.i2i_sft_config
        has_tier_policy = getattr(actor.adapter, "image_tier_policy", actor.adapter.family == "sensenova")
        if config.get("dp_tier_micro_balance", False) and not has_tier_policy:
            raise ValueError("DP tier micro balancing requires an adapter with a per-row image tier policy")
        from relax.utils.profile_utils import TrainProfiler

        self.profiler = TrainProfiler(self.args)
        self.step = 0
        dataset_error = None
        try:
            self.dataset = ImageEditDataset(self.args, actor.adapter)
        except Exception as exc:
            dataset_error = f"{type(exc).__name__}: {exc}"
        errors = _collect_weight_sync_errors(dataset_error)
        if errors:
            raise ValueError(f"Image dataset initialization failed: {errors}")
        self.sampler = ImageBatchSampler(config["dataset_size"], self.args.global_batch_size, self.args.seed)
        self.parameters = [p for p in actor.model.parameters() if p.requires_grad]
        warmup = int(getattr(self.args, "lr_warmup_iters", 0) or 0)
        self.scheduler = (
            torch.optim.lr_scheduler.LinearLR(actor.optimizer, start_factor=1e-8, end_factor=1.0, total_iters=warmup)
            if warmup > 0
            else torch.optim.lr_scheduler.LambdaLR(actor.optimizer, lambda _: 1.0)
        )
        self.contract = {
            "schema_version": 1,
            "family": actor.adapter.family,
            "adapter_path": self.args.model_adapter_path,
            "model_path": os.path.realpath(self.args.model_path),
            "metadata_sha256": self.dataset.sha256,
            # CPU scheduling controls do not change samples or optimizer math.
            # Keep old checkpoints resumable when prefetch is toggled.
            "config": {
                k: v
                for k, v in config.items()
                if k
                not in (
                    "image_prefetch_depth",
                    "image_prefetch_workers",
                    "condition_stage_metrics",
                    "condition_cache_enabled",
                    "condition_cache_max_entries",
                    "condition_cache_max_bytes",
                )
            },
            "world_size": self.world,
            "global_batch_size": self.args.global_batch_size,
            "seed": self.args.seed,
            "sampler": (
                "global-padded-randperm+dp-tier-micro-rotate-v2"
                if config.get("dp_tier_rank_rotation", False)
                else "global-padded-randperm+dp-tier-micro-v1"
                if config.get("dp_tier_micro_balance", False)
                else "global-padded-randperm-v1"
            ),
            "trainable_mode": actor._trainable_mode,
            "lora": actor._lora_contract(),
            "optimizer": {k: actor.optimizer.defaults[k] for k in ("lr", "betas", "eps", "weight_decay", "foreach")},
            "warmup": warmup,
            "clip_grad": self.args.clip_grad,
            "param_dtype": self.args.fsdp_param_dtype,
            "reduce_dtype": self.args.fsdp_reduce_dtype,
            "master_dtype": self.args.fsdp_master_dtype,
            "torch_version": torch.__version__,
        }
        # JSON roundtrip canonicalizes optimizer tuples before disk comparison.
        import json

        self.contract = json.loads(json.dumps(self.contract))
        cache_enabled = config.get("condition_cache_enabled", False)
        stage_metrics_enabled = config.get("condition_stage_metrics", False)
        initialization = (self.contract, cache_enabled, stage_metrics_enabled)
        if any(value != initialization for value in _collect_rank_objects(initialization)):
            raise ValueError("Image SFT dataset/model/config differs between training ranks")
        actor.adapter.on_device_ready(actor.model, actor.device)
        if self.args.load:
            self._resume()
        else:
            if self.args.save and checkpoint.find_latest_committed(self.args.save, TASK) is not None:
                raise FileExistsError("Output already contains SFT checkpoints; use --load or a fresh --save")
            seed_training(self.args.seed + self.rank)
        self.prefetch = None
        self.tracker = None
        self.condition_cache = None
        self._prev_cache_counters = (0, 0, 0, 0, 0, 0)
        depth = config.get("image_prefetch_depth", 0)
        workers = config.get("image_prefetch_workers", 2)
        if type(depth) is not int or depth < 0 or type(workers) is not int or workers <= 0:
            raise ValueError("Image prefetch depth/workers must be nonnegative/positive integers")
        try:
            if depth:
                cpu_only_prepare = getattr(
                    actor.adapter, "cpu_only_prepare_sample", actor.adapter.family == "sensenova"
                )
                if not cpu_only_prepare:
                    raise ValueError("Threaded image prefetch requires CPU-only sample preparation")
                from relax.engine.sft.image_prefetch import ImagePrefetch

                self.prefetch = ImagePrefetch(
                    self.dataset,
                    self.sampler,
                    self.rank,
                    self.world,
                    self.step,
                    self.args.num_rollout,
                    depth,
                    workers,
                )
            if stage_metrics_enabled:
                from relax.engine.sft.condition_tracker import ConditionTracker
                from relax.models.generative_sft import ConditionTrackerAdapter

                if not isinstance(actor.adapter, ConditionTrackerAdapter):
                    raise ValueError("The SFT adapter does not support condition stage tracking")
                self.tracker = ConditionTracker(rank=self.rank, world_size=self.world)
                actor.adapter.bind_tracker(actor.model, self.tracker)
            else:
                bind_tracker = getattr(actor.adapter, "bind_tracker", None)
                if callable(bind_tracker):
                    bind_tracker(actor.model, None)
            if cache_enabled:
                self._init_condition_cache()
            self.profiler.on_init_end()
        except BaseException:
            self.close(suppress_errors=True)
            raise

    def _init_condition_cache(self) -> None:
        from dataclasses import asdict

        from relax.backends.fsdp.actor import _collect_rank_objects, _collect_weight_sync_errors
        from relax.backends.fsdp.condition_cache import ConditionCacheBinding
        from relax.models.generative_sft import ConditionCacheAdapter
        from relax.utils.distributed_utils import get_gloo_group

        error = None
        try:
            self.control_group = get_gloo_group()
            if dist.get_process_group_ranks(self.control_group) != dist.get_process_group_ranks(self.group):
                raise ValueError("Condition cache control and FSDP groups must have identical members")
            if not isinstance(self.actor.adapter, ConditionCacheAdapter):
                raise ValueError("The SFT adapter does not support condition caching")
            self.condition_cache = ConditionCacheBinding(
                self.actor.model, self.actor.adapter, self.actor.device, self.args.i2i_sft_config
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        errors = _collect_weight_sync_errors(error)
        if errors:
            raise ValueError(f"Condition cache initialization failed: {errors}")
        declarations = [asdict(spec) for spec in self.condition_cache.specs]
        if any(value != declarations for value in _collect_rank_objects(declarations)):
            raise ValueError("Condition field declarations differ between ranks")

    def bump_encoder_version(self, spec_name: str | None = None, version_tag: Any = None) -> None:
        """Invalidate cached conditions after an encoder weight update.

        Call between micro-batches when frozen encoder weights change outside
        ``load_state_dict``. A call on any rank reaches all ranks at the next
        micro-batch. Does nothing when the condition cache is disabled.
        """
        if self.condition_cache is not None:
            self.condition_cache.bump_encoder_version(spec_name, version_tag)

    def _prepare_conditions(self, data: Any, step: int, micro: int, count: int) -> None:
        cache = self.condition_cache
        error = None
        states = [(0, 0, 0, 0)] * len(cache.specs)
        try:
            states = cache.prepare(data)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        started = time.monotonic()
        local = torch.tensor(
            [step, micro, count, int(error is not None), *(value for state in states for value in state)],
            dtype=torch.int64,
            device="cpu",
        )
        gathered = [torch.empty_like(local) for _ in range(self.world)]
        if self.world > 1:
            dist.all_gather(gathered, local, group=self.control_group)
        else:
            gathered[0] = local
        rows = [state.tolist() for state in gathered]
        cache.counters["control_ms"] += (time.monotonic() - started) * 1000
        if any(row[3] for row in rows):
            from relax.backends.fsdp.actor import _collect_weight_sync_errors

            errors = _collect_weight_sync_errors(error)
            raise ValueError(f"Condition preparation failed: {errors}")
        if any(row[:3] != rows[0][:3] for row in rows):
            raise ValueError("Condition cache micro-batch sequence differs between ranks")
        cache.decide([[tuple(row[index : index + 4]) for index in range(4, len(row), 4)] for row in rows])

    def _resume(self) -> None:
        latest = checkpoint.find_latest_committed(self.args.load, TASK)
        if latest is None:
            raise FileNotFoundError(f"No committed image SFT checkpoint under {self.args.load}")
        if checkpoint.read_adapter_contract(self.args.load, TASK, latest) != self.contract:
            raise ValueError("Checkpoint model/data/optimizer contract differs; refusing SFT resume")
        state = checkpoint.load_checkpoint(
            self.args.load,
            TASK,
            latest,
            self.actor.model,
            self.actor.optimizer,
            adapter_only=self.actor._trainable_mode == "lora",
        )
        self.scheduler.load_state_dict(state["scheduler"])
        self.step = int(state["completed_steps"])
        if self.step != latest:
            raise ValueError("Checkpoint iteration and completed SFT steps disagree")
        explicit = getattr(self.args, "_start_rollout_id_explicit", False)
        if explicit and self.args.start_rollout_id != self.step:
            raise ValueError("--start-rollout-id disagrees with the restored SFT cursor")
        restore_rng(Path(self.args.load) / TASK / checkpoint.iter_dir_name(latest), self.rank)

    def train(self, step: int) -> None:
        try:
            self._train_step(step)
        except BaseException as exc:
            if getattr(self, "condition_cache", None) is not None:
                traceback.clear_frames(exc.__traceback__)
            self.close(suppress_errors=True)
            raise

    def close(self, *, suppress_errors: bool = False) -> None:
        try:
            if self.prefetch:
                try:
                    self.prefetch.close()
                except Exception as exc:
                    if not suppress_errors:
                        raise
                    logger.warning("Image SFT prefetch close skipped during error cleanup: %s", exc)
        finally:
            try:
                tracker = getattr(self, "tracker", None)
                if tracker is not None:
                    try:
                        logger.info("i2i condition stage tracker rank=%s stats=%s", self.rank, tracker.stats())
                        actor = getattr(self, "actor", None)
                        bind_tracker = getattr(getattr(actor, "adapter", None), "bind_tracker", None)
                        if callable(bind_tracker):
                            bind_tracker(actor.model, None)
                    except Exception as exc:
                        if not suppress_errors:
                            raise
                        logger.warning("Image SFT condition tracker close skipped: %s", exc)
                    finally:
                        self.tracker = None
            finally:
                cache = getattr(self, "condition_cache", None)
                if cache is not None:
                    try:
                        try:
                            logger.info("i2i condition cache rank=%s stats=%s", self.rank, cache.stats())
                        finally:
                            cache.close()
                    except Exception as exc:
                        if not suppress_errors:
                            raise
                        logger.warning("Image SFT condition cache close skipped: %s", exc)
                    finally:
                        self.condition_cache = None

    def _train_step(self, step: int) -> None:
        from relax.backends.fsdp.actor import _collect_weight_sync_errors

        if step != self.step:
            raise ValueError(f"Expected SFT step {self.step}, received {step}")
        expected_ids = self.sampler.batch(step)
        holder: list[Any] = [None]

        def read_batch() -> None:
            rows = self.actor._read_train_partition(step)
            if rows is None:
                raise TimeoutError(f"No image SFT batch for step {step}")
            holder[0] = rows["sample_id"].tolist()
            if holder[0] != expected_ids:
                raise ValueError("TransferQueue sample order differs from the deterministic SFT sampler")

        self.actor._rank0_then_agree(read_batch, what=f"read image SFT step {step}")
        from relax.utils.distributed_utils import get_gloo_group

        dist.broadcast_object_list(holder, src=0, group=get_gloo_group())
        global_ids = holder[0]
        ids = assign_image_batch(global_ids, self.args.i2i_sft_config, step=step, world=self.world)[
            self.rank :: self.world
        ]
        started = time.monotonic()
        tracker = getattr(self, "tracker", None)
        if tracker is not None:
            tracker.begin_step(step, self.actor.device)
        optimizer = self.actor.optimizer
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=self.actor.device, dtype=torch.float32)
        data_wait = 0.0
        for micro, sample_id in enumerate(ids):
            data, error = None, None
            read_started = time.monotonic()
            try:
                data = self.prefetch.get(step, micro, sample_id) if self.prefetch else self.dataset[sample_id]
            except Exception as exc:
                error = f"sample {sample_id}: {type(exc).__name__}: {exc}"
            data_wait += time.monotonic() - read_started
            errors = _collect_weight_sync_errors(error)
            if errors:
                if self.prefetch:
                    self.prefetch.close()
                raise ValueError(f"Image decoding failed: {errors}")
            if tracker is not None:
                tracker.begin_micro(micro)
            cache = self.condition_cache
            loss = scaled_loss = None
            try:
                if cache is not None:
                    self._prepare_conditions(data, step, micro, len(ids))
                loss = self.actor.model(data)
                torch._assert_async(torch.isfinite(loss), "Non-finite SFT loss")
                scaled_loss = loss / len(ids)
                if tracker is not None:
                    with tracker.gpu_stage("backward_ms"):
                        scaled_loss.backward()
                else:
                    scaled_loss.backward()
                loss_sum.add_(loss.detach().float() / len(ids))
            finally:
                data = loss = scaled_loss = None
                if cache is not None:
                    cache.end_micro()
                if tracker is not None:
                    tracker.end_micro()
        if tracker is not None:
            with tracker.gpu_stage("optimizer_ms"):
                norm = clip_sharded_gradients(self.parameters, self.args.clip_grad, self.group)
                lr = optimizer.param_groups[0]["lr"]
                optimizer.step()
        else:
            norm = clip_sharded_gradients(self.parameters, self.args.clip_grad, self.group)
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
        self.scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        self.step += 1
        if self.prefetch and self.step == self.args.num_rollout:
            self.prefetch.close()
        self.profiler.step(step)
        dist.all_reduce(loss_sum, group=self.group)
        if tracker is not None:
            alloc, reserved = tracker.consume_step_memory(self.actor.device)
        else:
            alloc = torch.cuda.max_memory_allocated(self.actor.device)
            reserved = torch.cuda.max_memory_reserved(self.actor.device)
        peak_memory = torch.tensor(
            [
                alloc,
                reserved,
                int(data_wait * 1e9),
            ],
            device=self.actor.device,
            dtype=torch.int64,
        )
        dist.all_reduce(peak_memory, op=dist.ReduceOp.MAX, group=self.group)
        metrics = torch.stack([loss_sum / self.world, norm]).cpu().tolist()
        peak_allocated, peak_reserved, max_data_wait_ns = peak_memory.cpu().tolist()
        train_seconds = time.monotonic() - started
        step_stage = tracker.end_step(step, data_wait, train_seconds) if tracker is not None else None
        cache_metrics: dict[str, Any] = {}
        if self.condition_cache is not None:
            cache_stats = self.condition_cache.stats()
            prev_counters = getattr(self, "_prev_cache_counters", (0, 0, 0, 0, 0, 0))
            cur_counters = (
                int(cache_stats["lookups"]),
                int(cache_stats["local_hits"]),
                int(cache_stats["requests"]),
                int(cache_stats["effective_reuses"]),
                int(cache_stats["group_forced_online"]),
                int(cache_stats["evictions"]),
            )
            cache_sum_vals = [cur - prev for cur, prev in zip(cur_counters, prev_counters, strict=True)]
            self._prev_cache_counters = cur_counters
            cache_max_vals = [
                int(cache_stats["entries"]),
                int(cache_stats["charged_bytes"]),
                int(cache_stats["peak_charged_bytes"]),
            ]
            if self.world > 1:
                cache_sum_tensor = torch.tensor(cache_sum_vals, device=self.actor.device, dtype=torch.int64)
                cache_max_tensor = torch.tensor(cache_max_vals, device=self.actor.device, dtype=torch.int64)
                dist.all_reduce(cache_sum_tensor, op=dist.ReduceOp.SUM, group=self.group)
                dist.all_reduce(cache_max_tensor, op=dist.ReduceOp.MAX, group=self.group)
                cache_sum_vals = cache_sum_tensor.cpu().tolist()
                cache_max_vals = cache_max_tensor.cpu().tolist()
            lookups, local_hits, requests, effective_reuses, group_forced_online, evictions = cache_sum_vals
            entries, charged_bytes, peak_charged_bytes = cache_max_vals
            cache_metrics = {
                "condition_cache/lookups": lookups,
                "condition_cache/local_hits": local_hits,
                "condition_cache/local_hit_rate": local_hits / max(lookups, 1),
                "condition_cache/requests": requests,
                "condition_cache/effective_reuses": effective_reuses,
                "condition_cache/effective_reuse_rate": effective_reuses / max(requests, 1),
                "condition_cache/online_fallbacks": requests - effective_reuses,
                "condition_cache/group_forced_online": group_forced_online,
                "condition_cache/entries": entries,
                "condition_cache/charged_bytes": charged_bytes,
                "condition_cache/peak_charged_bytes": peak_charged_bytes,
                "condition_cache/evictions": evictions,
            }
        stage_metrics: dict[str, Any] = {}
        if step_stage is not None:
            tracker_max_vals = [
                int(step_stage["step_peak_allocated_bytes"]),
                int(step_stage["step_peak_reserved_bytes"]),
                int(step_stage["cpu_peak_rss_bytes"]),
            ]
            tracker_sum_vals = [
                int(step_stage["condition_encode_calls"]),
                int(step_stage["condition_transfer_bytes"]),
            ]
            stage_timings_ms = dict(step_stage["stage_timings_ms"])
            if self.world > 1:
                tracker_max_tensor = torch.tensor(tracker_max_vals, device=self.actor.device, dtype=torch.int64)
                tracker_sum_tensor = torch.tensor(tracker_sum_vals, device=self.actor.device, dtype=torch.int64)
                dist.all_reduce(tracker_max_tensor, op=dist.ReduceOp.MAX, group=self.group)
                dist.all_reduce(tracker_sum_tensor, op=dist.ReduceOp.SUM, group=self.group)
                tracker_max_vals = tracker_max_tensor.cpu().tolist()
                tracker_sum_vals = tracker_sum_tensor.cpu().tolist()
                gathered_timings: list[dict[str, float]] = [{} for _ in range(self.world)]
                dist.all_gather_object(gathered_timings, stage_timings_ms, group=get_gloo_group())
                all_stages = sorted({stage for item in gathered_timings for stage in item})
                stage_timings_ms = {
                    stage: max(float(item.get(stage, 0.0)) for item in gathered_timings) for stage in all_stages
                }
            stage_timings_ms["data_wait_ms"] = max_data_wait_ns / 1e6
            step_peak_alloc, step_peak_reserved, cpu_peak_rss = tracker_max_vals
            total_encode_calls, total_transfer_bytes = tracker_sum_vals
            stage_metrics = {
                "perf/step_peak_allocated_bytes": step_peak_alloc,
                "perf/step_peak_reserved_bytes": step_peak_reserved,
                "perf/cpu_peak_rss_bytes": cpu_peak_rss,
                "perf/condition_encode_calls": total_encode_calls,
                "perf/condition_transfer_bytes": total_transfer_bytes,
                **{f"perf/stage/{stage}": ms for stage, ms in stage_timings_ms.items()},
            }
        if self.rank == 0:
            values = {
                "train/loss": metrics[0],
                "train/grad_norm": metrics[1],
                "train/lr": lr,
                "perf/train_seconds": train_seconds,
                "perf/data_wait_seconds": max_data_wait_ns / 1e9,
                "perf/peak_allocated_bytes": peak_allocated,
                "perf/peak_reserved_bytes": peak_reserved,
                **cache_metrics,
                **stage_metrics,
            }
            values["train/step"] = self.step
            _report_sft_metrics(self.args, values)
            logger.info(
                "i2i SFT step=%s loss=%.8f grad_norm=%.8f lr=%g peak_allocated=%d peak_reserved=%d",
                self.step,
                *metrics,
                lr,
                peak_allocated,
                peak_reserved,
            )
        interval = self.args.save_interval
        if self.args.save and (self.step == self.args.num_rollout or (interval and self.step % interval == 0)):
            self.save()
        if self.step == self.args.num_rollout and (self.condition_cache is not None or self.tracker is not None):
            self.close()

    def save(self) -> None:
        try:
            self._save_checkpoint()
        except BaseException as exc:
            if getattr(self, "condition_cache", None) is not None:
                traceback.clear_frames(exc.__traceback__)
            self.close(suppress_errors=True)
            raise

    def _save_checkpoint(self) -> None:
        checkpoint.save_checkpoint(
            self.args.save,
            TASK,
            self.step,
            self.actor.model,
            self.actor.optimizer,
            trainer_state={"completed_steps": self.step, "scheduler": self.scheduler.state_dict()},
            weight_sync_manifest={},
            adapter_contract=self.contract,
            adapter_only=self.actor._trainable_mode == "lora",
            is_rank0=self.rank == 0,
            require_rng_state=True,
        )
        from relax.utils.rotate_ckpt import rotate_ckpt

        self.actor._rank0_then_agree(
            lambda: rotate_ckpt(
                self.args, global_step=self.step, save_dir=os.path.join(self.args.save, TASK), committed_only=True
            ),
            what=f"SFT checkpoint rotation at step {self.step}",
        )
