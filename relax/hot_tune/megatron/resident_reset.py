# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Bounded, same-layout SFT replay inside one actor training boundary."""

import hashlib
import math
import os
import re
import time
from typing import Any

import torch
from torch.utils._pytree import tree_map_only

from relax.hot_tune.protocol import PreparedUpdate, UpdatePlan
from relax.hot_tune.state import publish_json
from relax.utils.logging_utils import get_logger

from .initial_state import InitialState
from .profile import profile_specs
from .session import run_on_leader


logger = get_logger(__name__)
TARGET = "sft.resident_reset"


class ReplayBatch:
    """Private, post-fetch rank data.

    Neither a TQ reference nor an iterator is retained.
    """

    def __init__(self, data: dict) -> None:
        self.devices = []
        self.nbytes = 0

        def store(tensor: torch.Tensor) -> torch.Tensor:
            self.devices.append(tensor.device)
            self.nbytes += tensor.nbytes
            return tensor.detach().to("cpu", copy=True)

        self.data = tree_map_only(torch.Tensor, store, data)

    def load(self) -> dict:
        devices = iter(self.devices)
        return tree_map_only(torch.Tensor, lambda t: t.to(next(devices), copy=True), self.data)


class ResidentReset:
    def __init__(self, actor: Any, session: Any, settings: dict) -> None:
        self.session = session
        self.actor = actor
        self.limit = settings["steps"]
        self.target = settings.get("target")
        self.initial = None
        self.prefix = []
        self.digests = []
        self.active = None
        self.extra_steps = 0
        self.index = 0
        self.recording = False
        self.unavailable = self._unsupported()

    def _unsupported(self) -> str | None:
        from relax.engine.sft.runtime import is_rm_mode

        args = self.actor.args
        if (
            not args.hf_checkpoint
            or (args.load and args.load != args.hf_checkpoint)
            or getattr(args, "start_rollout_id", 0)
        ):
            return "Requires a fresh HF start"
        if getattr(args, "fully_async", False) or getattr(args, "use_megatron_fsdp", False):
            return "Requires synchronous Megatron DDP"
        if args.optimizer != "adam" or not args.bf16 or args.reset_optimizer_states:
            return "Requires BF16 Adam without per-step optimizer reset"
        if is_rm_mode(args) or getattr(args, "task_type", None) == "seq_cls":
            return "HF replay cannot reload the vocabulary head released after task-head initialization"
        if getattr(args, "fp8_param_gather", False) or getattr(args, "reuse_grad_buf_for_mxfp8_param_ag", False):
            return "Resident replay cannot restore FP8 parameter storage and its quantization metadata"
        if any(getattr(args, key, None) == torch.uint8 for key in ("exp_avg_dtype", "exp_avg_sq_dtype")):
            return "Resident replay cannot restore FP8 Adam moment quantizers"
        if (
            args.sft_async_prepack
            or getattr(args, "dynamic_context_parallel", False)
            or args.sft_updates.get("parallel_topology")
        ):
            return "Requires fixed layout and replayable rank-local batches"
        if args.save or getattr(args, "save_interval", None):
            return "Disable checkpoint writes for disposable replay"
        return None

    def _stage(self, name: str, function: Any) -> Any:
        started = time.monotonic()
        # Only exchange completion and errors. The stage result may be a rank-local
        # multimodal batch, which must never enter all_gather_object.
        result = None

        def execute() -> None:
            nonlocal result
            result = function()

        _, reports = self.session.collect_reports(execute)
        seconds = self.receipt["seconds"]
        seconds[name] = seconds.get(name, 0) + time.monotonic() - started
        if self.session.has_failures(reports):
            self.session.close_collectively(self.receipt, failed_stage=name, failed_ranks=reports)
            raise RuntimeError(f"SFT reset failed at {name}. Cold start required: {reports}")
        return result

    def _initialize(self) -> dict:
        from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

        args = self.actor.args
        before = torch.cuda.memory_allocated()
        self.initial = InitialState(self.actor, get_cuda_rng_tracker())
        return dict(
            pid=os.getpid(),
            restore_source="hf_checkpoint",
            disk_bytes=0,
            cpu_bytes=self.initial.cpu_bytes,
            gpu_bytes=torch.cuda.memory_allocated() - before,
            layout={
                k: getattr(args, k)
                for k in (
                    "tensor_model_parallel_size",
                    "pipeline_model_parallel_size",
                    "context_parallel_size",
                    "expert_model_parallel_size",
                    "expert_tensor_parallel_size",
                )
            },
        )

    def plan(self, candidate: dict) -> UpdatePlan:
        def refuse(reason: str) -> UpdatePlan:
            return UpdatePlan(0, (), reason=reason, supported=False)

        if self.unavailable:
            return refuse(self.unavailable)
        if self.active or self.session.history or self.session.trial or self.session.verifying:
            return refuse("Busy: roll back the active update before replay")
        if not isinstance(candidate, dict) or set(candidate) not in (
            {"steps", "digest"},
            {"steps", "digest", "profiles", "segment_step"},
        ):
            raise ValueError("Expected steps and digest (null for native), optionally profiles and segment_step")
        steps, key = candidate["steps"], candidate["digest"]
        if type(steps) is not int or not 1 <= steps <= self.limit:
            raise ValueError("Invalid resident replay budget")
        if "profiles" in candidate:
            index = candidate["segment_step"]
            if type(index) is not int or not 0 <= index < steps:
                raise ValueError("segment_step must be inside the replay budget")
            if self.session.profile is None:
                return refuse("Runtime profiling is disabled for this job")
            if self.session.profile.active is not None:
                return refuse("A profile request is already in flight")
            profile_specs(candidate["profiles"], self.session.profile.capabilities)
        if steps > len(self.prefix):
            return refuse("Not enough cached training steps")
        if key is not None:
            if (
                not isinstance(key, str)
                or not re.fullmatch("[0-9a-f]{40}", key)
                or self.target not in self.session.targets
            ):
                raise ValueError("Expected a registered candidate target and BLAKE2b-160 digest")
            plan = self.session.targets[self.target].plan(key)
            if not plan.supported or not plan.preserves_storage or plan.requires_trial or plan.rebuilds_training_state:
                return refuse("Candidate cannot be installed for replay")
        self.initial.validate()
        return UpdatePlan(
            1,
            (self.initial_id, key or "native", str(steps)),
            preserves_weights=False,
            preserves_optimizer=False,
            preserves_gradients=False,
            rebuilds_training_state=True,
        )

    def start(self, receipt: dict, request: dict, candidate: dict) -> None:
        key = candidate["digest"]
        self.receipt = receipt
        submitted = request["submitted_ns"]
        receipt.update(
            segment_id=receipt["id"],
            initial_id=self.initial_id,
            job_id=self.job_id,
            candidate=candidate,
            previous_revision=self.session.revision,
            global_step=receipt["step"] + self.extra_steps,
            submitted_ns=submitted,
            steps=[],
            seconds={"wait_boundary": (time.time_ns() - submitted) / 1e9},
        )

        def prepare() -> PreparedUpdate:
            if key is None:
                return PreparedUpdate("native", lambda: None, lambda: None, lambda: {"executed": True})
            prepared = self.session.targets[self.target].prepare(key)
            if prepared.identity != key:
                raise ValueError("Candidate digest changed")
            return prepared

        started = time.monotonic()
        prepared, reports = self.session.collect_reports(prepare)
        receipt["seconds"]["prepare"] = time.monotonic() - started
        if self.session.has_failures(reports):
            self.session.write_receipt(receipt, "refused", failed_stage="prepare", failed_ranks=reports)
            return
        self._stage("drain", self.session.drain_device)
        bridge = self._stage("prepare_hf", self.initial.prepare_reload)
        started = time.monotonic()
        try:
            self.initial.restore_weights(bridge)
        except (Exception, SystemExit) as exc:
            # Peers may be inside Bridge TP/PP collectives. Report directly to
            # the driver instead of waiting for a second collective on Gloo.
            self.session.closed = True
            report = dict(rank=self.session.rank, error=f"{type(exc).__name__}: {exc}")
            failure = dict(receipt, phase="in_doubt", failed_stage="weights", failed_ranks=[report], **report)
            self.session.job_state.close(self.session.revision, failure=failure)
            raise RuntimeError("SFT HF reload failed. Cold start required") from exc
        finally:
            del bridge
        receipt["seconds"]["weights"] = time.monotonic() - started
        self._stage("verify_weights", self.initial.verify_weights)
        self._stage("optimizer", self.initial.restore_optimizer)
        self._stage("synchronize", self.session.drain_device)
        self.index = 0
        self.first = self._stage("data", self.prefix[0].load)

        def install() -> None:
            prepared.commit()
            self.initial.validate()

        started = time.monotonic()
        _, reports = self.session.collect_reports(install)
        receipt["seconds"]["install"] = time.monotonic() - started
        if self.session.has_failures(reports):
            receipt.update(failed_stage="install", failed_ranks=reports)
            self._stage("rollback", prepared.rollback_checked)
            self._stage("validate", self.initial.validate)
            self._stage("rng", self.initial.restore_rng)
            self.first = None
            self.session.baseline.clear()
            self.session.commit_revision(receipt, "rejected", recovered=True)
            return
        self.active = prepared
        self._stage("rng", self.initial.restore_rng)
        self._stage("installed", self.session.drain_device)
        self.session.baseline.clear()
        self.session.window_end = None
        receipt["seconds"]["ready"] = (time.time_ns() - submitted) / 1e9
        receipt["installed_revision"] = self.session.revision + 1
        if "profiles" in candidate:
            receipt["profile"] = dict(
                id=receipt["id"],
                profiles=profile_specs(candidate["profiles"], self.session.profile.capabilities),
                segment_step=candidate["segment_step"],
                start_step=candidate["segment_step"],
                num_steps=1,
                phase="queued",
                steps=[],
            )
        self.session.commit_revision(receipt, "ready")

    def _finish(self, reason: str, request: dict | None = None) -> None:
        def restore() -> None:
            self.session.drain_device()
            self.active.rollback_checked()
            self.initial.validate()

        self._stage("rollback", restore)
        self.active = None
        self.first = None
        self.session.baseline.clear()
        profile = self.receipt.get("profile")
        if profile and profile["phase"] == "queued":
            profile["phase"] = "cancelled"
        self.receipt.update(reason=reason, completed_steps=self.index)
        self.receipt["seconds"]["total"] = (time.time_ns() - self.receipt["submitted_ns"]) / 1e9
        cancellation = None
        if request:
            cancellation = dict(
                id=request["id"], segment_id=self.receipt["id"], phase="rolled_back", completed_steps=self.index
            )
        self.session.commit_revision(
            self.receipt,
            "completed" if reason == "budget" else reason,
            rollback_of=self.receipt["id"],
            paired_receipt=cancellation,
        )
        logger.info("SFT reset segment %s ended after %d steps (%s)", self.receipt["id"], self.index, reason)

    def _poll_stop(self) -> bool:
        session = self.session
        message = [None, None]
        if session.publisher:
            try:
                message[0] = session.poll_command(False)
            except (OSError, ValueError) as exc:
                message[1] = str(exc)
        torch.distributed.broadcast_object_list(message, src=0, group=session.group)
        request, error = message
        if error:
            raise RuntimeError(f"Cannot read SFT update inbox: {error}")
        if not request:
            return False
        session.seen = request["id"]
        if request.get("update_id") == self.receipt["id"] and request["expected_revision"] == session.revision:
            self._finish("cancelled", request)
            return True
        session.write_receipt({"id": request["id"]}, "conflict", error="Replay in progress")
        return False

    def run(self, step: int, data: dict, train: Any) -> None:
        session = self.session
        if step == 0 and not self.unavailable:
            started = time.monotonic()
            _, reports = session.collect_reports(self._initialize)
            if session.has_failures(reports):
                session.close()
                raise RuntimeError(f"Cannot record initial SFT state: {reports}")
            import ray

            def publish_initial() -> tuple[str, str]:
                job_id = str(ray.get_runtime_context().get_job_id())
                initial_id = hashlib.sha256(f"{job_id}:{session.directory}".encode()).hexdigest()[:32]
                publish_json(
                    session.directory / "initial.json",
                    dict(
                        job_id=job_id,
                        initial_id=initial_id,
                        source=self.actor.args.hf_checkpoint,
                        ranks=reports,
                        seconds=time.monotonic() - started,
                    ),
                )
                return job_id, initial_id

            self.job_id, self.initial_id = run_on_leader(session.group, publish_initial)
        session.before_step(step)
        while self.active and not self._poll_stop():
            batch = self.first if self.index == 0 else self._stage("load_batch", self.prefix[self.index].load)
            self.first = None
            self.recording = True
            logger.info(
                "SFT reset segment %s global_step=%d segment_step=%d",
                self.receipt["id"],
                step + self.extra_steps,
                self.index,
            )
            train(step, batch, None, None)
            del batch
            self.index += 1
            self.extra_steps += 1
            if self.invalid:
                self._finish("rejected")
            elif self.index == self.receipt["candidate"]["steps"]:
                self._finish("budget")
        self.recording = step < self.limit
        if self.recording:
            _, reports = session.collect_reports(lambda: self._cache(data))
            if session.has_failures(reports):
                raise RuntimeError(f"Cannot cache initial SFT batches: {reports}")
        train(step, data, None, None)

    def _cache(self, data: dict) -> int:
        self.prefix.append(ReplayBatch(data))
        return self.prefix[-1].nbytes

    def capture(self, forward_kwargs: dict, batch: dict) -> None:
        from .input_capture import _portable

        fields = ("total_lengths", "response_lengths", "loss_masks", "unconcat_tokens", "pre_shifted_labels")
        # run_measured_step synchronizes the stream before observe() reads the CPU copies.
        self.inputs.append(_portable((forward_kwargs, {k: batch[k] for k in fields if k in batch}), non_blocking=True))

    def observe(self, step: int, measurement: Any) -> None:
        from .input_capture import _digest

        local = self.index if self.active else step

        def evidence() -> dict:
            if (
                measurement is None
                or not measurement.optimizer_updated
                or not self.inputs
                or any(
                    v is None or not math.isfinite(v)
                    for v in (measurement.loss, measurement.grad_norm, measurement.elapsed)
                )
            ):
                raise RuntimeError("Missing measured update or microbatch inputs")
            result = dict(
                pid=os.getpid(),
                inputs=_digest(self.inputs),
                update_sample=self.initial.update_sample(),
                scheduler_steps=self.actor.opt_param_scheduler.num_steps,
                microbatches=len(self.inputs),
                lr=self.actor.optimizer.param_groups[0]["lr"],
                loss=measurement.loss,
                grad_norm=measurement.grad_norm,
                train_s=measurement.elapsed,
                cache_bytes=self.prefix[local].nbytes,
            )
            if self.active and result["inputs"] != self.digests[local]:
                raise ValueError(f"Replay input differs from the initial batch at step {local}")
            if local == 0:
                result["checked_master_elements"] = self.initial.check_masters()
                if self.active:
                    result["witness"] = self.active.execution_witness()
            return result

        result, reports = self.session.collect_reports(evidence)
        self.inputs = []
        if self.session.has_failures(reports):
            if not self.active:
                raise RuntimeError(f"Invalid initial SFT evidence: {reports}")
            self.receipt["failed_ranks"] = reports
            self.invalid = True
            return
        row = dict(
            global_step=step + self.extra_steps, segment_step=local, revision=self.session.revision, ranks=reports
        )
        if not self.active:
            self.digests.append(result["inputs"])
            run_on_leader(
                self.session.group, lambda: publish_json(self.session.directory / f"initial-step-{local}.json", row)
            )
            return
        profile = self.receipt.get("profile")
        profiled = profile is not None and profile["segment_step"] == local
        if profiled:
            row.update(profiled=True, scoreable=False)
        self.receipt["steps"].append(row)
        self.invalid = profiled and profile["phase"] != "completed"
        if local == 0:
            self.receipt["execution_ranks"] = [dict(r, value=r["value"]["witness"]) for r in reports]
            self.invalid = self.invalid or not self.session.execution_verified(self.receipt["execution_ranks"])
            if not self.invalid:
                self.receipt["seconds"]["first_valid_result"] = (time.time_ns() - self.receipt["submitted_ns"]) / 1e9
        self.session.write_receipt(self.receipt, "replaying")
