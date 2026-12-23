# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import time
from argparse import Namespace
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from relax.engine.sft.runtime import is_sft_mode, resident_sft_param_overlap_enabled
from relax.hot_tune.operators import describe_methods, discover_methods, enabled
from relax.hot_tune.protocol import PreparedUpdate, Target, UpdatePlan
from relax.hot_tune.state import JobUpdateState, publish_json, read_json, request_file
from relax.hot_tune.trial import evaluate_trial, validate_trial
from relax.utils.misc import load_function
from relax.utils.timer import timer

from .state import (
    RESIDENT_CP_TARGET,
    RESIDENT_EP_TARGET,
    artifact_inbox,
    control_directory,
    topology_source,
)
from .trial_step import MeasuredStep, run_measured_step


class MegatronUpdateSession:
    """Run all update transactions on the resident training thread."""

    @classmethod
    def from_args(
        cls,
        args: Namespace,
        model: Sequence[torch.nn.Module],
        group: dist.ProcessGroup,
        *,
        resident_cp: Target | None = None,
        resident_ep: Target | None = None,
    ) -> "SFTUpdateSession | None":
        directory = control_directory(args)
        if directory is None:
            return None
        if not is_sft_mode(args) or args.offload_train or resident_sft_param_overlap_enabled(args):
            raise ValueError("sft_updates requires resident Megatron SFT without parameter overlap")
        settings = args.sft_updates
        cadence = settings.get("poll_every", 1)
        if type(cadence) is not int or cadence < 1:
            raise ValueError("sft_updates.poll_every must be a positive integer")
        from .targets import PackingTarget, TrainingRegion, outer_artifact_level

        packing = PackingTarget(args, model)
        if initial_packing := settings.get("initial_packing"):
            if not packing.plan(initial_packing).supported:
                raise ValueError("The initial training packing override is unsupported")
            packing.prepare(initial_packing).commit()
        targets: dict[str, Target] = {"sft.packing": packing}
        if resident_cp is not None:
            targets[RESIDENT_CP_TARGET] = resident_cp
        if resident_ep is not None:
            targets[RESIDENT_EP_TARGET] = resident_ep
        if factory := settings.get("target_factory"):
            extra = load_function(factory)(args, model)
            if targets.keys() & extra.keys():
                raise ValueError("SFT update target names must be unique")
            if any(isinstance(adapter, TrainingRegion) for adapter in extra.values()) and outer_artifact_level(model):
                raise ValueError("TrainingRegion requires an eager outer dispatch")
            targets.update(extra)
        depth = settings.get("rollback_depth", 1)
        if type(depth) is not int or depth < 1:
            raise ValueError("sft_updates.rollback_depth must be a positive integer")
        session = cls(
            directory,
            group,
            targets,
            cadence,
            depth,
            join_revision=getattr(args, "_sft_join_revision", None),
            topology_enabled=bool(settings.get("parallel_topology")),
        )
        session.packing = packing
        inbox = artifact_inbox(args)
        call_sites = {}
        gdn_cp = settings.get("runtime_gdn_cp", False)
        method_patches = settings.get("runtime_method_patches", [])
        if not isinstance(method_patches, list):
            raise ValueError("runtime_method_patches must be a list")
        discover = enabled(args, "actor")
        has_declared_patches = bool(discover or gdn_cp or method_patches or settings.get("runtime_optimizer"))
        ce_enabled = settings.get("runtime_ce", not has_declared_patches or args.context_parallel_size == 1)
        ce_options = ("runtime_linear_ce", "runtime_linear_ce_levels", "runtime_swiglu_levels")
        if not ce_enabled and any(settings.get(key) for key in ce_options):
            raise ValueError("CE and activation region options require runtime_ce")
        # Declared instance methods retain the job's existing CP group. Their
        # registered ABI owns any collectives.
        # CE and the built-in fusion adapters are still qualified only at CP1.
        if has_declared_patches and (
            inbox is None
            or args.context_parallel_size < 1
            or getattr(args, "dynamic_context_parallel", False)
            or resident_cp is not None
            or resident_ep is not None
            or session.topology_enabled
            or (args.context_parallel_size != 1 and (ce_enabled or settings.get("megatron_fusions")))
        ):
            raise ValueError("Runtime method patches require a trusted inbox and fixed supported parallel groups")
        if resident_cp is not None:
            call_sites[RESIDENT_CP_TARGET] = {"level": 1, "options": resident_cp.options}
        if resident_ep is not None:
            call_sites[RESIDENT_EP_TARGET] = {"level": 4}
        if inbox is not None or settings.get("megatron_fusions"):
            if (
                not args.bf16
                or args.reset_optimizer_states
                or args.overlap_param_gather
                or not args.calculate_per_token_loss
                or args.use_routing_replay
                or getattr(args, "use_rollout_indexer_replay", False)
                or args.custom_megatron_before_train_step_hook_path
                or (args.context_parallel_size != 1 and not has_declared_patches)
                or args.rollout_temperature != 1.0
                or args.enable_mtp_training
                or outer_artifact_level(model)
            ):
                raise ValueError("Runtime trials require resident eager BF16 per-token SFT with supported CP")
            session.runtime_artifacts = True
        if inbox is not None and not inbox.is_dir():
            raise ValueError("The trusted artifact inbox must be created by the job operator")
        if has_declared_patches:
            from .operators.bindings import RuntimeMethodPatch
            from .operators.gdn import gdn_cp_patch

            patches = [
                RuntimeMethodPatch.from_config(args, inbox, directory, model, config) for config in method_patches
            ]
            if gdn_cp:
                patches.append(gdn_cp_patch(args, inbox, directory, model))
            patches = [patch for patch in patches if patch is not None]
            bindings = set()
            for patch in patches:
                if patch.call_site in targets or bindings & patch.binding_keys:
                    raise ValueError(f"Duplicate runtime patch target or method: {patch.call_site}")
                bindings.update(patch.binding_keys)
                targets[patch.call_site] = patch
                call_sites[patch.call_site] = {
                    "abi": patch.abi,
                    "level": patch.level,
                    "method": patch.method,
                    "modules": len(patch.modules),
                    **patch.metadata,
                }
            if discover:
                methods = discover_methods(model, directory, inbox, exclude=bindings)
                if methods.keys() & targets.keys():
                    raise ValueError("Discovered method conflicts with a declared SFT target")
                targets.update(methods)
                call_sites.update(describe_methods(methods))
                if session.rank == 0:
                    publish_json(directory / "operator-inbox.json", {"directory": str(inbox)})
        if settings.get("runtime_optimizer"):
            from .operators.optimizer import RuntimeOptimizerPatch

            if inbox is None:
                raise ValueError("Optimizer runtime patches require a trusted artifact inbox")
            target = RuntimeOptimizerPatch(args, inbox, directory)
            if target.call_site in targets:
                raise ValueError(f"Duplicate SFT update target {target.call_site}")
            targets[target.call_site] = target
            call_sites[target.call_site] = {"abi": target.abi, "level": target.level}
        if inbox is not None and ce_enabled:
            from .operators.ce import ABI, CALL_SITE, RuntimeCrossEntropy

            if not args.sft_chunked_logits:
                raise ValueError("Runtime CE requires chunked SFT")
            if CALL_SITE in targets:
                raise ValueError(f"Duplicate SFT update call site {CALL_SITE}")
            targets[CALL_SITE] = RuntimeCrossEntropy(args, inbox, directory, model)
            call_sites[CALL_SITE] = {"abi": ABI, "level": 1}
            if settings.get("runtime_linear_ce"):
                from .operators.linear_ce import LINEAR_CE_ABI, LINEAR_CE_SITE, RuntimeLinearCrossEntropy

                if LINEAR_CE_SITE in targets:
                    raise ValueError(f"Duplicate SFT update target {LINEAR_CE_SITE}")
                targets[LINEAR_CE_SITE] = RuntimeLinearCrossEntropy(args, inbox, directory, model)
                call_sites[LINEAR_CE_SITE] = {"abi": LINEAR_CE_ABI, "level": 2}
            if levels := settings.get("runtime_linear_ce_levels"):
                from .operators.linear_ce import RuntimeLinearCERegion

                if levels not in ([3], [4], [3, 4]):
                    raise ValueError("runtime_linear_ce_levels must be [3], [4] or [3, 4]")
                for level in levels:
                    target = RuntimeLinearCERegion(args, inbox, directory, model, level)
                    if target.call_site in targets:
                        raise ValueError(f"Duplicate SFT update target {target.call_site}")
                    targets[target.call_site] = target
                    call_sites[target.call_site] = {"abi": target.abi, "level": level}
            if levels := settings.get("runtime_swiglu_levels"):
                from .operators.swiglu import RuntimeSwiGLU

                if levels not in ([3], [4], [3, 4]):
                    raise ValueError("runtime_swiglu_levels must be [3], [4] or [3, 4]")
                for level in levels:
                    target = RuntimeSwiGLU(args, inbox, directory, level)
                    if target.call_site in targets:
                        raise ValueError(f"Duplicate SFT update target {target.call_site}")
                    targets[target.call_site] = target
                    call_sites[target.call_site] = {"abi": target.abi, "level": level}

        if settings.get("megatron_fusions"):
            from .operators.fusions import OPTIONS, TARGET, MegatronFusions

            if TARGET in targets:
                raise ValueError(f"Duplicate SFT update target {TARGET}")
            targets[TARGET] = MegatronFusions(model, unfused_bda_baseline=settings.get("unfused_bda_baseline", False))
            call_sites[TARGET] = {"level": 1, "options": OPTIONS}
        if settings.get("megatron_recompute"):
            from .operators.recompute import GDN, TARGET, MegatronRecompute

            if TARGET in targets:
                raise ValueError(f"Duplicate SFT update target {TARGET}")
            if (
                getattr(args, "dynamic_context_parallel", False)
                or outer_artifact_level(model)
                or session.topology_enabled
                or resident_cp is not None
                or resident_ep is not None
            ):
                raise ValueError("Native recompute updates require an eager executor with fixed parallel groups")
            targets[TARGET] = MegatronRecompute(model)
            call_sites[TARGET] = {"level": 1, "options": [GDN]}
        if getattr(args, "pipeline_model_parallel_size", 1) > 1:
            for name in list(call_sites):
                target = targets[name]
                if getattr(target, "head", True) is None or not getattr(target, "layers", True):
                    del targets[name], call_sites[name]
            from megatron.core import mpu

            call_sites = session.pipeline_sites(call_sites, mpu.get_pipeline_model_parallel_rank())
            required = {config["call_site"] for config in method_patches}
            if gdn_cp:
                required.add("megatron.gdn_cp")
            if missing := required - call_sites.keys():
                raise ValueError(f"No pipeline stage owns {missing}")
        if reset := settings.get("resident_reset"):
            from .resident_reset import TARGET as reset_target

            call_sites[reset_target] = {"level": 1, "rebuilds_training_state": True, **reset}
        if call_sites and session.rank == 0:
            publish_json(directory / "call-sites.json", call_sites)
        if settings.get("capture_model_inputs", False):
            from .input_capture import SFTInputCapture

            if getattr(args, "dynamic_context_parallel", False):
                raise ValueError("Model-input capture currently requires static context parallelism")
            session.capture = SFTInputCapture(directory, group, args.num_rollout)
        if settings.get("runtime_profiling"):
            from .profile import SFTProfile

            capabilities = ["straggler"]
            if not args.use_pytorch_profiler:
                capabilities.append("torch")
            session.profile = SFTProfile(session, args.num_rollout, capabilities, settings.get("nsys_ranks", []))
        return session

    def __init__(
        self,
        directory: Path,
        group: dist.ProcessGroup,
        targets: dict[str, Target],
        cadence: int,
        rollback_depth: int = 1,
        *,
        join_revision: int | None = None,
        topology_enabled: bool = False,
        publisher: bool = True,
    ) -> None:
        self.directory = directory
        self.job_state = JobUpdateState(directory)
        self.group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.targets = targets
        self.absent_sites: set[str] = set()
        self.cadence = cadence
        self.revision = 0 if join_revision is None else join_revision
        self.topology_enabled = topology_enabled
        self.rollback_depth = rollback_depth
        self.closed = False
        self.capture = None
        self.profile = None
        self.trial = None
        self.resident_reset = None
        self.runtime_artifacts = False
        self.baseline: list[dict] = []
        self.history: list[tuple[str, PreparedUpdate]] = []
        self.plans: dict[str, tuple[str, Any, UpdatePlan]] = {}
        self.seen: str | None = None
        self.window_end: int | None = None
        self.verifying: tuple[dict[str, Any], PreparedUpdate] | None = None
        self.publisher = publisher and self.rank == 0
        if self.publisher and join_revision is None:
            self.job_state.initialize()

    @property
    def resident_reset_enabled(self) -> bool:
        return self.resident_reset is not None and not self.resident_reset.unavailable

    def pipeline_sites(self, local: dict, stage: int) -> dict:
        """Collect the union across stages, requiring consistent replicas
        within each stage."""
        rows = [None] * self.world_size
        dist.all_gather_object(rows, (stage, local), group=self.group)
        stages = {}
        merged = {}
        for stage, sites in rows:
            if stages.setdefault(stage, sites.keys()) != sites.keys():
                raise ValueError(f"Inconsistent operator discovery on pipeline stage {stage}")
            for name, fields in sites.items():
                entry = merged.setdefault(name, {**fields, "pipeline_stages": []})
                if any(entry.get(key) != fields.get(key) for key in ("abi", "level", "entry_point", "method")):
                    raise ValueError(f"Conflicting pipeline operator contracts for {name}")
                if stage not in entry["pipeline_stages"]:
                    entry["pipeline_stages"].append(stage)
        self.absent_sites = merged.keys() - local.keys()
        return merged

    def rejoin_topology(self, revision: int) -> None:
        if not self.topology_enabled or self.closed or self.history or self.verifying:
            raise RuntimeError("An active resident update prevents this worker from rejoining a topology trial")
        self.revision = revision
        self.plans.clear()
        self.baseline.clear()
        self.seen = None

    def _commit_revision(
        self, receipt: dict, phase: str, *, rollback_of: str | None = None, recovered: bool = False
    ) -> None:
        receipt["phase"] = phase

        def publish():
            if self.publisher:
                return self.job_state.commit(
                    self.revision,
                    receipt,
                    rollback_of=rollback_of,
                    recovered=recovered,
                    retained_undo=self.history[-1][0] if self.history else None,
                )

        _, reports = self._collect(publish)
        if self._failed(reports):
            raise RuntimeError(f"Could not publish the Megatron update revision: {reports}")
        self.revision = reports[0]["value"]
        self.plans.clear()

    def _receipt(self, receipt: dict[str, Any], phase: str, **fields: Any) -> None:
        receipt.update(fields, phase=phase, active_revision=self.revision)
        if self.publisher:
            publish_json(request_file(self.directory, receipt["id"], "receipt"), receipt)

    def _collect(self, function: Callable[[], Any]) -> tuple[Any, list[dict[str, Any]]]:
        started = time.monotonic()
        result = None
        error = None
        try:
            result = function()
        except (Exception, SystemExit) as exc:
            error = f"{type(exc).__name__}: {exc}"
        reports = [None] * dist.get_world_size(self.group)
        value = result.identity if isinstance(result, PreparedUpdate) else result
        if isinstance(value, UpdatePlan):
            value = asdict(value)
        dist.all_gather_object(
            reports,
            {"rank": self.rank, "error": error, "value": value, "elapsed_s": time.monotonic() - started},
            group=self.group,
        )
        return result, reports

    @staticmethod
    def _failed(reports: list[dict[str, Any]]) -> bool:
        return any(report["error"] is not None for report in reports)

    @staticmethod
    def _verified(reports: list[dict]) -> bool:
        if MegatronUpdateSession._failed(reports):
            return False
        owners = [row["value"] for row in reports if row["value"].get("participating", True)]
        return bool(owners) and all(value["executed"] for value in owners)

    def _plan(self, target: str, candidate: Any) -> UpdatePlan:
        if target not in self.targets:
            raise ValueError(f"Unknown Megatron update target {target!r}")
        return self.targets[target].plan(candidate)

    def _next_command(self, wait: bool) -> dict | None:
        # Only the publisher polls. Other ranks wait on the same bounded broadcast.
        deadline = time.monotonic() + (8 if wait else 0)
        while True:
            command = read_json(self.directory / "pending.json")
            if command and command["id"] != self.seen:
                if self.topology_enabled and topology_source(self.directory, command):
                    return None
                return command
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.02)

    def before_step(self, step: int, *, profile_only: bool = False) -> None:
        if step % self.cadence and (self.profile is None or self.profile.active is None):
            return
        message = [None, None, None]
        if self.publisher:
            try:
                if not profile_only and not step % self.cadence:
                    message[0] = self._next_command(step == self.window_end)
                if self.profile is not None:
                    message[2] = read_json(self.profile.directory / "pending.json")
            except (OSError, ValueError) as exc:
                message[1] = str(exc)
        dist.broadcast_object_list(message, src=0, group=self.group)
        request, transport_error, profile_command = message
        if transport_error is not None:
            raise RuntimeError(f"Cannot read SFT update inbox: {transport_error}")
        if self.profile is not None:
            self.profile.prepare(profile_command, step)
        # At most rollback -> plan -> apply. Preserve all revision and rank checks.
        for index in range(3):
            if request is None:
                return
            previous = self.revision
            self.dispatch(request, step)
            if request["action"] == "apply":
                return
            if request["action"] == "rollback":
                if self.window_end is None or self.revision == previous:
                    return
                self.window_end = None
            else:
                planned = self.plans.get(request["id"])
                if planned is None or not planned[2].supported:
                    return
                # Replay owns its own window. Wait for apply here, before consuming another live batch.
                target = self.targets.get(request["target"])
                if target is None or (target is not self.resident_reset and not getattr(target, "window_steps", 0)):
                    return
            if index == 2:
                return
            followup = [None, None]
            if self.publisher:
                try:
                    followup[0] = self._next_command(True)
                except (OSError, ValueError) as exc:
                    followup[1] = str(exc)
            dist.broadcast_object_list(followup, src=0, group=self.group)
            request, error = followup
            if error:
                raise RuntimeError(f"Cannot read SFT update inbox: {error}")

    def dispatch(self, request: dict | None, step: int) -> None:
        if request is None or request["id"] == self.seen:
            return
        self.seen = request["id"]
        receipt = {"id": self.seen, "step": step, "action": request["action"]}
        if request["expected_revision"] != self.revision:
            self._receipt(receipt, "conflict", error="Active revision changed")
            return
        if request["action"] == "rollback":
            self._rollback(request["update_id"], receipt)
            return
        if request["action"] == "plan":
            target, candidate = request["target"], request["candidate"]
        else:
            cached = self.plans.get(request["plan_id"])
            if cached is None:
                self._receipt(receipt, "refused", error="Plan is not available in this session")
                return
            target, candidate, _ = cached
        # Non-owning stages vote at every boundary but cannot bind or execute the operator.
        absent = target in self.absent_sites
        plan, reports = self._collect(lambda: None if absent else self._plan(target, candidate))
        receipt.update(target=target, plan_ranks=reports)
        plans = [report["value"] for report in reports if report["value"] is not None]
        if self._failed(reports) or not plans or any(value != plans[0] for value in plans):
            self._receipt(receipt, "refused", error="Ranks could not agree on the update plan")
            return
        if absent:
            plan = UpdatePlan(**{**plans[0], "artifacts": tuple(plans[0]["artifacts"])})
        receipt["plan"] = asdict(plan)
        if request["action"] == "plan":
            self.plans[self.seen] = (target, candidate, plan)
            self._receipt(receipt, "planned")
            return
        runtime_artifact = plan.artifact_sha256 is not None
        trial = request.get("trial")
        needs_trial = plan.requires_trial
        if needs_trial or trial is not None:
            try:
                validate_trial(trial)
                if not needs_trial:
                    raise ValueError("This target does not support a gated runtime trial")
                if runtime_artifact and trial.get("artifact_sha256") != plan.artifact_sha256:
                    raise ValueError("Trial must identify the planned runtime artifact digest")
                if not runtime_artifact and "artifact_sha256" in trial:
                    raise ValueError("A native fusion trial accepts the option value directly")
                baseline = self.baseline
                if "min_peak_memory_reduction_bytes" in trial:
                    baseline = [row for row in baseline if "peak_allocated_bytes" in row]
                if len(baseline) < 3:
                    raise ValueError("Trial requires three comparable measured baseline steps for its objective")
            except (ValueError, OverflowError) as exc:
                self._receipt(receipt, "refused", error=str(exc))
                return
        if (
            plan != cached[2]
            or not plan.supported
            or not 0 <= plan.level <= 4
            or not (plan.preserves_storage or plan.rebuilds_training_state)
        ):
            self._receipt(
                receipt,
                "refused",
                error=plan.reason or "Plan changed or cannot be applied with resident training state",
            )
            return

        if self.resident_reset is not None and self.targets.get(target) is self.resident_reset:
            self.resident_reset.start(receipt, request, candidate)
            return

        def prepare() -> PreparedUpdate | None:
            self._drain_device()
            if absent:
                return None
            result = self.targets[target].prepare(candidate)
            self._drain_device()
            return result

        prepare_started_ns = time.time_ns()
        prepared, reports = self._collect(prepare)
        receipt["prepare_ranks"] = reports
        identities = [row["value"] for row in reports if row["value"] is not None]
        if self._failed(reports) or not identities or any(value != identities[0] for value in identities):
            self._receipt(receipt, "refused", error="Ranks could not prepare the same artifact")
            return
        if absent:
            prepared = PreparedUpdate(identities[0], lambda: None, lambda: None, lambda: {"participating": False})
        _, reports = self._collect(prepared.commit)
        receipt["commit_ranks"] = reports
        if self._failed(reports):
            self._repair(prepared.rollback_checked, receipt)
            return
        self.history.append((self.seen, prepared))
        if "submitted_ns" in request:
            receipt["submitted_ns"] = request["submitted_ns"]
            ready_ns = time.time_ns()
            receipt["seconds"] = {
                "wait_boundary": (prepare_started_ns - request["submitted_ns"]) / 1e9,
                "boundary_to_ready": (ready_ns - prepare_started_ns) / 1e9,
                "cutover": (ready_ns - request["submitted_ns"]) / 1e9,
            }
        self._commit_revision(receipt, "awaiting_execution")
        self.verifying = (receipt, prepared)
        window = getattr(self.targets.get(target), "window_steps", 0)
        self.window_end = step + window if window and trial is None else None
        if trial is not None:
            self.trial = {
                "policy": trial,
                "committed_steps": 0,
                "samples": [],
                "baseline": baseline[-5:],
                "timing_scope": "synchronized_megatron_train",
            }
        self.baseline.clear()

    def _repair(
        self, undo: Callable[[], None], receipt: dict[str, Any], *, restored_phase: str = "rolled_back"
    ) -> None:
        _, reports = self._collect(undo)
        if self._failed(reports):
            self.trial = None
            self.close()
            self._receipt(receipt, "in_doubt", rollback_ranks=reports)
            raise RuntimeError("Megatron update rollback could not be confirmed on all ranks")
        self._receipt(receipt, restored_phase, rollback_ranks=reports)

    def _rollback(self, identifier: str, receipt: dict[str, Any]) -> None:
        if not self.history or self.history[-1][0] != identifier:
            self._receipt(receipt, "conflict", error="Only the active update can be rolled back")
            return
        _, prepared = self.history[-1]

        def restore() -> None:
            self._drain_device()
            prepared.rollback_checked()

        _, reports = self._collect(restore)
        receipt["commit_ranks"] = reports
        if self._failed(reports):
            self._repair(prepared.commit, receipt, restored_phase="refused")
            return
        if self.verifying is not None:
            self._receipt(
                self.verifying[0],
                "rolled_back",
                error="Explicit rollback",
                trial=self.trial,
                restored_revision=self.revision + 1,
            )
            self.trial = None
            self.verifying = None
        self.history.pop()
        self.baseline.clear()
        self._commit_revision(receipt, "rolled_back", rollback_of=identifier)

    @staticmethod
    def _drain_device() -> None:
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()

    def close(self) -> None:
        if self.profile is not None and self.profile.active is not None:
            self.profile.finish("failed", error="Job ended before capture completed")
        if self.trial is not None:
            self.reject_trial("Job ended before trial acceptance")
        self.closed = True
        if self.publisher:
            self.job_state.close(self.revision)

    def reject_trial(self, reason: str) -> None:
        self._reject_verification(reason)

    def _reject_verification(self, reason: str) -> None:
        receipt, prepared = self.verifying
        _, reports = self._collect(prepared.rollback_checked)
        if self._failed(reports):
            self.trial = None
            self.close()
            self._receipt(receipt, "in_doubt", rollback_ranks=reports)
            raise RuntimeError("Verification rollback failed")
        self.history.pop()
        self.baseline.clear()
        receipt.update(error=reason, rollback_ranks=reports, trial=self.trial)
        self._commit_revision(receipt, "rolled_back", rollback_of=receipt["id"])
        self.trial = None
        self.verifying = None

    def train_step(
        self,
        args: Namespace,
        optimizer: Any,
        train: Callable[..., None],
        *,
        step: int,
        single_update: bool,
        rewindable: bool,
        total_lengths: Sequence[int],
        profiler_active: bool,
    ) -> None:
        from megatron.core import mpu

        options = {}
        peaks = []
        if self.runtime_artifacts and single_update:
            options["allocated_peaks"] = peaks
        reset = self.resident_reset
        if reset is not None:
            options["log_rollout_id"] = step + reset.extra_steps
        if self.capture is not None and not (reset and reset.active) and self.capture.start(step, self.revision):
            if single_update:
                options["input_capture"] = self.capture.record
            else:
                self.capture.error = "Model-input capture requires one optimizer update per rollout"
        recording = reset is not None and reset.recording
        if recording:
            reset.inputs = []
            capture = options.get("input_capture")

            def record(forward_kwargs: dict, batch: dict) -> None:
                reset.capture(forward_kwargs, batch)
                if capture is not None:
                    capture(forward_kwargs, batch)

            options["input_capture"] = record
        profile = self.profile.capture(step) if self.profile is not None else nullcontext(False)
        with profile as profiled, timer("actor_train"):
            measurement = None
            tokens = 0
            if self.runtime_artifacts or recording:
                measurement = run_measured_step(self, optimizer, partial(train, **options), rewindable=rewindable)
                if (
                    mpu.get_tensor_model_parallel_rank() == 0
                    and mpu.get_context_parallel_rank() == 0
                    and mpu.is_pipeline_last_stage(ignore_virtual=True)
                ):
                    tokens = int(sum(total_lengths))
            else:
                train(**options)
            self.after_step(
                measurement,
                step=step,
                captured=profiler_active
                or profiled
                or (self.capture is not None and self.capture.request is not None),
                local_tokens=tokens,
                peak_allocated_bytes=peaks[0] if len(peaks) == 1 else None,
            )
        if recording:
            reset.observe(step, measurement)
        if self.capture is not None:
            self.capture.finish()
        if step + 1 >= args.num_rollout and not (reset and reset.active):
            self.close()

    def after_step(
        self,
        measurement: MeasuredStep | None = None,
        *,
        captured: bool = False,
        local_tokens: int = 0,
        peak_allocated_bytes: int | None = None,
        step: int = 0,
    ) -> None:
        sample = None
        committed = False
        if self.runtime_artifacts:
            rows = [None] * self.world_size
            dist.all_gather_object(rows, (measurement, captured, local_tokens, peak_allocated_bytes), group=self.group)
            committed = all(item is not None and item.optimizer_updated for item, *_ in rows)
            if (
                committed
                and step >= 2
                and all(
                    not captured and item.elapsed is not None and item.loss is not None and item.grad_norm is not None
                    for item, captured, _, _ in rows
                )
            ):
                tokens = sum(row[2] for row in rows)
                if tokens > 0:
                    sample = {"step": step, "seconds": max(row[0].elapsed for row in rows), "tokens": tokens}
                    if all(row[3] is not None for row in rows):
                        sample["peak_allocated_bytes"] = max(row[3] for row in rows)
        if self.verifying is None:
            if sample is not None:
                self.baseline.append(sample)
                del self.baseline[:-5]
            return
        receipt, prepared = self.verifying
        if self.trial is not None:
            _, reports = self._collect(prepared.execution_witness)
            verified = self._verified(reports)
            receipt["execution_ranks"] = reports
            if committed and not verified:
                self.reject_trial("Runtime implementation execution could not be confirmed")
                return
            trial = self.trial
            if committed and "submitted_ns" in receipt and "first_valid_result" not in receipt["seconds"]:
                receipt["seconds"]["first_valid_result"] = (time.time_ns() - receipt["submitted_ns"]) / 1e9
            trial["committed_steps"] += int(committed)
            policy = trial["policy"]
            warmup = policy.get("warmup_steps", 1)
            if trial["committed_steps"] > warmup and sample is not None:
                if "min_peak_memory_reduction_bytes" in policy and "peak_allocated_bytes" not in sample:
                    self.reject_trial("Candidate step did not provide peak allocated memory on all ranks")
                    return
                trial["samples"].append({**sample, "loss": measurement.loss, "grad_norm": measurement.grad_norm})
            if len(trial["samples"]) < policy["steps"]:
                if step >= receipt["step"] + warmup + policy["steps"] + 5:
                    self.reject_trial("Trial exceeded its step budget")
                    return
                self._receipt(receipt, "trial_running", trial=trial)
                return
            if reason := evaluate_trial(trial):
                self.reject_trial(reason)
                return
            if "submitted_ns" in receipt:
                receipt["seconds"]["trial_complete"] = (time.time_ns() - receipt["submitted_ns"]) / 1e9
            del self.history[: -self.rollback_depth]
            self._receipt(receipt, "verified", trial=trial)
            self.trial = None
            self.verifying = None
            return
        _, reports = self._collect(
            lambda: dict(prepared.execution_witness(), rollback_on_unverified=prepared.rollback_on_unverified)
        )
        verified = self._verified(reports)
        if not verified and (
            self._failed(reports) or any(report["value"]["rollback_on_unverified"] for report in reports)
        ):
            receipt["execution_ranks"] = reports
            self.window_end = None
            self._reject_verification("Update execution could not be confirmed on all ranks")
            return
        self.verifying = None
        if verified and "submitted_ns" in receipt:
            receipt["seconds"]["first_valid_result"] = (time.time_ns() - receipt["submitted_ns"]) / 1e9
        del self.history[: -self.rollback_depth]
        self._receipt(receipt, "verified" if verified else "unverified", execution_ranks=reports)


# Keep the existing SFT import and factory API.
SFTUpdateSession = MegatronUpdateSession


def create_sft_session(actor: Any, group: Any) -> MegatronUpdateSession:
    args = actor.args
    resident_cp = None
    if args.sft_updates.get("resident_context_parallel"):
        from relax.hot_tune.megatron.parallel.resident_cp import ResidentContextParallel

        resident_cp = ResidentContextParallel(args, actor.model, actor.optimizer, actor.opt_param_scheduler)
    resident_ep = None
    if args.sft_updates.get("resident_expert_parallel"):
        from relax.hot_tune.megatron.parallel.resident_ep import ResidentExpertParallel

        resident_ep = ResidentExpertParallel(actor)
    session = MegatronUpdateSession.from_args(
        args, actor.model, group, resident_cp=resident_cp, resident_ep=resident_ep
    )
    if "resident_reset" in args.sft_updates:
        from megatron.core.optimizer.optimizer import ChainedOptimizer

        from .resident_reset import TARGET, ResidentReset

        if TARGET in session.targets:
            raise ValueError(f"Duplicate update target {TARGET}")
        session.resident_reset = ResidentReset(actor, session, args.sft_updates["resident_reset"])
        if type(actor.optimizer) is not ChainedOptimizer:
            session.resident_reset.unavailable = "Requires measurable Megatron ChainedOptimizer updates"
        session.targets[TARGET] = session.resident_reset
    return session
