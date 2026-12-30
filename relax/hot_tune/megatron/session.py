# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import time
from argparse import Namespace
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from relax.hot_tune.protocol import PreparedUpdate, Target, UpdatePlan
from relax.hot_tune.state import JobUpdateState, publish_json, read_json, request_file
from relax.hot_tune.trial import evaluate_trial, validate_trial

from .state import topology_source
from .trial_step import MeasuredStep, collect_measurement


def run_on_leader(group: dist.ProcessGroup, operation: Callable[[], Any]) -> Any:
    """All ranks enter together. Propagate leader I/O failures before the next collective."""
    if dist.get_world_size(group) == 1:
        return operation()
    message = [None, None]
    if dist.get_rank(group) == 0:
        try:
            message[0] = operation()
        except Exception as exc:
            message[1] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(message, src=dist.get_global_rank(group, 0), group=group)
    if message[1] is not None:
        raise RuntimeError(message[1])
    return message[0]


class MegatronUpdateSession:
    """Run all update transactions on the resident training thread."""

    @classmethod
    def from_args(
        cls, args: Namespace, model: Sequence[torch.nn.Module], group: dist.ProcessGroup
    ) -> "MegatronUpdateSession | None":
        """Compatibility entry for existing SFT integrations."""
        from relax.hot_tune.sft.session import build_sft_session

        return build_sft_session(args, model, group)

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
        self.measure_trials = False
        self.baseline: list[dict] = []
        self.history: list[tuple[str, PreparedUpdate]] = []
        self.plans: dict[str, tuple[str, Any, UpdatePlan]] = {}
        self.seen: str | None = None
        self.window_end: int | None = None
        self.verifying: tuple[dict[str, Any], PreparedUpdate] | None = None
        self.publisher = publisher and self.rank == 0
        if publisher and join_revision is None:
            run_on_leader(group, self.job_state.initialize)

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

    def commit_revision(
        self,
        receipt: dict,
        phase: str,
        *,
        rollback_of: str | None = None,
        recovered: bool = False,
        paired_receipt: dict | None = None,
    ) -> None:
        receipt["phase"] = phase

        def publish():
            if self.publisher:
                return self.job_state.commit(
                    self.revision,
                    receipt,
                    rollback_of=rollback_of,
                    paired_receipt=paired_receipt,
                    recovered=recovered,
                    retained_undo=self.history[-1][0] if self.history else None,
                )

        _, reports = self.collect_reports(publish)
        if self.has_failures(reports):
            # The state may already be committed even though publishing its receipt failed.
            if self.publisher:
                if self.job_state.read()["active_revision"] == self.revision:
                    original = paired_receipt if paired_receipt and paired_receipt["id"] == rollback_of else receipt
                    failure = dict(original, phase="in_doubt", error=reports[0]["error"])
                    self.job_state.close(self.revision, failure=failure, expected_update=rollback_of)
                elif receipt.get("active_revision") == self.revision + 1:
                    failure = (
                        dict(receipt, error=reports[0]["error"]) if phase in ("awaiting_execution", "ready") else None
                    )
                    self.job_state.close(self.revision + 1, failure=failure)
            raise RuntimeError(f"Could not publish the Megatron update revision: {reports}")
        self.revision = reports[0]["value"]
        self.plans.clear()

    def write_receipt(self, receipt: dict[str, Any], phase: str, **fields: Any) -> None:
        receipt.update(fields, phase=phase, active_revision=self.revision)

        def publish() -> None:
            if self.publisher:
                publish_json(request_file(self.directory, receipt["id"], "receipt"), receipt)

        # All participants must leave this boundary together before the next collective (e.g. profiler export).
        _, reports = self.collect_reports(publish)
        if self.has_failures(reports):
            raise RuntimeError(f"Could not publish the Megatron update receipt: {reports}")

    def collect_reports(self, function: Callable[[], Any]) -> tuple[Any, list[dict[str, Any]]]:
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
    def has_failures(reports: list[dict[str, Any]]) -> bool:
        return any(report["error"] is not None for report in reports)

    @staticmethod
    def execution_verified(reports: list[dict]) -> bool:
        if MegatronUpdateSession.has_failures(reports):
            return False
        owners = [row["value"] for row in reports if row["value"].get("participating", True)]
        return bool(owners) and all(value["executed"] for value in owners)

    def _plan(self, target: str, candidate: Any) -> UpdatePlan:
        if target not in self.targets:
            raise ValueError(f"Unknown Megatron update target {target!r}")
        return self.targets[target].plan(candidate)

    def poll_command(self, wait: bool) -> dict | None:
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
                    message[0] = self.poll_command(step == self.window_end)
                if self.profile is not None:
                    message[2] = read_json(self.profile.directory / "pending.json")
            except (OSError, ValueError) as exc:
                message[1] = str(exc)
        dist.broadcast_object_list(message, src=0, group=self.group)
        request, transport_error, profile_command = message
        if transport_error is not None:
            raise RuntimeError(f"Cannot read Megatron update inbox: {transport_error}")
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
                    followup[0] = self.poll_command(True)
                except (OSError, ValueError) as exc:
                    followup[1] = str(exc)
            dist.broadcast_object_list(followup, src=0, group=self.group)
            request, error = followup
            if error:
                raise RuntimeError(f"Cannot read Megatron update inbox: {error}")

    def dispatch(self, request: dict | None, step: int) -> None:
        if request is None or request["id"] == self.seen:
            return
        self.seen = request["id"]
        receipt = {"id": self.seen, "step": step, "action": request["action"]}
        if request["expected_revision"] != self.revision:
            self.write_receipt(receipt, "conflict", error="Active revision changed")
            return
        if request["action"] == "rollback":
            self._rollback(request["update_id"], receipt)
            return
        if request["action"] == "plan":
            target, candidate = request["target"], request["candidate"]
        else:
            cached = self.plans.get(request["plan_id"])
            if cached is None:
                self.write_receipt(receipt, "refused", error="Plan is not available in this session")
                return
            target, candidate, _ = cached
        # Non-owning stages vote at every boundary but cannot bind or execute the operator.
        absent = target in self.absent_sites
        plan, reports = self.collect_reports(lambda: None if absent else self._plan(target, candidate))
        receipt.update(target=target, plan_ranks=reports)
        plans = [report["value"] for report in reports if report["value"] is not None]
        if self.has_failures(reports) or not plans or any(value != plans[0] for value in plans):
            self.write_receipt(receipt, "refused", error="Ranks could not agree on the update plan")
            return
        if absent:
            plan = UpdatePlan(**{**plans[0], "artifacts": tuple(plans[0]["artifacts"])})
        receipt["plan"] = asdict(plan)
        if request["action"] == "plan":
            self.plans[self.seen] = (target, candidate, plan)
            self.write_receipt(receipt, "planned", candidate=candidate)
            return
        if self.resident_reset_enabled and step < self.resident_reset.limit:
            self.write_receipt(receipt, "refused", error="Wait for the initial SFT recording to finish")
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
                self.write_receipt(receipt, "refused", error=str(exc))
                return
        if (
            plan != cached[2]
            or not plan.supported
            or not 0 <= plan.level <= 4
            or not (plan.preserves_storage or plan.rebuilds_training_state)
        ):
            self.write_receipt(
                receipt,
                "refused",
                error=plan.reason or "Plan changed or cannot be applied with resident training state",
            )
            return

        if self.resident_reset is not None and self.targets.get(target) is self.resident_reset:
            self.resident_reset.start(receipt, request, candidate)
            return

        def prepare() -> PreparedUpdate | None:
            self.drain_device()
            if absent:
                return None
            result = self.targets[target].prepare(candidate)
            self.drain_device()
            return result

        prepare_started_ns = time.time_ns()
        prepared, reports = self.collect_reports(prepare)
        receipt["prepare_ranks"] = reports
        identities = [row["value"] for row in reports if row["value"] is not None]
        if self.has_failures(reports) or not identities or any(value != identities[0] for value in identities):
            self.write_receipt(receipt, "refused", error="Ranks could not prepare the same artifact")
            return
        if absent:
            prepared = PreparedUpdate(identities[0], lambda: None, lambda: None, lambda: {"participating": False})
        _, reports = self.collect_reports(prepared.commit)
        receipt["commit_ranks"] = reports
        if self.has_failures(reports):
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
        self.commit_revision(receipt, "awaiting_execution")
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
        _, reports = self.collect_reports(undo)
        if self.has_failures(reports):
            self.close_collectively(receipt, rollback_ranks=reports)
            raise RuntimeError("Megatron update rollback could not be confirmed on all ranks")
        self.write_receipt(receipt, restored_phase, rollback_ranks=reports)

    def _rollback(self, identifier: str, receipt: dict[str, Any]) -> None:
        if not self.history or self.history[-1][0] != identifier:
            self.write_receipt(receipt, "conflict", error="Only the active update can be rolled back")
            return
        _, prepared = self.history[-1]

        def restore() -> None:
            self.drain_device()
            prepared.rollback_checked()

        _, reports = self.collect_reports(restore)
        receipt["commit_ranks"] = reports
        if self.has_failures(reports):
            self._repair(prepared.commit, receipt, restored_phase="refused")
            return
        interrupted = None
        if self.verifying is not None:
            interrupted = dict(self.verifying[0], phase="rolled_back", error="Explicit rollback", trial=self.trial)
            self.trial = None
            self.verifying = None
        self.history.pop()
        self.baseline.clear()
        self.commit_revision(receipt, "rolled_back", rollback_of=identifier, paired_receipt=interrupted)

    @staticmethod
    def drain_device() -> None:
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()

    def close(self, *, failure: dict | None = None) -> None:
        if self.trial is not None:
            self.reject_trial("Job ended before trial acceptance")
        self.closed = True
        try:
            if self.publisher:
                self.job_state.close(self.revision, failure=failure)
        finally:
            if self.resident_reset is not None:
                self.resident_reset.initial = None
            if self.profile is not None and self.profile.active is not None:
                self.profile.fail_local("Job ended before capture completed")

    def close_collectively(self, receipt: dict | None = None, **evidence: Any) -> None:
        failure = None
        if receipt is not None:
            self.trial = None
            failure = dict(receipt, phase="in_doubt", **evidence)
        _, reports = self.collect_reports(lambda: self.close(failure=failure))
        if self.has_failures(reports):
            raise RuntimeError(f"Could not close the Megatron update session: {reports}")

    def reject_trial(self, reason: str) -> None:
        self._reject_verification(reason)

    def _reject_verification(self, reason: str) -> None:
        receipt, prepared = self.verifying
        _, reports = self.collect_reports(prepared.rollback_checked)
        if self.has_failures(reports):
            self.close_collectively(receipt, rollback_ranks=reports)
            raise RuntimeError("Verification rollback failed")
        self.history.pop()
        self.baseline.clear()
        receipt.update(error=reason, rollback_ranks=reports, trial=self.trial)
        self.commit_revision(receipt, "rolled_back", rollback_of=receipt["id"])
        self.trial = None
        self.verifying = None

    def after_step(
        self,
        measurement: MeasuredStep | None = None,
        *,
        captured: bool = False,
        local_tokens: int = 0,
        peak_allocated_bytes: int | None = None,
        step: int = 0,
    ) -> None:
        sample, committed = (None, False)
        if self.measure_trials:
            sample, committed = collect_measurement(
                self.group, measurement, captured, local_tokens, peak_allocated_bytes, step
            )
        if self.verifying is None:
            if sample is not None:
                self.baseline.append(sample)
                del self.baseline[:-5]
            return
        receipt, prepared = self.verifying
        if self.trial is not None:
            _, reports = self.collect_reports(prepared.execution_witness)
            verified = self.execution_verified(reports)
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
                self.write_receipt(receipt, "trial_running", trial=trial)
                return
            if reason := evaluate_trial(trial):
                self.reject_trial(reason)
                return
            if "submitted_ns" in receipt:
                receipt["seconds"]["trial_complete"] = (time.time_ns() - receipt["submitted_ns"]) / 1e9
            del self.history[: -self.rollback_depth]
            self.write_receipt(receipt, "verified", trial=trial)
            self.trial = None
            self.verifying = None
            return
        _, reports = self.collect_reports(
            lambda: dict(prepared.execution_witness(), rollback_on_unverified=prepared.rollback_on_unverified)
        )
        verified = self.execution_verified(reports)
        if not verified and (
            self.has_failures(reports) or any(report["value"]["rollback_on_unverified"] for report in reports)
        ):
            receipt["execution_ranks"] = reports
            self.window_end = None
            self._reject_verification("Update execution could not be confirmed on all ranks")
            return
        self.verifying = None
        if verified and "submitted_ns" in receipt:
            receipt["seconds"]["first_valid_result"] = (time.time_ns() - receipt["submitted_ns"]) / 1e9
        del self.history[: -self.rollback_depth]
        self.write_receipt(receipt, "verified" if verified else "unverified", execution_ranks=reports)


# Keep the existing SFT import and factory API.
SFTUpdateSession = MegatronUpdateSession
