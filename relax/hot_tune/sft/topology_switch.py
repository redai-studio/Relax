# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import math
import time
import uuid
from argparse import Namespace
from collections.abc import Callable
from pathlib import Path
from threading import Event
from typing import Any

from relax.distributed.ray.actor_group import TrainGroupCleanupError
from relax.hot_tune.megatron.state import prepare_profile_restart, topology_source
from relax.hot_tune.state import JobUpdateState, publish_json, read_json, request_file
from relax.utils.data.packing import validate_token_budgets


class SFTTopologySwitch:
    """Coordinate same-placement training-group changes at the Actor step
    boundary."""

    def __init__(self, directory: Path, world_size: int, timeout: float, *, followup_wait: float = 0) -> None:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Parallel initialization timeout must be positive and finite")
        if not math.isfinite(followup_wait) or followup_wait < 0:
            raise ValueError("Parallel trial follow-up wait must be nonnegative and finite")
        self.directory = directory
        self.job_state = JobUpdateState(directory)
        self.world_size = world_size
        self.timeout = timeout
        self.result: dict[str, Any] | None = None
        self.followup_wait = followup_wait
        self._followup_ready = Event()
        self._await_followup = False

    def notify_followup(self) -> None:
        self._followup_ready.set()

    def wait_followup(self) -> None:
        if self._await_followup:
            self._await_followup = False
            self._followup_ready.wait(self.followup_wait)

    def _write(self, receipt: dict) -> None:
        publish_json(request_file(self.directory, receipt["id"], "receipt"), receipt)

    @staticmethod
    def _mark_ready(receipt: dict) -> None:
        ready_ns = time.time_ns()
        receipt["ready_ns"] = ready_ns
        receipt["seconds"]["cutover"] = (ready_ns - receipt["submitted_ns"]) / 1e9
        receipt["seconds"]["boundary_to_ready"] = (ready_ns - receipt["boundary_ns"]) / 1e9

    def _prepare(self, args: Namespace, request: dict, source: dict, state: dict, step: int) -> tuple[Namespace, dict]:
        from relax.hot_tune.megatron.parallel.topology import parallel_layout, resolve_sft_topology
        from relax.hot_tune.megatron.reconfigure import sft_changes

        revision = state["active_revision"]
        if request["expected_revision"] != revision:
            raise ValueError("Active revision changed")
        if state.get("active_update") and not state.get("topology_update"):
            raise ValueError("Restore the resident update before rebuilding the training group")
        if request.get("trial"):
            raise ValueError("Training group updates use the session's normal full-step measurement")
        previous = parallel_layout(args)
        restored_update = None
        if request["action"] == "rollback":
            record = read_json(request_file(self.directory, request["update_id"], "receipt"))
            axes, settings = record["previous_layout"], record.get("previous_settings", {})
            restored_update = record.get("previous_update")
        else:
            axes, settings = sft_changes(args, source["target"], source["candidate"])
        previous_settings = {key: getattr(args, key) for key in settings}
        target = resolve_sft_topology(args, axes or previous, self.world_size)
        vars(target).update(settings)
        validate_token_budgets(target)
        packing = (getattr(target, "sft_updates", None) or {}).get("initial_packing")
        if packing:
            validate_token_budgets(Namespace(**(vars(target) | packing)))
        layout = parallel_layout(target)
        if layout == previous and settings == previous_settings:
            raise ValueError("Requested configuration is already active")
        return target, {
            "id": request["id"],
            "step": step,
            "action": request["action"],
            "active_revision": revision,
            "target": source["target"],
            "role": "actor",
            "rebuild": ["actor"],
            "layout": layout,
            "previous_layout": previous,
            "settings": settings,
            "previous_settings": previous_settings,
            "previous_update": state.get("active_update"),
            "restored_update": restored_update,
            "gpu_budget": self.world_size,
        }

    def plan(self, args: Namespace, step: int, identifier: str) -> None:
        with self.job_state.locked():
            if read_json(request_file(self.directory, identifier, "receipt")):
                return
            request = read_json(request_file(self.directory, identifier, "request"))
            state = self.job_state.read()
            self._plan(args, step, request, state)

    def _plan(self, args: Namespace, step: int, request: dict, state: dict) -> None:
        try:
            _, receipt = self._prepare(args, request, request, state, step)
        except ValueError as exc:
            self._refused(request, state, step, exc)
            return
        reuse = ["placement", "preprocessed_samples"]
        self._write(
            dict(
                receipt,
                phase="planned",
                plan={
                    "level": 6,
                    "rebuild": ["actor"],
                    "settings": receipt["settings"],
                    "layout": receipt["layout"],
                    "supported": True,
                    "preserves_weights": False,
                    "preserves_gradients": False,
                    "preserves_optimizer": False,
                    "reuse": reuse,
                },
            )
        )

    def _refused(self, request: dict, state: dict, step: int, error: ValueError) -> None:
        self._write(
            {
                "id": request["id"],
                "step": step,
                "phase": "refused",
                "active_revision": state["active_revision"],
                "error": str(error),
            }
        )

    def before_step(
        self,
        args: Namespace,
        step: int,
        finish_data: Callable,
        stop_group: Callable[[], None],
        start_group: Callable,
    ) -> Namespace:
        from relax.hot_tune.megatron.parallel.topology import resolve_sft_topology

        boundary_ns = time.time_ns()
        with self.job_state.locked():
            request = read_json(self.directory / "pending.json")
            if not request or read_json(request_file(self.directory, request["id"], "receipt")):
                return args
            source = topology_source(self.directory, request)
            if not source:
                return args
            state = self.job_state.read()
            if request["action"] == "plan":
                self._plan(args, step, request, state)
                return args
            try:
                target, receipt = self._prepare(args, request, source, state, step)
            except ValueError as exc:
                self._refused(request, state, step, exc)
                return args
            revision = state["active_revision"]
            if not prepare_profile_restart(self.directory):
                self._write(dict(receipt, phase="refused", error="A profile is in flight"))
                return args
            self._write(dict(receipt, phase="switching"))
            state = self.job_state.begin_switch(state)

        started = time.monotonic()
        submitted_ns = request["submitted_ns"]
        receipt["submitted_ns"] = submitted_ns
        receipt["boundary_ns"] = max(boundary_ns, submitted_ns)
        stages = {"wait_boundary": (receipt["boundary_ns"] - submitted_ns) / 1e9}
        if request["action"] == "apply":
            stages["plan_to_apply"] = (submitted_ns - source["submitted_ns"]) / 1e9
        receipt["seconds"] = stages
        try:
            finish_data()
            stages["data_drain"] = time.monotonic() - started
            release_at = time.monotonic()
            stop_group()
            stages["release"] = time.monotonic() - release_at
        except Exception as exc:
            self._failed(state, receipt, exc)
            raise

        target._sft_join_revision = revision + 1
        target._sft_executor_generation = uuid.uuid4().hex
        receipt["executor_generation"] = target._sft_executor_generation
        try:
            receipt["ranks"] = start_group(target, stages)
        except TrainGroupCleanupError as exc:
            self._failed(state, receipt, exc)
            raise
        except Exception as exc:
            recovery_at = time.monotonic()
            try:
                recovered = resolve_sft_topology(args, receipt["previous_layout"], self.world_size)
                recovered._sft_join_revision = revision + 1
                recovered._sft_executor_generation = uuid.uuid4().hex
                receipt["recovery_ranks"] = start_group(recovered, {})
            except Exception as recovery_error:
                self._failed(state, receipt, recovery_error)
                raise
            stages["recover"] = time.monotonic() - recovery_at
            receipt.update(
                phase="awaiting_execution",
                recovered=True,
                error=str(exc),
                active_revision=revision + 1,
                executor_generation=recovered._sft_executor_generation,
            )
            self._mark_ready(receipt)
            self.result = receipt
            self.job_state.commit(revision, receipt, switching=True, replayable=True, topology=True, recovered=True)
            return recovered

        self._mark_ready(receipt)
        receipt.update(active_revision=revision + 1, phase="awaiting_execution")
        self.result = receipt
        self.job_state.commit(
            revision, receipt, switching=True, replayable=True, topology=True, rollback_of=request.get("update_id")
        )
        return target

    def _failed(self, state: dict, receipt: dict, error: Exception) -> None:
        self.job_state.close(
            state["active_revision"], switching=bool(state.get("switching")), failure=dict(receipt, error=str(error))
        )

    def abort_step(self, error: Exception) -> None:
        if self.result is not None:
            state = self.job_state.read()
            self._failed(state, self.result, error)
            self.result = None

    def after_step(self, step: int, result: dict | None) -> None:
        if self.result is None:
            return
        receipt = self.result
        result_ns = time.time_ns()
        receipt["seconds"]["ready_to_result"] = (result_ns - receipt["ready_ns"]) / 1e9
        loss = result.get("train/loss") if result else None
        grad_norm = result.get("train/grad_norm") if result else None
        valid = isinstance(loss, (int, float)) and math.isfinite(loss)
        valid = valid and isinstance(grad_norm, (int, float)) and math.isfinite(grad_norm)
        if valid and result.get("optimizer_updated") is True:
            if "boundary_ns" in receipt:
                receipt["seconds"]["boundary_to_update"] = (result_ns - receipt["boundary_ns"]) / 1e9
            receipt["seconds"]["first_valid_result"] = (result_ns - receipt["submitted_ns"]) / 1e9
            if self.followup_wait:
                self._followup_ready.clear()
                self._await_followup = True
            if receipt.get("recovered"):
                phase = "recovered"
            else:
                phase = "rolled_back" if receipt["action"] == "rollback" else "verified"
            self._write(dict(receipt, phase=phase, first_step=step, metrics=result))
        else:
            self._write(
                dict(
                    receipt,
                    phase="unverified",
                    error="Step lacks a successful optimizer update or finite training metrics",
                )
            )
        self.result = None
