# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from relax.distributed.settlement import UnsafeInferenceError
from relax.hot_tune import operators
from relax.hot_tune.rollout.sync import SyncAction
from relax.hot_tune.state import JobUpdateState, publish_json, read_json, request_file

from . import replay_chain, requires_weight_publication, requires_weight_reload, shares_rollout_gpus, uses_weight_sync
from .colocate import POOL_TARGET, ColocatePool, UnconfirmedShutdown
from .parallelism import CanaryBatch, RolloutParallelism
from .targets import (
    CONCURRENCY_TARGET,
    ENGINE_FIELDS,
    ENGINE_TARGET,
    GDN_TARGET,
    REFILL_TARGET,
    SYNC_TARGET,
    TP_TARGET,
    validate_candidate,
)


def _limit_only(args: Any) -> bool:
    """These pools can change scheduler admission but cannot replace engines."""
    return (
        args._hot_tune.mode == "runtime"
        or shares_rollout_gpus(args)
        or bool(getattr(args, "sglang_speculative_algorithm", None))
    )


class RolloutUpdateSession:
    """Consume decisions at weight sync or before generation."""

    @classmethod
    def create(cls, manager: Any, directory: Path) -> "RolloutUpdateSession":
        from relax.utils.data.processing_utils import load_tokenizer

        from . import uses_colocate_pool

        if uses_colocate_pool(manager.args):
            return cls(directory, ColocatePool(manager))

        shadow = []
        args = manager.args
        if not getattr(args, "_rollout_engine_blocker", None) and (
            not _limit_only(args) or operators.enabled(args, "rollout")
        ):
            tokenizer = load_tokenizer(manager.args.hf_checkpoint, trust_remote_code=True)
            shadow = tokenizer.encode("What is two plus two? The answer is", add_special_tokens=False)
        return cls(directory, RolloutParallelism(manager, shadow))

    async def generate(self, generate_batch: Callable, rollout_id: int) -> Any:
        from relax.engine.rollout.dispatch import rollout_dispatch_gate

        await self.before_generation(rollout_id)
        parallelism = self.parallelism
        dispatch_token = rollout_dispatch_gate.set(parallelism.dispatch)
        try:
            if getattr(parallelism, "handoff", None) is not None:
                return await parallelism.generate_during_handoff(generate_batch, rollout_id)
            else:
                return await asyncio.to_thread(generate_batch, rollout_id)
        finally:
            rollout_dispatch_gate.reset(dispatch_token)

    def __init__(self, directory: Path, parallelism: RolloutParallelism | ColocatePool) -> None:
        self.directory = directory
        self.state = JobUpdateState(directory)
        self.parallelism = parallelism
        self.request: dict[str, Any] | None = None
        self.decision: dict | None = None
        self.args = parallelism.manager.args
        self.colocated_methods = shares_rollout_gpus(self.args) and operators.enabled(self.args, "rollout")
        self.before_generate = not isinstance(parallelism, ColocatePool) and not uses_weight_sync(self.args)
        self.refill = self.args.over_sampling_batch_size
        self.sync_interval = getattr(self.args, "_restart_sync_interval", 1)
        self.last_synced_step: int | None = None
        self.initial_version: int | None = None
        self.weight_published = asyncio.Event()
        self.reload_ready: asyncio.Event | None = None
        if requires_weight_reload(self.args):
            # The initial weights are resident. Each subsequent batch needs a fresh Actor publication.
            self.reload_ready = asyncio.Event()
            self.reload_ready.set()
        if getattr(self.args, "_resume_rollout_updates", False):
            self.parallelism.revision = self.state.read()["active_revision"]
        else:
            self.state.initialize()

    def targets(self) -> dict:
        from ..kernels import catalog

        if isinstance(self.parallelism, ColocatePool):
            return {POOL_TARGET: list(self.parallelism.layout())}
        if self.colocated_methods:
            return catalog(self.directory)
        targets = {CONCURRENCY_TARGET: {"request_concurrency": self.parallelism.concurrency}}
        if self.before_generate:
            if self.args._hot_tune.running_capacity:
                targets[ENGINE_TARGET] = self.parallelism.scheduler_fields()
            return targets
        if self.args.hybrid:
            targets[REFILL_TARGET] = {"over_sampling_batch_size": self.refill}
            # An offloaded Rollout relies on every weight sync to reload its engines.
            if self.reload_ready is None:
                targets[SYNC_TARGET] = {"update_weights_interval": self.sync_interval}
        if getattr(self.args, "_rollout_engine_blocker", None):
            return targets
        if _limit_only(self.args):
            if self.parallelism.running_capacity:
                targets[ENGINE_TARGET] = self.parallelism.scheduler_fields()
            return targets
        if operators.enabled(self.args, "rollout"):
            targets.update(catalog(self.directory))
        elif self.parallelism.operator_digest is not None:
            from .sglang_gdn import IMPLEMENTATIONS

            targets[GDN_TARGET] = {
                "operator_digest": list(IMPLEMENTATIONS),
                "active": self.parallelism.operator_digest,
            }
        else:
            widths = getattr(self.args, "_rollout_tp_widths", [self.parallelism.source])
            if self.parallelism.source in widths:
                targets[ENGINE_TARGET] = list(ENGINE_FIELDS)
                if not self.parallelism.running_capacity:
                    targets[TP_TARGET] = {"tp": widths}
            elif self.parallelism.running_capacity:
                targets[ENGINE_TARGET] = self.parallelism.scheduler_fields()
        return targets

    def _read(self, identifier: str, kind: str) -> dict | None:
        return read_json(request_file(self.directory, identifier, kind))

    def _write(self, receipt: dict) -> None:
        publish_json(request_file(self.directory, receipt["id"], "receipt"), receipt)

    def _active_canary(self, state: dict) -> dict | None:
        if identifier := state["active_update"]:
            receipt = self._read(identifier, "receipt")
            if receipt.get("dp_ranks"):
                return receipt
        return None

    def snapshot(self) -> dict:
        with self.state.locked():
            state = self.state.read()
            snapshot = {**state, "targets": self.targets(), "layout": self.parallelism.layout()}
            if ENGINE_TARGET in snapshot["targets"] and self.args._hot_tune.running_capacity:
                snapshot["running_capacity"] = self.args._hot_tune.running_capacity
                snapshot["scheduler"] = {
                    "fields": self.parallelism.scheduler_fields(),
                    "chunk_capacity": self.parallelism.chunk_capacity,
                    "fixed": _limit_only(self.args),
                }
            if canary := self._active_canary(state):
                snapshot["canary"] = {key: canary[key] for key in ("id", "target", "candidate", "dp_ranks")}
            return snapshot

    def plan(self, identifier: str) -> None:
        with self.state.locked():
            if self._read(identifier, "receipt") is not None:
                return
            request = self._read(identifier, "request")
            if request is None or request["action"] != "plan":
                raise ValueError("Unknown rollout plan")
            candidate = request["candidate"]
            state = self.state.read()
            revision = state["active_revision"]
            receipt = {"id": identifier, "active_revision": revision, "phase": "refused"}
            try:
                if request["expected_revision"] != revision:
                    raise ValueError("Active revision changed")
                if self._active_canary(state):
                    raise ValueError("Promote or roll back the active DP canary before planning another update")
                target = request["target"]
                targets = self.targets()
                if target not in targets:
                    if target in (TP_TARGET, ENGINE_TARGET, GDN_TARGET):
                        if reason := getattr(self.args, "_rollout_engine_blocker", None):
                            raise ValueError(f"Rollout target {target} is unavailable: {reason}")
                    raise ValueError(f"Rollout target {target} is unavailable for this job")
                if operators.enabled(self.args, "rollout") and self.parallelism.operator_digest != "native":
                    raise ValueError("Roll back the live method before another rollout update")
                if target != POOL_TARGET:
                    validate_candidate(target, candidate)
                if target == POOL_TARGET:
                    from dataclasses import asdict

                    previous = self.parallelism.layout()
                    candidate = asdict(self.parallelism.propose(candidate))
                elif target == TP_TARGET:
                    if candidate["tp"] not in targets[target]["tp"]:
                        raise ValueError("Requested TP cannot be placed on the allocated GPUs")
                    previous = {"tp": self.parallelism.source}
                elif target == CONCURRENCY_TARGET:
                    previous = {"request_concurrency": self.parallelism.concurrency}
                elif target == GDN_TARGET:
                    previous = {"operator_digest": self.parallelism.operator_digest}
                elif target.startswith(("method.", "kernel.")):
                    manifest = self._read(candidate["artifact_id"], "artifact")
                    if not manifest or manifest["call_site"] != target or manifest["abi"] != targets[target]["abi"]:
                        raise ValueError("Unknown artifact for this method")
                    site = targets[target]
                    if reason := site.get("restart_required"):
                        raise ValueError(f"{reason}: SGLang scheduler TP ranks")
                    receipt["impact"] = {k: site[k] for k in ("paths", "cache", "recapture", "buffers") if k in site}
                    previous = {"artifact_id": "native"}
                elif target == REFILL_TARGET:
                    if candidate["over_sampling_batch_size"] < self.args.rollout_batch_size:
                        raise ValueError("Refill size must cover one rollout batch")
                    previous = {"over_sampling_batch_size": self.refill}
                elif target == SYNC_TARGET:
                    if candidate["update_weights_interval"] > max(1, self.args.max_staleness):
                        raise ValueError("Weight sync interval exceeds this job's staleness limit")
                    previous = {"update_weights_interval": self.sync_interval}
                else:
                    if not candidate.keys() <= set(targets[target]):
                        raise ValueError("This placement cannot rebuild the requested engines")
                    if candidate.get("schedule_policy") == "lpm" and getattr(
                        self.args, "sglang_enable_priority_scheduling", False
                    ):
                        raise ValueError("LPM does not support priority scheduling")
                    if _limit_only(self.args) and not self.parallelism.can_update_scheduler(candidate):
                        raise ValueError(f"Not available in the reserved scheduler pool: {candidate}")
                    previous = self.parallelism.engine_settings(candidate)
                if "dp_ranks" in request:
                    if not (
                        target == GDN_TARGET
                        or target.startswith(("method.", "kernel."))
                        or (
                            target == ENGINE_TARGET
                            and self.parallelism.can_update_scheduler(candidate)
                            and self.parallelism.can_update_scheduler(previous)
                        )
                    ):
                        raise ValueError(f"DP canaries require an in-place scheduler update, got {target} {candidate}")
                    ranks = request["dp_ranks"]
                    count = len(self.parallelism.server.engines)
                    if (
                        not isinstance(ranks, list)
                        or not 0 < len(ranks) < count
                        or any(type(rank) is not int or not 0 <= rank < count for rank in ranks)
                        or len(set(ranks)) != len(ranks)
                    ):
                        raise ValueError(f"dp_ranks must select a nonempty, unique proper subset of [0, {count})")
                    receipt["dp_ranks"] = sorted(ranks)
                if candidate == previous:
                    raise ValueError("Candidate is already active")
                receipt.update(
                    phase="planned",
                    target=target,
                    previous=previous,
                    candidate=candidate,
                    boundary="before_generation" if self.before_generate else "weight_sync",
                )
            except ValueError as error:
                receipt["error"] = str(error)
            self._write(receipt)

    def _admit(self, *, cadence_boundary: bool = False) -> None:
        with self.state.locked():
            if self.request is not None:
                return
            state = self.state.read()
            request = read_json(self.directory / "pending.json")
            if (
                state["closed"]
                or request is None
                or request["action"] == "plan"
                or self._read(request["id"], "receipt") is not None
            ):
                return
            if request["action"] == "rollback":
                receipt = self._read(request["update_id"], "receipt")
                previous, candidate = receipt["candidate"], receipt["previous"]
            else:
                identifier = request["promote_id"] if request["action"] == "promote" else request["plan_id"]
                receipt = self._read(identifier, "receipt")
                previous, candidate = receipt["previous"], receipt["candidate"]
            target = receipt["target"]
            if (target == SYNC_TARGET) != cadence_boundary:
                return
            if request["expected_revision"] != state["active_revision"] or (
                request["action"] == "apply" and target not in self.targets()
            ):
                self._write(
                    {
                        "id": request["id"],
                        "phase": "refused",
                        "active_revision": state["active_revision"],
                        "error": f"Rollout revision changed or target {target} is no longer available",
                    }
                )
                return
            next_revision = state["active_revision"] + 1
            self.decision = {"target": target, "candidate": candidate, "previous": previous}
            if target == ENGINE_TARGET:
                # A restart can shrink a previously enlarged request pool.
                self.decision["scheduler_update"] = receipt.get(
                    "scheduler_update", True
                ) and self.parallelism.can_update_scheduler(candidate)
            if target == TP_TARGET:
                self.parallelism.schedule(candidate["tp"], revision=next_revision)
            elif target == ENGINE_TARGET and not self.decision["scheduler_update"]:
                if _limit_only(self.args):
                    self._write(dict(id=request["id"], phase="refused", error="This pool cannot rebuild engines"))
                    return
                restore = None
                if request["action"] == "rollback" and self.parallelism.running_capacity:
                    restore = replay_chain(self.directory, receipt["previous_update"])
                self.parallelism.schedule(
                    self.parallelism.source, revision=next_revision, engine_settings=candidate, restore=restore
                )
            if request["action"] == "promote":
                self.decision.update(promoted_from=receipt["id"], canary_ranks=receipt["dp_ranks"])
            elif "dp_ranks" in receipt:
                self.decision["dp_ranks"] = receipt["dp_ranks"]
            self.request = request
            self.state.begin_switch(state)
            self._write({"id": request["id"], "phase": "switching", "active_revision": state["active_revision"]})

    def prepare_colocate(self, managers):
        """Run only between Actor sleep and restoring inference weights."""
        if not isinstance(self.parallelism, ColocatePool):
            return
        handoff = self.parallelism.handoff
        if self.request is not None and (handoff is None or not handoff.ready):
            return
        self._admit()
        if self.request is None:
            return
        pool = self.parallelism
        if pool.manager.status != "offload" or not managers or len(managers) != 1:
            self._finish("failed", error="Expected offloaded Rollout and one GenRM manager")
            return
        previous = pool.current
        try:
            target = pool.propose(self.decision["candidate"])
            if handoff is None:
                if pool.start_handoff(target, managers[0]):
                    self._write(
                        {
                            "id": self.request["id"],
                            "phase": "prewarming",
                            "active_revision": self.request["expected_revision"],
                            "candidate": self.decision["candidate"],
                        }
                    )
                    return
            elif handoff.error is not None:
                raise handoff.error
            pool.switch(target, managers[0])
        except UnconfirmedShutdown as error:
            self.close(str(error))
            raise
        except Exception as error:
            try:
                pool.switch(previous, managers[0])
            except Exception as recovery:
                self.close(f"Pool restoration failed: {recovery}")
                raise
            self._finish("failed", error=str(error), restored=True)

    def publish_colocate(self, rollout_id):
        if (
            isinstance(self.parallelism, ColocatePool)
            and self.request is not None
            and self.parallelism.handoff is None
        ):
            self._finish("applied", first_rollout_id=rollout_id, timings=self.parallelism.timings)

    @property
    def weight_version(self) -> int | None:
        return self.initial_version if self.last_synced_step is None else self.last_synced_step + 1

    def generation_ready(self, rollout_id: int) -> bool:
        if self.reload_ready is not None:
            return self.reload_ready.is_set()
        version = self.weight_version
        return version is None or rollout_id <= version + self.args.max_staleness

    def reset_window(self) -> None:
        # Maintenance publishes fresh weights before reopening admission at the resumed step.
        self.initial_version = self.last_synced_step = None
        if self.reload_ready is not None:
            self.reload_ready.set()

    async def before_generation(self, rollout_id: int) -> None:
        if self.initial_version is None and requires_weight_publication(self.args):
            self.initial_version = rollout_id
        while not self.generation_ready(rollout_id):
            self.weight_published.clear()
            await self.weight_published.wait()
        if self.reload_ready is not None:
            self.reload_ready.clear()
        # During colocated weight sync KV storage can still be offloaded. Probe only after onload.
        if not self.before_generate:
            self.publish_colocate(rollout_id)
            return
        self._admit()
        if self.request is None:
            return
        try:
            if self.colocated_methods:
                await self._update_operator()
            elif self.decision["target"] == ENGINE_TARGET:
                await self._update_scheduler(self.parallelism.update_scheduler, first_rollout_id=rollout_id)
            else:
                await self.parallelism.resize_dispatch(self.decision["candidate"]["request_concurrency"])
                self._finish("applied", first_rollout_id=rollout_id)
        except UnsafeInferenceError as error:
            self.close(str(error))
            raise

    async def _update_operator(self) -> None:
        key = "operator_digest" if self.decision["target"] == GDN_TARGET else "artifact_id"
        await self._update_scheduler(self.parallelism.update_operator, key)

    async def _update_scheduler(self, update: Callable, key: str | None = None, **evidence: Any) -> None:
        decision = self.decision
        value = decision["candidate"][key] if key else decision["candidate"]
        ranks = decision.get("dp_ranks") or decision.get("canary_ranks")
        if ranks:
            previous = decision["previous"][key] if key else decision["previous"]
            batch = CanaryBatch(ranks, previous, "promoted_from" in decision)
            receipts, error = await update(value, batch)
        else:
            receipts, error = await update(value)
        if error is None:
            self._finish("applied", receipts=receipts, **evidence)
        else:
            self._finish("recovered", receipts=receipts, error=error)

    async def prepare(self) -> SyncAction:
        if self.before_generate or not self.parallelism.manager.training_weight_updating:
            return SyncAction.COMPLETE
        self._admit()
        if self.request is None or self.decision["target"] == SYNC_TARGET:
            return SyncAction.COMPLETE
        target = self.decision["target"]
        if target == CONCURRENCY_TARGET:
            await self.parallelism.resize_dispatch(self.decision["candidate"]["request_concurrency"])
            self._finish("applied")
            return SyncAction.COMPLETE
        if target == GDN_TARGET or target.startswith(("method.", "kernel.")):
            await self._update_operator()
            return SyncAction.COMPLETE
        if target == ENGINE_TARGET and self.decision["scheduler_update"]:
            await self._update_scheduler(self.parallelism.update_scheduler)
            return SyncAction.COMPLETE
        if target == REFILL_TARGET:
            self.refill = self.decision["candidate"]["over_sampling_batch_size"]
            self._finish("applied")
            return SyncAction.COMPLETE
        action = await self.parallelism.prepare()
        self._finish_if_ready()
        return action

    def weight_sync_due(self, step: int) -> bool:
        from relax.utils.misc import should_run_periodic_action

        self._admit(cadence_boundary=True)
        pending = read_json(self.directory / "pending.json")
        return (
            self.request is not None
            or bool(pending and pending["action"] != "plan" and not self._read(pending["id"], "receipt"))
            or self.last_synced_step is None
            or step + 1 >= self.args.num_rollout
            or step - self.last_synced_step >= self.sync_interval
            # Actor publication also schedules evaluation and releases the Rollout prefetch gate.
            or should_run_periodic_action(
                step, getattr(self.args, "eval_interval", None), getattr(self.args, "num_rollout_per_epoch", None)
            )
        )

    def report_weight_sync(self, step: int) -> None:
        if self.decision is not None and self.decision["target"] == SYNC_TARGET:
            interval = self.decision["candidate"]["update_weights_interval"]
            self._finish("applied", weight_sync_step=step)
            self.sync_interval = interval
        self.last_synced_step = step
        self.weight_published.set()
        if self.reload_ready is not None:
            self.reload_ready.set()

    async def publish(self, weight: str, recipients: list[str]) -> SyncAction:
        action = await self.parallelism.publish(weight, recipients)
        self._finish_if_ready()
        return action

    def _finish_if_ready(self) -> None:
        parallelism = self.parallelism
        if parallelism.status == "succeeded":
            self._finish("applied", receipts=parallelism.receipts, timings=parallelism.timings)
        elif parallelism.status == "failed":
            self._finish(
                "recovered" if parallelism.receipts else "refused",
                receipts=parallelism.receipts,
                timings=parallelism.timings,
                error=parallelism.error,
            )

    def _finish(self, phase: str, **evidence: Any) -> None:
        request = self.request
        rollback_of = request.get("update_id") if phase == "applied" else None
        receipt = {
            "id": request["id"],
            "phase": "rolled_back" if rollback_of else phase,
            **self.decision,
            "layout": self.parallelism.layout(),
            "elapsed_seconds": (time.time_ns() - request["submitted_ns"]) / 1e9,
            **evidence,
        }
        self.state.commit(
            request["expected_revision"],
            receipt,
            switching=True,
            replayable=True,
            topology=self.decision["target"] in (TP_TARGET, POOL_TARGET),
            rollback_of=rollback_of,
            replace_active=self.decision.get("promoted_from") if phase == "applied" else None,
            recovered=phase != "applied",
        )
        self.request = None
        self.decision = None

    async def sync_failed(self, error: str) -> None:
        await self.parallelism.sync_failed()
        self.close(error)

    def close(self, error: str = "Job ended before the rollout update completed") -> None:
        self.state.close(failure={"error": error, "timings": self.parallelism.timings})
        if isinstance(self.parallelism, ColocatePool):
            self.parallelism.discard_standby()
