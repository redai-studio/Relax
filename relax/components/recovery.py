# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Component admission at complete training-batch boundaries."""

import time
from argparse import Namespace
from collections.abc import Callable
from typing import Any, NamedTuple

import ray

from relax.distributed.replay_manager.config import references_enabled, rollout_kinds
from relax.distributed.settlement import UnsafeInferenceError, wait_all
from relax.engine.sft.runtime import is_offline_mode
from relax.hot_tune.lifecycle import MaintenanceRequest, RoleLifecycle
from relax.hot_tune.mode import RUNTIME_REFUSAL, HotTuneMode
from relax.utils.async_utils import run


MAINTENANCE_NAMESPACE = "relax-rollout-maintenance"
ROLE_DRAINED = "rollout_drained"  # Existing Serve result on the wire.


class RecoveryDecision(NamedTuple):
    planned: bool
    attempt: int


class RecoveryGate:
    def __init__(self, config: Namespace, role: str) -> None:
        self.config = config
        self.role = str(role)
        self.state = getattr(config, "inference_recovery_state", None)
        self.generation = 0
        self.drained = False

    def admit(self, step: int, client: Any = None, fields: list | tuple = (), stop_event: Any = None) -> int | None:
        if self.state is None:
            return step
        while stop_event is None or not stop_event.is_set():
            status = ray.get(self.state.snapshot.remote())
            if status["generation"] != self.generation:
                self.generation = status["generation"]
                step = status["step"]
            if status.get("draining") and status["maintenance_role"] == self.role:
                self.drained = True
                return None
            if not status["paused"]:
                ready = not fields or self._batch_ready(client, step, list(dict.fromkeys(fields)))
                if ready and ray.get(self.state.enter.remote(self.role, step, self.generation)):
                    return step
            time.sleep(0.05)
        return None

    def _batch_ready(self, client: Any, step: int, fields: list[str]) -> bool:
        partition = f"train_{step}"
        if not run(client.async_check_production_completed(partition)):
            return False
        ids, status = run(client.async_get_production_status(data_fields=fields, partition_id=partition))
        size = self.config.rollout_batch_size * self.config.n_samples_per_prompt
        return (
            ids is not None
            and status is not None
            and len(ids) == size
            and tuple(status.shape) == (size, len(fields))
            and bool((status == 1).all())
        )

    def wait(self, refs: list) -> list:
        """Wait for normal work without a deadline.

        Settle peers after a rank failure.
        """
        try:
            return ray.get(refs)
        except Exception:
            if self.state is not None:
                wait_all(refs)
            raise

    def wait_for_maintenance(self, refs: list) -> list:
        """Bound startup and recovery synchronization when local recovery is
        enabled."""
        if self.state is None:
            return ray.get(refs)
        return wait_all(refs)

    def synchronize(self, operation: Callable[[], None]) -> bool:
        """Reserve the inference tail after all training ranks have settled.

        A failed or unknown tail retains the reservation, forcing global
        restart. Never clear it in a finally block.
        """
        if self.state is not None:
            while not ray.get(self.state.begin_sync.remote(), timeout=60):
                if ray.get(self.state.snapshot.remote(), timeout=60)["paused"]:
                    return False
                time.sleep(0.1)
        operation()
        if self.state is not None:
            ray.get(self.state.end_sync.remote(), timeout=60)
        return True

    def leave(self) -> None:
        if self.state is not None:
            ray.get(self.state.leave.remote(self.role))

    def fail(self, exc: Exception) -> None:
        if self.state is not None:
            ray.get(
                self.state.report_error.remote(
                    self.role,
                    f"{type(exc).__name__}: {exc}",
                    unsafe=isinstance(exc, (UnsafeInferenceError, ray.exceptions.RayActorError)),
                )
            )


@ray.remote(num_cpus=0)
class InferenceRecoveryState:
    """One serialized admission gate shared by the existing components."""

    def __init__(self, has_actor_fwd: bool, max_attempts: int = 3, hot_tune_mode: HotTuneMode | None = None) -> None:
        self.hot_tune_mode = hot_tune_mode
        self.has_actor_fwd = has_actor_fwd
        self.max_attempts = max_attempts
        self.paused = False
        self.failures: dict[str, str] = {}
        self.active: dict[str, int] = {}
        self.sync = False
        self.unsafe = False
        self.fwd_ready = False
        self.generation = 0
        self.step = 0
        self.attempts = 0
        self.lifecycle = RoleLifecycle()
        self.phase = "initializing"
        self.maintenance_role: str | None = None
        self.start_error: str | None = None
        self.actor_trained = False
        self.last_rollout_step: int | None = None

    def rollout_ready(self, last_step: int) -> None:
        if self.maintenance_role == "rollout":
            if self.paused or self.phase != "starting":
                raise RuntimeError("Rollout replacement is not ready for admission")
            self.lifecycle.finish("rollout", "running")
            self.maintenance_role = None
        self.last_rollout_step = last_step
        self.phase = "running"

    def lifecycle_request(self, role: str, action: str, body: dict, key: str | None = None) -> dict:
        if self.hot_tune_mode == HotTuneMode.RUNTIME and action not in ("snapshot", "status"):
            raise RuntimeError(RUNTIME_REFUSAL)
        if role not in self.lifecycle.roles:
            raise ValueError("Role maintenance unavailable")
        phase = self.phase if self.maintenance_role in (None, role) else "paused"
        if action == "snapshot":
            return dict(
                active_revision=self.lifecycle.revision(role),
                phase=phase,
                generation=self.generation,
                stop_id=self.lifecycle.stop_id if self.maintenance_role == role else None,
                error=self.start_error,
                **self.lifecycle.snapshot(role),
            )
        if self.paused and phase == "running":
            phase = "paused"
        request = self.lifecycle.prepare_request(role, action, body, key, phase=phase)
        if not isinstance(request, MaintenanceRequest):
            return request
        self._control(role, request.action, identifier=request.identifier, expected=request.revision)
        return self.lifecycle.record_request(request.identifier, action, body, request.plan)

    def replay_ready(self, step: int, ranks: list[dict]) -> None:
        if self.phase != "starting" or not self.paused:
            raise RuntimeError("No drained Actor replay is starting")
        self.lifecycle.replay_ready(step, ranks)

    def replay_updated(self, step: int) -> None:
        if self.active.get("actor") != step:
            raise RuntimeError("First Actor update is outside the replay window")
        self.lifecycle.replay_updated(step)

    def enable_maintenance(
        self, roles: list[str], rollout_directory: str | None = None, actor_config: Namespace | None = None
    ) -> None:
        self.lifecycle.enable(roles, rollout_directory, actor_config)

    def rollout_control(self, action: str = "status") -> dict:
        return self.control("rollout", action)

    def control(
        self, role: str, action: str = "status", *, identifier: str | None = None, expected: int | None = None
    ) -> dict:
        if action in ("stop", "start"):
            self.lifecycle.require_manual_control(role)
        return self._control(role, action, identifier=identifier, expected=expected)

    def _control(self, role: str, action: str, *, identifier: str | None, expected: int | None) -> dict:
        """Serialize operator requests with admission and weight
        synchronization."""
        if self.hot_tune_mode == HotTuneMode.RUNTIME and action != "status":
            raise RuntimeError(RUNTIME_REFUSAL)
        if role not in self.lifecycle.roles:
            raise ValueError(f"Maintenance unavailable for {role}. Available roles: {sorted(self.lifecycle.roles)}")
        if self.maintenance_role is not None and self.maintenance_role != role:
            raise RuntimeError(f"Maintenance already in progress for {self.maintenance_role}")
        if action == "stop":
            if self.phase != "running" or self.paused or self.sync:
                raise RuntimeError(f"{role} must be running and outside weight synchronization or recovery")
            if role == "actor" and not self.actor_trained:
                raise RuntimeError("Wait for the first Actor training step before stopping it")
            if role == "actor_fwd" and self.fwd_ready:
                raise RuntimeError("Wait until ActorFwd is outside weight synchronization")
            self.lifecycle.begin(role, action, identifier, expected)
            self.maintenance_role = role
            self.paused = True
            self.phase = "draining"
        elif action == "start":
            if self.phase != "stopped" or self.failures:
                raise RuntimeError(f"Wait for {role} to stop before starting it")
            self.lifecycle.begin(role, action, identifier, expected)
            self.start_error = None
            self.phase = "starting"
        elif action != "status":
            raise ValueError(f"Unknown maintenance action: {action}")
        if self.failures:
            return dict(phase="failed", generation=self.generation, error=dict(self.failures))
        status = dict(phase=self.phase, generation=self.generation, error=self.start_error)
        if role == "actor" and self.lifecycle.replay:
            status["actor_replay"] = True
        if self.phase == "starting":
            status["overrides"] = self.lifecycle.start_config(role)
        return status

    def rollout_stopped(self, error: str | None = None) -> None:
        self.mark_stopped("rollout", error)

    def mark_stopped(self, role: str, error: str | None = None) -> None:
        if self.maintenance_role != role or self.phase not in ("draining", "starting"):
            raise RuntimeError(f"No pending maintenance for {role}")
        if not self.paused or self.active or self.sync or self.failures:
            raise RuntimeError("Cannot park a busy or failed job")
        if self.lifecycle.advance_rebuild(error):
            self.phase = "starting"
            return
        self.lifecycle.finish(role, "stopped", error)
        self.start_error = error
        self.phase = "stopped"

    def snapshot(self) -> dict:
        return dict(
            paused=self.paused,
            draining=self.phase == "draining",
            maintenance_role=self.maintenance_role,
            failures=dict(self.failures),
            active=dict(self.active),
            sync=self.sync,
            unsafe=self.unsafe,
            fwd_ready=self.fwd_ready,
            generation=self.generation,
            step=self.step,
        )

    def enter(self, role: str, step: int, generation: int) -> bool:
        if self.paused or generation != self.generation:
            return False
        if role in self.active:
            raise RuntimeError(f"Concurrent {role} operation")
        if role == "rollout" and self.last_rollout_step is not None and step >= self.last_rollout_step:
            self.phase = "finishing"
        self.active[role] = step
        return True

    def leave(self, role: str) -> None:
        if role == "actor" and role in self.active and not self.failures:
            self.actor_trained = True
            if self.lifecycle.replay and self.phase == "draining":
                self.lifecycle.replay_boundary = time.monotonic()
        self.active.pop(role, None)

    def report_error(self, role: str, error: str, unsafe: bool = False) -> None:
        self.failures[role] = error
        self.unsafe |= self.sync or unsafe
        self.paused = True

    def request_recovery(self, role: str) -> RecoveryDecision:
        self.paused = True
        if self.phase == "draining":
            if role != self.maintenance_role or self.failures or self.sync or self.unsafe:
                raise RuntimeError("Failure during planned role maintenance")
            return RecoveryDecision(planned=True, attempt=self.attempts)
        if self.hot_tune_mode is not None:
            raise RuntimeError("Automatic recovery is disabled during Hot-Tuning")
        if role == "rollout":
            # resume() opens the gate before the replacement run loop advertises readiness.
            self.phase = "initializing"
        self.attempts += 1
        if self.unsafe or self.sync or set(self.failures) != {role}:
            raise RuntimeError("Concurrent failure or weight synchronization requires global restart")
        if self.attempts > self.max_attempts:
            raise RuntimeError(f"Local recovery budget ({self.max_attempts}) exhausted; require global restart")
        return RecoveryDecision(planned=False, attempt=self.attempts)

    def set_fwd_ready(self, ready: bool) -> bool:
        # Serialize the receiver with stop. Once draining, the old forward
        # group must never start a receive that the paused Actor cannot match.
        if ready and self.maintenance_role == "actor_fwd":
            return False
        self.fwd_ready = ready
        return True

    def begin_sync(self, maintenance: bool = False) -> bool:
        if self.sync or (self.paused and not maintenance):
            return False
        if not maintenance and self.has_actor_fwd and not self.fwd_ready:
            return False
        self.sync = True
        self.fwd_ready = False
        return True

    def end_sync(self) -> None:
        self.sync = False

    def resume(self, step: int) -> int:
        if self.active or self.sync or self.unsafe:
            raise RuntimeError("Old operations have not stopped")
        if self.phase in ("draining", "stopped") or (self.phase == "starting" and self.failures):
            raise RuntimeError("Role maintenance is incomplete")
        # The replacement Rollout announces readiness from its run loop after resume.
        if self.maintenance_role is not None and self.maintenance_role != "rollout":
            if self.lifecycle.replay and self.maintenance_role == "actor":
                self.actor_trained = False
            self.lifecycle.finish(self.maintenance_role, "running")
            self.maintenance_role = None
            self.phase = "running"
        self.generation += 1
        self.step = step
        self.failures.clear()
        self.fwd_ready = False
        self.paused = False
        return self.generation


def inference_recovery_enabled(config: Namespace) -> bool:
    """Select component recovery for supported fault-tolerant training."""
    return bool(getattr(config, "use_fault_tolerance", False)) and supports_inference_recovery(config)


def supports_inference_recovery(config: Namespace) -> bool:
    """Check the shared prerequisites for a planned stop or a failure
    recovery."""
    if is_offline_mode(config):
        return False
    # Local recovery reuses train_N, but replay closes retired partition names for the entire run.
    if references_enabled() and rollout_kinds(config):
        return False
    hybrid = bool(getattr(config, "hybrid", False))
    fully_async = bool(getattr(config, "fully_async", False))
    colocate = bool(getattr(config, "colocate", False))
    if not (fully_async or hybrid or colocate):
        return False
    # Replacing Rollout can publish a trained step before its old-policy snapshots rotate.
    if (hybrid or colocate) and getattr(config, "keep_old_actor", False):
        return False

    conflicts = [
        f"{name}={getattr(config, name, None)!r} (requires {required!r})"
        for name, required in (
            ("train_backend", "megatron"),
            ("advantage_estimator", "grpo"),
            ("kl_coef", 0),
            ("multimodal_keys", None),
            ("rollout_function_path", "relax.engine.rollout.sglang_rollout.generate_rollout"),
        )
        if getattr(config, name, None) != required
    ]
    conflicts.extend(
        f"{name}={getattr(config, name)!r} (requires disabled or empty)"
        for name in (
            "use_kl_loss",
            "use_agentic_rollout",
            "use_opd",
            "use_critic",
            "rollout_external",
            "debug_train_only",
            "debug_rollout_only",
            "use_dynamic_global_batch_size",
            "autoscaler_config",
            "sglang_config",
            "lora_adapter_mode",
            "custom_generate_function_path",
            "dynamic_sampling_filter_path",
            "_genrm_instances_resolved",
            "sglang_router_ip",
        )
        if getattr(config, name, False)
    )
    if fully_async and getattr(config, "use_routing_replay", False):
        conflicts.append(f"use_routing_replay={config.use_routing_replay!r} (requires disabled when fully_async=True)")
    if hybrid:
        conflicts.extend(
            f"{name}={getattr(config, name)!r} (requires disabled when hybrid=True)"
            for name in ("offload_train", "offload_rollout")
            if getattr(config, name, False)
        )
    elif colocate:
        conflicts.extend(
            f"{name}={getattr(config, name, False)!r} (requires enabled when colocate=True)"
            for name in ("offload_train", "offload_rollout", "enable_weights_backuper")
            if not getattr(config, name, False)
        )
    return not conflicts
