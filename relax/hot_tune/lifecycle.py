# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Job-local lifecycle requests.

The recovery actor serializes HTTP and CLI admission.
"""

import hashlib
import uuid
from argparse import Namespace
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from .megatron.state import TOPOLOGY_TARGET, prepare_profile_restart
from .state import JobUpdateState, publish_json, read_json, request_file


MAINTENANCE_ROLES = ("rollout", "advantages", "actor_fwd", "actor")


def deployment_config(config: Namespace, layout: dict, num_gpus: int) -> Namespace:
    from .megatron.parallel.topology import resolve_parallel_layout, sft_topology_layout

    return config if layout == sft_topology_layout(config) else resolve_parallel_layout(config, layout, num_gpus)


class RoleLifecycle:
    def __init__(self, rollout_directory: Path | None = None) -> None:
        self.rollout = JobUpdateState(rollout_directory) if rollout_directory else None
        self.phase = "initializing"
        self.roles = {"rollout"}
        self.role: str | None = None
        self.start_error: str | None = None
        self.training: Path | None = None
        self.revisions: dict[str, int] = {}
        self.requests: dict[str, tuple] = {}
        self.receipts: dict[str, dict] = {}
        self.stop_id: str | None = None
        self.pending: str | None = None
        self.actor_config: Namespace | None = None
        self.layout: dict[str, int] | None = None

    def enable(self, roles: list[str], rollout_directory: str | None, actor_config: Namespace | None) -> None:
        if rollout_directory and not self.rollout:
            self.rollout = JobUpdateState(Path(rollout_directory))
        settings = getattr(actor_config, "_hot_tune", None)
        if settings and settings.actor_directory:
            self.training = settings.actor_directory
        self.roles = set(roles).intersection(MAINTENANCE_ROLES)
        if actor_config is not None and "actor" in self.roles:
            self.configure_actor(actor_config)

    def control(self, gate: Any, role: str, action: str, identifier: str | None, expected: int | None) -> dict:
        if role not in self.roles:
            raise ValueError(f"Maintenance unavailable for {role}. Available roles: {sorted(self.roles)}")
        if self.role is not None and self.role != role:
            raise RuntimeError(f"Maintenance already in progress for {self.role}")
        if action == "stop":
            if self.phase != "running" or gate.paused or gate.sync:
                raise RuntimeError(f"{role} must be running and outside weight synchronization or recovery")
            if role == "actor" and not gate.actor_trained:
                raise RuntimeError("Wait for the first Actor training step before stopping it")
            if role == "actor_fwd" and gate.fwd_ready:
                raise RuntimeError("Wait until ActorFwd is outside weight synchronization")
            self.begin(role, action, identifier, expected)
            self.role = role
            gate.paused = True
            self.phase = "draining"
        elif action == "start":
            if self.phase != "stopped" or gate.failures:
                raise RuntimeError(f"Wait for {role} to stop before starting it")
            self.begin(role, action, identifier, expected)
            self.start_error = None
            self.phase = "starting"
        elif action != "status":
            raise ValueError(f"Unknown maintenance action: {action}")
        if gate.failures:
            return dict(phase="failed", generation=gate.generation, error=dict(gate.failures))
        status = dict(phase=self.phase, generation=gate.generation, error=self.start_error)
        if role == "actor" and self.phase == "starting" and self.layout:
            status["layout"] = self.start_layout()
        return status

    def mark_stopped(self, gate: Any, role: str, error: str | None) -> None:
        if self.role != role or self.phase not in ("draining", "starting"):
            raise RuntimeError(f"No pending maintenance for {role}")
        if not gate.paused or gate.active or gate.sync or gate.failures:
            raise RuntimeError("Cannot park a busy or failed job")
        if self.advance_layout(error):
            self.phase = "starting"
            return
        self.finish(role, "stopped", error)
        self.start_error = error
        self.phase = "stopped"

    def resume(self, gate: Any) -> None:
        if self.phase in ("draining", "stopped") or (self.phase == "starting" and gate.failures):
            raise RuntimeError("Role maintenance is incomplete")
        if self.role is not None:
            self.finish(self.role, "running")
        if self.role is not None and self.role != "rollout":
            self.phase = "running"
        self.role = None

    def configure_actor(self, args: Namespace) -> None:
        from .megatron.parallel.topology import sft_topology_layout
        from .rollout import shares_rollout_gpus

        # A separate ActorFwd retains its own layout. Controller reconnects it
        # and pushes the reconstructed policy through the raw weight transport.
        if (
            (shares_rollout_gpus(args) or ((args.hybrid or args.fully_async) and not args.offload_train))
            and not args.dynamic_context_parallel
            and not args.lora_rank
            and not args.use_routing_replay
            and args.use_distributed_optimizer
            and args.ckpt_fully_parallel_save
        ):
            self.actor_config = args
            self.layout = sft_topology_layout(args)

    def _plan_layout(self, role: str, candidate: dict) -> dict:
        from .megatron.parallel.topology import resolve_parallel_layout, sft_topology_layout

        args = self.actor_config
        if role != "actor" or args is None or not self.layout:
            raise ValueError("Actor topology changes are unavailable")
        if not candidate or candidate.keys() - self.layout.keys():
            raise ValueError("Expected a training layout")
        if not args.num_experts and candidate.get("etp", self.layout["etp"]) != self.layout["etp"]:
            raise ValueError("ETP changes require routed experts")
        current = {k: v for k, v in self.layout.items() if k != "dp"}
        resolved = resolve_parallel_layout(args, current | candidate, args.world_size)
        target = sft_topology_layout(resolved)
        if target == self.layout:
            raise ValueError("Training layout is already active")
        if any(target[k] != current[k] for k in ("tp", "ep", "etp")) and not args.dist_ckpt_optim_fully_reshardable:
            raise ValueError("TP, EP or ETP changes require --dist-ckpt-optim-fully-reshardable")
        return dict(previous=self.layout, layout=target, rebuild=["actor"], restore_rng=target["tp"] == current["tp"])

    def start_layout(self) -> dict | None:
        return self.receipts.get(self.pending, {}).get("layout", self.layout)

    def advance_layout(self, error: str | None) -> bool:
        """Keep admission closed across stop, replacement and one fallback
        attempt."""
        receipt = self.receipts.get(self.pending)
        if not receipt or "layout" not in receipt:
            return False
        if error is not None:
            if "start_error" in receipt:
                return False
            receipt.update(start_error=error, rejected_layout=receipt["layout"], layout=self.layout)
        receipt["phase"] = "starting"
        return True

    def _sessions(self, role: str) -> dict[str, JobUpdateState]:
        sessions = {"rollout": self.rollout} if self.rollout else {}
        if role in ("actor", "actor_fwd") and self.training is not None:
            sessions[role] = JobUpdateState(self.training)
        return sessions

    def revision(self, role: str) -> int:
        session = self._sessions(role).get(role)
        if session:
            return session.read()["active_revision"]
        return self.revisions.get(role, 0)

    def reserve(self, role: str, action: str, expected: int | None = None, *, plan: bool = False) -> None:
        """Check all affected inboxes before marking any of them busy."""
        sessions = self._sessions(role)
        with ExitStack() as locks:
            for owner, session in sessions.items():
                locks.enter_context(session.locked())
                state = session.read()
                if expected is not None and role == owner and expected != state["active_revision"]:
                    raise RuntimeError("Active revision changed")
                if action != "stop":
                    continue
                pending = read_json(session.directory / "pending.json")
                if pending:
                    receipt = read_json(request_file(session.directory, pending["id"], "receipt"))
                    if not receipt or receipt["phase"] in ("switching", "awaiting_execution", "trial_running"):
                        raise RuntimeError(f"{owner.capitalize()} update is pending")
                if state.get("closed") or state.get("switching") or state.get("maintenance"):
                    raise RuntimeError(f"{owner.capitalize()} session unavailable")
                if owner == role == "rollout":
                    from .rollout import replay_settings

                    replay_settings(session.directory)
                if owner != "rollout" and state.get("active_update"):
                    raise RuntimeError("Roll back the active operator before stopping its role")
                if owner == "actor" and not prepare_profile_restart(session.directory, plan=plan):
                    raise RuntimeError("A profile is in flight")
            if action == "stop" and not plan:
                for session in sessions.values():
                    publish_json(session.path, dict(session.read(), maintenance=role))

    def begin(self, role: str, action: str, identifier: str | None, expected: int | None) -> None:
        self.reserve(role, action, expected)
        self.pending = identifier or "life-" + uuid.uuid4().hex
        if action == "stop":
            self.stop_id = self.pending
        self.receipts[self.pending] = {
            "id": self.pending,
            "role": role,
            "action": action,
            "phase": "draining" if action == "stop" else "starting",
        }

    def finish(self, role: str, phase: str, error: str | None = None) -> None:
        if self.pending is None:
            return
        revision = self.revision(role) + int(error is None)
        self.revisions[role] = revision
        for owner, session in self._sessions(role).items():
            with session.locked():
                state = session.read()
                if role == owner:
                    state["active_revision"] = revision
                if phase == "running":
                    state.pop("maintenance", None)
                publish_json(session.path, state)
        receipt = self.receipts[self.pending]
        result = phase
        if phase == "running" and "layout" in receipt:
            self.layout = receipt["layout"]
            result = "rolled_back" if receipt["rollback"] else "applied"
            if "start_error" in receipt:
                result = "recovered"
        receipt.update(
            phase="failed" if error else result, active_revision=revision, error=error, stop_id=self.stop_id
        )
        self.pending = None
        if phase == "running":
            self.stop_id = None

    def request(self, gate: Any, role: str, action: str, body: dict, key: str | None) -> dict:
        if role not in self.roles:
            raise ValueError("Role maintenance unavailable")
        if action == "snapshot":
            return dict(
                active_revision=self.revision(role),
                phase=self.phase if self.role in (None, role) else "paused",
                generation=gate.generation,
                stop_id=self.stop_id if self.role == role else None,
                error=self.start_error,
                **({"layout": self.layout} if role == "actor" and self.layout else {}),
            )
        if action == "status":
            receipt = self.receipts.get(body["id"])
            if not receipt or receipt["role"] != role:
                raise KeyError("Unknown lifecycle request")
            return receipt
        identifier = "life-" + (hashlib.sha256(f"{role}/{key}".encode()).hexdigest()[:32] if key else uuid.uuid4().hex)
        if identifier in self.requests:
            if self.requests[identifier] != (action, body):
                raise RuntimeError("Idempotency key already used for another request")
            return {"id": identifier}
        revision = body.get("expected_revision")
        if type(revision) is not int or revision < 0:
            raise ValueError("Expected a nonnegative integer revision")
        if revision != self.revision(role):
            raise RuntimeError("Active revision changed")
        if action == "plan":
            candidate = body.get("candidate")
            if set(body) != {"target", "candidate", "expected_revision"} or not isinstance(candidate, dict):
                raise ValueError("Expected a lifecycle candidate")
            layout = {}
            if body["target"] == TOPOLOGY_TARGET:
                layout = self._plan_layout(role, candidate)
            elif body["target"] != "role.lifecycle":
                raise ValueError("Unknown lifecycle target")
            if layout or candidate == {"action": "stop"}:
                if self.phase != "running" or gate.paused:
                    raise RuntimeError("Role is not running")
            elif candidate.get("action") == "start" and set(candidate) == {"action", "stop_id"}:
                if self.phase != "stopped" or self.role != role or candidate["stop_id"] != self.stop_id:
                    raise RuntimeError("No matching stopped role")
            else:
                raise ValueError("Expected stop or start with stop_id")
            self.reserve(role, "stop" if layout else candidate["action"], revision, plan=True)
            self.receipts[identifier] = dict(
                id=identifier,
                role=role,
                phase="planned",
                active_revision=revision,
                candidate=candidate,
                plan=dict(
                    supported=True,
                    action="rebuild" if layout else candidate["action"],
                    pauses_training=True,
                    checkpoint_required=role == "actor",
                    target=body["target"],
                    **layout,
                ),
            )
        elif action == "apply":
            if set(body) != {"plan_id", "expected_revision"}:
                raise ValueError("Expected plan_id and expected_revision")
            plan = self.receipts.get(body["plan_id"])
            if not plan or plan["role"] != role or plan["phase"] != "planned" or plan["active_revision"] != revision:
                raise RuntimeError("Plan is missing or stale")
            decision = plan["plan"]
            if decision["target"] == TOPOLOGY_TARGET:
                gate.control(role, "stop", identifier=identifier, expected=revision)
                self.receipts[identifier].update(decision, rollback=False)
            else:
                gate.control(role, decision["action"], identifier=identifier, expected=revision)
        elif action == "rollback":
            applied = self.receipts.get(body.get("id"))
            if (
                role != "actor"
                or not applied
                or applied.get("phase") != "applied"
                or applied.get("active_revision") != revision
                or set(body) != {"id", "expected_revision"}
            ):
                raise RuntimeError("Expected the current Actor topology update")
            layout = self._plan_layout(role, applied["previous"])
            gate.control(role, "stop", identifier=identifier, expected=revision)
            self.receipts[identifier].update(layout, target=TOPOLOGY_TARGET, rollback=True)
        else:
            raise ValueError("Unsupported lifecycle action")
        self.requests[identifier] = (action, body)
        return {"id": identifier}
