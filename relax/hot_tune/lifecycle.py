# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Job-local lifecycle requests.

The recovery actor serializes HTTP and CLI admission.
"""

import hashlib
import time
import uuid
from argparse import Namespace
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple

from .megatron.state import prepare_profile_restart
from .mode import actor_replay
from .reconfigure import plan_rebuild, public_receipt, snapshot
from .state import JobUpdateState, publish_json, read_json, request_file


LIFECYCLE_PREFIX = "life-"
MAINTENANCE_ROLES = ("rollout", "advantages", "actor_fwd", "actor")


class MaintenanceRequest(NamedTuple):
    identifier: str
    action: str
    revision: int
    plan: dict


class RoleLifecycle:
    def __init__(self, rollout_directory: Path | None = None) -> None:
        self.rollout = JobUpdateState(rollout_directory) if rollout_directory else None
        self.roles = {"rollout"}
        self.training: Path | None = None
        self.revisions: dict[str, int] = {}
        self.requests: dict[str, tuple] = {}
        self.receipts: dict[str, dict] = {}
        self.stop_id: str | None = None
        self.pending: str | None = None
        self.replay: dict | None = None
        self.replay_boundary = 0.0
        self.config: Namespace | None = None
        self.overrides: dict[str, dict] = {}
        self.active_config_ids: dict[str, str | None] = {}

    def enable(self, roles: list[str], rollout_directory: str | None, actor_config: Namespace | None) -> None:
        if rollout_directory and not self.rollout:
            self.rollout = JobUpdateState(Path(rollout_directory))
        settings = getattr(actor_config, "_hot_tune", None)
        if settings and settings.actor_directory:
            self.training = settings.actor_directory
        self.roles = set(roles).intersection(MAINTENANCE_ROLES)
        self.config = actor_config

    def snapshot(self, role: str) -> dict:
        return dict(
            snapshot(self.config, role, self.overrides.get(role, {})),
            active_config_id=self.active_config_ids.get(role),
        )

    def start_config(self, role: str) -> dict:
        receipt = self.receipts.get(self.pending, {})
        return receipt.get("overrides", self.overrides.get(role, {}))

    def advance_rebuild(self, error: str | None) -> bool:
        """Keep admission closed across stop, replacement and one fallback attempt."""
        receipt = self.receipts.get(self.pending)
        if not receipt or "rebuild" not in receipt:
            return False
        if error is not None:
            if "start_error" in receipt:
                return False
            receipt.update(
                start_error=error, rejected_overrides=receipt["overrides"], overrides=receipt["previous_overrides"]
            )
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

    def require_manual_control(self, role: str) -> None:
        if role == "actor" and actor_replay(self.config):
            raise ValueError("actor_replay only supports Actor reconfiguration and rollback, not manual stop/start")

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
                with ExitStack() as undo:
                    for session in sessions.values():
                        state = session.read()
                        publish_json(session.path, dict(state, maintenance=role))
                        undo.callback(publish_json, session.path, state)
                    undo.pop_all()

    def begin(self, role: str, action: str, identifier: str | None, expected: int | None) -> None:
        self.reserve(role, action, expected)
        self.pending = identifier or LIFECYCLE_PREFIX + uuid.uuid4().hex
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
        sessions = self._sessions(role)
        with ExitStack() as locks, ExitStack() as undo:
            for session in sessions.values():
                locks.enter_context(session.locked())
            for owner, session in sessions.items():
                previous = session.read()
                state = previous.copy()
                if role == owner:
                    state["active_revision"] = revision
                if phase == "running":
                    state.pop("maintenance", None)
                publish_json(session.path, state)
                undo.callback(publish_json, session.path, previous)
            undo.pop_all()
        self.revisions[role] = revision
        receipt = self.receipts[self.pending]
        result = phase
        if phase == "running" and error is None and "rebuild" in receipt:
            if receipt is self.replay:
                receipt["seconds"]["boundary_to_resume"] = time.monotonic() - self.replay_boundary
            self.overrides[role] = receipt["overrides"]
            if "start_error" in receipt:
                result = "recovered"
            elif receipt["rollback"]:
                self.active_config_ids[role] = receipt["restore_config_id"]
                result = "rolled_back"
            else:
                receipt["previous_config_id"] = self.active_config_ids.get(role)
                self.active_config_ids[role] = self.pending
                result = "applied"
        receipt.update(
            phase="failed" if error else result, active_revision=revision, error=error, stop_id=self.stop_id
        )
        self.pending = None
        if phase == "running":
            self.stop_id = None

    def prepare_request(
        self, role: str, action: str, body: dict, key: str | None, *, phase: str
    ) -> dict | MaintenanceRequest:
        """Return a read/plan result or a transition for the recovery actor to admit."""
        if action == "status":
            receipt = self.receipts.get(body["id"])
            if not receipt or receipt["role"] != role:
                raise KeyError("Unknown lifecycle request")
            return public_receipt(self.config, receipt)
        identifier = LIFECYCLE_PREFIX + (
            hashlib.sha256(f"{role}/{key}".encode()).hexdigest()[:32] if key else uuid.uuid4().hex
        )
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
            rebuild = {}
            if body["target"] == "role.lifecycle":
                self.require_manual_control(role)
            else:
                rebuild = plan_rebuild(self.config, role, body["target"], candidate, self.overrides.get(role, {}))
            if rebuild or candidate == {"action": "stop"}:
                if phase != "running":
                    raise RuntimeError("Role is not running")
            elif candidate.get("action") == "start" and set(candidate) == {"action", "stop_id"}:
                if phase != "stopped" or candidate["stop_id"] != self.stop_id:
                    raise RuntimeError("No matching stopped role")
            else:
                raise ValueError("Expected stop or start with stop_id")
            self.reserve(role, "stop" if rebuild else candidate["action"], revision, plan=True)
            self.receipts[identifier] = dict(
                id=identifier,
                role=role,
                phase="planned",
                active_revision=revision,
                candidate=candidate,
                plan=dict(
                    supported=True,
                    action="rebuild" if rebuild else candidate["action"],
                    pauses_training=True,
                    checkpoint_required=role == "actor" and not (rebuild and actor_replay(self.config)),
                    target=body["target"],
                    **rebuild,
                ),
            )
        elif action == "apply":
            if set(body) != {"plan_id", "expected_revision"}:
                raise ValueError("Expected plan_id and expected_revision")
            plan = self.receipts.get(body["plan_id"])
            if not plan or plan["role"] != role or plan["phase"] != "planned" or plan["active_revision"] != revision:
                raise RuntimeError("Plan is missing or stale")
            decision = plan["plan"]
            if decision["action"] == "rebuild":
                return MaintenanceRequest(identifier, "stop", revision, dict(decision, rollback=False))
            return MaintenanceRequest(identifier, decision["action"], revision, {})
        elif action == "rollback":
            applied = self.receipts.get(body.get("id"))
            if (
                not applied
                or applied["role"] != role
                or applied.get("phase") != "applied"
                or applied["id"] != self.active_config_ids.get(role)
                or set(body) != {"id", "expected_revision"}
            ):
                raise RuntimeError("Expected the current role configuration update")
            restore = dict(
                target=applied["target"],
                rebuild=[role],
                rollback=True,
                restore_config_id=applied["previous_config_id"],
                overrides=applied["previous_overrides"],
                previous_overrides=applied["overrides"],
            )
            return MaintenanceRequest(identifier, "stop", revision, restore)
        else:
            raise ValueError("Unsupported lifecycle action")
        return self.record_request(identifier, action, body)

    def record_request(self, identifier: str, action: str, body: dict, plan: dict | None = None) -> dict:
        if plan:
            receipt = self.receipts[identifier]
            receipt.update(plan)
            if receipt["role"] == "actor" and "rebuild" in plan and actor_replay(self.config):
                self.replay = receipt
                self.replay_boundary = time.monotonic()
        self.requests[identifier] = (action, body)
        return {"id": identifier}

    def replay_ready(self, step: int, ranks: list[dict]) -> None:
        if self.replay is None:
            raise RuntimeError("No Actor replay in progress")
        self.replay.update(
            step=step, ranks=ranks, seconds={"boundary_to_ready": time.monotonic() - self.replay_boundary}
        )

    def replay_updated(self, step: int) -> None:
        if self.replay is None or self.replay["step"] != step:
            raise RuntimeError("First Actor update is outside the replay window")
        self.replay["seconds"]["boundary_to_update"] = time.monotonic() - self.replay_boundary
        self.replay = None
