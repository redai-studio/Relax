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

from .sft.state import TOPOLOGY_TARGET
from .state import JobUpdateState, publish_json, read_json, request_file


class RoleLifecycle:
    def __init__(self, rollout_directory: Path | None = None) -> None:
        self.rollout = JobUpdateState(rollout_directory) if rollout_directory else None
        self.training: Path | None = None
        self.revisions: dict[str, int] = {}
        self.requests: dict[str, tuple] = {}
        self.receipts: dict[str, dict] = {}
        self.stop_id: str | None = None
        self.pending: str | None = None
        self.actor_config: Namespace | None = None
        self.layout: dict[str, int] | None = None

    def configure_actor(self, args: Namespace) -> None:
        from .rollout import shares_rollout_gpus
        from .sft.megatron.parallel.topology import sft_topology_layout

        # A separate ActorFwd retains its own layout. Controller reconnects it
        # and pushes the reconstructed policy through the raw weight transport.
        if (
            (shares_rollout_gpus(args) or ((args.hybrid or args.fully_async) and not args.offload_train))
            and args.pipeline_model_parallel_size == 1
            and not args.dynamic_context_parallel
            and not args.lora_rank
            and not args.use_routing_replay
            and args.use_distributed_optimizer
            and args.ckpt_fully_parallel_save
        ):
            self.actor_config = args
            self.layout = sft_topology_layout(args)

    def _plan_layout(self, role: str, candidate: dict) -> dict:
        from .sft.megatron.parallel.topology import resolve_parallel_layout, sft_topology_layout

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
        if role not in gate.maintenance_roles:
            raise ValueError("Role maintenance unavailable")
        if action == "snapshot":
            return dict(
                active_revision=self.revision(role),
                phase=gate.phase if gate.maintenance_role in (None, role) else "paused",
                generation=gate.generation,
                stop_id=self.stop_id if gate.maintenance_role == role else None,
                error=gate.start_error,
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
                if gate.phase != "running" or gate.paused:
                    raise RuntimeError("Role is not running")
            elif candidate.get("action") == "start" and set(candidate) == {"action", "stop_id"}:
                if gate.phase != "stopped" or gate.maintenance_role != role or candidate["stop_id"] != self.stop_id:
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
