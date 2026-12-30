# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Authenticated request admission for job-local online updates."""

import fcntl
import hashlib
import json
import re
import secrets
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import Header, HTTPException

from .mode import RUNTIME_REFUSAL, HotTuneConfig, HotTuneMode
from .rollout.targets import CONCURRENCY_TARGET, ENGINE_TARGET, REFILL_TARGET, SYNC_TARGET, positive_int
from .state import JobUpdateState, publish_json, read_json, request_file


def load_or_create_token(directory: Path, mode: HotTuneMode) -> str:
    mode = HotTuneMode(mode)
    with (directory / "http.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = directory / "http-token.json"
        credentials = read_json(path)
        if credentials is None:
            credentials = {"token": secrets.token_urlsafe(32), "mode": mode.value}
            publish_json(path, credentials)
        if credentials.get("mode") != mode:
            raise ValueError("Cannot change hot_tune.mode in an existing job directory")
        return credentials["token"]


def require_benchmark(mode: HotTuneMode) -> None:
    if mode != HotTuneMode.BENCHMARK:
        raise HTTPException(409, {"code": RUNTIME_REFUSAL, "mode": mode})


class UpdateControl:
    def __init__(
        self,
        directory: Path,
        token: str | None = None,
        *,
        mode: HotTuneMode,
        rollout: HotTuneConfig | None = None,
        concurrency_limit: int | None = None,
        running_capacity: int = 0,
        inbox: Path | None = None,
        trial_validator: Callable[[Any], None] | None = None,
    ) -> None:
        self.mode = HotTuneMode(mode)
        self.rollout = rollout
        self.concurrency_limit = rollout.concurrency_limit if rollout else concurrency_limit
        self.running_capacity = rollout.running_capacity if rollout else running_capacity
        self.directory = directory
        self.job_state = JobUpdateState(directory)
        self.token = token
        self.inbox = inbox
        self.trial_validator = trial_validator

    def authorize(self, authorization: str | None) -> None:
        if self.token is not None and (
            authorization is None
            or not secrets.compare_digest(authorization.encode(), f"Bearer {self.token}".encode())
        ):
            raise HTTPException(401, "Invalid job token")

    def read(self, identifier: str, kind: str) -> dict[str, Any] | None:
        try:
            return read_json(request_file(self.directory, identifier, kind))
        except ValueError as exc:
            raise HTTPException(404, "Unknown update") from exc

    def snapshot(self, state: dict) -> dict:
        state["mode"] = self.mode.value
        if self.mode == HotTuneMode.RUNTIME:
            allowed = self._runtime_targets()
            state["targets"] = {k: v for k, v in state.get("targets", {}).items() if k in allowed}
            if ENGINE_TARGET in state["targets"]:
                state["targets"][ENGINE_TARGET] = ["max_running_requests"]
                state["running_capacity"] = self.running_capacity
            if CONCURRENCY_TARGET in state["targets"]:
                state["max_request_concurrency"] = self.concurrency_limit
        return state

    def _runtime_targets(self) -> dict[str, dict]:
        targets = {}
        if self.rollout and self.rollout.refill_minimum is not None:
            targets[REFILL_TARGET] = {"over_sampling_batch_size": None}
        if self.rollout and self.rollout.sync_limit is not None:
            targets[SYNC_TARGET] = {"update_weights_interval": self.rollout.sync_limit}
        if positive_int(self.concurrency_limit):
            targets[CONCURRENCY_TARGET] = {"request_concurrency": self.concurrency_limit}
        if positive_int(self.running_capacity):
            targets[ENGINE_TARGET] = {"max_running_requests": self.running_capacity}
        return targets

    def _admit(self, operation: dict, *, rollback: bool = False) -> None:
        if self.mode == HotTuneMode.BENCHMARK:
            return
        candidate = operation.get("previous" if rollback else "candidate")
        limits = self._runtime_targets().get(operation.get("target"))
        if not limits or not isinstance(candidate, dict) or candidate.keys() != limits.keys():
            require_benchmark(self.mode)
        for field, limit in limits.items():
            if not positive_int(candidate[field]) or (limit is not None and candidate[field] > limit):
                require_benchmark(self.mode)
        if (
            operation["target"] == REFILL_TARGET
            and candidate["over_sampling_batch_size"] < self.rollout.refill_minimum
        ):
            require_benchmark(self.mode)

    def enqueue(self, action: str, fields: dict[str, Any], key: str | None) -> dict[str, Any]:
        if action == "plan":
            self._admit(fields)
        if "trial" in fields:
            require_benchmark(self.mode)
        revision = fields.get("expected_revision")
        if type(revision) is not int or revision < 0:
            raise HTTPException(422, "expected_revision must be a nonnegative integer")
        request = dict(fields, action=action)
        try:
            json.dumps(request, allow_nan=False)
        except ValueError as exc:
            raise HTTPException(422, "Request must contain finite JSON values") from exc
        identifier = hashlib.sha256(key.encode()).hexdigest()[:32] if key else uuid.uuid4().hex
        request["id"] = identifier
        with self.job_state.locked():
            previous = self.read(identifier, "request")
            pending = read_json(self.directory / "pending.json")
            if previous is not None:
                if {name: value for name, value in previous.items() if name != "submitted_ns"} != request:
                    raise HTTPException(409, "Idempotency key already used for another request")
                if (pending and pending["id"] == identifier) or self.read(identifier, "receipt") is not None:
                    return {"id": identifier}
                # Interrupted between request and pending publication. Recheck admission before redelivery.
                request = previous
            state = self.job_state.read()
            if state is None:
                raise HTTPException(503, "The executor has not initialized the update session")
            if state.get("maintenance"):
                raise HTTPException(409, "Role maintenance in progress")
            if state.get("switching"):
                raise HTTPException(409, "The executor is switching")
            if state.get("closed", False):
                raise HTTPException(409, "The update session is closed")
            if state["active_revision"] != revision:
                raise HTTPException(409, "Active revision changed")
            if pending is not None:
                receipt = self.read(pending["id"], "receipt")
                if (
                    receipt is None
                    or receipt["phase"] in ("awaiting_execution", "trial_running", "ready", "replaying")
                    and action != "rollback"
                ):
                    raise HTTPException(409, "An update request is still in flight")
            if action == "promote":
                if fields["promote_id"] != state.get("active_update"):
                    raise HTTPException(409, "Only the active Rollout canary can be promoted")
                canary = self.read(fields["promote_id"], "receipt")
                if not canary or not canary.get("dp_ranks"):
                    raise HTTPException(409, "The active update is not a Rollout canary")
                self._admit(canary)
            if action == "apply":
                plan = self.read(fields["plan_id"], "receipt")
                if not plan or plan["phase"] != "planned" or plan["active_revision"] != revision:
                    raise HTTPException(409, "Plan is missing, refused or stale")
                self._admit(plan)
            if action == "rollback" and (
                fields["update_id"] != state.get("active_update") or not state.get("can_rollback", True)
            ):
                raise HTTPException(409, "Only an active update with a retained rollback can be rolled back")
            if action == "rollback" and self.mode == HotTuneMode.RUNTIME:
                self._admit(self.read(fields["update_id"], "receipt") or {}, rollback=True)
            if previous is None:
                request["submitted_ns"] = time.time_ns()
                publish_json(request_file(self.directory, identifier, "request"), request)
            # RPC plans are read directly by ID. Only polled requests own the inbox.
            if action != "plan" or self.rollout is None:
                publish_json(self.directory / "pending.json", request)
        return {"id": identifier}

    def plan(self, body: dict[str, Any], idempotency_key: str | None = Header(None)) -> dict[str, Any]:
        fields = {"target", "candidate", "expected_revision"}
        if self.rollout and "dp_ranks" in body:
            fields.add("dp_ranks")
        if set(body) != fields or not isinstance(body["target"], str):
            raise HTTPException(422, "Expected target, candidate and expected_revision")
        return self.enqueue("plan", body, idempotency_key)

    def apply(self, body: dict[str, Any], idempotency_key: str | None = Header(None)) -> dict[str, Any]:
        if self.rollout and set(body) == {"promote_id", "expected_revision"} and isinstance(body["promote_id"], str):
            return self.enqueue("promote", body, idempotency_key)
        if set(body) - {"plan_id", "expected_revision", "trial"} or not isinstance(body.get("plan_id"), str):
            raise HTTPException(422, "Expected plan_id, expected_revision and optional trial")
        if "trial" in body:
            require_benchmark(self.mode)
            if self.trial_validator is None:
                raise HTTPException(422, "This session does not accept trial options")
            try:
                self.trial_validator(body["trial"])
            except (ValueError, OverflowError) as exc:
                raise HTTPException(422, str(exc)) from exc
        return self.enqueue("apply", body, idempotency_key)

    def status(self, identifier: str) -> dict[str, Any]:
        with self.job_state.locked():
            if self.read(identifier, "request") is None:
                raise HTTPException(404, "Unknown update")
            return self.read(identifier, "receipt") or {"id": identifier, "phase": "queued"}

    def rollback(
        self, identifier: str, body: dict[str, Any], idempotency_key: str | None = Header(None)
    ) -> dict[str, Any]:
        if set(body) != {"expected_revision"}:
            raise HTTPException(422, "Expected expected_revision")
        return self.enqueue("rollback", dict(body, update_id=identifier), idempotency_key)

    def call_sites(self) -> dict:
        from .kernels import catalog

        return catalog(self.directory)

    def register_artifact(self, body: dict) -> dict:
        require_benchmark(self.mode)
        if self.inbox is None:
            raise HTTPException(404, "Runtime artifacts are disabled for this job")
        digest = body.get("sha256")
        if (
            set(body) != {"sha256", "call_site", "abi"}
            or not isinstance(digest, str)
            or not re.fullmatch("[0-9a-f]{64}", digest)
        ):
            raise HTTPException(422, "Expected sha256, call_site and abi")
        call_site = body["call_site"]
        if (
            not isinstance(call_site, str)
            or not isinstance(body["abi"], str)
            or self.call_sites().get(call_site, {}).get("abi") != body["abi"]
        ):
            raise HTTPException(422, "Unknown call-site ABI")
        path = self.inbox / f"{digest}.py"
        if not path.is_file() or path.is_symlink():
            raise HTTPException(404, "Artifact is missing from the trusted inbox")
        identifier = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:32]
        publish_json(request_file(self.directory, identifier, "artifact"), body)
        return {"id": identifier, **body}

    def artifact_status(self, identifier: str) -> dict:
        artifact = self.read(identifier, "artifact")
        if artifact is None:
            raise HTTPException(404, "Unknown runtime artifact")
        return {"id": identifier, **artifact}


ArtifactControl = UpdateControl
