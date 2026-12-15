# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Authenticated request admission for job-local online updates."""

import fcntl
import hashlib
import json
import secrets
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import Header, HTTPException

from .state import JobUpdateState, publish_json, read_json, request_file


def load_or_create_token(directory: Path) -> str:
    with (directory / "http.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = directory / "http-token.json"
        credentials = read_json(path)
        if credentials is None:
            credentials = {"token": secrets.token_urlsafe(32)}
            publish_json(path, credentials)
        return credentials["token"]


class UpdateControl:
    def __init__(
        self, directory: Path, token: str | None = None, *, trial_validator: Callable[[Any], None] | None = None
    ) -> None:
        self.directory = directory
        self.job_state = JobUpdateState(directory)
        self.token = token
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

    def enqueue(self, action: str, fields: dict[str, Any], key: str | None) -> dict[str, Any]:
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
            if previous is not None:
                if {name: value for name, value in previous.items() if name != "submitted_ns"} != request:
                    raise HTTPException(409, "Idempotency key already used for another request")
                return {"id": identifier}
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
            pending = read_json(self.directory / "pending.json")
            if pending is not None:
                receipt = self.read(pending["id"], "receipt")
                if (
                    receipt is None
                    or receipt["phase"] in ("awaiting_execution", "trial_running")
                    and action != "rollback"
                ):
                    raise HTTPException(409, "An update request is still in flight")
            if action == "apply":
                plan = self.read(fields["plan_id"], "receipt")
                if not plan or plan["phase"] != "planned" or plan["active_revision"] != revision:
                    raise HTTPException(409, "Plan is missing, refused or stale")
            if action == "rollback" and (
                fields["update_id"] != state.get("active_update") or not state.get("can_rollback", True)
            ):
                raise HTTPException(409, "Only an active update with a retained rollback can be rolled back")
            request["submitted_ns"] = time.time_ns()
            publish_json(request_file(self.directory, identifier, "request"), request)
            publish_json(self.directory / "pending.json", request)
        return {"id": identifier}

    def plan(self, body: dict[str, Any], idempotency_key: str | None = Header(None)) -> dict[str, Any]:
        if set(body) != {"target", "candidate", "expected_revision"} or not isinstance(body["target"], str):
            raise HTTPException(422, "Expected target, candidate and expected_revision")
        return self.enqueue("plan", body, idempotency_key)

    def apply(self, body: dict[str, Any], idempotency_key: str | None = Header(None)) -> dict[str, Any]:
        if set(body) - {"plan_id", "expected_revision", "trial"} or not isinstance(body.get("plan_id"), str):
            raise HTTPException(422, "Expected plan_id, expected_revision and optional trial")
        if "trial" in body:
            if self.trial_validator is None:
                raise HTTPException(422, "This session does not accept trial options")
            try:
                self.trial_validator(body["trial"])
            except (ValueError, OverflowError) as exc:
                raise HTTPException(422, str(exc)) from exc
        return self.enqueue("apply", body, idempotency_key)

    def status(self, identifier: str) -> dict[str, Any]:
        if self.read(identifier, "request") is None:
            raise HTTPException(404, "Unknown update")
        return self.read(identifier, "receipt") or {"id": identifier, "phase": "queued"}

    def rollback(
        self, identifier: str, body: dict[str, Any], idempotency_key: str | None = Header(None)
    ) -> dict[str, Any]:
        if set(body) != {"expected_revision"}:
            raise HTTPException(422, "Expected expected_revision")
        return self.enqueue("rollback", dict(body, update_id=identifier), idempotency_key)
