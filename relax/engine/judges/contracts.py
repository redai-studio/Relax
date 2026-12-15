# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Versioned, vendor-independent inputs and results for external judges."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Literal


class JudgeContractError(ValueError):
    """An invalid identity or protocol is fatal, never an incomplete
    judgment."""


class JudgeProviderTimeoutError(TimeoutError):
    """A provider exceeded its runtime deadline and its call was drained."""


def _json_value(value: Any) -> None:
    if value is None or type(value) in (bool, str, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is list:
        for item in value:
            _json_value(item)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            _json_value(item)
        return
    raise JudgeContractError("expected finite JSON data with string object keys")


def canonical_json(value: Any) -> str:
    _json_value(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _text(value: Any, name: str) -> None:
    if type(value) is not str or not value.strip():
        raise JudgeContractError(f"{name} must be a nonempty string")


def _object_json(value: Any, name: str) -> None:
    if type(value) is not str:
        raise JudgeContractError(f"{name} must be canonical JSON")
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError) as error:
        raise JudgeContractError(f"{name} must be canonical JSON") from error
    if type(parsed) is not dict or canonical_json(parsed) != value:
        raise JudgeContractError(f"{name} must be a canonical JSON object")


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


@dataclass(frozen=True)
class JudgeRequest:
    run_id: str
    group_id: str
    candidate_id: str
    route: str
    provider_id: str
    payload_json: str
    provider_revision: str = "unversioned"

    def __post_init__(self) -> None:
        for name in ("run_id", "group_id", "candidate_id", "route", "provider_id", "provider_revision"):
            _text(getattr(self, name), name)
        _object_json(self.payload_json, "payload_json")

    @property
    def fingerprint(self) -> str:
        return _fingerprint({"schema": "relax-judge-request.v1", **asdict(self)})

    @property
    def payload(self) -> dict[str, Any]:
        """Return a detached copy; providers cannot mutate the request."""
        return json.loads(self.payload_json)


@dataclass(frozen=True)
class GroupRequest:
    run_id: str
    group_id: str
    requests: tuple[JudgeRequest, ...]
    expected_size: int

    def __post_init__(self) -> None:
        _text(self.run_id, "run_id")
        _text(self.group_id, "group_id")
        if type(self.expected_size) is not int or self.expected_size < 1:
            raise JudgeContractError("expected_size must be a positive integer")
        if type(self.requests) is not tuple or len(self.requests) != self.expected_size:
            raise JudgeContractError("group must contain exactly expected_size requests")
        if any(not isinstance(item, JudgeRequest) for item in self.requests):
            raise JudgeContractError("group requests must be JudgeRequest objects")
        if any((item.run_id, item.group_id) != (self.run_id, self.group_id) for item in self.requests):
            raise JudgeContractError("request does not belong to the group")
        if len({item.candidate_id for item in self.requests}) != self.expected_size:
            raise JudgeContractError("duplicate candidate identity")

    @property
    def fingerprint(self) -> str:
        return _fingerprint(
            {
                "schema": "relax-judge-group.v1",
                "run_id": self.run_id,
                "group_id": self.group_id,
                "expected_size": self.expected_size,
                "requests": [item.fingerprint for item in self.requests],
            }
        )


@dataclass(frozen=True)
class EvaluationContext:
    """Policy-owned context; the runtime never interprets opaque contents."""

    opaque: Any = None


@dataclass(frozen=True)
class JudgeOutcome:
    request_fingerprint: str
    status: Literal["completed", "incomplete"]
    report_json: str = "{}"
    reason: str | None = None

    def __post_init__(self) -> None:
        _text(self.request_fingerprint, "request_fingerprint")
        _object_json(self.report_json, "report_json")
        if self.status not in ("completed", "incomplete"):
            raise JudgeContractError("unknown judge outcome status")
        if self.status == "completed" and self.reason is not None:
            raise JudgeContractError("completed judgment cannot have a failure reason")
        if self.status == "incomplete":
            _text(self.reason, "incomplete reason")

    @property
    def report(self) -> dict[str, Any]:
        return json.loads(self.report_json)


@dataclass(frozen=True)
class GroupOutcome:
    status: Literal["accepted", "rejected"]
    results: tuple[dict[str, Any], ...] = ()
    reason: str | None = None

    def __post_init__(self) -> None:
        if type(self.results) is not tuple:
            raise JudgeContractError("group results must be a tuple")
        if self.status == "rejected":
            _text(self.reason, "rejection reason")
            if self.results:
                raise JudgeContractError("rejected group cannot contain scores")
        elif self.status == "accepted":
            if self.reason is not None:
                raise JudgeContractError("accepted group cannot have a rejection reason")
            for item in self.results:
                if type(item) is not dict or set(item) != {"candidate_id", "payload"}:
                    raise JudgeContractError("result requires candidate_id and payload")
                _text(item["candidate_id"], "result candidate_id")
                if type(item["payload"]) is not dict:
                    raise JudgeContractError("result payload must be a JSON object")
                canonical_json(item["payload"])
        else:
            raise JudgeContractError("unknown group outcome status")
