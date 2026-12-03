# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Immutable discovery observations; snapshots do not grant request
admission."""

from dataclasses import dataclass
from enum import Enum
from typing import Any


class Role(str, Enum):
    ROLLOUT = "rollout"
    GENRM = "genrm"
    TEACHER = "teacher"


class LifecycleState(str, Enum):
    STARTING = "starting"
    READY = "ready"
    DRAINING = "draining"
    SLEEPING = "sleeping"
    ONLOADING = "onloading"
    DEAD = "dead"


@dataclass(frozen=True)
class ReplicaSnapshot:
    # Stable logical replica identity; it survives replacement of the process.
    engine_id: str
    state: LifecycleState
    base_url: str | None = None
    weight_version: str | None = None
    # Whether a client may send requests straight to this replica. Only a READY
    # replica of a direct-routed model is eligible; the Manager enforces it.
    direct_eligible: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return the wire representation used by v2 discovery."""
        return {
            "engine_id": self.engine_id,
            "base_url": self.base_url,
            "state": self.state.value,
            "weight_version": self.weight_version,
            "direct_eligible": self.direct_eligible,
        }


@dataclass(frozen=True)
class ModelSnapshot:
    model_id: str
    replicas: tuple[ReplicaSnapshot, ...] = ()
    router_url: str | None = None
    state: LifecycleState | None = None
    admission: bool = False
    required_weight_version: str | None = None
    # PD prefill/decode workers as ``(worker_type, worker)``. Diagnostic only:
    # requests use the Router, so these are never replicas or direct targets.
    pd_workers: tuple[tuple[str, ReplicaSnapshot], ...] = ()
    # ``(scope, reason)`` for every engine slot this observation could not
    # confirm; any issue makes the view incomplete, so scaling must wait.
    issues: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value if self.state is not None else None,
            "admission": self.admission,
            "router_url": self.router_url,
            "required_weight_version": self.required_weight_version,
            "engines": [replica.to_dict() for replica in self.replicas],
            "pd_workers": [
                {"worker_type": worker_type, **worker.to_dict()} for worker_type, worker in self.pd_workers
            ],
            "issues": [{"scope": scope, "reason": reason} for scope, reason in self.issues],
        }


@dataclass(frozen=True)
class RoutingSpec:
    default_model: str | None = None
    route_key_to_model: tuple[tuple[str, str], ...] = ()
    config_version: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "default_model": self.default_model,
            "route_key_to_model": dict(self.route_key_to_model),
            "config_version": self.config_version,
        }


@dataclass(frozen=True)
class RoleSnapshot:
    role: Role
    # Stable identifier for one Manager/control-plane lifetime. A rebuild or
    # restart creates a new epoch; snapshots from different epochs are never
    # comparable, even when their numeric revisions happen to match.
    manager_epoch: str
    topology_revision: int = 0
    # Current phase reported by this role's own Manager. This is descriptive
    # only; it does not grant resource ownership or request admission.
    phase: str | None = None
    models: tuple[ModelSnapshot, ...] = ()
    routing: RoutingSpec = RoutingSpec()

    def to_dict(self) -> dict[str, Any]:
        """Serialize a complete, JSON-compatible v2 discovery snapshot."""
        return {
            "schema_version": 2,
            "role": self.role.value,
            "manager_epoch": self.manager_epoch,
            "topology_revision": self.topology_revision,
            "phase": self.phase,
            "routing": self.routing.to_dict(),
            "models": {model.model_id: model.to_dict() for model in self.models},
            "observation": self.observation(),
        }

    def observation(self) -> dict[str, Any]:
        """Whether every engine slot of the role was confirmed, independent of
        any status filter."""
        issues = [{"scope": scope, "reason": reason} for model in self.models for scope, reason in model.issues]
        return {"complete": not issues, "issues": issues}


@dataclass(frozen=True)
class RouteTarget:
    """A routing candidate; a Gateway must still acquire a Manager permit."""

    model_id: str
    base_url: str
