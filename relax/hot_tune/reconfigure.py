# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Resolve role-local patches before admission. Only backend-approved overrides reach Service."""

from argparse import Namespace
from copy import copy

from .megatron import reconfigure as megatron
from .megatron.state import TOPOLOGY_TARGET
from .protocol import RECONFIGURE_TARGET
from .rollout import reconfigure as rollout


def configurable_fields(args: Namespace, role: str) -> list[str]:
    if role == "rollout":
        return rollout.configurable_fields(args)
    return megatron.configurable_fields(args, role)


def deployment_config(config: Namespace, overrides: dict) -> Namespace:
    """Leave Controller and Service launch settings intact, including on rollback."""
    resolved = copy(config)
    vars(resolved).update(overrides)
    return resolved


def snapshot(args: Namespace | None, role: str, overrides: dict) -> dict:
    if args is None:
        return {"settings": {}, "reconfigure_fields": []}
    fields = configurable_fields(args, role)
    if role == "actor":
        return dict(megatron.describe(args, overrides), reconfigure_fields=fields)
    return {"settings": overrides, "reconfigure_fields": fields}


def plan_rebuild(args: Namespace | None, role: str, target: str, candidate: dict, previous: dict) -> dict:
    if target not in (TOPOLOGY_TARGET, RECONFIGURE_TARGET):
        raise ValueError("Unknown lifecycle target")
    if not candidate:
        raise ValueError("Expected nonempty configuration changes")
    if args is None:
        raise ValueError(f"Reconfiguration unavailable for {role}")
    if target == RECONFIGURE_TARGET:
        unknown = candidate.keys() - set(configurable_fields(args, role))
        if unknown:
            raise ValueError(f"Unsupported {role} configuration fields: {sorted(unknown)}")
    elif role != "actor":
        raise ValueError("Actor topology changes are unavailable")
    if role == "rollout":
        overrides = rollout.resolve(args, candidate, previous)
    else:
        overrides = megatron.resolve(args, role, target, candidate, previous)
    if overrides == previous:
        raise ValueError("Requested configuration is already active")
    return dict(rebuild=[role], previous_overrides=previous, overrides=overrides)


def public_receipt(args: Namespace, receipt: dict) -> dict:
    """Project the internal overrides onto the existing plan and status wire format."""
    if "plan" in receipt:
        return dict(receipt, plan=public_receipt(args, receipt["plan"]))
    if "overrides" not in receipt:
        return receipt
    result = receipt.copy()
    before = result.pop("previous_overrides")
    after = result.pop("overrides")
    rejected = result.pop("rejected_overrides", None)
    if result["rebuild"] == ["actor"]:
        result.update(megatron.describe_change(args, before, after, rejected))
    else:
        result.update(settings=after, previous_settings=before)
        if rejected is not None:
            result["rejected_settings"] = rejected
    return result
