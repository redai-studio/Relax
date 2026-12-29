# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Add examples and payload schemas for the dict-based hot-tuning routes."""

from fastapi import FastAPI

from relax.hot_tune.api import app as control
from relax.hot_tune.rollout.service import install_rollout_routes
from relax.hot_tune.sft.service import install_sft_routes


def _object(required: list[str], **fields: dict) -> dict:
    return {"type": "object", "required": required, "properties": fields, "additionalProperties": False}


def _ref(name: str) -> dict:
    return {"$ref": f"#/components/schemas/{name}"}


def _schemas() -> dict:
    revision = {"type": "integer", "minimum": 0, "description": "Use the current active_revision."}
    text = {"type": "string"}
    ranks = {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 1, "uniqueItems": True}
    plan = dict(target=text, candidate={"type": "object"}, expected_revision=revision)
    apply = dict(plan_id=text, expected_revision=revision)
    profiler = dict(profiler=text, ranks=ranks, options={"type": "object"}, output_subdir=text)
    window = dict(num_steps={"type": "integer", "minimum": 1}, start_step={"type": "integer", "minimum": 0})
    return {
        "Plan": _object(list(plan), **plan),
        "RolloutPlan": _object(
            list(plan),
            **plan,
            dp_ranks={
                **ranks,
                "description": "Rollout only. Select a proper subset of independent replicas. Omit for the full pool.",
            },
        ),
        "Apply": _object(list(apply), **apply),
        "TrainingApply": _object(
            list(apply),
            **apply,
            trial={"type": "object", "description": "Training trials only, when required by the plan."},
        ),
        "Promote": _object(
            ["promote_id", "expected_revision"],
            promote_id={**text, "description": "Active Rollout canary apply ID."},
            expected_revision=revision,
        ),
        "Rollback": _object(["expected_revision"], expected_revision=revision),
        "Artifact": _object(
            ["call_site", "abi", "sha256"], call_site=text, abi=text, sha256={**text, "pattern": "^[0-9a-f]{64}$"}
        ),
        "Capture": _object(
            ["step"],
            step={"type": "integer", "minimum": 0},
            ranks=ranks,
            max_microbatches={"type": "integer", "minimum": 1},
            digest_only={"type": "boolean"},
        ),
        "Profile": {
            "oneOf": [
                _object(["num_steps", "profiler"], **window, **profiler),
                _object(
                    ["num_steps", "profiles"],
                    **window,
                    profiles={"type": "array", "minItems": 1, "items": _object(["profiler"], **profiler)},
                ),
            ],
        },
    }


def _body(operation: dict, schema: dict, **examples: dict) -> None:
    media = operation["requestBody"]["content"]["application/json"]
    media["schema"] = schema
    media["examples"] = {name: {"value": value} for name, value in examples.items()}


def _updates(paths: dict, root: str, *, rollout: bool, training: bool) -> None:
    plan = paths[f"{root}/plan"]["post"]
    submit = paths[root]["post"]
    rollback = paths[root + "/{identifier}/rollback"]["post"]
    status = paths[root + "/{identifier}"]["get"]
    plans = {}
    if rollout:
        submit["summary"] = "Apply a plan or promote a Rollout canary"
        submit["description"] = "Promotion takes the active canary apply ID and changes only the remaining replicas."
        snapshot = paths[root]["get"]
        snapshot["summary"] = "Inspect available targets and the active revision"
        snapshot["responses"]["200"]["content"]["application/json"]["example"] = {
            "active_revision": 1,
            "active_update": "<canary-apply-id>",
            "running_capacity": 8,
            "layout": [{"gpu_offset": 0, "tp": 1, "replicas": 2}],
            "targets": {"sglang.engine": ["max_running_requests"]},
            "canary": {
                "id": "<canary-apply-id>",
                "target": "sglang.engine",
                "dp_ranks": [1],
                "candidate": {"max_running_requests": 7},
            },
        }
        status["responses"]["200"]["content"]["application/json"]["example"] = {
            "id": "<promotion-id>",
            "phase": "applied",
            "active_revision": 2,
            "promoted_from": "<canary-apply-id>",
            "canary_ranks": [1],
            "receipts": [{"dp_rank": 0, "limit": 7}],
        }
        plans["Rollout canary"] = dict(
            target="sglang.engine", candidate={"max_running_requests": 7}, dp_ranks=[1], expected_revision=0
        )
        plans["Rollout concurrency"] = dict(
            target="rollout.request_concurrency", candidate={"request_concurrency": 4}, expected_revision=0
        )
    if training:
        plans["SFT packing"] = dict(target="sft.packing", candidate={"max_tokens_per_gpu": 4096}, expected_revision=0)
    plan["summary"] = "Validate a candidate at the current revision"
    _body(plan, _ref("RolloutPlan" if rollout else "Plan"), **plans)
    apply = _ref("TrainingApply" if training else "Apply")
    examples = {"Apply plan": dict(plan_id="<plan-id>", expected_revision=0)}
    if rollout:
        apply = {"oneOf": [apply, _ref("Promote")]}
        examples["Promote Rollout canary"] = dict(promote_id="<canary-apply-id>", expected_revision=1)
    _body(submit, apply, **examples)
    rollback["summary"] = "Roll back the active update by ID"
    _body(rollback, _ref("Rollback"), rollback={"expected_revision": 1})
    status["summary"] = "Read the receipt for a request ID"
    for operation in (plan, submit, rollback):
        operation["responses"]["202"]["description"] = "Accepted. Poll the returned id for the decision."
        operation["responses"]["202"]["content"]["application/json"]["example"] = {"id": "<request-id>"}
        operation["responses"]["409"] = {"description": "Check the mode, active revision and pending requests."}


def hot_tune_spec() -> dict:
    app = FastAPI(title="Relax Hot-Tuning", version="1.0.0")
    app.include_router(control.router, prefix="/hot-tune", tags=["Job"])
    rollout = FastAPI()
    install_rollout_routes(rollout)
    app.include_router(rollout.router, prefix="/rollout", tags=["Rollout"])
    sft = FastAPI()
    install_sft_routes(sft)
    app.include_router(sft.router, prefix="/actor", tags=["SFT"])

    spec = app.openapi()
    spec["components"]["schemas"].update(_schemas())
    spec["components"]["securitySchemes"] = {"Bearer": {"type": "http", "scheme": "bearer"}}
    spec["security"] = [{"Bearer": []}]
    paths = spec["paths"]
    for operations in paths.values():
        for operation in operations.values():
            # OpenAPI represents Authorization through security schemes, not header parameters.
            operation["parameters"] = [p for p in operation.get("parameters", []) if p["name"] != "authorization"]
            for parameter in operation["parameters"]:
                if parameter["name"] == "role":
                    parameter["description"] = (
                        "Choose a role returned by GET /hot-tune/roles. Use rollout for DP canaries."
                    )
                    parameter["example"] = "rollout"
            operation["responses"]["401"] = {"description": "Missing or invalid token for this endpoint."}
    _updates(paths, "/hot-tune/roles/{role}/updates", rollout=True, training=True)
    _updates(paths, "/rollout/updates", rollout=True, training=False)
    _updates(paths, "/actor/sft/updates", rollout=False, training=True)
    for root in ("/hot-tune/roles/actor", "/actor/sft"):
        _body(
            paths[f"{root}/profiles"]["post"],
            _ref("Profile"),
            torch={"profiler": "torch", "num_steps": 1, "ranks": [0]},
        )
        _body(
            paths[f"{root}/captures"]["post"], _ref("Capture"), capture={"step": 10, "ranks": [0], "digest_only": True}
        )
        download = paths[root + "/captures/{identifier}/ranks/{rank}"]["get"]
        download["responses"]["200"]["content"] = {
            "application/octet-stream": {"schema": {"type": "string", "format": "binary"}}
        }
    for path in ("/hot-tune/roles/{role}/operators/artifacts", "/actor/sft/artifacts"):
        _body(
            paths[path]["post"],
            _ref("Artifact"),
            artifact={"call_site": "<call-site>", "abi": "<abi>", "sha256": "0" * 64},
        )
    return spec
