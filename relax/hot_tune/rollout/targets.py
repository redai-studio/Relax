# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from typing import Any


TP_TARGET = "sglang.parallel_topology"
ENGINE_TARGET = "sglang.engine"
CONCURRENCY_TARGET = "rollout.request_concurrency"
GDN_TARGET = "sglang.gdn_decode"
ROUTER_TARGET = "sglang.router_canary"
REFILL_TARGET = "rollout.refill"
SYNC_TARGET = "rollout.weight_sync"
TP_WIDTHS = (1, 2, 4)
ENGINE_FIELDS = (
    "max_running_requests",
    "chunked_prefill_size",
    "prefill_max_requests",
    "schedule_policy",
    "mem_fraction_static",
    "cuda_graph_max_bs_decode",
)


def positive_int(value: Any) -> bool:
    return type(value) is int and value > 0


def engine_value_allowed(field: str, value: Any) -> bool:
    if field == "schedule_policy":
        return value in ("fcfs", "lpm")
    if field == "mem_fraction_static":
        return type(value) in (int, float) and 0 < value < 1
    return positive_int(value)


def effective_engine_value(info: dict, field: str) -> Any:
    if field == "max_running_requests":
        (state,) = info["internal_states"]
        return state["effective_max_running_requests_per_dp"]
    return info[field]


def validate_candidate(target: str, candidate: Any) -> None:
    if not isinstance(candidate, dict) or not candidate:
        raise ValueError("Candidate must be a nonempty object")
    if target == TP_TARGET:
        if set(candidate) != {"tp"} or not positive_int(candidate["tp"]) or candidate["tp"] not in TP_WIDTHS:
            raise ValueError("Candidate requires tp of 1, 2 or 4")
    elif target == CONCURRENCY_TARGET:
        if set(candidate) != {"request_concurrency"} or not positive_int(candidate["request_concurrency"]):
            raise ValueError("Candidate requires a positive request_concurrency per replica")
    elif target == ENGINE_TARGET:
        if len(candidate) > 1 and set(candidate) != {"max_running_requests", "chunked_prefill_size"}:
            raise ValueError(
                "Change one engine field at a time or pair max_running_requests with chunked_prefill_size"
            )
        for field, value in candidate.items():
            if field not in ENGINE_FIELDS or not engine_value_allowed(field, value):
                raise ValueError(f"Unsupported SGLang engine candidate {field}={value!r}")
    elif target.startswith(("method.", "kernel.")):
        if set(candidate) != {"artifact_id"} or not isinstance(candidate["artifact_id"], str):
            raise ValueError("Candidate requires a registered method artifact_id")
    elif target == GDN_TARGET:
        from .sglang_gdn import IMPLEMENTATIONS

        digest = candidate.get("operator_digest")
        if set(candidate) != {"operator_digest"} or not isinstance(digest, str) or digest not in IMPLEMENTATIONS:
            raise ValueError("Candidate requires a registered GDN operator_digest")
    elif target == ROUTER_TARGET:
        percent = candidate.get("percent")
        if set(candidate) != {"percent"} or type(percent) is not int or not 0 <= percent <= 100:
            raise ValueError("Candidate requires an integer router canary percent from 0 to 100")
    elif target in (REFILL_TARGET, SYNC_TARGET):
        field = "over_sampling_batch_size" if target == REFILL_TARGET else "update_weights_interval"
        if set(candidate) != {field} or not positive_int(candidate[field]):
            raise ValueError(f"Candidate requires a positive {field}")
    else:
        raise ValueError(f"Unknown rollout target {target}")
