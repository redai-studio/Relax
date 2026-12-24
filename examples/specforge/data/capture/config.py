# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Dedicated capture engine options, with DeepSeek-V4-specific KV budgets."""

from typing import Any, Dict


DSV4_MAX_PREFILL_TOKENS = 65535
DSV4_PAGE_SIZE = 256
DEFAULT_PREFILL_TOKENS = 32768
# tp_worker.get_worker_info reserves 1 context token, then 5 input tokens;
# validate_input_length rejects equality. Leave one further generated token.
CONTEXT_MARGIN = 8


def capture_engine_options(
    max_length: int, max_requests: int, prefill_tokens: int, *, algorithm: str = "dspark"
) -> Dict[str, Any]:
    """Keep the forward budget independent of the full request length."""
    if max_length < 1 or max_requests < 1:
        raise ValueError("max_length and max_requests must be positive")
    if algorithm not in ("dspark", "dflash"):
        raise ValueError(f"unsupported capture algorithm: {algorithm}")
    if prefill_tokens < 1:
        raise ValueError("prefill_tokens must be positive")
    if algorithm == "dspark" and (prefill_tokens > DSV4_MAX_PREFILL_TOKENS or prefill_tokens % DSV4_PAGE_SIZE):
        raise ValueError("prefill_tokens must be a positive multiple of 256, at most 65280")
    # Full KV admission reserves the remaining prompt even with chunking. The
    # SWA pool is only 0.1 of max_total_tokens in the current DSv4 backend.
    full_budget = 2 * max_requests * (max_length + DSV4_PAGE_SIZE)
    swa_budget = 20 * (prefill_tokens + max_requests * DSV4_PAGE_SIZE)
    total = max(full_budget, swa_budget)
    total = (total + DSV4_PAGE_SIZE - 1) // DSV4_PAGE_SIZE * DSV4_PAGE_SIZE
    options = {
        "context_length": max_length + CONTEXT_MARGIN,
        "chunked_prefill_size": prefill_tokens,
        "max_prefill_tokens": prefill_tokens,
        "max_running_requests": max_requests,
        "disable_cuda_graph": True,
        "disable_prefill_cuda_graph": True,
        "disable_radix_cache": True,
        "enable_mixed_chunk": False,
        "enable_dynamic_chunking": False,
        "allow_auto_truncate": False,
    }
    if algorithm == "dspark":
        options["max_total_tokens"] = total
    return options


def validate_capture_server(info: Dict[str, Any], max_length: int, *, algorithm: str = "dspark") -> None:
    """Reject incompatible existing HTTP servers before sending long inputs."""
    chunk = info.get("chunked_prefill_size", 0)
    capture_engine_options(max_length, 1, chunk, algorithm=algorithm)
    if info.get("context_length", 0) < max_length + CONTEXT_MARGIN:
        raise ValueError("capture server context_length must cover max_length + 8")
    for key in ("disable_cuda_graph", "disable_prefill_cuda_graph", "disable_radix_cache"):
        if info.get(key) is not True:
            raise ValueError(f"capture server requires {key}=True")
    for key in ("enable_mixed_chunk", "enable_dynamic_chunking", "allow_auto_truncate"):
        if info.get(key) is not False:
            raise ValueError(f"capture server requires {key}=False")
    for key in ("dp_size", "pp_size", "ep_size", "moe_dp_size", "attn_cp_size", "dcp_size"):
        if info.get(key, 1) != 1:
            raise ValueError(f"offline capture supports pure TP only; requires {key}=1")
    if info.get("enable_dp_attention", False):
        raise ValueError("offline capture does not support DP attention")
    if info.get("enable_prefill_cp", False):
        raise ValueError("offline capture does not support context-parallel prefill")
    if "max_req_input_len" in info and info["max_req_input_len"] <= max_length:
        raise ValueError("capture server KV/input capacity is too small for max_length")
