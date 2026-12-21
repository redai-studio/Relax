# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Group-affine SessionShard lifecycle and agentic API routing."""

from __future__ import annotations

import asyncio
import copy
import ctypes
import hashlib
import json
import time
from argparse import Namespace
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from types import ModuleType
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Optional, Tuple, cast
from uuid import uuid4

import httpx
import numpy as np
import ray
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from ray import serve
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from starlette.requests import ClientDisconnect

from relax.agentic import AGENTIC_CHAT_API_ROUTE_PREFIX, AGENTIC_CHAT_API_SERVICE_NAME
from relax.agentic.inventory import session_sampling_config
from relax.agentic.observability import SessionObservation, ShardTrajectoryRecorder, shard_generation_args
from relax.agentic.pipeline import (
    MissingSessionResourceReceipt,
    RecoverableSessionFailure,
    RuntimeGroupError,
    SessionExportTransport,
    SessionGroupProgress,
    SessionShardProgress,
    SessionSpec,
    TrainingFieldArtifact,
    UnconfirmedPrefillTransport,
    UnconfirmedSessionResources,
)
from relax.agentic.pipeline.runtime import (
    BackendContextLengthExceededError,
    BackendRequestConflictError,
    SGLangBackendAdapter,
    finish_before_cancellation,
    is_unconfirmed_pd_transport,
)
from relax.agentic.profile import (
    TRACE_KEY,
    agentic_trace_events,
    mark_agentic_event,
    mark_agentic_event_once,
    mark_sample_agentic_event,
)
from relax.agentic.runner import (
    AgentExecutionError,
    ManagedAgentLauncher,
    ManagedAgentProcess,
    SessionInput,
    SupervisorSpawnUnavailable,
    load_agent_app_spec_from_args,
)
from relax.agentic.session.admission import compute_reservation_tokens
from relax.agentic.session.admission_coordinator import AdmissionCoordinator, RankHint, RayAdmissionClient
from relax.agentic.session.replay import ReplayHoldings, validate_reference_exports
from relax.agentic.session.state import (
    InflightRequest,
    MsgNode,
    ReplaySkip,
    RequestKind,
    SessionForest,
    _merge_export_metadata,
    _messages_tools_template_state_hash,
    _multimodal_inputs_from_messages,
    check_messages,
    merge_routed_experts,
    normalize_template_kwargs,
    normalize_tools,
)
from relax.agentic.startup_metrics import FirstRequestMetrics
from relax.distributed import replay_manager
from relax.distributed.replay_manager.producer import prepare_replay_export
from relax.engine.lora_versions.identity import VersionIdentity
from relax.engine.lora_versions.manager import SessionKey
from relax.utils import tracing
from relax.utils.agentic_obs import collect_agentic_observations
from relax.utils.agentic_obs.records import utc_now
from relax.utils.agentic_obs.writers import best_effort
from relax.utils.chat_template import THINKING_KEYS, merge_chat_template_kwargs
from relax.utils.http_utils import is_router_no_available_workers
from relax.utils.logging_utils import get_logger
from relax.utils.megatron_peft_utils import is_lora_adapter_mode
from relax.utils.tracing.agentic import SessionTrace
from relax.utils.types import WeightVersionSpan


# Stable actor-name prefix embedded in opaque Session route tokens. Renaming it
# invalidates every live token and therefore requires a fleet-wide restart.
AGENTIC_SESSION_SHARD_NAME_PREFIX = "agentic_session_shard"
# Legacy fleet topology for callers that do not configure a Shard count.
_DEFAULT_SESSION_SHARD_COUNT = 16
_SESSION_SHARD_NUM_CPUS = 0.25
_SESSION_SHARD_STARTUP_TIMEOUT_S = 180.0
# Per-replica transport admission ceiling for agentic chat requests. Keep this
# wider than expected concurrent and pre-lease IR fanout so Ray Serve admission
# does not participate in Session first-request barriers. Runtime residency and
# SGLang permits remain the resource limits.
_AGENTIC_CHAT_MAX_ONGOING_REQUESTS = 9182
_AGENTIC_SSE_HEARTBEAT_INTERVAL_S = 15.0
# Bound glibc arena growth and make free chunks eligible for malloc_trim().
# These settings mitigate long-lived Shard Private Dirty; they cannot fully
# recover fragmentation that only process exit releases.
_AGENTIC_SHARD_ALLOCATOR_ENV = {
    "MALLOC_ARENA_MAX": "2",
    "MALLOC_TRIM_THRESHOLD_": "0",
}
# Maximum concurrent top-level Ray methods per Shard. Excess calls queue in
# Ray's actor mailbox; this is not the SGLang generation capacity. Too small a
# value can starve long-lived chat/progress RPCs, while an unnecessarily large
# value permits more live Python coroutines and memory pressure.
_AGENTIC_SHARD_MAX_CONCURRENCY = 4096
_SESSION_CLOSE_TIMEOUT_S = 2.0
_BACKEND_CONTROL_TIMEOUT_S = 2.0
# The completion-version status query is audit metadata on the finalize path:
# bound it so a queued or slow RPC cannot delay the normal export. Past the
# bound the version exports as unknown, same as an RPC failure.
_COMPLETION_VERSION_TIMEOUT_S = 2.0
_BACKEND_CLEANUP_RETRY_SECONDS = 1.0
_AGENT_CLEANUP_TIMEOUT_S = 150.0
# Explicit external-resource accounting includes the supervisor's separate root
# and descendant TERM/KILL windows, without delaying logical Session retirement.
_RESOURCE_CLEANUP_TIMEOUT_S = 300.0
# Bound startup even while the active-time budget is not running yet. This is
# per Session execution, and ends when its first usable IR is registered.
_FIRST_IR_TIMEOUT_S = 3600.0
_AGENT_SLOT_QUEUE_TIMEOUT_S = 1800.0
_AGENT_STARTUP_TIMEOUT_S = 1800.0
# One final abort (2s) plus all three close windows (6.5s), with join slack.
_SHUTDOWN_CLEANUP_GRACE_S = 10.0
_ADMISSION_SHUTDOWN_TIMEOUT_S = 5.0

# Identity sentinels encode the complete result-cell state machine without a
# parallel status field. They must remain unique objects and must never cross a
# Ray serialization boundary.
_EMPTY = object()
_DROPPED = object()
_DROPPED_TAKEN = object()
_TAKEN = object()

# Shared FastAPI schema mounted by the Ray Serve deployment. Creating multiple
# app instances would duplicate route registration and drift from the fixed
# OpenAI ingress contract.
app = FastAPI()
logger = get_logger(__name__)
_DEPLOYED_ADMISSION_COORDINATOR: Optional[Any] = None
_DEPLOYED_SESSION_SHARDS: Optional[Tuple[Any, ...]] = None


def agentic_session_shard_name(index: int) -> str:
    """Return the stable actor name for one SessionShard."""

    return f"{AGENTIC_SESSION_SHARD_NAME_PREFIX}_{index}"


def resolve_chat_api_base_url() -> str:
    from relax.utils.utils import get_serve_url

    return f"{get_serve_url(route_prefix=AGENTIC_CHAT_API_ROUTE_PREFIX)}/"


def _resolve_fastapi_request_endpoint(func: Callable[..., Any]) -> Callable[..., Any]:
    """Let FastAPI inspect the class-bound Request endpoint correctly."""

    func.__annotations__["request"] = Request
    func.__annotations__["return"] = Response
    return func


async def _wait_process(process: ManagedAgentProcess) -> Optional[BaseException]:
    """Return process failure as data so watcher cancellation stays
    unambiguous."""

    try:
        await process.wait()
    except asyncio.CancelledError as error:
        return error
    except Exception as error:
        return error
    return None


def _is_ray_task_cancelled(error: BaseException) -> bool:
    return isinstance(error, ray.exceptions.TaskCancelledError) or (
        isinstance(error, ray.exceptions.RayTaskError)
        and isinstance(error.as_instanceof_cause(), ray.exceptions.TaskCancelledError)
    )


def _extend_token_ids(target: set[int], value: Any) -> None:
    if isinstance(value, int):
        target.add(value)
    elif isinstance(value, (list, tuple, set)):
        target.update(int(item) for item in value)


def _last_token_is_stop_token(
    *,
    token_ids: list[int],
    tokenizer: Any,
    sampling_params: dict[str, Any],
) -> bool:
    if not token_ids:
        return False
    stop_token_ids: set[int] = set()
    _extend_token_ids(stop_token_ids, getattr(tokenizer, "eos_token_id", None))
    _extend_token_ids(stop_token_ids, getattr(tokenizer, "eos_token_ids", None))
    _extend_token_ids(stop_token_ids, getattr(tokenizer, "additional_stop_token_ids", None))
    _extend_token_ids(stop_token_ids, sampling_params.get("stop_token_ids"))
    return token_ids[-1] in stop_token_ids


def _backend_request_id(ir: InflightRequest) -> str:
    return f"{ir.request_id}:{ir.abort_count}"


def _openai_token_logprobs_payload(
    *,
    tokenizer: Any,
    token_ids: list[int],
    token_logprobs: list[float],
) -> dict[str, Any]:
    content = []
    for position, token_id in enumerate(token_ids):
        logprob = token_logprobs[position]
        token = str(tokenizer.decode([token_id], skip_special_tokens=False))
        content.append(
            {
                "token": token,
                "logprob": float(logprob),
                "bytes": list(token.encode("utf-8")),
                "top_logprobs": [],
            }
        )
    return {"content": content}


def _function_tool_call(call_id: Any, name: Any, arguments: Any) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _decode_response_payload(
    *,
    args: Namespace,
    tokenizer: Any,
    generation_prompt: str | None,
    chat_template_kwargs: dict[str, Any],
    token_ids: list[int],
    tools: list[dict[str, Any]],
    parent_state_hash: str,
    template_adapter: ModuleType | None = None,
    tool_parser_adapter: ModuleType | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    if not token_ids:
        raise RuntimeError("Generation backend returned a terminal response without output tokens")
    response_fn = getattr(template_adapter, "response_token_ids", None)
    message_ids = response_fn(tokenizer, token_ids) if callable(response_fn) else token_ids
    text = str(tokenizer.decode(message_ids, skip_special_tokens=False))
    if not text:
        raise RuntimeError("Tokenizer decoded non-empty output tokens to empty text")
    reasoning_text: Optional[str] = None
    if args.agentic_reasoning_parser:
        from sglang.srt.parser.reasoning_parser import ReasoningParser

        if hasattr(ReasoningParser, "for_generation"):
            parser = ReasoningParser.for_generation(
                str(args.agentic_reasoning_parser),
                tokenizer=tokenizer,
                generation_prompt=generation_prompt,
                output_text=text,
                chat_template_kwargs=chat_template_kwargs,
                tools=tools,
                tool_call_parser_active=bool(args.agentic_tool_call_parser and tools),
            )
        else:
            parser_kwargs: dict[str, Any] = {
                "model_type": str(args.agentic_reasoning_parser),
                "stream_reasoning": False,
            }
            force_fn = getattr(template_adapter, "should_force_reasoning", None)
            if callable(force_fn):
                if force_fn(chat_template_kwargs=chat_template_kwargs, generation_prompt=generation_prompt):
                    parser_kwargs["force_reasoning"] = True
            elif getattr(template_adapter, "FORCE_REASONING", False):
                parser_kwargs["force_reasoning"] = True
            parser = ReasoningParser(**parser_kwargs)
        parsed_reasoning, parsed_text = parser.parse_non_stream(text)
        reasoning_text = parsed_reasoning if isinstance(parsed_reasoning, str) and parsed_reasoning else None
        text = parsed_text if isinstance(parsed_text, str) else ""

    tool_calls: list[dict[str, Any]] = []
    tool_call_parser_name = args.agentic_tool_call_parser
    if tool_call_parser_name and tools:
        from sglang.srt.entrypoints.openai.protocol import Tool
        from sglang.srt.function_call.function_call_parser import FunctionCallParser

        parser_name = str(tool_call_parser_name)
        parser = FunctionCallParser([Tool.model_validate(tool) for tool in tools], parser_name)
        parser_input, expected_calls = text, None
        parse_error = None
        if tool_parser_adapter is not None:
            try:
                parser_input, expected_calls = tool_parser_adapter.normalize_tool_calls(text, tools, parser_name)
            except (ValueError, RecursionError) as error:
                parse_error = str(error)
        if parse_error is None:
            parsed_text, call_items = parser.parse_non_stream(parser_input)
            if expected_calls is not None and len(call_items) != expected_calls:
                parse_error = f"Expected {expected_calls} tool calls, parsed {len(call_items)}"
            else:
                text = parsed_text if isinstance(parsed_text, str) else ""
        if parse_error is not None:
            # Keep the original response scoreable without executing a partial batch.
            call_items = []
            if diagnostics is not None:
                diagnostics.update(tool_parse_error=parse_error, tool_calls_executed=False)
            logger.warning("Preserving invalid %s tool output without execution: %s", parser_name, parse_error)
        for call_index, call_item in enumerate(call_items):
            call_payload = json.dumps(
                {
                    "call_index": call_index,
                    "parent_state_hash": parent_state_hash,
                    "token_ids": token_ids,
                },
                separators=(",", ":"),
                sort_keys=True,
            )
            tool_calls.append(
                _function_tool_call(
                    f"call_{hashlib.sha256(call_payload.encode()).hexdigest()[:24]}",
                    str(call_item.name or ""),
                    call_item.parameters,
                )
            )

    if not text and reasoning_text is None and not tool_calls:
        raise RuntimeError("Response parsers produced an empty assistant message")

    message: dict[str, Any] = {"role": "assistant", "content": text}
    if reasoning_text:
        message["reasoning_content"] = reasoning_text
    if tool_calls:
        message["tool_calls"] = tool_calls
    return check_messages([message]), bool(tool_calls)


def _allows_routing_replay_mismatch(args: Namespace) -> bool:
    """Whether this run opted into router top-k fallback on capture
    mismatch."""
    return args.train_backend == "fsdp_turbo" and bool(getattr(args, "routing_replay_allow_mismatch", False))


def _decode_routed_experts(
    *,
    args: Namespace,
    meta_info: dict[str, Any],
    token_count: int,
) -> Any:
    encoded = meta_info.get("routed_experts")
    if encoded is None:
        return None
    import numpy as np
    import pybase64

    values = np.frombuffer(
        pybase64.b64decode(str(encoded).encode("ascii")),
        dtype=np.int32,
    )
    rows = max(token_count - 1, 0)
    expected_shape = (rows, args.num_layers, args.moe_router_topk)
    if values.size != rows * args.num_layers * args.moe_router_topk:
        message = f"Routed-expert alignment mismatch: values.size={values.size} expected_shape={expected_shape}"
        if not _allows_routing_replay_mismatch(args):
            raise ValueError(message)
        # A dedicated marker survives the forest merge and makes the
        # training-side non-strict controller use the router's own top-k for
        # the whole microbatch. A real zero-row capture (history length one
        # before any token is generated) stays an ndarray and can still be
        # extended by a later complete capture.
        logger.warning("%s; marking routing replay skipped for this sample", message)
        return ReplaySkip(layers=args.num_layers, topk=args.moe_router_topk)
    return values.reshape(expected_shape)


class AgenticChatRequestError(HTTPException):
    """Request failure returned through the agentic API gateway."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "invalid_request_error",
        param: Optional[str] = None,
        status_code: int = 400,
        error_type: str = "invalid_request_error",
    ) -> None:
        super().__init__(status_code=status_code, detail=message)
        self.message = message
        self.code = code
        self.param = param
        self.error_type = error_type


def _session_discarded_error(session_id: str) -> AgenticChatRequestError:
    return AgenticChatRequestError(
        f"Unknown or discarded agentic session {session_id!r}.",
        code="session_discarded",
        param="session_id",
        status_code=404,
        error_type="not_found_error",
    )


def _error_result(
    message: str,
    *,
    code: str = "invalid_request_error",
    param: Optional[str] = None,
    status_code: int = 400,
    error_type: str = "invalid_request_error",
) -> dict[str, Any]:
    return {
        "_http_status": status_code,
        "error": {
            "message": message,
            "type": error_type,
            "param": param,
            "code": code,
        },
    }


def _internal_error_result(message: str) -> dict[str, Any]:
    return _error_result(
        message,
        code="internal_error",
        status_code=500,
        error_type="internal_error",
    )


def _error_from_exception(error: AgenticChatRequestError) -> dict[str, Any]:
    return _error_result(
        error.message,
        code=error.code,
        param=error.param,
        status_code=error.status_code,
        error_type=error.error_type,
    )


def _context_length_error_result(
    *,
    max_context_len: Optional[int],
    prompt_tokens: Optional[int],
    requested_completion_tokens: Optional[int] = None,
) -> dict[str, Any]:
    if max_context_len is None:
        message = "This model's maximum context length was exceeded. Please reduce the length of the messages."
    elif prompt_tokens is None:
        message = (
            f"This model's maximum context length is {max_context_len} tokens. "
            "Please reduce the length of the messages."
        )
    elif requested_completion_tokens is None:
        message = (
            f"This model's maximum context length is {max_context_len} tokens. "
            f"However, your messages resulted in {prompt_tokens} tokens. "
            "Please reduce the length of the messages."
        )
    else:
        total_tokens = prompt_tokens + requested_completion_tokens
        message = (
            f"This model's maximum context length is {max_context_len} tokens. "
            f"However, your messages resulted in {prompt_tokens} tokens and requested "
            f"{requested_completion_tokens} completion tokens ({total_tokens} tokens total). "
            "Please reduce the length of the messages or max_completion_tokens."
        )
    return _error_result(
        message,
        code="context_length_exceeded",
        param="messages",
    )


def _context_length_error(*, max_context_len: int, prompt_tokens: int) -> AgenticChatRequestError:
    error = cast(
        dict[str, Any],
        _context_length_error_result(
            max_context_len=max_context_len,
            prompt_tokens=prompt_tokens,
        )["error"],
    )
    return AgenticChatRequestError(
        error["message"],
        code=error["code"],
        param=error["param"],
    )


def _openai_error_response(result: dict[str, Any]) -> JSONResponse:
    status_code = int(result.get("_http_status") or 400)
    payload = {key: value for key, value in result.items() if key != "_http_status"}
    headers = {}
    error = result["error"]
    if error.get("type") == "internal_error" or error.get("code") in {"internal_error", "session_discarded"}:
        headers["x-should-retry"] = "false"
    return JSONResponse(payload, status_code=status_code, headers=headers)


def _positive_integer(value: Any, *, field: str, required: bool = False) -> Optional[int]:
    if value is None:
        if required:
            raise AgenticChatRequestError(f"{field} is required", param=field)
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise AgenticChatRequestError(f"{field} must be a positive integer", param=field)
    return value


def _required_nonempty_string(value: Any, *, field: str, param: str) -> str:
    if not isinstance(value, str) or not value:
        raise AgenticChatRequestError(f"{field} must be a non-empty string", param=param)
    return value


_FUNCTION_TOOL_FIELDS: dict[str, tuple[str, frozenset[Optional[str]]]] = {
    "responses": ("parameters", frozenset({"function"})),
    "anthropic": ("input_schema", frozenset({None, "custom"})),
}


def _project_function_tools(tools: Any, *, protocol: str) -> list[dict[str, Any]]:
    if tools is None:
        return []
    if not isinstance(tools, list):
        raise AgenticChatRequestError("tools must be a list", param="tools")
    parameters_key, allowed_types = _FUNCTION_TOOL_FIELDS[protocol]
    canonical = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") not in allowed_types:
            continue
        name = _required_nonempty_string(tool.get("name"), field="tools.name", param="tools")
        parameters = tool.get(parameters_key)
        if not isinstance(parameters, dict):
            raise AgenticChatRequestError(
                f"tools.{parameters_key} must be a JSON object",
                param="tools",
            )
        canonical.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "parameters": parameters,
                    "description": tool.get("description"),
                },
            }
        )
    return canonical


def _normalized_generation_request(
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    chat_template_kwargs: dict[str, Any] | None,
    messages_param: str,
    max_completion_tokens: Optional[int],
    stop: Optional[list[str] | str],
    seed: Optional[int],
    logprobs: bool,
    reasoning: tuple[bool, str | None] | None = None,
) -> dict[str, Any]:
    try:
        messages = check_messages(messages)
        tools = normalize_tools(tools)
        chat_template_kwargs = normalize_template_kwargs(chat_template_kwargs)
    except (TypeError, ValueError) as error:
        raise AgenticChatRequestError(str(error), param=messages_param) from error
    if not messages:
        raise AgenticChatRequestError(
            f"{messages_param} projected to zero supported messages",
            param=messages_param,
        )
    if reasoning is not None:
        # The default template convention also serves callers without a configured reasoning parser.
        chat_template_kwargs["enable_thinking"] = reasoning[0]
    return {
        "messages": messages,
        "tools": tools,
        "chat_template_kwargs": chat_template_kwargs,
        "reasoning": reasoning,
        "logprobs": logprobs,
        "max_completion_tokens": max_completion_tokens,
        "stop": stop,
        "seed": seed,
    }


def _text_block_content(
    content: Any,
    *,
    block_type: str,
    separator: str,
    field: str,
    param: str,
    allow_empty_string: bool = False,
) -> Optional[str]:
    if isinstance(content, str):
        if not content and not allow_empty_string:
            raise AgenticChatRequestError(f"{field} must not be empty", param=param)
        return content
    if not isinstance(content, list):
        raise AgenticChatRequestError(f"{field} must be a string or text block list", param=param)
    texts = []
    for index, block in enumerate(content):
        if not isinstance(block, dict) or block.get("type") != block_type:
            continue
        text = block.get("text")
        if not isinstance(text, str) or not text:
            raise AgenticChatRequestError(f"{field}[{index}].text must be non-empty", param=param)
        texts.append(text)
    return separator.join(texts) if texts else None


def _tool_result_content(
    content: Any,
    *,
    text_type: str,
    image_type: str,
    image_block: Callable[..., dict[str, Any]],
    field: str,
    param: str,
) -> Any:
    text = _text_block_content(
        content, block_type=text_type, separator="", field=field, param=param, allow_empty_string=True
    )
    if not isinstance(content, list) or not any(
        isinstance(block, dict) and block.get("type") == image_type for block in content
    ):
        return text
    return [
        image_block(block, field=f"{field}[{index}]")
        if block["type"] == image_type
        else {"type": "text", "text": block["text"]}
        for index, block in enumerate(content)
        if isinstance(block, dict) and block.get("type") in {text_type, image_type}
    ]


def _responses_input_messages(request_input: Any, instructions: Any) -> list[dict[str, Any]]:
    def image_block(block: dict[str, Any], *, field: str) -> dict[str, Any]:
        image_url = block.get("image_url")
        if not isinstance(image_url, str) or not image_url:
            raise AgenticChatRequestError(f"{field}.image_url must be a non-empty string", param="input")
        return {"type": "image_url", "image_url": {"url": image_url}}

    def message_content(content: Any, *, role: str, field: str) -> Any:
        if isinstance(content, str):
            return content
        if not isinstance(content, list):
            raise AgenticChatRequestError(f"{field} must be a string or list", param="input")
        canonical_parts = []
        has_image = False
        for index, part in enumerate(content):
            part_field = f"{field}[{index}]"
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            if part_type in {"input_text", "output_text"}:
                text = part.get("text")
                if not isinstance(text, str) or (not text and role != "assistant"):
                    raise AgenticChatRequestError(f"{part_field} text must be non-empty", param="input")
                canonical_parts.append({"type": "text", "text": text})
            elif part_type == "input_image" and role == "user":
                canonical_parts.append(image_block(part, field=part_field))
                has_image = True
        if not canonical_parts:
            return ""
        if not has_image:
            separator = "\n\n" if role == "system" else ""
            return separator.join(cast(str, part["text"]) for part in canonical_parts)
        return canonical_parts

    def reasoning_text(item: dict[str, Any]) -> str:
        for key in ("summary", "content"):
            parts = item.get(key)
            if not isinstance(parts, list):
                continue
            texts = []
            for part in parts:
                if isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"]:
                    texts.append(part["text"])
            if texts:
                return "\n\n".join(texts)
        return ""

    if isinstance(request_input, str):
        items: list[Any] = [{"role": "user", "content": request_input}]
    elif isinstance(request_input, list):
        items = request_input
    else:
        raise AgenticChatRequestError("input is required and must be a string or list", param="input")

    messages: list[dict[str, Any]] = []
    if instructions is not None:
        if not isinstance(instructions, str) or not instructions:
            raise AgenticChatRequestError("instructions must be a non-empty string", param="instructions")
        messages.append({"role": "system", "content": instructions})

    pending_reasoning: list[str] = []
    pending_text: list[str] = []
    pending_tool_calls: list[dict[str, Any]] = []
    pending_assistant_field: Optional[str] = None

    def flush_assistant() -> None:
        nonlocal pending_assistant_field
        if not pending_reasoning and not pending_text and not pending_tool_calls:
            if pending_assistant_field is not None:
                raise AgenticChatRequestError(
                    f"{pending_assistant_field}.content projected to no supported content",
                    param="input",
                )
            return
        message: dict[str, Any] = {"role": "assistant", "content": "".join(pending_text)}
        if pending_reasoning:
            message["reasoning_content"] = "\n\n".join(pending_reasoning)
        if pending_tool_calls:
            message["tool_calls"] = copy.deepcopy(pending_tool_calls)
        messages.append(message)
        pending_reasoning.clear()
        pending_text.clear()
        pending_tool_calls.clear()
        pending_assistant_field = None

    for index, item in enumerate(items):
        field = f"input[{index}]"
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        role = item.get("role")
        if item_type in (None, "message") and role in {"user", "assistant", "system", "developer"}:
            canonical_role = "system" if role == "developer" else cast(str, role)
            if canonical_role != "assistant":
                flush_assistant()
            content = message_content(
                item.get("content"),
                role=canonical_role,
                field=f"{field}.content",
            )
            if canonical_role == "assistant":
                pending_assistant_field = field
                if content:
                    pending_text.append(cast(str, content))
            else:
                messages.append({"role": canonical_role, "content": content})
        elif item_type == "reasoning":
            reasoning = reasoning_text(item)
            if reasoning:
                pending_reasoning.append(reasoning)
        elif item_type == "function_call":
            call_id = _required_nonempty_string(item.get("call_id"), field=f"{field}.call_id", param="input")
            name = _required_nonempty_string(item.get("name"), field=f"{field}.name", param="input")
            arguments = item.get("arguments")
            if not isinstance(arguments, str):
                raise AgenticChatRequestError(f"{field}.arguments must be a JSON string", param="input")
            pending_tool_calls.append(_function_tool_call(call_id, name, arguments))
        elif item_type == "function_call_output":
            flush_assistant()
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": _required_nonempty_string(
                        item.get("call_id"), field=f"{field}.call_id", param="input"
                    ),
                    "content": _tool_result_content(
                        item.get("output"),
                        text_type="input_text",
                        image_type="input_image",
                        image_block=image_block,
                        field=f"{field}.output",
                        param="input",
                    ),
                }
            )
    flush_assistant()
    return messages


def _anthropic_input_messages(raw_messages: Any, system: Any) -> list[dict[str, Any]]:
    def system_messages(value: Any) -> list[dict[str, Any]]:
        if value is None:
            return []
        text = _text_block_content(
            value,
            block_type="text",
            separator="\n\n",
            field="system",
            param="system",
        )
        return [{"role": "system", "content": text}] if text is not None else []

    def image_block(block: dict[str, Any], *, field: str) -> dict[str, Any]:
        source = block.get("source")
        if not isinstance(source, dict):
            raise AgenticChatRequestError(f"{field}.source must be a JSON object", param="messages")
        source_type = source.get("type")
        if source_type == "base64":
            media_type = source.get("media_type")
            data = source.get("data")
            if not isinstance(media_type, str) or not media_type.startswith("image/"):
                raise AgenticChatRequestError(f"{field}.source.media_type must be an image type", param="messages")
            if not isinstance(data, str) or not data:
                raise AgenticChatRequestError(f"{field}.source.data must be non-empty", param="messages")
            url = f"data:{media_type};base64,{data}"
        elif source_type == "url":
            url = source.get("url")
            if not isinstance(url, str) or not url:
                raise AgenticChatRequestError(f"{field}.source.url must be non-empty", param="messages")
        else:
            raise AgenticChatRequestError(f"{field}.source.type is not supported", param="messages")
        return {"type": "image_url", "image_url": {"url": url}}

    if not isinstance(raw_messages, list):
        raise AgenticChatRequestError("messages is required and must be a list", param="messages")
    messages = system_messages(system)
    for message_index, raw_message in enumerate(raw_messages):
        field = f"messages[{message_index}]"
        if not isinstance(raw_message, dict):
            continue
        role = raw_message.get("role")
        if role not in {"user", "assistant"}:
            continue
        content = raw_message.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise AgenticChatRequestError(f"{field}.content must be a string or list", param="messages")
        if role == "assistant":
            text_parts = []
            reasoning_parts = []
            tool_calls = []
            for block_index, block in enumerate(content):
                block_field = f"{field}.content[{block_index}]"
                if not isinstance(block, dict):
                    continue
                block_type = block.get("type")
                if block_type == "text":
                    text = block.get("text")
                    if not isinstance(text, str) or not text:
                        raise AgenticChatRequestError(f"{block_field}.text must be non-empty", param="messages")
                    text_parts.append(text)
                elif block_type == "thinking":
                    thinking = block.get("thinking")
                    if not isinstance(thinking, str):
                        raise AgenticChatRequestError(
                            f"{block_field}.thinking must be a string",
                            param="messages",
                        )
                    if thinking:
                        reasoning_parts.append(thinking)
                elif block_type == "tool_use":
                    tool_id = _required_nonempty_string(block.get("id"), field=f"{block_field}.id", param="messages")
                    name = _required_nonempty_string(block.get("name"), field=f"{block_field}.name", param="messages")
                    arguments = block.get("input")
                    if not isinstance(arguments, dict):
                        raise AgenticChatRequestError(
                            f"{block_field}.input must be a JSON object",
                            param="messages",
                        )
                    tool_calls.append(_function_tool_call(tool_id, name, arguments))
            assistant: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
            if reasoning_parts:
                assistant["reasoning_content"] = "\n\n".join(reasoning_parts)
            if tool_calls:
                assistant["tool_calls"] = tool_calls
            messages.append(assistant)
            continue

        pending_user_parts: list[dict[str, Any]] = []
        message_start = len(messages)

        def flush_user() -> None:
            if not pending_user_parts:
                return
            if all(part["type"] == "text" for part in pending_user_parts):
                user_content: Any = "".join(cast(str, part["text"]) for part in pending_user_parts)
            else:
                user_content = copy.deepcopy(pending_user_parts)
            messages.append({"role": "user", "content": user_content})
            pending_user_parts.clear()

        for block_index, block in enumerate(content):
            block_field = f"{field}.content[{block_index}]"
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type == "text":
                text = block.get("text")
                if not isinstance(text, str) or not text:
                    raise AgenticChatRequestError(f"{block_field}.text must be non-empty", param="messages")
                pending_user_parts.append({"type": "text", "text": text})
            elif block_type == "image":
                pending_user_parts.append(image_block(block, field=block_field))
            elif block_type == "tool_result":
                flush_user()
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": _required_nonempty_string(
                            block.get("tool_use_id"),
                            field=f"{block_field}.tool_use_id",
                            param="messages",
                        ),
                        "content": _tool_result_content(
                            block.get("content", ""),
                            text_type="text",
                            image_type="image",
                            image_block=image_block,
                            field=f"{block_field}.content",
                            param="messages",
                        ),
                    }
                )
        flush_user()
        if len(messages) == message_start:
            raise AgenticChatRequestError(
                f"{field}.content projected to no supported content",
                param="messages",
            )
    return messages


def _session_id_from_request(request: Request) -> str:
    header = request.headers.get("Authorization")
    if header is None:
        raise AgenticChatRequestError(
            "Missing Authorization header",
            code="authentication_error",
            status_code=401,
            error_type="authentication_error",
        )
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise AgenticChatRequestError(
            "Authorization header must be 'Bearer <token>'",
            code="authentication_error",
            status_code=401,
            error_type="authentication_error",
        )
    return token


def _normalized_chat_request(payload: dict[str, Any]) -> dict[str, Any]:
    messages = payload.get("messages")

    chat_template_kwargs = payload.get("chat_template_kwargs") or {}
    reserved = sorted({"add_generation_prompt", "tokenize", "tools"}.intersection(chat_template_kwargs))
    if reserved:
        raise AgenticChatRequestError(
            f"chat_template_kwargs cannot set reserved keys: {', '.join(reserved)}",
            param="chat_template_kwargs",
        )
    requested_logprobs = payload.get("logprobs", False)
    if requested_logprobs is None:
        logprobs = False
    elif isinstance(requested_logprobs, bool):
        logprobs = requested_logprobs
    else:
        raise AgenticChatRequestError("logprobs must be a boolean", param="logprobs")

    for field_name in ("max_completion_tokens", "max_tokens"):
        _positive_integer(payload.get(field_name), field=field_name)
    max_completion_tokens = payload.get("max_completion_tokens") or payload.get("max_tokens")

    stop = payload.get("stop")
    if stop is not None and not (
        isinstance(stop, str) or (isinstance(stop, list) and all(isinstance(item, str) for item in stop))
    ):
        raise AgenticChatRequestError("stop must be a string or list of strings", param="stop")

    return _normalized_generation_request(
        messages=messages,
        tools=payload.get("tools"),
        chat_template_kwargs=chat_template_kwargs,
        messages_param="messages",
        max_completion_tokens=max_completion_tokens,
        stop=stop,
        seed=payload.get("seed"),
        logprobs=logprobs,
    )


def _normalized_responses_request(payload: dict[str, Any]) -> dict[str, Any]:
    instructions = payload.get("instructions")
    messages = _responses_input_messages(payload.get("input"), instructions)
    max_output_tokens = _positive_integer(payload.get("max_output_tokens"), field="max_output_tokens")
    reasoning = payload.get("reasoning")
    effort = reasoning.get("effort") if isinstance(reasoning, dict) else None
    reasoning = (
        (effort != "none", effort) if effort in {"none", "minimal", "low", "medium", "high", "xhigh", "max"} else None
    )
    return _normalized_generation_request(
        messages=messages,
        tools=_project_function_tools(payload.get("tools"), protocol="responses"),
        chat_template_kwargs=None,
        reasoning=reasoning,
        messages_param="input",
        max_completion_tokens=max_output_tokens,
        stop=None,
        seed=None,
        logprobs=False,
    )


def _normalized_anthropic_request(payload: dict[str, Any]) -> dict[str, Any]:
    messages = _anthropic_input_messages(payload.get("messages"), payload.get("system"))
    max_tokens = _positive_integer(payload.get("max_tokens"), field="max_tokens", required=True)
    thinking = payload.get("thinking")
    thinking_type = thinking.get("type") if isinstance(thinking, dict) else None
    reasoning = (thinking_type != "disabled", None) if thinking_type in {"disabled", "enabled", "adaptive"} else None
    stop_sequences = payload.get("stop_sequences")
    if stop_sequences is not None and (
        not isinstance(stop_sequences, list) or any(not isinstance(item, str) for item in stop_sequences)
    ):
        raise AgenticChatRequestError("stop_sequences must be a list of strings", param="stop_sequences")
    return _normalized_generation_request(
        messages=messages,
        tools=_project_function_tools(payload.get("tools"), protocol="anthropic"),
        chat_template_kwargs=None,
        reasoning=reasoning,
        messages_param="messages",
        max_completion_tokens=max_tokens,
        stop=stop_sequences,
        seed=None,
        logprobs=False,
    )


def _new_api_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


def _compact_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _sse_event(event: str, payload: Any) -> str:
    return f"event: {event}\ndata: {_compact_json(payload)}\n\n"


def _openai_error_payload(result: dict[str, Any]) -> dict[str, Any]:
    return {key: copy.deepcopy(value) for key, value in result.items() if key != "_http_status"}


def _anthropic_error_payload(result: dict[str, Any]) -> dict[str, Any]:
    status_code = int(result.get("_http_status") or 400)
    message = result["error"]["message"]
    error_type = {
        401: "authentication_error",
        404: "not_found_error",
    }.get(status_code, "api_error" if status_code >= 500 else "invalid_request_error")
    return {
        "type": "error",
        "error": {
            "type": error_type,
            "message": str(message),
        },
    }


def _anthropic_error_response(result: dict[str, Any]) -> JSONResponse:
    status_code = int(result.get("_http_status") or 400)
    headers = {}
    if status_code >= 500 or status_code == 404:
        headers["x-should-retry"] = "false"
    return JSONResponse(_anthropic_error_payload(result), status_code=status_code, headers=headers)


def _chat_completion_payload(
    result: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": _new_api_id("chatcmpl"),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": payload.get("model"),
        "choices": [
            {
                "index": 0,
                "message": copy.deepcopy(result["message"]),
                "logprobs": result["logprobs"],
                "finish_reason": result["finish_reason"],
            }
        ],
        "usage": copy.deepcopy(result["usage"]),
    }


def _chat_sse_payload(
    result: dict[str, Any],
    payload: dict[str, Any],
) -> str:
    if result.get("error"):
        return f"data: {_compact_json(_openai_error_payload(result))}\n\ndata: [DONE]\n\n"
    message = copy.deepcopy(result["message"])
    tool_calls = message.get("tool_calls")
    if tool_calls:
        message["tool_calls"] = [
            {**cast(dict[str, Any], tool_call), "index": index} for index, tool_call in enumerate(tool_calls)
        ]
    chunk: dict[str, Any] = {
        "id": _new_api_id("chatcmpl"),
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": payload.get("model"),
        "choices": [
            {
                "index": 0,
                "delta": message,
                "logprobs": result["logprobs"],
                "finish_reason": result["finish_reason"],
            }
        ],
        "usage": result["usage"],
    }
    return f"data: {_compact_json(chunk)}\n\ndata: [DONE]\n\n"


def _responses_output_items(result: dict[str, Any]) -> list[dict[str, Any]]:
    message = cast(dict[str, Any], result["message"])
    output: list[dict[str, Any]] = []
    reasoning_content = message.get("reasoning_content")
    if reasoning_content:
        output.append(
            {
                "id": _new_api_id("rs"),
                "type": "reasoning",
                "status": "completed",
                "summary": [],
                "content": [{"type": "reasoning_text", "text": reasoning_content}],
            }
        )
    content = message.get("content")
    if content:
        text_part: dict[str, Any] = {
            "type": "output_text",
            "text": content,
            "annotations": [],
        }
        output.append(
            {
                "id": _new_api_id("msg"),
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [text_part],
            }
        )
    tool_calls = message.get("tool_calls")
    if tool_calls:
        for tool_call in tool_calls:
            function = cast(dict[str, Any], tool_call["function"])
            output.append(
                {
                    "id": _new_api_id("fc"),
                    "type": "function_call",
                    "status": "completed",
                    "call_id": tool_call["id"],
                    "name": function["name"],
                    "arguments": function["arguments"],
                }
            )
    return output


def _responses_response_payload(
    result: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    error = result.get("error")
    failed = error is not None
    incomplete = not failed and result["finish_reason"] == "length"
    status = "failed" if failed else "incomplete" if incomplete else "completed"
    response: dict[str, Any] = {
        "id": _new_api_id("resp"),
        "object": "response",
        "created_at": int(time.time()),
        "status": status,
        "model": payload.get("model"),
        "output": [] if failed else _responses_output_items(result),
    }
    if failed:
        response["error"] = copy.deepcopy(error)
    elif incomplete:
        response["incomplete_details"] = {"reason": "max_output_tokens"}
    if not failed:
        usage = cast(dict[str, Any], result["usage"])
        response["usage"] = {
            "input_tokens": usage["prompt_tokens"],
            "output_tokens": usage["completion_tokens"],
            "total_tokens": usage["total_tokens"],
        }
    return response


def _responses_sse_payload(
    result: dict[str, Any],
    payload: dict[str, Any],
) -> str:
    response = _responses_response_payload(result, payload)
    created_response = {
        "id": response["id"],
        "object": response["object"],
        "created_at": response["created_at"],
        "status": "in_progress",
        "model": response["model"],
        "output": [],
    }
    frames = [
        _sse_event(
            "response.created",
            {"type": "response.created", "sequence_number": 0, "response": created_response},
        )
    ]
    if response["status"] == "failed":
        frames.append(
            _sse_event(
                "response.failed",
                {"type": "response.failed", "sequence_number": 1, "response": response},
            )
        )
        return "".join(frames)
    for index, item in enumerate(response["output"]):
        frames.append(
            _sse_event(
                "response.output_item.done",
                {
                    "type": "response.output_item.done",
                    "sequence_number": index + 1,
                    "output_index": index,
                    "item": item,
                },
            )
        )
    terminal_type = "response.incomplete" if response["status"] == "incomplete" else "response.completed"
    frames.append(
        _sse_event(
            terminal_type,
            {
                "type": terminal_type,
                "sequence_number": len(response["output"]) + 1,
                "response": response,
            },
        )
    )
    return "".join(frames)


_ANTHROPIC_STOP_REASONS = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
}


def _anthropic_content_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    blocks = []
    reasoning_content = message.get("reasoning_content")
    if reasoning_content:
        blocks.append(
            {
                "type": "thinking",
                "thinking": reasoning_content,
                "signature": f"sig_{uuid4().hex}",
            }
        )
    content = message.get("content")
    if content:
        blocks.append({"type": "text", "text": content})
    tool_calls = message.get("tool_calls")
    if tool_calls:
        for tool_call in tool_calls:
            function = cast(dict[str, Any], tool_call["function"])
            arguments = json.loads(function["arguments"])
            blocks.append(
                {
                    "type": "tool_use",
                    "id": tool_call["id"],
                    "name": function["name"],
                    "input": arguments,
                }
            )
    return blocks


def _anthropic_message_payload(
    result: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    usage = cast(dict[str, Any], result["usage"])
    return {
        "id": _new_api_id("msg"),
        "type": "message",
        "role": "assistant",
        "model": payload.get("model"),
        "content": _anthropic_content_blocks(cast(dict[str, Any], result["message"])),
        "stop_reason": _ANTHROPIC_STOP_REASONS[result["finish_reason"]],
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage["prompt_tokens"],
            "output_tokens": usage["completion_tokens"],
        },
    }


def _anthropic_sse_payload(
    result: dict[str, Any],
    payload: dict[str, Any],
) -> str:
    if result.get("error"):
        return _sse_event("error", _anthropic_error_payload(result))
    message = _anthropic_message_payload(result, payload)
    usage = cast(dict[str, Any], message["usage"])
    start_message = {
        **message,
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": usage["input_tokens"], "output_tokens": 0},
    }
    frames = [_sse_event("message_start", {"type": "message_start", "message": start_message})]
    for index, block in enumerate(message["content"]):
        block_type = block["type"]
        if block_type == "text":
            start_block = {"type": "text", "text": ""}
            deltas = [{"type": "text_delta", "text": block["text"]}]
        elif block_type == "thinking":
            start_block = {"type": "thinking", "thinking": "", "signature": ""}
            deltas = [
                {"type": "thinking_delta", "thinking": block["thinking"]},
                {"type": "signature_delta", "signature": block["signature"]},
            ]
        else:
            start_block = {
                "type": "tool_use",
                "id": block["id"],
                "name": block["name"],
                "input": {},
            }
            deltas = [{"type": "input_json_delta", "partial_json": _compact_json(block["input"])}]
        frames.append(
            _sse_event(
                "content_block_start",
                {"type": "content_block_start", "index": index, "content_block": start_block},
            )
        )
        for delta in deltas:
            frames.append(
                _sse_event(
                    "content_block_delta",
                    {"type": "content_block_delta", "index": index, "delta": delta},
                )
            )
        frames.append(
            _sse_event(
                "content_block_stop",
                {"type": "content_block_stop", "index": index},
            )
        )
    frames.append(
        _sse_event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {
                    "stop_reason": message["stop_reason"],
                    "stop_sequence": message["stop_sequence"],
                },
                "usage": {"output_tokens": usage["output_tokens"]},
            },
        )
    )
    frames.append(_sse_event("message_stop", {"type": "message_stop"}))
    return "".join(frames)


async def _buffered_sse_events(
    *,
    completion_factory: Callable[[], Awaitable[dict[str, Any]]],
    render_terminal: Callable[[dict[str, Any]], str],
    connected_frame: str,
    heartbeat_frame: str,
    heartbeat_interval_s: float = _AGENTIC_SSE_HEARTBEAT_INTERVAL_S,
) -> AsyncIterator[str]:
    completion_task = asyncio.create_task(completion_factory(), name="agentic-buffered-sse")
    try:
        yield connected_frame
        while not completion_task.done():
            done, _ = await asyncio.wait({completion_task}, timeout=heartbeat_interval_s)
            if not done:
                yield heartbeat_frame
        result = completion_task.result()
        try:
            terminal = render_terminal(result)
        except Exception as error:
            logger.warning("Buffered SSE terminal rendering failed: %s", error, exc_info=True)
            terminal = render_terminal(_internal_error_result("Internal error while rendering agentic response."))
        yield terminal
    finally:
        if not completion_task.done():
            completion_task.cancel()
        await asyncio.gather(completion_task, return_exceptions=True)


class _NonFinalizableExportError(AgentExecutionError):
    """Controlled Session exit without an exportable committed response."""


def _accept_inline_routed_experts(args: Namespace, ir: Any, result: Any) -> None:
    """Decode and merge one full-delivery attempt into the IR lineage."""
    token_count = len(ir.history_train_token_prefix) + len(ir.pending_token_delta)
    routed_experts = _decode_routed_experts(args=args, meta_info=result.meta_info, token_count=token_count)
    if args.use_rollout_routing_replay and result.new_tokens and routed_experts is None:
        raise ValueError("Backend omitted routed experts for newly accepted tokens")
    ir.pending_routed_experts = merge_routed_experts(
        ir.pending_routed_experts,
        routed_experts,
        expected_rows=max(0, token_count - 1),
    )


def _validate_inline_r3_export_shape(
    args: Namespace,
    *,
    expected_shape: tuple[int, ...],
    actual_shape: tuple[int, ...] | None,
) -> None:
    """Allow a zero-row skip marker through non-strict inline R3 exports."""
    if actual_shape == expected_shape:
        return
    if _allows_routing_replay_mismatch(args) and actual_shape is not None and actual_shape[0] == 0:
        return
    raise _NonFinalizableExportError(
        f"R3 export routed-experts shape {actual_shape} does not match expected {expected_shape}"
    )


class SessionPhase(Enum):
    ACTIVE = auto()
    FINALIZING = auto()


class GroupOwnership(Enum):
    PREPARE = auto()
    RUNTIME = auto()


_SessionResultPayload = SessionExportTransport | RuntimeGroupError | RecoverableSessionFailure | None


@dataclass(eq=False)
class _SessionResultCell:
    """Single-publish, single-take terminal cell for one Session."""

    payload: object = _EMPTY

    @property
    def terminal(self) -> bool:
        return self.payload is not _EMPTY

    @property
    def available(self) -> bool:
        return self.payload is not _EMPTY and self.payload is not _DROPPED_TAKEN and self.payload is not _TAKEN

    @property
    def dropped(self) -> bool:
        return self.payload is _DROPPED or self.payload is _DROPPED_TAKEN

    def publish(self, result: _SessionResultPayload) -> None:
        if self.terminal:
            raise RuntimeGroupError("session result already published")
        self.payload = _DROPPED if result is None else result

    def take(self) -> _SessionResultPayload:
        if not self.available:
            raise RuntimeGroupError("session result is not available")
        if self.payload is _DROPPED:
            self.payload = _DROPPED_TAKEN
            return None
        result = cast(_SessionResultPayload, self.payload)
        self.payload = _TAKEN
        return result


@dataclass
class SessionResources:
    """Agent process capabilities owned by one Session cleanup task."""

    process: ManagedAgentProcess
    process_wait: asyncio.Task[Optional[BaseException]]
    watcher_task: asyncio.Task[None]


@dataclass(eq=False)
class ResidentGroup:
    """Shard-local owner of ordered Sessions and their result cells."""

    rollout_mode: str
    group_id: str
    result_cells: Dict[str, _SessionResultCell]
    sessions: list["_SessionRecord"]
    resource_released_session_ids: set[str] = field(default_factory=set)
    requires_resource_release: bool = False
    resource_cleanup_tasks: set[asyncio.Task[None]] = field(default_factory=set)
    ownership: GroupOwnership = GroupOwnership.PREPARE
    change_revision: int = 0
    drop_task: Optional[asyncio.Task[None]] = None
    stop_reason: tuple[str, str, str] | None = None
    drop_committed: bool = False
    replay: ReplayHoldings = field(default_factory=ReplayHoldings)
    pending_session_specs: Dict[str, SessionSpec] = field(default_factory=dict)
    eager_session_generation: bool = False
    leased_rollout_id: int | None = None
    first_ir_seen_session_ids: set[str] = field(default_factory=set)
    closing: bool = False
    eager_failure: RuntimeGroupError | None = None
    eager_controlled_drop: bool = False
    startup_metrics_scope: str | None = None

    @property
    def all_first_ir_arrived(self) -> bool:
        return len(self.first_ir_seen_session_ids) == len(self.result_cells)

    @property
    def first_request_barrier_crossed(self) -> bool:
        if self.eager_session_generation:
            return self.ownership is GroupOwnership.PREPARE and not self.closing and self.all_first_ir_arrived
        return (
            self.ownership is GroupOwnership.PREPARE
            and self.first_error() is None
            and not self.dropped
            and self.all_first_ir_arrived
        )

    @property
    def interrupted(self) -> bool:
        if self.eager_session_generation:
            return False  # This fixed-step lane never grants fully-async close credit.
        if (
            self.ownership is GroupOwnership.PREPARE
            or not self.all_first_ir_arrived
            or self.first_error() is not None
            or self.dropped
        ):
            return False
        unfinished = sum(not cell.terminal for cell in self.result_cells.values())
        return unfinished > 0 and unfinished == sum(session.interrupted for session in self.sessions)

    @property
    def protected(self) -> bool:
        return any(session.protected_until_finalize for session in self.sessions)

    @property
    def terminal(self) -> bool:
        return all(cell.terminal for cell in self.result_cells.values())

    def first_error(self) -> Optional[RuntimeGroupError]:
        if self.eager_failure is not None:
            return self.eager_failure
        for cell in self.result_cells.values():
            if isinstance(cell.payload, RuntimeGroupError):
                return cell.payload
        return None

    @property
    def dropped(self) -> bool:
        return self.drop_committed or any(cell.dropped for cell in self.result_cells.values())


@dataclass(eq=False)
class _SessionRecord:
    """Shard-local owner of one Session's Forest, IR, process, and result."""

    group: ResidentGroup
    session_id: str
    session_sampling_params: Dict[str, Any]
    result_cell: _SessionResultCell
    rollout_id: int = 0
    next_ir_sequence: int = 0
    last_dp_rank: RankHint | None = None
    forest: Optional[SessionForest] = None
    phase: SessionPhase = SessionPhase.ACTIVE
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    live_irs: set[InflightRequest] = field(default_factory=set)
    queued_irs: deque[InflightRequest] = field(default_factory=deque)
    resp_state_hash_by_request_id: Dict[str, str] = field(default_factory=dict)
    resources: Optional[SessionResources] = None
    process_launch_attempted: bool = False
    eager_timeout_active: bool = False
    finish_task: Optional["asyncio.Task[None]"] = None
    cleanup_task: Optional["asyncio.Task[None]"] = None
    cleanup_retry: Optional[asyncio.TimerHandle] = None
    cleanup_retry_delay_s: float = 0.0
    cleanup_initialized: bool = False
    cleanup_observed: bool = False
    cleanup_succeeded: bool = False
    cleanup_failure: tuple[str, str, str] | None = None
    cleanup_native_outcome: dict[str, Any] | None = None
    protection_pending_until_resume: bool = False
    protected_until_finalize: bool = False
    lora_key: Optional[SessionKey] = None
    lora_binding: Optional[VersionIdentity] = None
    lora_bind_task: Optional[asyncio.Task] = None
    observation: SessionObservation | None = None
    previous_observation_cleanup: asyncio.Task[None] | None = None
    first_ir_ready: asyncio.Event = field(default_factory=asyncio.Event)
    replay: ReplayHoldings = field(default_factory=ReplayHoldings)
    trace: SessionTrace = field(default_factory=SessionTrace)
    restart_spec: SessionSpec | None = None
    original_session_id: str | None = None
    retry_count: int = 0
    retrying: bool = False
    process_released: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def result_session_id(self) -> str:
        return self.original_session_id or self.session_id

    @property
    def interrupted(self) -> bool:
        """Report a Session that can be retained across an async boundary."""

        return (
            self.phase is SessionPhase.ACTIVE
            and not self.protected_until_finalize
            and (
                # The agent may be running a tool without a live request.
                not self.live_irs
                or (
                    all(ir.runner_task is None and ir in self.queued_irs for ir in self.live_irs)
                    and any(ir.pending_status == "aborted" and ir.abort_count > 0 for ir in self.live_irs)
                )
            )
        )


@ray.remote(max_concurrency=_AGENTIC_SHARD_MAX_CONCURRENCY)
class AgenticSessionShard:
    """Group-affine owner of every live Session, IR, process, and barrier."""

    def __init__(
        self,
        args: Namespace,
        admission_coordinator: Any,
    ) -> None:
        tracing.set_process_role("agentic_session_shard", group="rollout")
        self.args = args
        self._groups: Dict[str, ResidentGroup] = {}
        self._resource_release_receipts: Dict[str, Tuple[str, ...]] = {}
        # OpenAI ingress index. ResidentGroup.sessions owns each Session's
        # lifecycle; this table resolves a route token to that direct ref.
        self._session_records: Dict[str, _SessionRecord] = {}
        self._closed = False
        self._lora_runtime: Any = None
        self._lora_configuring = False
        self._lora_shard_id = ""
        self._lora_instance_id = uuid4().hex
        self._lora_sequence = 0
        self._lora_live_sequences: set[int] = set()
        self._lora_pending_releases: set[SessionKey] = set()
        self._lora_release_lock = asyncio.Lock()
        self._train_generation_open = False
        self._train_rollout_id = 0
        self._generation_gate_lock = asyncio.Lock()
        self._agent_cleanup_tasks: set[asyncio.Task[None]] = set()
        self._pending_backend_cleanups: dict[str, _SessionRecord] = {}
        self._standalone_eager_scope = False
        self._eager_shutdown = False
        self._eager_gate_lock = asyncio.Lock()
        self._state_revision = 0
        self._state_changed = asyncio.Event()
        self._sglang_request_limiter = admission_coordinator
        self._admission_client = RayAdmissionClient(admission_coordinator) if args.agentic_program_admission else None
        self._permit_cleanup_tasks: set["asyncio.Task[None]"] = set()
        self._trajectory_recorder = ShardTrajectoryRecorder(args)
        self._generation_backend = SGLangBackendAdapter(args)
        self._agent_launcher = ManagedAgentLauncher(
            load_agent_app_spec_from_args(args),
            resolve_chat_api_base_url(),
        )

    async def runtime_node_id(self) -> str:
        """Expose this owner's node once when Runtime borrows its handle."""

        return ray.get_runtime_context().get_node_id()

    @best_effort
    def _record_startup_event(self, session: _SessionRecord, event: str) -> None:
        # Lazy initialization also keeps metrics independent of recorder setup.
        if not hasattr(self, "_first_request_metrics"):
            self._first_request_metrics = FirstRequestMetrics()
        observer = self._first_request_metrics
        if event == "start":
            observer.start(session.session_id, session.group.startup_metrics_scope or session.group.rollout_mode)
        else:
            getattr(observer, event)(session.session_id)

    async def first_request_metrics(self, rollout_mode: str, reset: bool = False) -> dict[str, Any]:
        observer = getattr(self, "_first_request_metrics", None)
        if observer is None:
            observer = FirstRequestMetrics()
        return observer.snapshot(rollout_mode, reset=reset)

    async def read_first_request_metrics(self, scope: str, *, after: dict[str, Any] | None = None) -> dict[str, Any]:
        observer = getattr(self, "_first_request_metrics", None)
        if observer is None:
            self._first_request_metrics = observer = FirstRequestMetrics()
        return observer.read(scope, after)

    async def retire_first_request_metrics(self, scope: str) -> None:
        observer = getattr(self, "_first_request_metrics", None)
        if observer is not None:
            observer.retire(scope)

    async def set_router_address(self, router_ip: str, router_port: int) -> None:
        """Bind the ready managed router before any Session is launched."""
        endpoint = (self.args.sglang_router_ip, self.args.sglang_router_port)
        if endpoint[0] is not None and endpoint != (router_ip, router_port):
            raise RuntimeError("Cannot replace a SessionShard router within its lifecycle")
        self.args.sglang_router_ip, self.args.sglang_router_port = router_ip, router_port

    async def set_lora_runtime(self, runtime: Any, shard_id: str) -> None:
        if self._closed or self._lora_configuring:
            raise RuntimeError("SessionShard is closed or being configured")
        if getattr(self, "_lora_runtime", None) is not None:
            if self._lora_runtime == runtime and self._lora_shard_id == shard_id:
                return
            raise RuntimeError("Cannot replace a SessionShard LoRA runtime")
        if self._groups:
            raise RuntimeError("LoRA runtime must be configured before any Session starts")
        self._lora_configuring = True
        try:
            await runtime.register_shard.remote(
                shard_id, self._lora_instance_id, ray.get_runtime_context().current_actor
            )
            if self._closed:
                await runtime.close_shard.remote(shard_id, self._lora_instance_id)
                raise RuntimeError("SessionShard closed during LoRA configuration")
            self._lora_shard_id = shard_id
            self._lora_runtime = runtime
        except BaseException:
            self._closed = True
            raise
        finally:
            self._lora_configuring = False

    async def _bind_lora_session(self, session: _SessionRecord) -> VersionIdentity:
        if session.lora_bind_task is not None and session.lora_bind_task.done():
            if session.lora_bind_task.cancelled() or session.lora_bind_task.exception() is not None:
                session.lora_bind_task = None
        if session.lora_bind_task is None:

            async def bind() -> VersionIdentity:
                binding = await self._lora_runtime.bind.remote(session.lora_key)
                session.lora_binding = binding
                return binding

            session.lora_bind_task = asyncio.create_task(bind())
        return await asyncio.shield(session.lora_bind_task)

    async def lora_heartbeat(self) -> None:
        """Retry lost release ACKs without losing tombstone ownership."""
        async with self._lora_release_lock:
            if self._lora_runtime is None:
                return
            for key in tuple(self._lora_pending_releases):
                await self._lora_runtime.release.remote(key)
                self._lora_pending_releases.discard(key)
                self._lora_live_sequences.discard(key.sequence)
            # Include Sessions that have not reached their first request yet.
            watermark = min(self._lora_live_sequences, default=self._lora_sequence) - 1
            if watermark >= 0:
                await self._lora_runtime.advance_watermark.remote(
                    self._lora_shard_id, self._lora_instance_id, watermark
                )

    async def _release_lora_session(self, session: _SessionRecord) -> Optional[BaseException]:
        if session.lora_key is None:
            return None
        # Keep the heartbeat retry owner even if cleanup times out while binding.
        self._lora_pending_releases.add(session.lora_key)
        if session.lora_bind_task is not None:
            await asyncio.gather(session.lora_bind_task, return_exceptions=True)
        try:
            await self.lora_heartbeat()
        except Exception as error:
            return error
        return None

    def _notify_state_change(self, group: Optional[ResidentGroup] = None) -> None:
        """Advance the Shard event cursor after owned refs change."""

        self._state_revision += 1
        if group is not None:
            group.change_revision = self._state_revision
            if group.all_first_ir_arrived:
                self._mark_group_timing(group, "group_first_requests_ready_at")
        self._state_changed.set()

    @best_effort
    def _mark_group_timing(self, group: ResidentGroup, event: str) -> None:
        """First-start milestones only; never participate in scheduling."""
        if not self._trajectory_recorder.enabled:
            return
        timestamp = time.time()
        for session in group.sessions:
            if session.forest is not None:
                events = agentic_trace_events(session.forest.static_metadata)
                mark_agentic_event_once(events, event, timestamp)

    def _current_progress(self, known_revision: int) -> SessionShardProgress:
        """Project progress from Groups changed after one cursor."""

        groups = tuple(group for group in self._groups.values() if group.change_revision > known_revision)
        return SessionShardProgress(
            revision=self._state_revision,
            groups=tuple(
                SessionGroupProgress(
                    group_id=group.group_id,
                    ready_for_lease=(
                        group.ownership is GroupOwnership.PREPARE and not group.dropped and group.first_error() is None
                    ),
                    takeable_session_ids=tuple(
                        session_id for session_id, cell in group.result_cells.items() if cell.available
                    ),
                    interrupted=group.interrupted,
                    protected=group.protected,
                    resource_released_session_ids=tuple(sorted(group.resource_released_session_ids)),
                    all_first_ir_arrived=group.all_first_ir_arrived,
                )
                for group in groups
            ),
        )

    async def wait_for_state_change(self, known_revision: int) -> SessionShardProgress:
        """Wait for one Shard change and return a ref-derived view.

        One Runtime observer holds this RPC for each Shard. The number of live
        Groups, Sessions, and IRs therefore does not create more waiting actor
        methods.
        """

        while self._state_revision == known_revision:
            self._state_changed.clear()
            if self._state_revision != known_revision:
                break
            await self._state_changed.wait()
        return self._current_progress(known_revision)

    async def wake_state_change_waiters(self) -> None:
        """Release Runtime observers that are ending their borrowed
        lifecycle."""

        self._notify_state_change()

    async def start_group(
        self,
        rollout_mode: str,
        group_id: str,
        session_specs: Tuple[SessionSpec, ...],
        *,
        start_session_ids: Optional[Tuple[str, ...]] = None,
        standalone_eager_session_generation: bool = False,
        startup_metrics_scope: str | None = None,
    ) -> None:
        """Register every logical member; start only identities with granted
        credits."""

        if getattr(self, "_closed", False) or getattr(self, "_lora_configuring", False):
            raise RuntimeGroupError("SessionShard is not accepting new groups")
        if type(standalone_eager_session_generation) is not bool:
            raise RuntimeGroupError("Eager startup requires an explicit boolean")
        if standalone_eager_session_generation:
            if (
                rollout_mode != "train"
                or len(session_specs) != 16
                or start_session_ids is None
                or not all(spec.require_resource_release for spec in session_specs)
                or not self._train_generation_open
                or self._eager_shutdown
                or any(not group.eager_session_generation for group in self._groups.values())
                or any(
                    getattr(self.args, name, False) for name in ("partial_rollout", "fully_async", "agentic_prelaunch")
                )
            ):
                raise RuntimeGroupError("Eager startup requires the open fixed-step n16 resource-accounted lane")
            self._standalone_eager_scope = True
        elif getattr(self, "_standalone_eager_scope", False):
            raise RuntimeGroupError("Cannot mix ordinary groups into a standalone eager Shard")
        if group_id in self._groups:
            raise RuntimeGroupError(f"group token is already resident: {group_id}")
        all_ids = tuple(spec.session_id for spec in session_specs)
        if start_session_ids is not None:
            if (
                not all(spec.require_resource_release for spec in session_specs)
                or len(set(start_session_ids)) != len(start_session_ids)
                or not set(start_session_ids) <= set(all_ids)
            ):
                raise RuntimeGroupError("Deferred startup requires exact budgeted Session identities")

        result_cells = {session_spec.session_id: _SessionResultCell() for session_spec in session_specs}
        group = ResidentGroup(
            rollout_mode=rollout_mode,
            group_id=group_id,
            result_cells=result_cells,
            sessions=[],
            requires_resource_release=any(spec.require_resource_release for spec in session_specs),
            pending_session_specs={spec.session_id: spec for spec in session_specs},
            eager_session_generation=standalone_eager_session_generation,
            startup_metrics_scope=startup_metrics_scope,
        )
        collect_observations = collect_agentic_observations(self.args)
        for sample_position, session_spec in enumerate(session_specs):
            session_id = session_spec.session_id
            group.sessions.append(
                _SessionRecord(
                    group=group,
                    session_id=session_id,
                    session_sampling_params={},
                    result_cell=result_cells[session_id],
                    trace=SessionTrace(args=self.args, group=group, spec=session_spec),
                    observation=(
                        SessionObservation(
                            stage_id=session_spec.observation_stage_id or f"session:{session_id}:rollout",
                            started_at_utc=session_spec.observation_started_at or utc_now(),
                        )
                        if collect_observations
                        else None
                    ),
                )
            )
        self._groups[group_id] = group
        if getattr(self, "_lora_runtime", None) is not None:
            for session in group.sessions:
                session.lora_key = SessionKey(self._lora_shard_id, self._lora_instance_id, self._lora_sequence)
                self._lora_live_sequences.add(self._lora_sequence)
                self._lora_sequence += 1
        self._session_records.update((session.session_id, session) for session in group.sessions)

        await self.start_group_sessions(group_id, all_ids if start_session_ids is None else start_session_ids)

    async def start_group_sessions(self, group_id: str, session_ids: Tuple[str, ...]) -> bool | None:
        """Idempotently start granted members of an already registered
        Group."""
        group = self._groups.get(group_id)
        if (
            group is None
            or len(set(session_ids)) != len(session_ids)
            or not set(session_ids) <= group.result_cells.keys()
        ):
            raise RuntimeGroupError("Session grant does not belong to this resident Group")
        if (
            group.eager_session_generation
            and (group.dropped or group.eager_controlled_drop)
            and group.first_error() is None
        ):
            return False  # Controlled closure: no new process; caller still owes exact resource receipts.
        if not any(sid in group.pending_session_specs for sid in session_ids):
            return
        if (
            group.ownership not in (GroupOwnership.PREPARE, GroupOwnership.RUNTIME)
            or group.closing
            or group.drop_task is not None
            or group.first_error() is not None
            or group.dropped
            or group.terminal
        ):
            raise RuntimeGroupError("Cannot start a member after Group preparation closed")
        try:
            for session_id in session_ids:
                session_spec = group.pending_session_specs.pop(session_id, None)
                if session_spec is None:
                    continue
                session = self._session_records[session_id]
                sample_position = tuple(group.result_cells).index(session_id)
                session.session_sampling_params = self._session_sampling_params(session_spec, sample_position)
                if group.rollout_mode == "train" and self.args.fully_async and self._lora_runtime is None:
                    session.restart_spec = session_spec
                session.forest = SessionForest.create_empty(
                    session_id=session.session_id,
                    group_index=session_spec.group_index,
                    index=session_spec.index,
                    label=session_spec.label,
                    train_metadata=session_spec.train_metadata,
                    metadata=session_spec.metadata,
                )
                self._start_session(
                    session,
                    SessionInput(
                        session_id=session.session_id,
                        group_id=group_id,
                        rollout_mode=group.rollout_mode,
                        input_payload=session_spec.input_payload,
                    ),
                    require_resource_release=session_spec.require_resource_release,
                )
        except BaseException as error:
            failure = ("session_prepare_failed", "infra", f"{type(error).__name__}: {error}")
            for session in tuple(group.sessions):
                if session.observation is not None:
                    session.observation.failure = failure
            await self.drop_group(group_id)
            raise

    def _session_sampling_params(
        self,
        session_spec: SessionSpec,
        sample_position: int,
    ) -> Dict[str, Any]:
        """Apply sampling precedence before the first OpenAI request."""

        return session_sampling_config(self.args, session_spec.sampling_params, sample_position)

    def _observe_session(self, session: _SessionRecord, stage: str, status: str, **fields: Any) -> None:
        observation = session.observation
        # The replacement may finish before the first attempt's backend drains.
        # Delay only the terminal snapshot so it includes late calls and diagnostics.
        previous = session.previous_observation_cleanup
        is_terminal = fields.get("is_terminal")
        if is_terminal and previous is not None and not previous.done():
            previous.add_done_callback(lambda _: self._observe_session(session, stage, status, **fields))
            return
        if observation is not None:
            self._trajectory_recorder.record_session(
                observation,
                session_id=session.result_session_id,
                group_id=session.group.group_id,
                rollout_mode=session.group.rollout_mode,
                rollout_id=session.rollout_id if session.group.ownership is GroupOwnership.RUNTIME else None,
                stage=stage,
                status=status,
                **fields,
            )
        if is_terminal:
            session.trace.finish(success=session.cleanup_succeeded, observation=observation)

    @staticmethod
    def _accumulate_request_meta(request, *, meta_info: dict[str, Any]) -> None:
        weight_version = meta_info.get("weight_version")
        if weight_version is not None:
            request.pending_weight_version_delta.append(str(weight_version))
        request.pending_prefix_cache_delta["cached_tokens"] += int(meta_info.get("cached_tokens", 0) or 0)
        request.pending_prefix_cache_delta["total_prompt_tokens"] += int(meta_info.get("prompt_tokens", 0) or 0)

    async def lease_group(self, group_id: str, rollout_id: int) -> None:
        """Move one prepared group ref into Runtime and release its IR gate."""

        group = self._groups[group_id]
        if group.eager_session_generation:
            async with self._eager_gate_lock:
                self._raise_group_error(group)
                if group.dropped or group.eager_controlled_drop:
                    return
                if (
                    rollout_id != 0
                    or group.closing
                    or self._eager_shutdown
                    or not self._train_generation_open
                    or group.dropped
                    or group.terminal
                ):
                    raise RuntimeGroupError("Eager lease requires the live fixed rollout 0")
                if group.leased_rollout_id is not None:
                    if group.leased_rollout_id != rollout_id:
                        raise RuntimeGroupError("Eager Group cannot change rollout identity")
                    return
                for session in tuple(group.sessions):
                    async with session.lock:
                        session.rollout_id = rollout_id
                        session.trace.record_step(rollout_id)
                group.leased_rollout_id = rollout_id
                group.ownership = GroupOwnership.RUNTIME
            await self._open_group(group)
            return
        self._raise_group_error(group)
        if group.drop_task is not None or group.dropped:
            return
        # Commit every Session ID and Runtime ownership before a drop can interleave at an await.
        for session in group.sessions:
            session.rollout_id = rollout_id
            session.trace.record_step(rollout_id)
        group.ownership = GroupOwnership.RUNTIME
        self._mark_group_timing(group, "group_runtime_leased_at")
        await self._open_group(group)

    def _group_generation_open(self, group: ResidentGroup) -> bool:
        """Derive gate state from the Runtime-owned rollout mode."""

        if group.eager_session_generation and (group.closing or self._eager_shutdown):
            return False
        return group.rollout_mode != "train" or self._train_generation_open

    async def _close_eager_group(
        self, group: ResidentGroup, error: RuntimeGroupError | None = None, *, controlled: bool = False
    ) -> None:
        """Order permanent closing after any in-flight first timer
        activation."""
        async with self._eager_gate_lock:
            if error is not None and group.eager_failure is None:
                group.eager_failure = error
            group.eager_controlled_drop |= controlled
            group.closing = True
        self._notify_state_change(group)

    async def _activate_eager_session(self, session: "_SessionRecord") -> None:
        """Only a leased member with a real first IR can start active time."""
        group = session.group
        async with self._eager_gate_lock:
            async with session.lock:
                if (
                    self._groups.get(group.group_id) is not group
                    or group.ownership is not GroupOwnership.RUNTIME
                    or group.leased_rollout_id != 0
                    or not self._group_generation_open(group)
                    or session.result_session_id not in group.first_ir_seen_session_ids
                    or session.phase is not SessionPhase.ACTIVE
                    or session.result_cell.terminal
                ):
                    return
                if session.resources is None:
                    raise RuntimeGroupError("Eager member has an IR without its process owner")
                if not session.eager_timeout_active:
                    await session.resources.process.set_timeout_active(True)
                    session.eager_timeout_active = True
                if self._group_generation_open(group) and session.phase is SessionPhase.ACTIVE:
                    self._dispatch_queued_irs_locked(session)

    def _max_context_len(self, group: ResidentGroup) -> Optional[int]:
        return self.args.eval_max_context_len if group.rollout_mode == "eval" else self.args.rollout_max_context_len

    async def _open_group(self, group: ResidentGroup) -> None:
        """Release a prepared group when the resident rollout step is open."""

        self._raise_group_error(group)
        if group.ownership is not GroupOwnership.RUNTIME or group.dropped or group.terminal:
            return
        if group.eager_session_generation:
            for session in tuple(group.sessions):
                await self._activate_eager_session(session)
            self._notify_state_change(group)
            return
        if self._group_generation_open(group):
            self._mark_group_timing(group, "group_generation_open_at")
            for session in tuple(group.sessions):
                if session.result_cell.terminal:
                    continue
                await self._activate_session(session)
        # Scheduling or gating changes the Group's fully-async close credit.
        self._notify_state_change(group)

    async def _activate_session(self, session: _SessionRecord) -> None:
        """Activate one leased member after its first IR, under the step
        gate."""

        async with self._generation_gate_lock:
            async with session.lock:
                group = session.group
                if (
                    session.phase is not SessionPhase.ACTIVE
                    or group.ownership is not GroupOwnership.RUNTIME
                    or group.dropped
                    or group.first_error() is not None
                    or session.result_session_id not in group.first_ir_seen_session_ids
                    or (not self._group_generation_open(group) and not session.protected_until_finalize)
                ):
                    return
                if session.resources is not None:
                    await session.resources.process.set_timeout_active(True)
                self._dispatch_queued_irs_locked(session)

    async def pause_generation(self) -> int:
        """Gate train generation and park requests actually aborted."""

        if getattr(self, "_standalone_eager_scope", False):
            raise RuntimeGroupError("Standalone eager generation requires permanent drop/shutdown, not pause")
        async with self._generation_gate_lock:
            self._train_generation_open = False
            await self._set_runtime_timeouts_active(False)
        await self._interrupt_running_requests()
        self._notify_state_change()
        return self._state_revision

    async def _interrupt_running_requests(self) -> None:
        """Ask selected backend attempts to return their generated prefix."""

        async def abort_owned_request(session: _SessionRecord, request_id: str) -> None:
            try:
                # A pause ACK can precede generation. Keep tracking this RID until the response arrives.
                await finish_before_cancellation(
                    asyncio.wait_for(
                        self._generation_backend.abort_request(request_id, retain_request=True),
                        _BACKEND_CONTROL_TIMEOUT_S,
                    ),
                    f"backend-pause:{request_id}",
                )
            except BaseException as error:
                cancelled = isinstance(error, asyncio.CancelledError) or _is_ray_task_cancelled(error)
                if cancelled and session.phase is SessionPhase.FINALIZING:
                    return
                raise

        runner_tasks: list[asyncio.Task[None]] = []
        backend_aborts: list[tuple[_SessionRecord, str]] = []
        try:
            for group in tuple(self._groups.values()):
                self._raise_group_error(group)
                if (
                    group.rollout_mode != "train"
                    or group.ownership is GroupOwnership.PREPARE
                    or group.dropped
                    or group.terminal
                ):
                    continue
                for session in tuple(group.sessions):
                    if session.result_cell.terminal:
                        continue
                    async with session.lock:
                        if session.phase is not SessionPhase.ACTIVE:
                            continue
                        if session.protected_until_finalize:
                            continue
                        requeued_irs: list[InflightRequest] = []
                        for ir in session.live_irs:
                            runner = ir.runner_task
                            if runner is None:
                                continue
                            if not ir.backend_started:
                                ir.runner_task = None
                                requeued_irs.append(ir)
                                runner.cancel()
                                runner_tasks.append(runner)
                                continue
                            backend_aborts.append((session, _backend_request_id(ir)))
                            runner_tasks.append(runner)
                        session.queued_irs.extendleft(reversed(requeued_irs))
                self._notify_state_change(group)
        finally:
            abort_outcomes = await asyncio.gather(
                *(abort_owned_request(session, request_id) for session, request_id in backend_aborts),
                return_exceptions=True,
            )
            await asyncio.gather(*runner_tasks, return_exceptions=True)
            for outcome in abort_outcomes:
                if isinstance(outcome, BaseException):
                    raise outcome

    async def resume_generation(self, rollout_id: int) -> int:
        """Open the step and release prepared or interrupted Runtime groups."""

        if getattr(self, "_standalone_eager_scope", False):
            if rollout_id != 0 or self._eager_shutdown or not self._train_generation_open:
                raise RuntimeGroupError("Standalone eager generation cannot change step or reopen")
            return self._state_revision  # Idempotent: do not repeat any timer=True.
        async with self._generation_gate_lock:
            if getattr(self, "_closed", False):
                raise RuntimeGroupError("Cannot open a new paused rollout after shutdown")
            # Keep the gate closed until every resident Session carries this step's
            # rollout ID. A concurrent OpenAI request therefore cannot start with
            # the preceding step's ID.
            for group in tuple(self._groups.values()):
                if group.rollout_mode == "train" and group.ownership is GroupOwnership.RUNTIME:
                    for session in tuple(group.sessions):
                        async with session.lock:
                            if session.phase is SessionPhase.ACTIVE:
                                session.rollout_id = rollout_id
                                session.trace.record_step(rollout_id)
                                if session.protection_pending_until_resume:
                                    session.protection_pending_until_resume = False
                                    session.protected_until_finalize = True
                                    for ir in session.live_irs:
                                        ir.kind = RequestKind.PROTECTED

            runtime_groups = tuple(
                group
                for group in self._groups.values()
                if group.rollout_mode == "train" and group.ownership is GroupOwnership.RUNTIME
            )
            self._train_rollout_id = rollout_id
            self._train_generation_open = True
        for group in runtime_groups:
            await self._open_group(group)
        self._notify_state_change()
        return self._state_revision

    async def _set_runtime_timeouts_active(self, active: bool) -> None:
        """Set timeout activity for every Runtime-owned group."""

        await asyncio.gather(
            *(
                self._set_group_timeout_active(group, active)
                for group in self._groups.values()
                if group.rollout_mode == "train" and group.ownership is GroupOwnership.RUNTIME
            )
        )

    @staticmethod
    async def _set_group_timeout_active(group: ResidentGroup, active: bool) -> None:
        """Set timeout activity through direct process capabilities."""

        await asyncio.gather(
            *(
                session.resources.process.set_timeout_active(active)
                for session in group.sessions
                if session.phase is SessionPhase.ACTIVE
                and session.resources is not None
                and not session.result_cell.terminal
                and session.result_session_id in group.first_ir_seen_session_ids
                and (active or not session.protected_until_finalize)
            )
        )

    async def take_session_results(
        self,
        group_id: str,
        session_ids: Tuple[str, ...],
    ) -> Tuple[_SessionResultPayload, ...]:
        """Move announced Session payloads out in one group RPC.

        The event stream carries lightweight Session tokens. Batching their
        direct returns avoids both per-Session Ray calls and nested ``ray.put``
        ObjectRefs while each actor-local cell releases its heavy payload.
        """

        group = self._groups[group_id]
        if group.drop_task is not None and group.replay:
            raise RuntimeGroupError(f"cannot take results from a group being discarded: {group_id}")
        return tuple(group.result_cells[session_id].take() for session_id in session_ids)

    async def release_group(self, group_id: str) -> Tuple[str, ...]:
        """Retire a terminal Group, confirming optional external credits
        independently of its already-published exports."""

        group = self._groups.get(group_id)
        if group is None:
            return self._resource_release_receipts.get(group_id, ())
        if group.drop_task is not None and group.replay:
            raise RuntimeGroupError(f"cannot release a group being discarded: {group_id}")
        self._raise_group_error(group)
        if not group.terminal:
            raise RuntimeGroupError(f"cannot release unfinished group: {group_id}")
        receipt = await self._collect_resource_release(group)
        self._groups.pop(group_id, None)
        self._notify_state_change()
        return receipt

    async def _collect_resource_release(self, group: ResidentGroup) -> Tuple[str, ...]:
        """Keep unconfirmed physical owners visible even after logical Sessions
        have retired."""

        if not group.requires_resource_release:
            return ()
        if group.resource_cleanup_tasks:
            await asyncio.wait(tuple(group.resource_cleanup_tasks), timeout=_RESOURCE_CLEANUP_TIMEOUT_S)
        missing = group.result_cells.keys() - group.resource_released_session_ids
        # A join may outlive the cleanup task that started it. Recheck all
        # owners after waiting, giving an independent hard failure priority.
        pending = 0
        for task in group.resource_cleanup_tasks:
            if not task.done():
                pending += 1
            elif not task.cancelled() and (error := task.exception()) is not None:
                raise error
        if pending:
            raise UnconfirmedSessionResources(
                f"Unconfirmed task resources for {group.group_id}: {len(missing)} Session(s), "
                f"{pending} cleanup task(s) pending"
            )
        if missing:
            raise MissingSessionResourceReceipt(
                f"Cleanup ended without release receipts for {group.group_id}: {sorted(missing)}"
            )
        receipt = tuple(sorted(group.resource_released_session_ids))
        self._resource_release_receipts[group.group_id] = receipt
        return receipt

    async def drop_group(self, group_id: str, *, reason: tuple[str, str, str] | None = None) -> Tuple[str, ...]:
        """Discard one group through an idempotent cleanup path."""

        group = self._groups.get(group_id)
        if group is None:
            # Replay a committed cleanup receipt after a lost RPC response.
            return self._resource_release_receipts.get(group_id, ())
        if group.eager_session_generation:
            await self._close_eager_group(group)
        task = group.drop_task
        if task is None or (task.done() and (task.cancelled() or task.exception() is not None)):
            group.stop_reason = reason
            task = asyncio.create_task(
                self._drop_group(group),
                name=f"drop-group:{group.group_id}",
            )
            group.drop_task = task
        await finish_before_cancellation(
            task,
            f"drop-group:{group.group_id}",
        )
        return tuple(sorted(group.resource_released_session_ids))

    async def forget_resource_receipt(self, group_id: str) -> None:
        """Runtime acknowledges the drop receipt after retiring its physical
        debit."""
        self._resource_release_receipts.pop(group_id, None)

    async def chat(
        self,
        *,
        session_id: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        chat_template_kwargs: dict[str, Any],
        max_completion_tokens: Optional[int],
        stop: Optional[list[str] | str],
        seed: Optional[int],
        logprobs: bool = False,
        reasoning: tuple[bool, str | None] | None = None,
        trace_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Resolve one HTTP route token to the actor-local Session ref."""

        request_id = None
        try:
            session = self._session_records.get(session_id)
            if session is None:
                raise _session_discarded_error(session_id)
            if session.phase is SessionPhase.ACTIVE:
                if trace_headers:
                    session.trace.record_chat_trace_id(trace_headers)
                request_id = f"req_{session.session_id}_{session.next_ir_sequence}"
                session.next_ir_sequence += 1
                if session.observation is not None:
                    session.observation.begin_call(request_id)
            return await self._chat(
                session=session,
                trace_headers=trace_headers,
                request_id=request_id,
                messages=messages,
                tools=tools,
                chat_template_kwargs=chat_template_kwargs,
                max_completion_tokens=max_completion_tokens,
                stop=stop,
                seed=seed,
                logprobs=logprobs,
                reasoning=reasoning,
            )
        except asyncio.CancelledError:
            # A disconnected caller does not cancel a shielded live IR. Only
            # requests that never reached the scheduler ended at this boundary.
            if session is not None and session.observation is not None and request_id is not None:
                if not any(ir.request_id == request_id for ir in session.live_irs):
                    session.observation.finish_call(request_id, "cancelled", reason_code="request_cancelled")
            raise
        except AgenticChatRequestError as error:
            if session is not None and session.phase is SessionPhase.ACTIVE:
                self._observe_session(
                    session,
                    "request",
                    "failed",
                    request_id=request_id,
                    reason_code="request_rejected",
                    category="execution",
                    reason=str(error),
                )
            return _error_from_exception(error)
        except Exception as error:
            if session is not None and session.phase is SessionPhase.ACTIVE:
                self._observe_session(
                    session,
                    "request",
                    "failed",
                    request_id=request_id,
                    reason_code="request_prepare_failed",
                    category="execution",
                    reason=f"{type(error).__name__}: {error}",
                )
            raise

    async def mark_chat_service_response_ready(
        self,
        *,
        session_id: str,
        request_id: str,
        remote_return_at: float,
        response_ready_at: float,
        http_return_at: float,
    ) -> bool:
        """Complete the HTTP-return trace on its response node."""

        session = self._session_records.get(session_id)
        if session is None:
            return False
        async with session.lock:
            forest = session.forest
            state_hash = session.resp_state_hash_by_request_id.get(request_id)
            if forest is None or state_hash is None:
                return False
            response_node = forest.nodes_by_hash.get(state_hash)
            if response_node is None:
                return False
            events = agentic_trace_events(response_node.export_metadata_patch)
            mark_agentic_event_once(events, "chat_service_remote_return_at", remote_return_at)
            mark_agentic_event_once(events, "chat_service_response_ready_at", response_ready_at)
            mark_agentic_event_once(events, "chat_service_http_return_at", http_return_at)
            return True

    async def shutdown(self) -> None:
        """Shut down the Shard through normal group cleanup."""

        await finish_before_cancellation(self._shutdown(), "session-shard-shutdown")

    async def trim_memory(self) -> Dict[str, Any]:
        """Run allocator maintenance outside Session control flow."""

        active_sessions = sum(len(group.sessions) for group in self._groups.values())
        active_requests = sum(len(session.live_irs) for group in self._groups.values() for session in group.sessions)
        try:
            trimmed = int(ctypes.CDLL("libc.so.6").malloc_trim(0))
        except Exception as error:
            return {
                "ok": False,
                "error": str(error)[:500],
                "active_sessions": active_sessions,
                "active_requests": active_requests,
            }
        return {
            "ok": True,
            "trimmed": trimmed,
            "active_sessions": active_sessions,
            "active_requests": active_requests,
        }

    async def health(self) -> dict[str, Any]:
        """Project liveness from the Shard's current Session refs."""

        sessions = tuple(self._session_records.values())
        return {
            "ok": True,
            "active_sessions": len(sessions),
            "active_requests": sum(len(session.live_irs) for session in sessions),
            "forest_nodes": sum(
                len(session.forest.nodes_by_hash) for session in sessions if session.forest is not None
            ),
            "ir_queue": {"queued": sum(len(session.queued_irs) for session in sessions)},
        }

    async def debug_state(self) -> dict[str, Any]:
        """Project actor-local refs into a debug dictionary."""

        groups = tuple(self._group_debug_state(group) for group in self._groups.values())
        session_ids = tuple(self._session_records)
        return {
            "train_generation_open": self._train_generation_open,
            "groups": groups,
            "group_ids": tuple(group["group_id"] for group in groups),
            "group_count": len(groups),
            "session_ids": session_ids,
            "session_count": len(session_ids),
            "retained_request_count": sum(group["retained_request_count"] for group in groups),
            "backend_request_count": sum(group["backend_request_count"] for group in groups),
            "live_process_count": sum(group["live_process_count"] for group in groups),
            "interrupted_group_ids": tuple(group["group_id"] for group in groups if group["interrupted"]),
            "permit_cleanup_task_count": len(self._permit_cleanup_tasks),
        }

    def _group_debug_state(self, group: ResidentGroup) -> dict[str, Any]:
        """Project one group from owned refs."""

        sessions = tuple(group.sessions)
        return {
            "rollout_mode": group.rollout_mode,
            "group_id": group.group_id,
            "generation_open": self._group_generation_open(group),
            "ownership": group.ownership,
            "live_session_count": len(sessions),
            "published_session_result_count": sum(cell.terminal for cell in group.result_cells.values()),
            "retained_request_count": sum(len(session.live_irs) for session in sessions),
            "backend_request_count": sum(ir.backend_started for session in sessions for ir in session.live_irs),
            "live_process_count": sum(session.resources is not None for session in sessions),
            "interrupted_session_count": sum(session.interrupted for session in sessions),
            "ready_for_lease": (
                group.ownership is GroupOwnership.PREPARE and not group.dropped and group.first_error() is None
            ),
            "interrupted": group.interrupted,
            "terminal": group.terminal,
        }

    async def _shutdown(self) -> None:
        """Drop resident groups, then release the Shard-owned backend."""

        task = getattr(self, "_shutdown_task", None)
        if task is None or (task.done() and (task.cancelled() or task.exception() is not None)):
            task = asyncio.create_task(self._shutdown_once())
            self._shutdown_task = task
        await asyncio.shield(task)

    async def _shutdown_once(self) -> None:
        self._closed = True
        self._train_generation_open = False
        if getattr(self, "_standalone_eager_scope", False):
            async with self._eager_gate_lock:
                self._eager_shutdown = True
                for group in self._groups.values():
                    group.closing = True
        group_drops = {
            asyncio.create_task(
                self.drop_group(group.group_id, reason=("shutdown", "selection", "shard shut down")),
                name=f"shutdown-group:{group.group_id}",
            )
            for group in tuple(self._groups.values())
        }
        for task in group_drops:
            self._agent_cleanup_tasks.add(task)
            task.add_done_callback(self._agent_cleanup_done)
        if group_drops:
            # Group replay/resource waits share this window instead of adding
            # one independent timeout per Group ahead of recorder finalization.
            _, pending_groups = await asyncio.wait(group_drops, timeout=_RESOURCE_CLEANUP_TIMEOUT_S)
            if pending_groups:
                logger.warning("Shard shutdown left %s Group cleanups pending", len(pending_groups))
        for session in tuple(self._pending_backend_cleanups.values()):
            self._schedule_agent_cleanup(session)
        tasks = self._agent_cleanup_tasks | self._permit_cleanup_tasks
        if tasks:
            done, pending = await asyncio.wait(tasks, timeout=_SHUTDOWN_CLEANUP_GRACE_S)
            for task in done:
                if not task.cancelled() and (error := task.exception()) is not None:
                    logger.warning("Shard cleanup failed during shutdown: %s", error)
            for task in pending:
                task.cancel()
            if pending:
                logger.warning("Shard shutdown leaving %s unfinished cleanup tasks", len(pending))
                # Session cleanup finally publishes its terminal observation.
                await asyncio.sleep(0)
        unconfirmed_cleanup = bool(self._pending_backend_cleanups or self._groups)

        async def close_native_replay() -> None:
            recorder = getattr(self._generation_backend, "_native_replay", None)
            if recorder is not None:
                await asyncio.to_thread(recorder.close)

        async def close_lora_shard() -> None:
            if getattr(self, "_lora_runtime", None) is not None:
                await self._lora_runtime.close_shard.remote(self._lora_shard_id, self._lora_instance_id)
                self._lora_pending_releases.clear()
                self._lora_live_sequences.clear()
                self._lora_runtime = None

        operations = {
            asyncio.create_task(self._trajectory_recorder.aclose(), name="trajectory-recorder-close"),
        }
        if unconfirmed_cleanup:
            # Finalize diagnostics without closing the transport or releasing a
            # version whose request cleanup has not been acknowledged.
            operations.add(asyncio.create_task(close_native_replay(), name="native-replay-close"))
        else:
            operations.update(
                {
                    asyncio.create_task(self._generation_backend.shutdown(), name="agent-backend-shutdown"),
                    asyncio.create_task(close_lora_shard(), name="lora-shard-close"),
                }
            )
        for task in operations:
            self._agent_cleanup_tasks.add(task)
            task.add_done_callback(self._agent_cleanup_done)
        _, pending = await asyncio.wait(operations, timeout=_SHUTDOWN_CLEANUP_GRACE_S)
        for task in pending:
            task.cancel()
        if pending:
            logger.warning("Shard final cleanup did not finish within its shutdown grace")
        # The fleet calls ray.kill after shutdown, which skips the SDK's atexit flush.
        await asyncio.to_thread(tracing.flush)
        if unconfirmed_cleanup:
            raise RuntimeGroupError("Backend cleanup is unconfirmed; retain request and version ownership")

    def _resolve_chat_template_kwargs(
        self,
        forest: SessionForest,
        request_kwargs: dict[str, Any],
        tools: list[dict[str, Any]],
        reasoning: tuple[bool, str | None] | None = None,
    ) -> dict[str, Any]:
        backend = self._generation_backend
        defaults = backend.compiler.apply_chat_template_kwargs
        sample_kwargs = forest.static_metadata.get("apply_chat_template_kwargs")
        if isinstance(sample_kwargs, dict) and not any(request_kwargs.get(key) is not None for key in THINKING_KEYS):
            # An agent owns its request template and tools. Inherit only the sample's
            # thinking intent and resolve its spelling against the template actually used.
            request_kwargs = {**request_kwargs, **{k: sample_kwargs[k] for k in THINKING_KEYS if k in sample_kwargs}}
        if reasoning is not None and self.args.agentic_reasoning_parser:
            from sglang.srt.parser import reasoning_parser

            if hasattr(reasoning_parser, "reasoning_template_kwargs"):
                enabled, effort = reasoning
                # Protocol intent replaces all prior switches. Let the parser choose the
                # native setting, including models controlled by reasoning_effort alone.
                options = merge_chat_template_kwargs(defaults, request_kwargs)
                options = {k: v for k, v in options.items() if k not in THINKING_KEYS}
                try:
                    request_kwargs = reasoning_parser.reasoning_template_kwargs(
                        self.args.agentic_reasoning_parser,
                        tokenizer=backend.tokenizer,
                        chat_template_kwargs=options,
                        enabled=enabled,
                        reasoning_effort=effort,
                        tools=tools,
                    )
                except ValueError as error:
                    raise AgenticChatRequestError(
                        str(error), param="reasoning.effort" if effort else "thinking"
                    ) from error
                # All ordinary settings already went through the protocol translator.
                # Keep only the enum spelling hint for templates with opaque native modes.
                defaults = (
                    {"thinking_mode": defaults["thinking_mode"]}
                    if "thinking_mode" in defaults and any(key in request_kwargs for key in THINKING_KEYS)
                    else {}
                )
        return normalize_template_kwargs(
            merge_chat_template_kwargs(defaults, request_kwargs, tokenizer=backend.tokenizer, tools=tools)
        )

    async def _chat(
        self,
        *,
        session: _SessionRecord,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        chat_template_kwargs: dict[str, Any],
        max_completion_tokens: Optional[int],
        stop: Optional[list[str] | str],
        seed: Optional[int],
        logprobs: bool,
        request_id: str | None = None,
        reasoning: tuple[bool, str | None] | None = None,
        trace_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Commit one full OpenAI request to the Forest before scheduling
        it."""

        chat_request_arrive_at = time.time()
        wall_started_at = time.monotonic()
        group = session.group
        async with session.lock:
            chat_lock_acquired_at = time.time()
            if session.phase is not SessionPhase.ACTIVE:
                raise _session_discarded_error(session.session_id)
            forest = cast(SessionForest, session.forest)
            try:
                chat_template_kwargs = self._resolve_chat_template_kwargs(
                    forest, chat_template_kwargs, tools, reasoning
                )
            except ValueError as error:
                raise AgenticChatRequestError(str(error), param="chat_template_kwargs") from error
            sampling_params = copy.deepcopy(session.session_sampling_params)
            if max_completion_tokens is not None:
                sampling_params["max_new_tokens"] = int(max_completion_tokens)
            if stop is not None:
                sampling_params["stop"] = stop
            if seed is not None:
                sampling_params["sampling_seed"] = int(seed)
            parent, observation = self._match_parent_state(
                forest=forest,
                messages=messages,
                tools=tools,
                chat_template_kwargs=chat_template_kwargs,
            )
            generation_parent, compiler_timing = await self._append_observation(
                session=session,
                forest=forest,
                parent=parent,
                messages_delta=observation,
                tools=tools,
                chat_template_kwargs=chat_template_kwargs,
            )
            if session.observation is not None and request_id is not None:
                session.observation.calls[request_id]["parent_state_hash"] = generation_parent.state_hash
            kind = forest.resolve_request_kind(
                abort_count=generation_parent.abort_count,
                protected_abort_count_threshold=(
                    self.args.partial_rollout_max_aborted_count if self.args.partial_rollout else None
                ),
            )
            if session.protected_until_finalize:
                kind = RequestKind.PROTECTED
            prefix = forest.build_execution_prefix(generation_parent.state_hash)
            max_context_len = self._max_context_len(group)
            if max_context_len is not None:
                prompt_tokens = len(prefix.train_token_prefix)
                context_budget = int(max_context_len) - prompt_tokens
                if context_budget <= 0:
                    raise _context_length_error(
                        max_context_len=int(max_context_len),
                        prompt_tokens=prompt_tokens,
                    )
                if int(sampling_params["max_new_tokens"]) > context_budget:
                    sampling_params["max_new_tokens"] = context_budget
            if request_id is None:
                request_id = f"req_{session.session_id}_{session.next_ir_sequence}"
                session.next_ir_sequence += 1
            if session.observation is not None:
                session.observation.begin_call(request_id)
                session.observation.calls[request_id]["parent_state_hash"] = generation_parent.state_hash
            waiter = asyncio.get_running_loop().create_future()
            ir = InflightRequest(
                request_id=request_id,
                trace_headers=trace_headers,
                parent_state_hash=generation_parent.state_hash,
                rollout_id=session.rollout_id,
                kind=kind,
                abort_count=generation_parent.abort_count,
                waiter=waiter,
                wall_started_at=wall_started_at,
                sampling_params=sampling_params,
                logprobs=logprobs,
                history_train_token_prefix=prefix.train_token_prefix,
                history_rollout_token_prefix=prefix.rollout_token_prefix,
                history_backend_image_data=prefix.backend_image_data,
                history_backend_audio_data=prefix.backend_audio_data,
                history_backend_video_data=prefix.backend_video_data,
                pending_routed_experts=prefix.route_spans,
            )
            profile = agentic_trace_events(ir.pending_export_metadata_patch)
            profile.update(copy.deepcopy(compiler_timing))
            mark_agentic_event(profile, "chat_request_arrive_at", chat_request_arrive_at)
            mark_agentic_event(profile, "chat_lock_acquired_at", chat_lock_acquired_at)
            mark_agentic_event(profile, "ir_created_at")
            session.live_irs.add(ir)
            session.queued_irs.append(ir)
            group.first_ir_seen_session_ids.add(session.result_session_id)
            session.first_ir_ready.set()
            self._record_startup_event(session, "arrive")
            if session.observation is not None:
                self._observe_session(
                    session,
                    "request",
                    "running",
                    request_id=request_id,
                    sampling_config=copy.deepcopy(sampling_params),
                )
        if not group.eager_session_generation:
            await self._activate_session(session)
        self._notify_state_change(group)
        if group.eager_session_generation:
            await finish_before_cancellation(
                self._activate_eager_session(session), f"eager-activate:{session.session_id}"
            )
        try:
            return await asyncio.shield(ir.waiter)
        except AgenticChatRequestError as error:
            return _error_from_exception(error)
        except Exception:
            return _internal_error_result("Internal error while handling agentic chat request.")

    @staticmethod
    def _match_parent_state(
        *,
        forest: SessionForest,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        chat_template_kwargs: dict[str, Any],
    ) -> tuple[MsgNode, list[dict[str, Any]]]:
        for prefix_length in range(len(messages), 0, -1):
            prefix_hash = _messages_tools_template_state_hash(
                messages[:prefix_length],
                tools,
                chat_template_kwargs,
            )
            parent = forest.nodes_by_hash.get(prefix_hash)
            if parent is not None:
                # Observations already end with an open assistant generation prompt.
                # Reuse them only for an exact retry; appending messages would add
                # a second assistant header instead of completing the first one.
                if parent.kind == "obs" and prefix_length < len(messages):
                    continue
                return parent, messages[prefix_length:]
        root_state_hash = forest.root_state_hash
        assert root_state_hash is not None
        return forest.nodes_by_hash[root_state_hash], messages

    async def _append_observation(
        self,
        *,
        session: _SessionRecord,
        forest: SessionForest,
        parent: MsgNode,
        messages_delta: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        chat_template_kwargs: dict[str, Any],
    ) -> tuple[MsgNode, dict[str, float]]:
        if not messages_delta:
            return parent, {}
        if parent.state_hash == forest.root_state_hash:
            encoded = await self._generation_backend.compiler.encode_messages(
                messages_delta,
                tools=tools,
                chat_template_kwargs=chat_template_kwargs,
                multimodal_inputs=_multimodal_inputs_from_messages(messages_delta),
            )
            abort_count = 0
            node_tools = tools
            node_chat_template_kwargs = chat_template_kwargs
        else:
            subtree_root = forest.subtree_root_node(parent.state_hash)
            assert subtree_root is not None
            if tools != subtree_root.tools:
                raise RuntimeGroupError(f"tools changed inside session subtree: {session.session_id}")
            if chat_template_kwargs != subtree_root.chat_template_kwargs:
                raise RuntimeGroupError(f"chat template changed inside session subtree: {session.session_id}")
            encoded = await self._generation_backend.compiler.encode_observation_delta(
                messages_delta,
                tools=tools,
                chat_template_kwargs=chat_template_kwargs,
                multimodal_inputs=_multimodal_inputs_from_messages(messages_delta),
                previous_message=parent.messages_delta[-1] if parent.messages_delta else None,
                previous_token=parent.rollout_token_delta[-1] if parent.rollout_token_delta else None,
            )
            abort_count = parent.abort_count
            node_tools = None
            node_chat_template_kwargs = None
        self._raise_if_observation_exceeds_context(
            session=session,
            forest=forest,
            parent=parent,
            observation_train_tokens=encoded.train_prompt_ids,
        )
        node = forest.append_obs(
            parent_state_hash=parent.state_hash,
            rollout_id=session.rollout_id,
            abort_count=abort_count,
            messages_delta=messages_delta,
            train_token_delta=encoded.train_prompt_ids,
            rollout_token_delta=encoded.backend_prompt_ids,
            generation_prompt=encoded.generation_prompt,
            multimodal_train_inputs_delta=encoded.multimodal_train_inputs,
            backend_image_data_delta=encoded.backend_image_data,
            backend_audio_data_delta=encoded.backend_audio_data,
            backend_video_data_delta=encoded.backend_video_data,
            tools=node_tools,
            chat_template_kwargs=node_chat_template_kwargs,
        )
        return node, dict(encoded.timing)

    def _raise_if_observation_exceeds_context(
        self,
        *,
        session: _SessionRecord,
        forest: SessionForest,
        parent: MsgNode,
        observation_train_tokens: list[int],
    ) -> None:
        max_context_len = self._max_context_len(session.group)
        if max_context_len is None:
            return
        prompt_tokens = forest.train_token_count(parent.state_hash) + len(observation_train_tokens)
        if prompt_tokens >= int(max_context_len):
            raise _context_length_error(
                max_context_len=int(max_context_len),
                prompt_tokens=prompt_tokens,
            )

    def _start_session(
        self, session: _SessionRecord, session_input: SessionInput, *, require_resource_release: bool = False
    ) -> None:
        """Attach a record-owned process to one Session."""

        session.trace.start()
        session.trace.record_config(
            input_payload=session_input.input_payload,
            sampling_params=session.session_sampling_params,
        )
        if session.group.eager_session_generation or session.group.ownership is GroupOwnership.RUNTIME:
            session.trace.record_step(session.rollout_id)
        process = (
            self._agent_launcher.start_agent(session_input, require_resource_release=True)
            if require_resource_release
            else self._agent_launcher.start_agent(session_input)
        )
        session.process_launch_attempted = True
        process_wait = asyncio.create_task(
            _wait_process(process),
            name=f"agent-process-wait:{session.session_id}",
        )
        watcher_task = asyncio.create_task(
            self._watch_agent_process(session, process_wait),
            name=f"agent-process-watch:{session.session_id}",
        )
        session.resources = SessionResources(
            process=process,
            process_wait=process_wait,
            watcher_task=watcher_task,
        )
        self._record_startup_event(session, "start")
        if session.observation is not None:
            log_path = self._trajectory_recorder.session_log_path(session.session_id)
            if log_path is not None:
                process.configure_observability(log_path)

    @staticmethod
    def _raise_group_error(group: ResidentGroup) -> None:
        """Surface Session export errors at each group control edge."""

        error = group.first_error()
        if error is not None:
            raise error

    def _dispatch_queued_irs_locked(self, session: _SessionRecord) -> None:
        """Dispatch every queued IR allowed by the Session gate.

        Drain the Session's queued IRs by traversing direct refs. A runner task
        records dispatch; backend execution begins later at the generation
        boundary.
        """

        if session.phase is not SessionPhase.ACTIVE:
            return
        group = session.group
        if group.ownership is not GroupOwnership.RUNTIME or group.dropped or group.first_error() is not None:
            return
        if group.eager_session_generation and not session.eager_timeout_active:
            return
        if not self._group_generation_open(group) and not session.protected_until_finalize:
            return
        while session.queued_irs:
            ir = session.queued_irs.popleft()
            remaining_tokens = int(ir.sampling_params["max_new_tokens"]) - len(ir.pending_token_delta)
            if remaining_tokens == 0:
                # Commit an interrupted response that already used its budget.
                try:
                    payload = self._context_exhausted_response_locked(session, ir)
                except Exception as error:
                    self._fail_ir_locked(session, ir, error)
                    continue
                self._observe_session(
                    session,
                    "request",
                    "failed" if "error" in payload else "completed",
                    request_id=ir.request_id,
                    reason_code="completion_budget_exhausted",
                    category="execution",
                )
                session.live_irs.remove(ir)
                ir.waiter.set_result(payload)
                continue
            ir.rollout_id = session.rollout_id
            ir.backend_started = False
            profile = agentic_trace_events(ir.pending_export_metadata_patch)
            mark_agentic_event(profile, "ir_activated_at")
            mark_agentic_event(profile, "generation_queue_enter_at")
            ir.runner_task = asyncio.create_task(
                self._run_ir(session, ir),
                name=f"chat:{session.session_id}:{ir.request_id}",
            )

    def _fail_ir_locked(
        self,
        session: _SessionRecord,
        ir: InflightRequest,
        error: Exception,
    ) -> None:
        """Release one failed IR, wake its caller, and continue sibling IRs."""

        logger.error(
            "Agentic request failed session_id=%s request_id=%s", session.session_id, ir.request_id, exc_info=error
        )
        self._observe_session(
            session,
            "request",
            "failed",
            request_id=ir.request_id,
            reason_code="request_failed",
            category="execution",
            reason=f"{type(error).__name__}: {error}",
        )
        session.live_irs.remove(ir)
        ir.runner_task = None
        ir.waiter.set_exception(error)
        self._dispatch_queued_irs_locked(session)

    async def _cancel_sglang_request_permit(self, permit_id: str) -> None:
        try:
            await finish_before_cancellation(
                self._sglang_request_limiter.cancel_request_permit.remote(permit_id),
                "sglang-permit-cancel",
            )
        except Exception as error:
            raise RuntimeGroupError(f"SGLang permit cancellation failed: {type(error).__name__}: {error}") from error

    async def _release_sglang_request_permit(self, permit_id: str) -> None:
        # Ray can cancel a remote release despite asyncio.shield. Release is
        # idempotent by permit_id, so retry with a fresh ObjectRef, not the cancelled one.
        for attempt in range(3):
            try:
                await self._sglang_request_limiter.release_request_permit.remote(permit_id)
                return
            except Exception as error:
                if not _is_ray_task_cancelled(error) or attempt == 2:
                    raise RuntimeGroupError(
                        f"SGLang permit release failed: {type(error).__name__}: {error}"
                    ) from error

    async def _release_sglang_request_permit_after_cancel(self, acquire_ref: Any, permit_id: str) -> None:
        """Release a remote permit acquired after runner cancellation."""

        try:
            acquired = await acquire_ref
        except Exception as error:
            if _is_ray_task_cancelled(error):
                return
            await self._cancel_sglang_request_permit(permit_id)
            raise RuntimeGroupError(f"SGLang permit acquire failed: {type(error).__name__}: {error}") from error
        if acquired:
            await finish_before_cancellation(
                self._release_sglang_request_permit(permit_id),
                "sglang-permit-release-after-cancel",
            )

    def _discard_successful_permit_cleanup(self, task: "asyncio.Task[None]") -> None:
        """Release successful compensation refs; retain failures."""

        if not task.cancelled() and task.exception() is None:
            self._permit_cleanup_tasks.discard(task)

    @asynccontextmanager
    async def _admission_lease(self, session: _SessionRecord, ir: InflightRequest):
        """Hold one execution-token lease for the current backend attempt."""

        lease_id = None
        admission_client = self._admission_client
        scope_allowed = self.args.agentic_admission_scope == "all" or session.group.rollout_mode == "train"
        if admission_client is not None and scope_allowed:
            remaining_tokens = int(ir.sampling_params["max_new_tokens"]) - len(ir.pending_token_delta)
            prompt_tokens = len(ir.history_train_token_prefix) + len(ir.pending_token_delta)
            expected_decode_cap = self.args.agentic_admission_expected_decode_cap
            if expected_decode_cap is not None:
                remaining_tokens = min(remaining_tokens, int(expected_decode_cap))
            ticket_id = _backend_request_id(ir)
            decision = await admission_client.acquire(
                {
                    "ticket_id": ticket_id,
                    "reservation_tokens": compute_reservation_tokens(
                        prompt_tokens=prompt_tokens,
                        remaining_completion_tokens=remaining_tokens,
                    ),
                    "protected": ir.kind is RequestKind.PROTECTED or session.protected_until_finalize,
                }
            )
            lease_id = decision.get("lease_id")
        try:
            yield
        finally:
            if lease_id is not None and admission_client is not None:
                await finish_before_cancellation(
                    admission_client.release(lease_id),
                    "agentic-admission-lease-release",
                )

    @asynccontextmanager
    async def _sglang_request_permit(self, hint: RankHint | None = None):
        """Hold one fleet request permit around backend execution."""

        for attempt in range(2):
            permit_id = uuid4().hex
            acquire = self._sglang_request_limiter.acquire_request_permit.remote
            acquire_ref = acquire(permit_id) if hint is None else acquire(permit_id, hint)
            try:
                acquired = await asyncio.shield(acquire_ref)
                break
            except asyncio.CancelledError:
                cleanup_task = asyncio.create_task(
                    self._release_sglang_request_permit_after_cancel(acquire_ref, permit_id),
                    name="sglang-permit-cancel",
                )
                self._permit_cleanup_tasks.add(cleanup_task)
                cleanup_task.add_done_callback(self._discard_successful_permit_cleanup)
                raise
            except Exception as error:
                if _is_ray_task_cancelled(error):
                    raise asyncio.CancelledError() from error
                await self._cancel_sglang_request_permit(permit_id)
                # A lost RPC reply may hide an active permit. Only retry after
                # confirmed cancellation, with a fresh ID for the new attempt.
                if attempt == 0 and isinstance(error, ray.exceptions.ActorUnavailableError):
                    logger.warning("Retrying SGLang permit after transient coordinator failure: %s", error)
                    continue
                raise RuntimeGroupError(f"SGLang permit acquire failed: {type(error).__name__}: {error}") from error
        if not acquired:
            raise asyncio.CancelledError()
        try:
            yield
        finally:
            await finish_before_cancellation(
                self._release_sglang_request_permit(permit_id),
                "sglang-permit-release",
            )

    async def _abort_backend_ir(self, ir: InflightRequest) -> None:
        """Keep one abort owner until the original backend attempt
        acknowledges."""

        if not ir.backend_started:
            return
        request_id = _backend_request_id(ir)
        task = ir.backend_abort_task
        if task is None or (task.done() and (task.cancelled() or task.exception() is not None)):

            async def abort() -> None:
                await asyncio.wait_for(
                    self._generation_backend.abort_request(request_id), timeout=_BACKEND_CONTROL_TIMEOUT_S
                )

                ir.backend_started = False

            task = asyncio.create_task(abort(), name=f"backend-abort:{request_id}")
            ir.backend_abort_task = task

        await finish_before_cancellation(task, f"backend-abort:{request_id}")

    async def _run_ir(
        self,
        session: _SessionRecord,
        ir: InflightRequest,
    ) -> None:
        """Run one IR while keeping all partial deltas on that ref."""

        # Import in the worker so Ray does not capture the unpicklable ContextVar.
        from relax.utils.http_utils import PostObservation, post_observation

        group = session.group
        runner_task = asyncio.current_task()
        router_recovery_enabled = group.rollout_mode == "train" and (
            self.args.fully_async or self.args.partial_rollout
        )

        def is_current() -> bool:
            return session.phase is SessionPhase.ACTIVE and ir in session.live_irs and ir.runner_task is runner_task

        def can_resample() -> bool:
            return is_current() and (self._group_generation_open(group) or session.protected_until_finalize)

        async with session.lock:
            if not is_current():
                return
            if not self._group_generation_open(group) and not session.protected_until_finalize:
                ir.runner_task = None
                session.queued_irs.appendleft(ir)
                self._notify_state_change(group)
                return

        try:
            for recovery_attempt in range(2):
                router_unavailable = False
                async with self._admission_lease(session, ir):
                    async with self._sglang_request_permit(session.last_dp_rank):
                        managed_kwargs = {}
                        if session.lora_key is not None:
                            async with session.lock:
                                if not is_current():
                                    return
                                if not self._group_generation_open(group) and not session.protected_until_finalize:
                                    ir.runner_task = None
                                    session.queued_irs.appendleft(ir)
                                    self._notify_state_change(group)
                                    return
                            # A shared, shielded task survives pause/cancel and
                            # is joined by finalization before releasing its key.
                            binding = await self._bind_lora_session(session)
                            endpoint = await self._lora_runtime.route.remote(session.lora_key, binding)
                            managed_kwargs = {"lora_path": binding.lora_name, "engine_url": endpoint}
                        async with session.lock:
                            if not is_current():
                                return
                            if not self._group_generation_open(group) and not session.protected_until_finalize:
                                ir.runner_task = None
                                session.queued_irs.appendleft(ir)
                                self._notify_state_change(group)
                                return
                            backend_request_id = _backend_request_id(ir)
                            ir.backend_abort_task = None
                            ir.backend_started = True
                            remaining_tokens = int(ir.sampling_params["max_new_tokens"]) - len(ir.pending_token_delta)
                            mark_agentic_event(
                                agentic_trace_events(ir.pending_export_metadata_patch),
                                "generation_start_at",
                            )

                        observation = session.observation
                        http_observation = PostObservation() if observation is not None else None
                        observation_token = (
                            post_observation.set(http_observation) if http_observation is not None else None
                        )
                        observation_attempt = (
                            observation.begin_attempt(
                                ir.request_id, ir.rollout_id, backend_request_id=backend_request_id
                            )
                            if observation
                            else None
                        )
                        # Allocate the span ordinal before dispatch, at the same
                        # point the observation timeline numbers this attempt.
                        # A router 503 retry then yields timeline [(0, failed),
                        # (1, completed)] for the same request, and the committed
                        # span must say attempt 1 — reading a post-result counter
                        # would attribute the kept tokens to the failed attempt.
                        attempt_seq = ir.weight_version_attempt_count
                        ir.weight_version_attempt_count += 1
                        generation_complete = False
                        try:
                            result = await self._generation_backend.generate(
                                headers=ir.trace_headers,
                                input_ids=ir.history_rollout_token_prefix + ir.pending_token_delta,
                                sampling_params={**ir.sampling_params, "max_new_tokens": remaining_tokens},
                                session_id=session.session_id,
                                request_id=backend_request_id,
                                image_data=ir.history_backend_image_data,
                                audio_data=ir.history_backend_audio_data,
                                video_data=ir.history_backend_video_data,
                                return_logprob=group.rollout_mode == "train" or ir.logprobs,
                                collect_score_centering=group.rollout_mode == "train",
                                evaluation=group.rollout_mode == "eval",
                                routed_experts_start_len=ir.referenced_route_rows,
                                fail_fast_no_workers=router_recovery_enabled,
                                can_resample=can_resample,
                                **managed_kwargs,
                            )
                            generation_complete = True
                            # Capture ownership before releasing the generate permit,
                            # which can await while a Session is being finalized.
                            if group.rollout_mode == "train" and not await session.replay.adopt_response(
                                self.args,
                                session.session_id,
                                result.meta_info,
                                is_current,
                                cleanup_timeout=_AGENT_CLEANUP_TIMEOUT_S,
                            ):
                                return
                            if session.lora_binding is not None:
                                result.meta_info["engine_weight_version"] = result.meta_info.get("weight_version")
                                result.meta_info["weight_version"] = str(session.lora_binding.version_id)
                            elif is_lora_adapter_mode(self.args):
                                # Traditional adapter mode sends no ``lora_path``, so
                                # SGLang 0.5.21 serves the frozen base for this request
                                # while the engine's counter still advances with every
                                # adapter publish. That counter cannot prove this request
                                # used the adapter, so the span version must stay unknown;
                                # the engine's own label is kept for diagnostics only.
                                result.meta_info["engine_weight_version"] = result.meta_info.get("weight_version")
                                result.meta_info["weight_version"] = None
                            rank = result.meta_info.get("dp_rank")
                            engine = result.meta_info.get("dp_engine_id")
                            # Standard SGLang reports a local rank. It is unambiguous
                            # without an engine identity only on a single engine.
                            if (
                                rank is not None
                                and engine is None
                                and self.args.rollout_num_gpus == self.args.rollout_num_gpus_per_engine
                            ):
                                engine = "single"
                            session.last_dp_rank = (
                                (engine, rank) if isinstance(engine, str) and isinstance(rank, int) else None
                            )
                            if observation is not None:
                                # Count each returned delta before cleanup or a
                                # superseding generation gate can discard it.
                                observation.record_backend_timing(observation_attempt, result.meta_info)
                                observation.generated_tokens += len(result.new_tokens)
                                observation_attempt.update(
                                    status="aborted" if result.finish_type == "abort" else "completed",
                                    generated_tokens=len(result.new_tokens),
                                    finish_reason=result.finish_type,
                                )
                        except BaseException as error:
                            if isinstance(error, httpx.HTTPStatusError):
                                logger.warning(
                                    "Agentic HTTP request failed group_id=%s session_id=%s logical_request_id=%s "
                                    "backend_request_id=%s http_status=%s error_type=%s",
                                    group.group_id,
                                    session.session_id,
                                    ir.request_id,
                                    backend_request_id,
                                    error.response.status_code,
                                    type(error).__name__,
                                )
                            router_unavailable = (
                                not managed_kwargs
                                and router_recovery_enabled
                                and isinstance(error, httpx.HTTPStatusError)
                                and is_router_no_available_workers(error)
                            )
                            before_dispatch = router_unavailable or isinstance(error, BackendRequestConflictError)
                            if before_dispatch:
                                # This IR has no worker to abort. A conflicting ID
                                # still belongs to the earlier attempt.
                                ir.backend_started = False
                            if observation is not None:
                                # A pre-dispatch rejection cannot hide generated tokens.
                                if not before_dispatch:
                                    observation.token_count_complete = False
                                observation_attempt.update(
                                    status="cancelled" if isinstance(error, asyncio.CancelledError) else "failed",
                                    reason_code=type(error).__name__,
                                )
                            if not router_unavailable:
                                if (
                                    group.rollout_mode == "train"
                                    and self.args.fully_async
                                    and not managed_kwargs
                                    and isinstance(error, httpx.HTTPStatusError)
                                    and not generation_complete
                                    and is_unconfirmed_pd_transport(error)
                                ):
                                    raise UnconfirmedPrefillTransport("Unconfirmed PD transport failure") from error
                                # Contain a second backend failure at the generation boundary.
                                # RuntimeGroupError and post-generation failures must propagate.
                                if (
                                    session.retry_count
                                    and not generation_complete
                                    and (type(error) is RuntimeError or isinstance(error, httpx.TransportError))
                                ):
                                    raise RecoverableSessionFailure(
                                        f"Replacement generation failed: {error}"
                                    ) from error
                                if isinstance(error, httpx.HTTPStatusError) and error.response.status_code == 400:
                                    # The backend rejected this submission. Any earlier
                                    # generation with the same RID has its own owner.
                                    ir.backend_started = False
                                raise
                        finally:
                            if observation_attempt is not None:
                                observation_attempt["finished_at"] = utc_now()
                            if observation_token is not None:
                                post_observation.reset(observation_token)
                                observation.token_count_complete &= http_observation.token_count_complete
                            mark_agentic_event(
                                agentic_trace_events(ir.pending_export_metadata_patch),
                                "generation_end_at",
                            )
                if not router_unavailable:
                    break
                async with session.lock:
                    if not is_current():
                        return
                    if not self._group_generation_open(group) and not session.protected_until_finalize:
                        ir.runner_task = None
                        session.queued_irs.appendleft(ir)
                        self._notify_state_change(group)
                        return
                if recovery_attempt:
                    raise RuntimeGroupError("SGLang router still has no available workers after recovery wait")
                wait_s = float(getattr(self.args, "router_cb_timeout_duration_secs", 60)) + 2
                logger.warning("SGLang router has no available workers; retrying generation once after %.1fs", wait_s)
                await asyncio.sleep(wait_s)
        except asyncio.CancelledError:
            async with session.lock:
                expected_runtime_cancel = (
                    session.result_cell.terminal
                    or session.finish_task is not None
                    or ir.runner_task is not runner_task
                )
                if not expected_runtime_cancel:
                    ir.runner_task = None
            if not expected_runtime_cancel:
                self._observe_session(
                    session,
                    "request",
                    "failed",
                    request_id=ir.request_id,
                    reason_code="request_runner_cancelled",
                    category="infra",
                )
                await self._handle_infra_failure(
                    session,
                    RuntimeGroupError(f"chat runner cancelled itself for {session.session_id}/{ir.request_id}"),
                )
            return
        except BackendContextLengthExceededError:
            async with session.lock:
                if is_current():
                    ir.runner_task = None
                    ir.backend_started = False
                    try:
                        payload = self._context_exhausted_response_locked(session, ir, remaining_tokens)
                    except Exception as error:
                        self._fail_ir_locked(session, ir, error)
                    else:
                        self._observe_session(
                            session,
                            "request",
                            "failed" if "error" in payload else "completed",
                            request_id=ir.request_id,
                            reason_code="context_length_exceeded",
                            category="execution",
                        )
                        session.live_irs.remove(ir)
                        ir.waiter.set_result(payload)
                        self._dispatch_queued_irs_locked(session)
            self._notify_state_change(group)
            return
        except Exception as error:
            async with session.lock:
                if not is_current():
                    return
                if not ir.backend_started and not isinstance(error, RuntimeGroupError):
                    self._fail_ir_locked(session, ir, error)
                    self._notify_state_change(group)
                    return
                # Publish the logical failure without waiting for a remote abort.
                # Physical cleanup owns this IR until its acknowledgement arrives.
                session.phase = SessionPhase.FINALIZING
                ir.runner_task = None
            self._observe_session(
                session,
                "request",
                "failed",
                request_id=ir.request_id,
                reason_code="request_infra_failed",
                category="infra",
                reason=str(error),
            )
            await self._handle_infra_failure(session, error)
            self._notify_state_change(group)
            return

        async with session.lock:
            if not is_current():
                return
            ir.runner_task = None
            ir.backend_started = False
            try:
                self._apply_generate_result(ir, result, session=session, attempt_seq=attempt_seq)
                finish_type = result.finish_type
                if _last_token_is_stop_token(
                    token_ids=result.new_tokens,
                    tokenizer=self._generation_backend.tokenizer,
                    sampling_params=ir.sampling_params,
                ):
                    finish_type = "stop"
            except Exception as error:
                self._fail_ir_locked(session, ir, error)
                self._notify_state_change(group)
                return

            if finish_type == "abort":
                if group.rollout_mode == "eval":
                    self._fail_ir_locked(session, ir, RuntimeGroupError("SGLang aborted an evaluation request"))
                    self._notify_state_change(group)
                    return
                self._observe_session(
                    session, "request", "paused", request_id=ir.request_id, reason_code="generation_aborted"
                )
                ir.abort_count += 1
                protected_abort_count_threshold = (
                    self.args.partial_rollout_max_aborted_count if self.args.partial_rollout else None
                )
                ir.kind = cast(SessionForest, session.forest).resolve_request_kind(
                    abort_count=ir.abort_count,
                    resumed=True,
                )
                ir.pending_status = "aborted"
                if protected_abort_count_threshold is not None and ir.abort_count >= protected_abort_count_threshold:
                    # Activate protection at the next rollout boundary, after this interrupted step has closed.
                    session.protection_pending_until_resume = True
                session.queued_irs.append(ir)
                self._dispatch_queued_irs_locked(session)
                self._notify_state_change(group)
                return

            ir.pending_status = "truncated" if finish_type == "length" else "completed"
            try:
                payload = self._terminal_response_locked(
                    session=session,
                    ir=ir,
                    finish_type=finish_type,
                )
            except Exception as error:
                self._fail_ir_locked(session, ir, error)
                self._notify_state_change(group)
                return
            session.live_irs.remove(ir)
            if session.observation is not None:
                call = session.observation.calls.get(ir.request_id)
                if call is not None:
                    call["response_length"] = len(ir.pending_token_delta)
                    call.setdefault("finish_reason", finish_type)
            self._observe_session(
                session,
                "request",
                "failed" if "error" in payload else "completed",
                request_id=ir.request_id,
                reason_code="context_length_exceeded" if "error" in payload else None,
            )
            ir.waiter.set_result(payload)
            self._dispatch_queued_irs_locked(session)
        self._notify_state_change(group)

    def _apply_generate_result(
        self,
        ir: InflightRequest,
        result: Any,
        *,
        session: _SessionRecord | None = None,
        attempt_seq: int | None = None,
    ) -> None:
        """Accumulate one backend attempt on the stable IR ref.

        ``attempt_seq`` is the ordinal allocated at dispatch (before
        ``generate``), so the span names the attempt the result came from even
        after a router 503 retry. ``None`` (direct callers and older tests)
        allocates one here for compatibility.
        """

        if attempt_seq is None:
            attempt_seq = ir.weight_version_attempt_count
            ir.weight_version_attempt_count += 1
        token_start = len(ir.pending_token_delta)
        ir.pending_token_delta.extend(result.new_tokens)
        token_end = len(ir.pending_token_delta)
        ir.pending_logprob_delta.extend(result.new_log_probs)
        if getattr(result, "new_topk_token_ids", None) is not None:
            ir.pending_topk_token_ids_delta.append(result.new_topk_token_ids)
            ir.pending_topk_logprob_delta.append(result.new_topk_log_probs)
            coverage = getattr(result, "new_topk_support_complete", None)
            ir.pending_topk_support_complete_delta.append(
                coverage if coverage is not None else np.zeros(len(result.new_tokens), dtype=bool)
            )
        ir.pending_generation_elapsed_s += result.elapsed
        ir.latest_backend_meta = dict(result.meta_info)
        weight_version = result.meta_info.get("weight_version")
        if token_end > token_start:
            ir.pending_weight_version_spans.append(
                WeightVersionSpan(
                    version=str(weight_version) if weight_version is not None else None,
                    token_start=token_start,
                    token_end=token_end,
                    attempt_seq=attempt_seq,
                )
            )
        self._accumulate_request_meta(ir, meta_info=result.meta_info)
        if result.new_tokens or result.finish_type != "abort":
            ir.pending_spec_info.add(result.meta_info)
        if replay_manager.replay_data_manager.uses_references and replay_manager.rollout_kinds(self.args):
            if session is not None and session.group.rollout_mode == "train":
                session.replay.apply_response(self.args, ir, result)
            return
        rollout_routing_replay = self.args.use_rollout_routing_replay
        if (
            rollout_routing_replay
            and not result.new_tokens
            and session is not None
            and session.group.rollout_mode == "train"
            and self.args.fully_async
            and not self.args.hybrid
        ):
            # A retry can use newer weights. Only an attempt that accepts tokens owns the new route rows.
            return
        _accept_inline_routed_experts(self.args, ir, result)

    def _context_exhausted_response_locked(
        self,
        session: _SessionRecord,
        ir: InflightRequest,
        requested_tokens: Optional[int] = None,
    ) -> dict[str, Any]:
        """Keep partial generation when a resumed request exhausts capacity."""
        if ir.pending_token_delta or ir.pending_logprob_delta:
            ir.pending_status = "truncated"
            return self._terminal_response_locked(session=session, ir=ir, finish_type="length")
        return _context_length_error_result(
            max_context_len=self._max_context_len(session.group),
            prompt_tokens=len(ir.history_train_token_prefix),
            requested_completion_tokens=requested_tokens,
        )

    def _terminal_response_locked(
        self,
        *,
        session: _SessionRecord,
        ir: InflightRequest,
        finish_type: str,
    ) -> dict[str, Any]:
        """Commit one terminal IR to its Forest and build its OpenAI
        response."""

        finish_reason = ir.latest_backend_meta.get("finish_reason") or {}
        if (
            finish_type == "length"
            and finish_reason.get("length") == 0
            and not ir.pending_token_delta
            and not ir.pending_logprob_delta
            and int(ir.sampling_params.get("max_new_tokens", 0)) > 0
        ):
            # A KV capacity rejection must not become an empty successful
            # response or discard generation retained from earlier attempts.
            return _context_length_error_result(
                max_context_len=self._max_context_len(session.group),
                prompt_tokens=len(ir.history_rollout_token_prefix),
                requested_completion_tokens=int(ir.sampling_params["max_new_tokens"]),
            )
        mark_agentic_event(agentic_trace_events(ir.pending_export_metadata_patch), "chat_end_at")
        ir.pending_export_metadata_patch.update(
            {
                "request_id": ir.request_id,
                "request_kind": ir.kind.value,
                "base_state_hash": ir.parent_state_hash,
            }
        )
        forest = cast(SessionForest, session.forest)
        template_adapter = getattr(self._generation_backend, "template_adapter", None)
        span_fn = getattr(template_adapter, "visible_content_token_spans", None)
        chat_template_kwargs = (
            forest.subtree_chat_template_kwargs(ir.parent_state_hash)
            if self.args.agentic_reasoning_parser or callable(span_fn)
            else {}
        )
        generation_prompt = forest.nodes_by_hash[ir.parent_state_hash].generation_prompt
        parser_diagnostics: dict[str, Any] = {}
        response_messages, has_tool_calls = _decode_response_payload(
            args=self.args,
            tokenizer=self._generation_backend.tokenizer,
            template_adapter=template_adapter,
            tool_parser_adapter=getattr(self._generation_backend, "tool_parser_adapter", None),
            generation_prompt=generation_prompt,
            chat_template_kwargs=chat_template_kwargs if self.args.agentic_reasoning_parser else {},
            token_ids=ir.pending_token_delta,
            tools=forest.subtree_tools(ir.parent_state_hash),
            parent_state_hash=ir.parent_state_hash,
            diagnostics=parser_diagnostics,
        )
        if parser_diagnostics:
            ir.pending_export_metadata_patch["response_parser"] = parser_diagnostics
        if callable(span_fn):
            spans = span_fn(
                self._generation_backend.tokenizer,
                ir.pending_token_delta,
                chat_template_kwargs=chat_template_kwargs,
                generation_prompt=generation_prompt,
            )
            if spans is not None:
                ir.pending_export_metadata_patch["visible_content_token_spans"] = [
                    [int(start), int(end)] for start, end in spans
                ]
        response_node = forest.append_resp(
            parent_state_hash=ir.parent_state_hash,
            rollout_id=ir.rollout_id,
            abort_count=ir.abort_count,
            messages_delta=response_messages,
            token_delta=ir.pending_token_delta,
            logprob_delta=ir.pending_logprob_delta,
            topk_token_ids_delta=np.concatenate(ir.pending_topk_token_ids_delta)
            if ir.pending_topk_token_ids_delta
            else None,
            topk_logprob_delta=np.concatenate(ir.pending_topk_logprob_delta)
            if ir.pending_topk_logprob_delta
            else None,
            topk_support_complete_delta=np.concatenate(ir.pending_topk_support_complete_delta)
            if ir.pending_topk_support_complete_delta
            else None,
            weight_version_delta=ir.pending_weight_version_delta,
            weight_version_spans=ir.pending_weight_version_spans,
            request_id=ir.request_id,
            spec_info=ir.pending_spec_info,
            prefix_cache_delta=ir.pending_prefix_cache_delta,
            wall_elapsed_s=time.monotonic() - ir.wall_started_at,
            generation_elapsed_s=ir.pending_generation_elapsed_s,
            status=ir.pending_status,
            rollout_routed_experts=ir.pending_routed_experts,
            rollout_mm_embedding_refs=ir.pending_mm_embedding_refs,
            export_metadata_patch=ir.pending_export_metadata_patch,
        )
        session.resp_state_hash_by_request_id[ir.request_id] = response_node.state_hash
        prompt_tokens = int(ir.latest_backend_meta.get("prompt_tokens", 0))
        completion_tokens = len(ir.pending_token_delta)
        payload = {
            "request_id": ir.request_id,
            "message": response_messages[0],
            "logprobs": (
                _openai_token_logprobs_payload(
                    tokenizer=self._generation_backend.tokenizer,
                    token_ids=ir.pending_token_delta,
                    token_logprobs=ir.pending_logprob_delta,
                )
                if ir.logprobs
                else None
            ),
            "finish_reason": "length" if finish_type == "length" else ("tool_calls" if has_tool_calls else "stop"),
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
        if session.observation is not None:
            session.observation.calls[ir.request_id].update(
                usage=payload["usage"],
                finish_reason=payload["finish_reason"],
                resp_state_hash=response_node.state_hash,
            )
        response_node.wall_elapsed_s = time.monotonic() - ir.wall_started_at
        return payload

    async def _watch_agent_process(
        self,
        session: _SessionRecord,
        process_wait: "asyncio.Task[Optional[BaseException]]",
    ) -> None:
        """Watch one process and finalize its Session result."""

        process = getattr(session.resources, "process", None)
        wait_for_first_ir = getattr(process, "wait_for_first_ir", None)
        first_ir = asyncio.create_task(
            wait_for_first_ir(
                session.first_ir_ready,
                queue_timeout_s=_AGENT_SLOT_QUEUE_TIMEOUT_S,
                startup_timeout_s=_AGENT_STARTUP_TIMEOUT_S,
            )
            if wait_for_first_ir is not None
            else session.first_ir_ready.wait()
        )
        try:
            done, _ = await asyncio.wait(
                (process_wait, first_ir), timeout=_FIRST_IR_TIMEOUT_S, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            first_ir.cancel()
            await asyncio.gather(first_ir, return_exceptions=True)
        if session.phase is not SessionPhase.ACTIVE or self._session_records.get(session.session_id) is not session:
            return
        startup_error = first_ir.exception() if first_ir in done and not first_ir.cancelled() else None
        if process_wait in done:
            process_error = await asyncio.shield(process_wait)
        elif startup_error is not None:
            if isinstance(startup_error, AgentExecutionError):
                self._record_startup_event(session, "timeout")
            process_error = startup_error
        elif not done and not session.first_ir_ready.is_set() and not process_wait.done():
            self._record_startup_event(session, "timeout")
            process_error = AgentExecutionError(
                f"agent did not create its first IR within the total budget of {_FIRST_IR_TIMEOUT_S:g} seconds",
                reason_code="agent_startup_timeout",
            )
        else:
            process_error = await asyncio.shield(process_wait)
        if session.phase is not SessionPhase.ACTIVE or self._session_records.get(session.session_id) is not session:
            return
        if process_error is None and not session.first_ir_ready.is_set():
            process_error = AgentExecutionError(
                "agent exited before its first request", reason_code="agent_no_request"
            )
        session.trace.record_execution_end(process_error)

        group = session.group
        if isinstance(process_error, AgentExecutionError):
            logger.error(
                "Dropping failed resident agentic session session_id=%s group_id=%s error_type=%s\n%s",
                session.session_id,
                group.group_id,
                type(process_error).__name__,
                process_error,
            )
            await self._handle_controlled_agent_failure(session, process_error)
            return
        if process_error is None:
            await finish_before_cancellation(
                self._finalize_terminal_session(session),
                f"session-finalize:{session.session_id}",
            )
            return
        if not session.first_ir_ready.is_set() and isinstance(process_error, SupervisorSpawnUnavailable):
            process_error = RecoverableSessionFailure(f"Agent launcher resource unavailable: {process_error}")
        if not isinstance(process_error, Exception):
            process_error = RuntimeGroupError(f"agent session task cancelled unexpectedly for {session.session_id}")
        await self._handle_infra_failure(session, process_error)

    async def _handle_controlled_agent_failure(
        self,
        session: _SessionRecord,
        error: AgentExecutionError | None = None,
    ) -> None:
        """Map a controlled agent failure to whole-group drop."""

        await finish_before_cancellation(
            self._finish_session(
                session,
                RecoverableSessionFailure(f"Replacement agent failed: {error}") if session.retry_count else None,
                failure=(
                    getattr(error, "reason_code", "agent_execution_failed"),
                    "execution",
                    str(error or "agent failed"),
                ),
            ),
            f"dropped-session-cleanup:{session.session_id}",
        )

    async def _handle_infra_failure(
        self,
        session: _SessionRecord,
        error: Exception,
    ) -> None:
        """Contain a recoverable Session failure or preserve the existing hard
        failure."""
        if isinstance(error, RecoverableSessionFailure):
            if isinstance(error, UnconfirmedPrefillTransport):
                reason = "prefill_transport_unconfirmed"
            elif session.retry_count:
                reason = "session_retry_failed"
            else:
                reason = "agent_launch_resource_unavailable"
            await finish_before_cancellation(
                self._finish_session(session, error, failure=(reason, "infra", str(error))),
                f"dropped-session:{session.session_id}",
            )
            return

        wrapped = (
            error
            if isinstance(error, RuntimeGroupError)
            else RuntimeGroupError(f"agent process failed for {session.session_id}: {type(error).__name__}: {error}")
        )
        await finish_before_cancellation(
            self._finish_session(session, wrapped, failure=("session_infra_failed", "infra", str(wrapped))),
            f"failed-session-cleanup:{session.session_id}",
        )

    async def _finalize_terminal_session(self, session: _SessionRecord) -> None:
        """Build the compact export and publish before physical cleanup."""

        finalize_arrive_at = time.time()
        outcome: _SessionResultPayload
        failure = None
        # Close the Session's commit window before the stamp query: the query
        # is a bounded await, and while it is in flight a late reply (an agent
        # exiting on the first round's result while the second round's response
        # lands) must be rejected by the existing ``is_current`` checks rather
        # than being able to commit into the Forest past the finalize marker.
        # The finalize timestamps still bracket the whole window: the stamp
        # query sits between them on the same path.
        async with session.lock:
            finalize_lock_acquired_at = time.time()
            if session.phase is not SessionPhase.ACTIVE:
                return
            session.phase = SessionPhase.FINALIZING
        completion_version = await self._completion_weight_version(session)
        async with session.lock:
            # The stamp query released the lock, and a controlled group drop
            # during that window may already have published the Session's
            # result (``_finish_session`` saw no finish task and the Session
            # still in its group) and scheduled cleanup that clears
            # ``resources`` / ``forest``. Exporting here would either crash on
            # the cleared resources (turning a normal drop into a fatal
            # RuntimeGroupError in eager mode) or write an orphan trajectory
            # no later drop can mark failed.
            if session.finish_task is not None or session not in session.group.sessions:
                return
            try:
                output = cast(SessionResources, session.resources).process.output
                # The completion stamp rides with the finalize timestamps: both
                # land in the trajectory trace's ``events`` mapping via
                # ``_build_sample``, and ``None`` (unknown boundary) writes
                # nothing rather than publishing a guess.
                finalize_events = {
                    "finalize_arrive_at": finalize_arrive_at,
                    "finalize_lock_acquired_at": finalize_lock_acquired_at,
                    "finalize_start_at": time.time(),
                    "generation_complete_weight_version": completion_version,
                }
                outcome = self._build_session_export_transport(
                    session=session,
                    reward=output.reward,
                    metadata=output.metadata,
                    output_records=output.records,
                    finalize_events=finalize_events,
                )
            except AgentExecutionError as error:
                logger.error(
                    "Dropping non-finalizable agentic session session_id=%s group_id=%s error_type=%s\n%s",
                    session.session_id,
                    session.group.group_id,
                    type(error).__name__,
                    error,
                )
                outcome = None
                failure = ("export_validation_failed", "execution", str(error))
            except Exception as error:
                outcome = RuntimeGroupError(
                    f"agent export failed for {session.session_id}: {type(error).__name__}: {error}"
                )
                failure = ("export_failed", "infra", str(outcome))
        await self._finish_session(session, outcome, failure=failure)

    async def _completion_weight_version(self, session: _SessionRecord) -> str | None:
        """Confirmed release read where the completion marker meets the ledger.

        Read once after the Session's commit window is closed (FINALIZING) —
        the point on the completion path closest to the completion event itself
        — and only from a publication ledger carrying confirmed releases in the
        same version-id space the span labels use. On the managed LoRA path
        that ledger is the runtime's
        ``default_version`` (``LoRAVersionManager.commit`` advances it, and
        only then), so a release that landed while the Session's last tool call
        was still returning is included. The finalize marker arrives at the
        actor as one status RPC, and the reply is the ledger snapshot taken
        where that marker lands — the same single event loop the commits run
        on, so the stamp and every publication are totally ordered and no
        cross-process clock comparison is involved. Every release committing
        between the Session's completion and the read is folded into the stamp,
        so the wait undercounts all of them — the guide documents this bounded
        approximation explicitly. Paths with no ledger to read (the ordinary
        colocate/hybrid/traditional-DCS paths) leave the completion stamp
        ``None`` and the wait unknown — never a substitute observation.

        Observability metadata only: with dumping off the query would be a pure
        extra RPC on the finalize path, so it is skipped; the read stays bounded
        by ``_COMPLETION_VERSION_TIMEOUT_S`` so a queued or slow reply cannot
        delay the normal export.
        """

        if not self._trajectory_recorder.enabled:
            return None
        # ``getattr`` with a default: the query is observability metadata and
        # must not fail finalization, and test shards built without ``__init__``
        # carry no ``_lora_runtime`` attribute at all.
        if getattr(self, "_lora_runtime", None) is None:
            # Ordinary path: no publication ledger at the completion event, so
            # the boundary stays unknown.
            return None
        try:
            status = await asyncio.wait_for(self._lora_runtime.status.remote(), timeout=_COMPLETION_VERSION_TIMEOUT_S)
        except asyncio.TimeoutError:
            logger.warning(
                "agentic_obs: completion weight version timed out after %ss for session_id=%s",
                _COMPLETION_VERSION_TIMEOUT_S,
                session.session_id,
            )
            return None
        except Exception as error:  # noqa: BLE001 - observability must not fail finalization
            logger.warning(
                "agentic_obs: completion weight version unavailable for session_id=%s: %s: %s",
                session.session_id,
                type(error).__name__,
                error,
            )
            return None
        default = status.get("default_version") if isinstance(status, dict) else None
        # The ledger snapshot taken where the finalize marker lands is the
        # boundary itself; a missing value (no publisher, bare status shape)
        # leaves the wait unknown rather than borrowing any other observation.
        return None if default is None else str(default)

    def _build_session_export_transport(
        self,
        *,
        session: _SessionRecord,
        reward: Any,
        metadata: dict[str, Any],
        output_records: tuple[dict[str, Any], ...],
        finalize_events: dict[str, float],
    ) -> SessionExportTransport:
        forest = cast(SessionForest, session.forest)
        export_started_at = time.time()
        prepared: list[tuple[str, dict[str, Any]]] = []
        if output_records:
            for output_record in output_records:
                unit_metadata = copy.deepcopy(metadata)
                _merge_export_metadata(unit_metadata, output_record["metadata"])
                tools = output_record.get("tools", [])
                try:
                    template_kwargs = self._resolve_chat_template_kwargs(
                        forest, output_record.get("chat_template_kwargs", {}), tools
                    )
                except ValueError as error:
                    raise _NonFinalizableExportError(
                        f"invalid explicit export chat_template_kwargs: {error}"
                    ) from error
                state_hash = _messages_tools_template_state_hash(
                    output_record["messages"],
                    tools,
                    template_kwargs,
                )
                if state_hash not in forest.nodes_by_hash:
                    raise _NonFinalizableExportError("explicit export does not match a committed Forest state")
                sample = self._build_sample(
                    forest=forest,
                    state_hash=state_hash,
                    reward=output_record.get("reward"),
                    metadata=unit_metadata,
                    mutate_node=False,
                    finalize_events=finalize_events,
                )
                sample.sample_export_id = self._trajectory_recorder.next_sample_export_id()
                sample.agentic_group_id = session.group.group_id
                sample.session_id = session.result_session_id
                prepared.append((state_hash, self._export_payload(name=output_record["name"], sample=sample)))
        else:
            state_hash = self._implicit_export_state_hash(forest)
            sample = self._build_sample(
                forest=forest,
                state_hash=state_hash,
                reward=reward,
                metadata=metadata,
                mutate_node=True,
                finalize_events=finalize_events,
            )
            sample.sample_export_id = self._trajectory_recorder.next_sample_export_id()
            sample.agentic_group_id = session.group.group_id
            sample.session_id = session.result_session_id
            prepared.append((state_hash, self._export_payload(name=None, sample=sample)))
        # Retain only compact payloads; full Samples contain long training arrays.
        del sample
        export_payloads = [payload for _, payload in prepared]
        if session.group.rollout_mode == "train" and replay_manager.replay_data_manager.uses_references:
            try:
                validate_reference_exports(self.args, export_payloads)
            except ValueError as error:
                raise _NonFinalizableExportError(str(error)) from error
        elif session.group.rollout_mode == "train" and self.args.use_rollout_routing_replay:
            # NOTE(wulumeng): An observation leaf has no routed experts (None). Samples should never end there, so this safeguard should never trigger.
            for export_payload in export_payloads:
                sample_payload = export_payload["sample_payload"]
                expected_shape = (len(sample_payload["tokens"]) - 1, self.args.num_layers, self.args.moe_router_topk)
                routed_experts = sample_payload["rollout_routed_experts"]
                actual_shape = None if routed_experts is None else routed_experts.shape
                _validate_inline_r3_export_shape(
                    self.args,
                    expected_shape=expected_shape,
                    actual_shape=actual_shape,
                )
        session.trace.record_exports(prepared, export_started_at)
        # Publish trajectories only after every export has passed validation.
        for state_hash, export_payload in prepared:
            sample_payload = export_payload["sample_payload"]
            metadata = sample_payload.get("metadata") or {}
            trace = metadata.get(TRACE_KEY)
            if session.result_session_id != forest.session_id and isinstance(trace, dict):
                trace.update(session_id=session.result_session_id, attempt_session_id=forest.session_id)
            self._trajectory_recorder.record(
                forest=forest,
                result_session_id=session.result_session_id,
                state_hash=state_hash,
                sample_export_id=sample_payload["sample_export_id"],
                metadata=metadata,
                export_name=export_payload["name"],
                group_id=session.group.group_id,
                rollout_mode=session.group.rollout_mode,
            )
        if session.observation is not None:
            session.observation.export_ids = [
                payload["sample_payload"]["sample_export_id"] for payload in export_payloads
            ]
        return SessionExportTransport(exports=tuple(export_payloads))

    def _build_sample(
        self,
        *,
        forest: SessionForest,
        state_hash: str,
        reward: Any,
        metadata: dict[str, Any],
        mutate_node: bool,
        finalize_events: dict[str, float],
    ) -> Any:
        lineage = forest.lineage(state_hash)
        if not any(node.kind == "resp" for node in lineage):
            raise _NonFinalizableExportError("export leaf has no committed response")
        node = lineage[-1]
        if mutate_node:
            _merge_export_metadata(node.export_metadata_patch, metadata)
            agentic_trace_events(node.export_metadata_patch).update(finalize_events)
        sample = forest.build_sample(leaf_state_hash=state_hash, tokenizer=self._generation_backend.tokenizer)
        order_fn = getattr(getattr(self._generation_backend, "template_adapter", None), "order_messages", None)
        if sample.multimodal_inputs is not None and callable(order_fn):
            sample.multimodal_inputs = _multimodal_inputs_from_messages(order_fn(forest.full_messages(state_hash)))
        prepare_replay_export(sample, self.args)
        if reward is not None:
            sample.reward = copy.deepcopy(reward)
        if not mutate_node:
            _merge_export_metadata(sample.metadata, metadata)
            agentic_trace_events(sample.metadata).update(finalize_events)
        mark_sample_agentic_event(sample, "finalize_end_at")
        return sample

    @staticmethod
    def _implicit_export_state_hash(forest: SessionForest) -> str:
        exportable = [
            leaf_hash
            for leaf_hash in forest.export_leaf_hashes()
            if any(node.kind == "resp" for node in forest.lineage(leaf_hash))
        ]
        if len(exportable) != 1:
            raise _NonFinalizableExportError(f"implicit export requires one committed leaf, found {len(exportable)}")
        return exportable[0]

    @staticmethod
    def _export_payload(*, name: Optional[str], sample: Any) -> dict[str, Any]:
        mark_sample_agentic_event(sample, "sample_export_ready_at")
        return {
            "name": name,
            "sample_payload": TrainingFieldArtifact.from_sample(sample).sample_payload,
        }

    async def _finish_session(
        self,
        session: _SessionRecord,
        outcome: _SessionResultPayload,
        *,
        failure: tuple[str, str, str] | None = None,
    ) -> None:
        """Publish once and detach before best-effort physical cleanup."""

        if session.group.eager_session_generation and (outcome is None or isinstance(outcome, BaseException)):
            await self._close_eager_group(
                session.group, outcome if isinstance(outcome, RuntimeGroupError) else None, controlled=outcome is None
            )
        async with session.lock:
            if session.finish_task is None and session in session.group.sessions:
                session.phase = SessionPhase.FINALIZING
                if session.observation is not None and session.observation.failure is None and failure is not None:
                    session.observation.failure = failure
                session.finish_task = asyncio.create_task(
                    self._finish_session_once(session, outcome), name=f"session-finish:{session.session_id}"
                )
            finish_task = session.finish_task
        if finish_task is not None:
            await asyncio.shield(finish_task)

    def _native_replay_session_outcome(
        self, session: _SessionRecord, outcome: _SessionResultPayload
    ) -> dict[str, Any] | None:
        if not self.args.agentic_native_replay_dir:
            return
        group = session.group
        try:
            # This is the Session export fact, before group RM/advantage and
            # filtering. It must not claim the Session reached training.
            forest = session.forest
            exports = []
            if isinstance(outcome, SessionExportTransport):
                for export in outcome.exports:
                    sample = export["sample_payload"]
                    metadata = sample.get("metadata") or {}
                    trace = metadata.get("agentic_trace") or {}
                    exports.append(
                        {
                            "name": export["name"],
                            "reward": sample.get("reward"),
                            "outcome_reward": metadata.get("outcome_reward"),
                            "leaf_state_hash": trace.get("leaf_state_hash"),
                            "turns": trace.get("turns", []),
                        }
                    )
            return {
                "stage": "session_export_before_group_reward_and_filter",
                "group_id": group.group_id,
                "group_index": forest.group_index if forest is not None else None,
                "sample_index": forest.index if forest is not None else None,
                "task": (forest.static_metadata.get("harbor") or {}).get("task") if forest is not None else None,
                "rollout_id": session.rollout_id,
                "mode": group.rollout_mode,
                "outcome_type": type(outcome).__name__,
                "error_type": type(outcome).__name__ if isinstance(outcome, BaseException) else None,
                "error_message": str(outcome) if isinstance(outcome, BaseException) else None,
                "exports": exports,
                "group_filter_result": None,
            }
        except Exception as error:
            recorder = getattr(self._generation_backend, "_native_replay", None)
            if recorder is not None:
                recorder.record_gap(error)

    async def _restart_failed_session(self, session: _SessionRecord, error: RecoverableSessionFailure) -> bool:
        """Replace one failed attempt while retaining its logical result and
        host credit."""

        group = session.group
        spec = cast(SessionSpec, session.restart_spec)
        session.restart_spec = None
        session.retrying = True
        session.protected_until_finalize = False
        session.protection_pending_until_resume = False
        self._session_records.pop(session.session_id, None)
        for ir in session.live_irs:
            if not ir.waiter.done():
                ir.waiter.set_result(_error_from_exception(_session_discarded_error(session.session_id)))
            if ir.runner_task is not None and not ir.backend_started:
                ir.runner_task.cancel()
        self._record_startup_event(session, "discard")
        self._schedule_agent_cleanup(session, error)
        self._notify_state_change(group)
        try:
            await asyncio.wait_for(session.process_released.wait(), timeout=_RESOURCE_CLEANUP_TIMEOUT_S)
        except asyncio.TimeoutError:
            logger.warning("Session retry could not reclaim agent resources session_id=%s", session.session_id)
        except BaseException:
            session.retrying = False
            if session.process_released.is_set() and group.requires_resource_release:
                group.resource_released_session_ids.add(session.result_session_id)
            raise
        launch_failure = None
        async with self._generation_gate_lock:
            if (
                not session.process_released.is_set()
                or self._closed
                or group.closing
                or group.drop_task is not None
                or group.dropped
                or group.first_error() is not None
            ):
                session.retrying = False
                if session.process_released.is_set() and group.requires_resource_release:
                    group.resource_released_session_ids.add(session.result_session_id)
                return False

            session_id = f"{session.session_id}.retry-{uuid4().hex}"
            replacement = _SessionRecord(
                group=group,
                session_id=session_id,
                session_sampling_params=dict(session.session_sampling_params),
                result_cell=session.result_cell,
                rollout_id=getattr(self, "_train_rollout_id", session.rollout_id),
                original_session_id=session.result_session_id,
                retry_count=1,
                forest=SessionForest.create_empty(
                    session_id=session_id,
                    group_index=spec.group_index,
                    index=spec.index,
                    label=spec.label,
                    train_metadata=spec.train_metadata,
                    metadata=spec.metadata,
                ),
                observation=session.observation,
                trace=session.trace,
            )
            if replacement.observation is not None:
                replacement.observation.begin_retry(session.session_id, session_id)
                replacement.previous_observation_cleanup = session.cleanup_task
            group.sessions[group.sessions.index(session)] = replacement
            group.first_ir_seen_session_ids.discard(session.result_session_id)
            self._session_records[session_id] = replacement
            logger.warning(
                "Restarting failed session group_id=%s member=%s old_session=%s new_session=%s retry=1",
                group.group_id,
                session.result_session_id,
                session.session_id,
                session_id,
            )
            try:
                self._start_session(
                    replacement,
                    SessionInput(
                        session_id=session_id,
                        group_id=group.group_id,
                        rollout_mode=group.rollout_mode,
                        input_payload=spec.input_payload,
                    ),
                    require_resource_release=spec.require_resource_release,
                )
            except Exception as launch_error:
                launch_failure = launch_error
        if launch_failure is not None:
            # A rejected launch can end the retry. Preserve invariant failures
            # and errors attaching an already-started process.
            if not replacement.process_launch_attempted and (
                type(launch_failure) is RuntimeError
                or isinstance(launch_failure, (OSError, SupervisorSpawnUnavailable, AgentExecutionError))
            ):
                launch_failure = RecoverableSessionFailure(f"Replacement session launch failed: {launch_failure}")
            await self._handle_infra_failure(replacement, launch_failure)
        self._notify_state_change(group)
        return True

    async def _finish_session_once(self, session: _SessionRecord, outcome: _SessionResultPayload) -> None:
        group = session.group
        if isinstance(outcome, RecoverableSessionFailure) and session.restart_spec is not None:
            if await self._restart_failed_session(session, outcome):
                return
        session.restart_spec = None
        if session.replay and isinstance(outcome, SessionExportTransport):
            session.replay.transfer_exports(group.replay, outcome.exports)
        group.sessions.remove(session)
        self._session_records.pop(session.session_id, None)
        self._record_startup_event(session, "discard")
        if outcome is None or isinstance(outcome, (RuntimeGroupError, RecoverableSessionFailure)):
            group.drop_committed = True
        session.protected_until_finalize = False
        for ir in session.live_irs:
            if not ir.waiter.done():
                ir.waiter.set_result(_error_from_exception(_session_discarded_error(session.session_id)))
            # Keep the HTTP send observable until terminal cleanup aborts it.
            # A worker can ACK an abort before it receives the generation request.
            if ir.runner_task is not None and not ir.backend_started:
                ir.runner_task.cancel()
        group.pending_session_specs.pop(session.result_session_id, None)
        if session.resources is None and not session.process_launch_attempted:
            group.resource_released_session_ids.add(session.result_session_id)
        session.result_cell.publish(outcome)
        self._schedule_agent_cleanup(session, outcome)
        self._notify_state_change(group)

    def _schedule_agent_cleanup(self, session: _SessionRecord, outcome: _SessionResultPayload = None) -> None:
        if not session.cleanup_initialized:
            session.cleanup_initialized = True
            session.cleanup_native_outcome = self._native_replay_session_outcome(session, outcome)
            session.cleanup_succeeded = isinstance(outcome, SessionExportTransport)
            session.cleanup_failure = session.observation.failure if session.observation is not None else None
            if not session.cleanup_succeeded and session.cleanup_failure is None:
                session.cleanup_failure = (
                    ("session_infra_failed", "infra", str(outcome))
                    if isinstance(outcome, RuntimeGroupError)
                    else ("group_discarded", "selection", "group discarded before session completion")
                )
        if session.cleanup_task is not None and not session.cleanup_task.done():
            return
        if session.cleanup_retry is not None:
            session.cleanup_retry.cancel()
            session.cleanup_retry = None
        self._pending_backend_cleanups[session.session_id] = session
        task = asyncio.create_task(self._cleanup_session_once(session), name=f"agent-cleanup:{session.session_id}")
        session.cleanup_task = task
        self._agent_cleanup_tasks.add(task)
        if session.group.requires_resource_release and session.resources is not None:
            session.group.resource_cleanup_tasks.add(task)

        def expire() -> None:
            logger.warning("Agent cleanup timed out for session_id=%s", session.session_id)
            task.cancel()

        timeout_s = (
            _RESOURCE_CLEANUP_TIMEOUT_S if session.group.requires_resource_release else _AGENT_CLEANUP_TIMEOUT_S
        )
        deadline = asyncio.get_running_loop().call_later(timeout_s, expire)
        task.add_done_callback(lambda _: deadline.cancel())

        def completed(finished: asyncio.Task[None]) -> None:
            self._agent_cleanup_done(finished)
            if session.session_id in self._pending_backend_cleanups and not getattr(self, "_closed", False):
                delay = session.cleanup_retry_delay_s or _BACKEND_CLEANUP_RETRY_SECONDS
                session.cleanup_retry_delay_s = min(delay * 2, 30.0)
                session.cleanup_retry = asyncio.get_running_loop().call_later(
                    delay, self._schedule_agent_cleanup, session
                )

        task.add_done_callback(completed)

    def _agent_cleanup_done(self, task: asyncio.Task[None]) -> None:
        self._agent_cleanup_tasks.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.warning("Agent cleanup failed task=%s: %s", task.get_name(), error)

    async def _cleanup_session_once(self, session: _SessionRecord) -> None:
        """Clean retired resources without changing their published result."""

        group = session.group
        irs = tuple(session.live_irs)
        resources = session.resources
        runner_tasks = tuple(ir.runner_task for ir in irs if ir.runner_task is not None)
        if resources is not None:
            resources.watcher_task.cancel()
        elif not session.process_launch_attempted:
            session.process_released.set()

        async def cleanup_backend() -> None:
            abort_outcomes = await asyncio.gather(
                *(self._abort_backend_ir(ir) for ir in irs if ir.backend_started),
                session.replay.discard(),
                return_exceptions=True,
            )
            for error in abort_outcomes:
                if isinstance(error, BaseException):
                    # The retained Session owns both unfinished requests and any
                    # fixed-version lease. Neither can be released before ACK.
                    raise RuntimeGroupError(
                        f"Agent backend cleanup failed for {session.session_id}: {error}"
                    ) from error
            await asyncio.gather(*runner_tasks, return_exceptions=True)
            # Draining the runners can deliver a final replay response.
            await session.replay.discard()
            if getattr(self.args, "router_decode_policy", None) == "session_least_load":
                try:
                    await self._generation_backend.release_routing_key(
                        session.session_id, timeout_s=_BACKEND_CONTROL_TIMEOUT_S
                    )
                except Exception:
                    self._observe_session(
                        session,
                        "cleanup",
                        "failed",
                        reason_code="routing_key_release_failed",
                        category="infra",
                        reason="router binding release was not confirmed",
                    )
                    raise
            release_error = await self._release_lora_session(session)
            if release_error is not None:
                raise RuntimeGroupError(f"LoRA session release failed for {session.session_id}: {release_error}")
            self._pending_backend_cleanups.pop(session.session_id, None)

        async def cleanup_process() -> None:
            try:
                await resources.process.terminate_and_join()
                if (
                    not group.requires_resource_release
                    or getattr(resources.process, "resource_released", False) is True
                ):
                    session.process_released.set()
            finally:
                if session.observation is not None:
                    session.observation.finish_process(resources.process)
                # A retry keeps this member's credit until its replacement exits.
                if group.requires_resource_release and getattr(resources.process, "resource_released", False) is True:
                    session.process_released.set()
                    if not session.retrying:
                        group.resource_released_session_ids.add(session.result_session_id)
                        self._notify_state_change(group)

        operations = [asyncio.create_task(cleanup_backend(), name=f"backend-cleanup:{session.session_id}")]
        if resources is not None:
            join = asyncio.create_task(cleanup_process(), name=f"process-cleanup:{session.session_id}")
            operations.append(join)
            if group.requires_resource_release:
                group.resource_cleanup_tasks.add(join)
        for operation in operations:
            self._agent_cleanup_tasks.add(operation)
            operation.add_done_callback(self._agent_cleanup_done)
        try:
            await asyncio.wait(operations)
            if group.requires_resource_release:
                for operation in operations:
                    operation.result()
        finally:
            # A cancellation-resistant process join stays owned in the task set,
            # and cannot hold up logical retirement or Shard shutdown.
            for operation in operations:
                if not operation.done():
                    operation.cancel()
            if resources is not None:
                resources.process_wait.cancel()
            for ir in irs:
                if not ir.backend_started:
                    ir.runner_task = None
            session.live_irs.difference_update(ir for ir in irs if not ir.backend_started)
            session.queued_irs.clear()
            metadata, session.cleanup_native_outcome = session.cleanup_native_outcome, None
            if metadata is not None:
                try:
                    self._generation_backend.record_session_outcome(session.session_id, metadata)
                except Exception as error:
                    recorder = getattr(self._generation_backend, "_native_replay", None)
                    if recorder is not None:
                        recorder.record_gap(error)
            if session.forest is not None:
                session.trace.record_states(session.forest, retrying=session.retrying)
            session.forest = None
            session.resp_state_hash_by_request_id.clear()
            session.resources = None
            if not session.retrying and not session.cleanup_observed:
                session.cleanup_observed = True
                if session.cleanup_succeeded:
                    self._observe_session(session, "rollout", "completed", is_terminal=True)
                else:
                    failure = session.cleanup_failure
                    if session.observation is not None:
                        session.observation.failure = failure
                    self._observe_session(
                        session,
                        "rollout",
                        "cancelled" if failure[1] == "selection" else "failed",
                        is_terminal=True,
                        reason_code=failure[0],
                        category=failure[1],
                        reason=failure[2],
                    )

    async def _drop_group(self, group: ResidentGroup) -> None:
        """Discard a group and release every Session owner."""

        group_id = group.group_id
        if self._groups.get(group_id) is not group:
            return
        sessions = tuple(group.sessions)
        failure = (
            ("group_member_failed", "selection", "another session in the group failed")
            if group.dropped or group.first_error() is not None
            else group.stop_reason
        )
        cleanup_outcomes = await asyncio.gather(
            *(self._finish_session(session, None, failure=failure) for session in sessions),
            return_exceptions=True,
        )
        if group.replay:
            await asyncio.wait_for(group.replay.discard(), _AGENT_CLEANUP_TIMEOUT_S)
        # Driver-side drop accounting can only see delivered results. Retire
        # successful exports still owned by this shard before deleting them.
        # A result already taken by an RPC is the driver's responsibility.
        for cell in group.result_cells.values():
            if isinstance(cell.payload, SessionExportTransport):
                self._trajectory_recorder.record_export_failure(
                    cell.payload.exports,
                    group_id=group_id,
                    rollout_mode=group.rollout_mode,
                    reason="group discarded before export delivery",
                    reason_code="group_discarded_before_delivery",
                    category="selection",
                )
        await self._collect_resource_release(group)
        self._groups.pop(group_id, None)
        self._notify_state_change()
        for outcome in cleanup_outcomes:
            if isinstance(outcome, BaseException):
                raise outcome
        if group.eager_session_generation and group.eager_failure is not None:
            # A member may already have retired before a sibling's controlled
            # drop reaches us. Its fatal result must survive that drop; the
            # committed physical receipt remains replayable on the next RPC.
            raise group.eager_failure


def _session_shard_count(config: Namespace) -> int:
    count = getattr(config, "agentic_session_shard_count", None)
    if count is None:
        return _DEFAULT_SESSION_SHARD_COUNT
    if type(count) is not int or count <= 0:
        raise ValueError("--agentic-session-shard-count must be a positive integer.")
    return count


def _session_shard_worker_node_ids(shard_count: int) -> Tuple[str, ...]:
    # Use total resources: training placement groups may already own the GPUs.
    # A GPU-bearing head is also a compute worker and must not be omitted.
    workers = [node for node in ray.nodes() if node.get("Alive") and node.get("Resources", {}).get("GPU", 0) > 0]
    if len(workers) != shard_count:
        raise RuntimeError(
            f"Configured {shard_count} SessionShards but found {len(workers)} alive GPU workers; "
            "explicit Shard placement requires one Shard per worker."
        )
    for node in workers:
        if node["Resources"].get("CPU", 0) < _SESSION_SHARD_NUM_CPUS:
            raise RuntimeError(
                f"GPU worker {node['NodeID']} cannot host a SessionShard: "
                f"requires {_SESSION_SHARD_NUM_CPUS} total CPUs."
            )
    return tuple(sorted(node["NodeID"] for node in workers))


def create_agentic_session_shards(
    config: Namespace,
    admission_coordinator: Any,
) -> Tuple[Tuple[str, Any], ...]:
    """Create the named Shard fleet for one Serve deployment.

    Every Shard is the resource-visible actor that directly owns its short-
    lived Session records and agent processes.
    """

    shard_count = _session_shard_count(config)
    worker_node_ids = (
        _session_shard_worker_node_ids(shard_count)
        if getattr(config, "agentic_session_shard_count", None) is not None
        else None
    )
    shard_entries: list[tuple[str, Any]] = []
    shard_config = shard_generation_args(config)
    # The driver can join an existing Ray job before choosing its replay run.
    shard_env = {**_AGENTIC_SHARD_ALLOCATOR_ENV, **replay_manager.reference_environment()}
    try:
        for placement in range(shard_count):
            actor_name = agentic_session_shard_name(placement)
            shard = AgenticSessionShard.options(
                name=actor_name,
                # Pure control-plane heads advertise zero CPU and cannot host process owners.
                num_cpus=_SESSION_SHARD_NUM_CPUS,
                max_restarts=0,
                scheduling_strategy=(
                    NodeAffinitySchedulingStrategy(node_id=worker_node_ids[placement], soft=False)
                    if worker_node_ids is not None
                    else "SPREAD"
                ),
                runtime_env={"env_vars": shard_env},
            ).remote(
                shard_config,
                admission_coordinator,
            )
            shard_entries.append((actor_name, shard))
        if worker_node_ids is not None:
            actual_node_ids = tuple(
                ray.get(
                    [shard.runtime_node_id.remote() for _name, shard in shard_entries],
                    timeout=_SESSION_SHARD_STARTUP_TIMEOUT_S,
                )
            )
            if actual_node_ids != worker_node_ids or len(set(actual_node_ids)) != shard_count:
                raise RuntimeError(
                    f"SessionShard worker coverage mismatch: expected {worker_node_ids}, actual {actual_node_ids}."
                )
            logger.info("Agentic SessionShards cover all %s GPU workers: %s", shard_count, actual_node_ids)
    except BaseException:
        _shutdown_agentic_session_shards(tuple(handle for _name, handle in shard_entries))
        raise
    return tuple(shard_entries)


@serve.deployment
@serve.ingress(app)
class AgenticChatAPIService:
    """Multi-protocol agentic ingress and deployment-owned SessionShard
    directory."""

    def __init__(
        self,
        args: Namespace,
        session_shards: Tuple[Tuple[str, Any], ...],
        admission_coordinator: Optional[Any],
    ) -> None:
        self.args = args
        self._session_shards = dict(session_shards)
        self._admission_coordinator = admission_coordinator

    def _shard_handle(self, session_id: str) -> Any:
        actor_name = session_id.rsplit(".session-", maxsplit=1)[0]
        return self._session_shards[actor_name]

    async def _complete_generation(
        self,
        *,
        shard: Any,
        session_id: str,
        normalized: dict[str, Any],
        trace_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        with tracing.stage(
            "relax.agentic_chatapi", parent=None, parent_headers=trace_headers, active=tracing.enabled()
        ) as span:
            headers = span.headers()
            try:
                response = await shard.chat.remote(
                    session_id=session_id,
                    messages=normalized["messages"],
                    tools=normalized["tools"],
                    chat_template_kwargs=normalized["chat_template_kwargs"],
                    max_completion_tokens=normalized["max_completion_tokens"],
                    stop=normalized["stop"],
                    seed=normalized["seed"],
                    logprobs=normalized["logprobs"],
                    reasoning=normalized.get("reasoning"),
                    **({"trace_headers": headers} if headers else {}),
                )
            except (ray.exceptions.RayTaskError, ray.exceptions.TaskCancelledError) as error:
                if not _is_ray_task_cancelled(error):
                    raise
                response = _error_result(
                    "client disconnected before agentic completion was produced",
                    code="client_disconnect",
                    status_code=499,
                    error_type="client_disconnect",
                )
            if error := response.get("error"):
                span.mark_error(RuntimeError(error["message"]))
                return response
            remote_return_at = time.time()
            response_ready_at = time.time()
            # Buffered SSE records terminal-response readiness here. Socket flush
            # may happen later and is intentionally outside the Shard trace.
            http_return_at = time.time()
            try:
                await shard.mark_chat_service_response_ready.remote(
                    session_id=session_id,
                    request_id=response["request_id"],
                    remote_return_at=remote_return_at,
                    response_ready_at=response_ready_at,
                    http_return_at=http_return_at,
                )
            except Exception as error:
                logger.warning(
                    "Failed to record agentic service response trace for session=%s request=%s: %s",
                    session_id,
                    response["request_id"],
                    error,
                )
            return response

    async def _handle_generation_request(
        self,
        request: Request,
        *,
        normalizer: Callable[[dict[str, Any]], dict[str, Any]],
        render_json: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]],
        render_sse: Callable[[dict[str, Any], dict[str, Any]], str],
        error_response: Callable[[dict[str, Any]], JSONResponse],
        connected_frame: str,
        heartbeat_frame: str,
    ) -> Response:
        try:
            payload = await request.json()
        except ClientDisconnect:
            return error_response(
                _error_result(
                    "client disconnected before agentic request body was read",
                    code="client_disconnect",
                    status_code=499,
                    error_type="client_disconnect",
                )
            )
        except ValueError as error:
            return error_response(_error_result(f"Invalid request body: {error}", param="body"))
        try:
            if not isinstance(payload, dict):
                raise AgenticChatRequestError("request body must be a JSON object", param="body")
            stream = payload.get("stream", False)
            normalized = normalizer(payload)
            session_id = _session_id_from_request(request)
        except AgenticChatRequestError as error:
            return error_response(_error_from_exception(error))
        try:
            shard = self._shard_handle(session_id)
        except KeyError:
            return error_response(_error_from_exception(_session_discarded_error(session_id)))

        async def complete_generation() -> dict[str, Any]:
            try:
                return await self._complete_generation(
                    shard=shard,
                    session_id=session_id,
                    normalized=normalized,
                    trace_headers={
                        k: request.headers[k] for k in ("traceparent", "tracestate") if k in request.headers
                    },
                )
            except Exception as error:
                logger.warning("Agentic completion failed: %s", error, exc_info=True)
                return _internal_error_result("Internal error while handling agentic request.")

        if stream:
            return StreamingResponse(
                _buffered_sse_events(
                    completion_factory=complete_generation,
                    render_terminal=lambda result: render_sse(result, payload),
                    connected_frame=connected_frame,
                    heartbeat_frame=heartbeat_frame,
                ),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        result = await complete_generation()
        if result.get("error"):
            return error_response(result)
        try:
            return JSONResponse(render_json(result, payload))
        except Exception as error:
            logger.warning("Agentic JSON rendering failed: %s", error, exc_info=True)
            return error_response(_internal_error_result("Internal error while rendering agentic response."))

    @app.get("/health")
    @app.get("/healthz")
    async def healthz(self) -> dict[str, Any]:
        snapshots = await asyncio.gather(*(shard.health.remote() for shard in self._session_shards.values()))
        return {"ok": True, "shards": snapshots}

    @app.get("/debug_state")
    async def debug_state(self) -> dict[str, Any]:
        snapshots = await asyncio.gather(*(shard.debug_state.remote() for shard in self._session_shards.values()))
        return {
            "totals": {
                "group_count": sum(snapshot["group_count"] for snapshot in snapshots),
                "session_count": sum(snapshot["session_count"] for snapshot in snapshots),
                "retained_request_count": sum(snapshot["retained_request_count"] for snapshot in snapshots),
                "backend_request_count": sum(snapshot["backend_request_count"] for snapshot in snapshots),
                "live_process_count": sum(snapshot["live_process_count"] for snapshot in snapshots),
            },
            "shards": snapshots,
        }

    @app.get("/models")
    @app.get("/v1/models")
    async def models(self) -> JSONResponse:
        checkpoint = self.args.hf_checkpoint
        model_id = Path(checkpoint).name if isinstance(checkpoint, str) and checkpoint else None
        data = []
        if model_id is not None:
            data.append(
                {
                    "id": model_id,
                    "object": "model",
                    "created": 0,
                    "owned_by": "relax",
                }
            )
        return JSONResponse({"object": "list", "data": data})

    @app.post("/")
    @app.post("/chat/completions")
    @app.post("/v1/chat/completions")
    @_resolve_fastapi_request_endpoint
    async def chat_completions(self, request: Request) -> Response:
        """Normalize and forward one Chat Completions request."""

        return await self._handle_generation_request(
            request,
            normalizer=_normalized_chat_request,
            render_json=_chat_completion_payload,
            render_sse=_chat_sse_payload,
            error_response=_openai_error_response,
            connected_frame=": connected\n\n",
            heartbeat_frame=": heartbeat\n\n",
        )

    @app.post("/responses")
    @app.post("/v1/responses")
    @_resolve_fastapi_request_endpoint
    async def responses(self, request: Request) -> Response:
        """Normalize and forward one OpenAI Responses request."""

        return await self._handle_generation_request(
            request,
            normalizer=_normalized_responses_request,
            render_json=_responses_response_payload,
            render_sse=_responses_sse_payload,
            error_response=_openai_error_response,
            connected_frame=": connected\n\n",
            heartbeat_frame=": heartbeat\n\n",
        )

    @app.post("/messages")
    @app.post("/v1/messages")
    @_resolve_fastapi_request_endpoint
    async def messages(self, request: Request) -> Response:
        """Normalize and forward one Anthropic Messages request."""

        ping_frame = _sse_event("ping", {"type": "ping"})
        return await self._handle_generation_request(
            request,
            normalizer=_normalized_anthropic_request,
            render_json=_anthropic_message_payload,
            render_sse=_anthropic_sse_payload,
            error_response=_anthropic_error_response,
            connected_frame=ping_frame,
            heartbeat_frame=ping_frame,
        )

    async def runtime_resources(self) -> tuple[Tuple[Tuple[str, Any], ...], Optional[Any]]:
        """Lend Shards and their shared admission Coordinator to Runtime."""

        return tuple(self._session_shards.items()), self._admission_coordinator


def deploy_agentic_chat_api_services(
    *,
    config: Namespace,
    runtime_env: dict[str, Any] | None,
) -> None:
    """Create Shards and bind their handles into Ray Serve.

    Request and Serve capacities are derived from the Agentic configuration.
    """

    from relax.distributed.ray.rollout import _resolve_sglang_config, _start_router

    resolved_config = _resolve_sglang_config(config)
    router_ip, router_port = _start_router(
        config,
        has_pd_disaggregation=resolved_config.models[0].has_pd_disaggregation,
        force_new=False,
    )
    if router_ip is not None:
        config.sglang_router_ip = router_ip
        config.sglang_router_port = router_port

    global _DEPLOYED_ADMISSION_COORDINATOR, _DEPLOYED_SESSION_SHARDS

    shard_entries: Tuple[Tuple[str, Any], ...] = ()
    admission_coordinator = None
    try:
        admission_coordinator = AdmissionCoordinator.options(num_cpus=0, max_restarts=0).remote(config)
        ray.get(admission_coordinator.start.remote())
        shard_entries = create_agentic_session_shards(
            config=config,
            admission_coordinator=admission_coordinator,
        )
        deployment = AgenticChatAPIService.options(
            num_replicas=_session_shard_count(config),
            max_ongoing_requests=_AGENTIC_CHAT_MAX_ONGOING_REQUESTS,
            ray_actor_options={"runtime_env": runtime_env},
        )
        serve.run(
            deployment.bind(config, shard_entries, admission_coordinator),
            name=AGENTIC_CHAT_API_SERVICE_NAME,
            route_prefix=AGENTIC_CHAT_API_ROUTE_PREFIX,
        )
        _DEPLOYED_ADMISSION_COORDINATOR = admission_coordinator
        _DEPLOYED_SESSION_SHARDS = tuple(handle for _name, handle in shard_entries)
    except BaseException:
        _shutdown_agentic_session_shards(tuple(handle for _name, handle in shard_entries))
        _shutdown_admission_coordinator(admission_coordinator)
        raise


def shutdown_agentic_chat_api_services() -> None:
    """Delete Serve ingress and join Shards after Runtime borrowers stop."""

    global _DEPLOYED_ADMISSION_COORDINATOR, _DEPLOYED_SESSION_SHARDS

    admission_coordinator = _DEPLOYED_ADMISSION_COORDINATOR
    _DEPLOYED_ADMISSION_COORDINATOR = None
    deployed_shards = _DEPLOYED_SESSION_SHARDS
    _DEPLOYED_SESSION_SHARDS = None
    try:
        serve.delete(AGENTIC_CHAT_API_SERVICE_NAME)
    except Exception as error:
        logger.warning("Failed to delete Agentic Serve ingress during shutdown: %s", error)
    finally:
        shards = list(deployed_shards) if deployed_shards is not None else []
        if deployed_shards is None:
            for index in range(_DEFAULT_SESSION_SHARD_COUNT):
                try:
                    shards.append(ray.get_actor(agentic_session_shard_name(index)))
                except Exception:
                    continue
        _shutdown_agentic_session_shards(tuple(shards))
        _shutdown_admission_coordinator(admission_coordinator)


def _shutdown_admission_coordinator(coordinator: Optional[Any]) -> None:
    if coordinator is None:
        return
    try:
        ray.get(coordinator.shutdown.remote(), timeout=_ADMISSION_SHUTDOWN_TIMEOUT_S)
    except Exception as error:
        logger.warning("Failed to join Agentic admission coordinator: %s", error)
    finally:
        try:
            ray.kill(coordinator, no_restart=True)
        except Exception as error:
            logger.warning("Failed to kill Agentic admission coordinator: %s", error)


def _shutdown_agentic_session_shards(shards: Tuple[Any, ...]) -> None:
    """Join every Shard within one deadline before killing remaining owners."""

    if not shards:
        return
    deadline = time.monotonic() + _RESOURCE_CLEANUP_TIMEOUT_S + 3 * _SHUTDOWN_CLEANUP_GRACE_S
    pending = []
    try:
        for shard in shards:
            try:
                pending.append(shard.shutdown.remote())
            except Exception as error:
                logger.warning("Failed to submit Agentic SessionShard shutdown: %s", error)
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            ready, pending = ray.wait(pending, num_returns=1, timeout=remaining)
            if not ready:
                break
            for ref in ready:
                try:
                    ray.get(ref)
                except Exception as error:
                    # One failed Shard must not cancel other Shards' final close
                    # attempts or recorder flushes.
                    logger.warning("Failed to join Agentic SessionShard: %s", error)
        if pending:
            logger.warning("Agentic fleet shutdown deadline left %s unfinished Shards", len(pending))
    finally:
        for shard in shards:
            try:
                ray.kill(shard, no_restart=True)
            except Exception as error:
                logger.warning("Failed to kill Agentic SessionShard: %s", error)
