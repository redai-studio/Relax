# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Runtime control plane over group-affine Ray SessionShards."""

from __future__ import annotations

import asyncio
import base64
import os
import threading
import time
import uuid
from argparse import Namespace
from concurrent.futures import Executor
from dataclasses import dataclass, field
from functools import partial
from io import BytesIO
from typing import Any, Awaitable, Callable, Dict, List, Literal, Sequence, Tuple, cast

import httpx
import numpy as np
import ray
import torch

from relax.agentic import AGENTIC_CHAT_API_SERVICE_NAME, format_agentic_status
from relax.agentic.config import AgenticConfig
from relax.agentic.inventory import InventoryRecorder
from relax.agentic.pipeline import (
    GroupExport,
    GroupInput,
    MissingSessionResourceReceipt,
    RecoverableSessionFailure,
    RuntimeGroupError,
    SampleExport,
    SessionExport,
    SessionExportTransport,
    SessionShardProgress,
    SessionSpec,
    TrainingFieldArtifact,
    UnconfirmedSessionResources,
)
from relax.agentic.pipeline.chat_template import render_prompt
from relax.agentic.pipeline.session_capacity import SessionCapacity, SessionReservation
from relax.agentic.profile import mark_sample_agentic_event
from relax.agentic.session.state import _multimodal_inputs_from_messages, check_messages
from relax.agentic.startup_metrics import aggregate_first_request_metrics
from relax.backends.sglang.admin_auth import admin_request_headers, get_engine_admin_headers
from relax.distributed.replay_manager import replay_data_manager, rollout_kinds
from relax.distributed.replay_manager.backend.sglang import post_generation_request
from relax.engine.rollout import on_policy_distillation as opd
from relax.utils import tracing
from relax.utils.agentic_obs.records import utc_now
from relax.utils.async_utils import finish_before_cancellation
from relax.utils.http_utils import (
    get,
    init_http_client,
    is_abort_acknowledged,
    is_expected_sglang_499,
    is_router_no_available_workers,
    is_router_upstream_failure,
    post,
    router_routing_policies,
    router_uses_pd_disaggregation,
    router_worker_base_urls,
)
from relax.utils.logging_utils import get_logger
from relax.utils.model_assets import get_local_model_assets, load_model_assets
from relax.utils.multimodal.config import MultimodalConfig
from relax.utils.s3_model_loader import prepare_model_maybe_update_args
from relax.utils.score_centering import (
    _decode_logprob_arrays,
    configure_score_centering_request,
    parse_score_centering_response,
    resolve_score_centering_vocab_size,
    score_centering_enabled,
)
from relax.utils.types import Sample


logger = get_logger(__name__)
_CLEANUP_GRACE_S = 5.0
_RESOURCE_CLEANUP_GRACE_S = 300.0
_RESAMPLE_ABORT_TIMEOUT_S = 10.0
_PD_TRANSPORT_CODES = ("prefill_server_error", "decode_server_error")


def _pd_failure_headers(response: httpx.Response) -> tuple[str, str]:
    cleanup = "unconfirmed" if response.headers.get("x-sglang-pd-cleanup") == "unconfirmed" else "unknown"
    code = response.headers.get("x-smg-error-code")
    return cleanup, code if code in _PD_TRANSPORT_CODES else "unknown"


def is_unconfirmed_pd_transport(error: httpx.HTTPStatusError) -> bool:
    """Only router headers on a 502 establish an unconfirmed dispatch."""
    cleanup, code = _pd_failure_headers(error.response)
    return error.response.status_code == 502 and cleanup == "unconfirmed" and code in _PD_TRANSPORT_CODES


def _http_failure_metadata(error: httpx.HTTPStatusError) -> tuple[str, str]:
    """Keep only bounded, protocol-owned fields from an untrusted error
    body."""
    cleanup = "unknown"
    code = "unknown"
    try:
        cleanup, code = _pd_failure_headers(error.response)
        if len(error.response.content) <= 16384:
            body = error.response.json()
            detail = body.get("error") if isinstance(body, dict) else None
            value = detail.get("code") if isinstance(detail, dict) else None
            if value in (*_PD_TRANSPORT_CODES, "prefill_internal_error", "no_available_workers"):
                code = value
            elif error.response.status_code == 424 and value == "pd_cancellation_unconfirmed":
                # This router response does not carry the cleanup header.
                code = value
                cleanup = "unconfirmed"
    except Exception:
        # Diagnostics must not replace the original HTTP error.
        pass
    return cleanup, code


@dataclass(frozen=True)
class AgenticCompilerResources:
    """CPU resources shared by one message compiler."""

    tokenizer: Any
    processor: Any
    cpu_executor: Executor
    processor_pool: Any | None = None

    def shutdown(self) -> None:
        if self.processor_pool is not None:
            self.processor_pool.shutdown(wait=False)


def load_agentic_compiler_resources(args: Namespace) -> AgenticCompilerResources:
    """Load compiler resources used by one SessionShard."""
    from relax.utils.data.processing_utils import configure_encode_executor, load_processor, load_tokenizer

    prepare_model_maybe_update_args(args, completeness="metadata")
    tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
    processor = load_processor(args.hf_checkpoint, trust_remote_code=True)
    cpu_executor = configure_encode_executor(args.encode_max_workers)
    processor_pool = None
    if args.mm_processor_pool_size > 0:
        from relax.utils.data.processor_pool import ProcessorPool

        processor_pool = ProcessorPool(
            model_path=args.hf_checkpoint,
            pool_size=args.mm_processor_pool_size,
            trust_remote_code=True,
        )
    return AgenticCompilerResources(
        tokenizer=tokenizer,
        processor=processor,
        cpu_executor=cpu_executor,
        processor_pool=processor_pool,
    )


def _normalize_multimodal_inputs_sync(
    multimodal_inputs: dict[str, Any] | None,
    processor: Any,
    use_audio_in_video: bool,
    multimodal_config: Any | None = None,
) -> tuple[dict[str, Any] | None, dict[str, float]]:
    if not multimodal_inputs:
        return None, {}

    images = list(multimodal_inputs.get("images") or [])
    videos = list(multimodal_inputs.get("videos") or [])
    audio_items = list(multimodal_inputs.get("audio") or [])
    content = [
        {"type": modality, modality: value}
        for modality, values in (("image", images), ("video", videos), ("audio", audio_items))
        for value in values
        if value is not None
    ]
    if not content:
        return None, {}
    if processor is None:
        raise RuntimeError("Agentic multimodal inputs require a processor loaded from the model checkpoint.")
    from relax.utils.data.processing_utils import process_vision_info

    started_at = time.monotonic()
    return process_vision_info(
        [{"role": "user", "content": content}], processor, use_audio_in_video, multimodal_config
    ), {"process_vision_info_elapsed_s": time.monotonic() - started_at}


@dataclass
class EncodedMessages:
    """Compiler output consumed by SessionForest and the generation backend."""

    train_prompt_ids: list[int]
    backend_prompt_ids: list[int]
    backend_image_data: list[str] = field(default_factory=list)
    backend_audio_data: list[str] = field(default_factory=list)
    backend_video_data: list[str] = field(default_factory=list)
    multimodal_train_inputs: dict[str, Any] | None = None
    timing: dict[str, float] = field(default_factory=dict)
    generation_prompt: str | None = None


@dataclass
class BackendGenerateResult:
    """One SGLang-shaped generation attempt for a stable IR."""

    new_tokens: list[int]
    new_log_probs: list[float]
    finish_type: str
    meta_info: dict[str, Any]
    elapsed: float
    new_topk_token_ids: np.ndarray | None = None
    new_topk_log_probs: np.ndarray | None = None
    new_topk_support_complete: np.ndarray | None = None
    raw_output_ids: list[int] | None = None


class BackendContextLengthExceededError(RuntimeError):
    """The generation backend rejected a request whose context is too long."""


class BackendRequestConflictError(RuntimeError):
    """An earlier generation still owns this backend request ID."""


class BackendDuplicateRequestError(httpx.HTTPStatusError):
    """SGLang rejected this submission because its physical RID was already in
    use."""


class SGLangMessageCompiler:
    """Message compiler used by the Shard-owned SGLang adapter."""

    def __init__(
        self,
        *,
        tokenizer: Any,
        processor: Any,
        processor_pool: Any | None = None,
        apply_chat_template_kwargs: dict[str, Any] | None = None,
        reasoning_parser: str | None = None,
        use_audio_in_video: bool = False,
        multimodal_config: Any | None = None,
        cpu_executor: Executor,
    ) -> None:
        self.tokenizer = tokenizer
        assets, _ = get_local_model_assets(getattr(tokenizer, "name_or_path", None))
        self.template_adapter = getattr(assets, "AGENTIC_CHAT_TEMPLATE", None)
        tool_parser = getattr(assets, "AGENTIC_TOOL_PARSER", None)
        self.tool_parser_adapter = load_model_assets(*tool_parser) if tool_parser else None
        self.processor = processor
        self.processor_pool = processor_pool
        self.apply_chat_template_kwargs = apply_chat_template_kwargs or {}
        self.use_audio_in_video = use_audio_in_video
        self.multimodal_config = multimodal_config
        self.cpu_executor = cpu_executor
        self._capture_generation_prompt = callable(
            getattr(self.template_adapter, "visible_content_token_spans", None)
        ) or callable(getattr(self.template_adapter, "should_force_reasoning", None))
        if not self._capture_generation_prompt and reasoning_parser:
            from sglang.srt.parser.reasoning_parser import ReasoningParser

            self._capture_generation_prompt = hasattr(ReasoningParser, "for_generation")

    def _build_prompt_sync(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any] | None,
        observation: bool = False,
        previous_message: dict[str, Any] | None = None,
        previous_token: int | None = None,
        image_count: int = 0,
    ) -> tuple[str, list[int], int, dict[str, float], str | None]:
        from relax.utils.data.processing_utils import encode_rollout_prompt

        template_started_at = time.monotonic()
        prompt_text, prefix, generation_prompt = render_prompt(
            self.tokenizer,
            messages,
            tools,
            chat_template_kwargs or {},
            template_adapter=self.template_adapter,
            capture_generation_prompt=self._capture_generation_prompt,
            observation=observation,
            previous_message=previous_message,
            previous_token=previous_token,
        )
        template_elapsed_s = time.monotonic() - template_started_at

        tokenize_started_at = time.monotonic()
        trim_length = len(encode_rollout_prompt(self.tokenizer, prefix, 0)) if prefix else 0
        backend_prompt_ids = encode_rollout_prompt(self.tokenizer, prompt_text, image_count)
        if trim_length:
            backend_prompt_ids = backend_prompt_ids[trim_length:]
        if observation and generation_prompt:
            # The delta compiler drops the dummy prefix before sending this turn.
            header_start = len(prompt_text) - len(generation_prompt)
            if not backend_prompt_ids or not prompt_text.startswith(prefix, 0, header_start):
                generation_prompt = None
        return (
            prompt_text,
            backend_prompt_ids,
            trim_length,
            {
                "apply_chat_template_elapsed_s": template_elapsed_s,
                "tokenizer_encode_elapsed_s": time.monotonic() - tokenize_started_at,
            },
            generation_prompt,
        )

    async def _run_processor_async(
        self,
        prompt_text: str,
        multimodal_inputs: dict[str, Any],
        *,
        trim_length: int = 0,
    ) -> tuple[list[int], dict[str, Any] | None, dict[str, float]]:
        loop = asyncio.get_running_loop()
        started_at = time.monotonic()
        if self.processor_pool is not None:
            from relax.utils.data.processor_pool import prepare_mm_inputs_for_ipc, process_sample_in_worker

            mm_inputs_ipc = prepare_mm_inputs_for_ipc(multimodal_inputs)
            processor_kwargs = {
                "use_audio_in_video": self.use_audio_in_video,
                "return_mm_token_type_ids": False,
            }
            train_prompt_ids, multimodal_train_inputs = await loop.run_in_executor(
                self.processor_pool.executor,
                process_sample_in_worker,
                prompt_text,
                mm_inputs_ipc,
                processor_kwargs,
            )
            train_prompt_ids = list(train_prompt_ids)
        else:

            def _run_processor_sync():
                from relax.utils.data.processing_utils import (
                    adapt_processor_kwargs,
                    expand_kimi_k25_placeholders,
                    extract_processor_input_ids,
                    remap_mm_train_inputs,
                )

                processor_kwargs = adapt_processor_kwargs(
                    self.processor,
                    multimodal_inputs,
                    {
                        "use_audio_in_video": self.use_audio_in_video,
                        "return_mm_token_type_ids": False,
                    },
                )
                processor_output = self.processor(text=prompt_text, **processor_kwargs)
                prompt_ids = extract_processor_input_ids(processor_output)
                train_inputs = {
                    key: (torch.from_numpy(value) if isinstance(value, np.ndarray) else value)
                    for key, value in processor_output.items()
                    if key not in {"input_ids", "attention_mask"}
                } or None
                train_inputs = remap_mm_train_inputs(self.processor, train_inputs)
                prompt_ids = expand_kimi_k25_placeholders(self.processor, prompt_ids, train_inputs)
                return prompt_ids, train_inputs

            train_prompt_ids, multimodal_train_inputs = await loop.run_in_executor(
                self.cpu_executor,
                _run_processor_sync,
            )

        if trim_length:
            train_prompt_ids = train_prompt_ids[trim_length:]
        return (
            train_prompt_ids,
            multimodal_train_inputs,
            {"processor_elapsed_s": time.monotonic() - started_at},
        )

    async def _encode_media_async(
        self,
        multimodal_inputs: dict[str, Any] | None,
    ) -> tuple[list[str], list[str], list[str], dict[str, float]]:
        if not multimodal_inputs:
            return [], [], [], {}
        started_at = time.monotonic()
        images = multimodal_inputs.get("images") or []
        videos = multimodal_inputs.get("videos") or []
        audio_items = list(multimodal_inputs.get("audio") or [])

        from relax.utils.data.processing_utils import (
            encode_audio_for_rollout_engine,
            encode_image_for_rollout_engine,
            encode_video_tensor_for_rollout_engine,
        )

        loop = asyncio.get_running_loop()
        tasks = [loop.run_in_executor(self.cpu_executor, encode_image_for_rollout_engine, image) for image in images]
        tasks.extend(
            loop.run_in_executor(
                self.cpu_executor,
                encode_video_tensor_for_rollout_engine,
                video,
            )
            for video in videos
        )
        for audio in audio_items:
            if isinstance(audio, tuple) and len(audio) == 2:
                waveform, sample_rate = audio
                tasks.append(
                    loop.run_in_executor(
                        self.cpu_executor,
                        encode_audio_for_rollout_engine,
                        waveform,
                        sample_rate,
                    )
                )

        if not tasks:
            return [], [], [], {}

        results = await asyncio.gather(*tasks)
        offset = 0
        image_data = results[offset : offset + len(images)]
        offset += len(images)
        video_data = results[offset : offset + len(videos)]
        offset += len(videos)
        audio_data = list(results[offset:])
        return image_data, audio_data, video_data, {"media_encode_elapsed_s": time.monotonic() - started_at}

    async def _encode(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any] | None,
        multimodal_inputs: dict[str, Any] | None,
        observation: bool = False,
        previous_message: dict[str, Any] | None = None,
        previous_token: int | None = None,
    ) -> EncodedMessages:
        total_started_at = time.monotonic()
        order_fn = getattr(self.template_adapter, "order_messages", None)
        if callable(order_fn):
            ordered_messages = order_fn(messages, previous_message if observation else None)
            if ordered_messages != messages:
                messages = ordered_messages
                if multimodal_inputs is not None:
                    rebuilt = _multimodal_inputs_from_messages(ordered_messages)
                    if rebuilt is not None:
                        multimodal_inputs = rebuilt
        image_count = sum(1 for value in ((multimodal_inputs or {}).get("images") or ()) if value is not None)
        loop = asyncio.get_running_loop()
        prompt_future = loop.run_in_executor(
            self.cpu_executor,
            self._build_prompt_sync,
            messages,
            tools,
            chat_template_kwargs,
            observation,
            previous_message,
            previous_token,
            image_count,
        )
        if multimodal_inputs is not None:
            multimodal_future = loop.run_in_executor(
                self.cpu_executor,
                _normalize_multimodal_inputs_sync,
                multimodal_inputs,
                self.processor,
                self.use_audio_in_video,
                self.multimodal_config,
            )
        else:
            multimodal_future = None

        normalized_multimodal_inputs = None
        multimodal_timing: dict[str, float] = {}
        if multimodal_future is None:
            prompt_result = await prompt_future
        else:
            prompt_result, multimodal_result = await asyncio.gather(prompt_future, multimodal_future)
            normalized_multimodal_inputs, multimodal_timing = multimodal_result
        prompt_text, backend_prompt_ids, trim_length, prompt_timing, generation_prompt = prompt_result
        has_media = normalized_multimodal_inputs is not None and any(
            normalized_multimodal_inputs.get(key) for key in ("images", "videos", "audio")
        )

        train_prompt_ids = backend_prompt_ids
        multimodal_train_inputs = None
        processor_timing: dict[str, float] = {}
        media_timing: dict[str, float] = {}
        image_data: list[str] = []
        audio_data: list[str] = []
        video_data: list[str] = []

        if has_media:
            processor_result, media_result = await asyncio.gather(
                self._run_processor_async(prompt_text, normalized_multimodal_inputs, trim_length=trim_length),
                self._encode_media_async(normalized_multimodal_inputs),
            )
            train_prompt_ids, multimodal_train_inputs, processor_timing = processor_result
            image_data, audio_data, video_data, media_timing = media_result

        trim_fn = getattr(self.template_adapter, "trim_observation_boundary", None)
        if observation and previous_token is not None and callable(trim_fn):
            train_prompt_ids, backend_prompt_ids = trim_fn(
                self.tokenizer,
                previous_token,
                train_prompt_ids,
                backend_prompt_ids,
            )

        timing = {
            key: value
            for timings in (prompt_timing, multimodal_timing, processor_timing, media_timing)
            for key, value in timings.items()
        }
        timing["total_elapsed_s"] = time.monotonic() - total_started_at
        return EncodedMessages(
            train_prompt_ids=train_prompt_ids,
            backend_prompt_ids=backend_prompt_ids,
            backend_image_data=image_data,
            backend_audio_data=audio_data,
            backend_video_data=video_data,
            multimodal_train_inputs=multimodal_train_inputs,
            timing=timing,
            generation_prompt=generation_prompt,
        )

    async def encode_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any] | None = None,
        multimodal_inputs: dict[str, Any] | None = None,
    ) -> EncodedMessages:
        return await self._encode(
            messages,
            tools=tools,
            chat_template_kwargs=chat_template_kwargs,
            multimodal_inputs=multimodal_inputs,
        )

    async def encode_observation_delta(
        self,
        messages_delta: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any] | None = None,
        multimodal_inputs: dict[str, Any] | None = None,
        previous_message: dict[str, Any] | None = None,
        previous_token: int | None = None,
    ) -> EncodedMessages:
        return await self._encode(
            messages_delta,
            tools=tools,
            chat_template_kwargs=chat_template_kwargs,
            multimodal_inputs=multimodal_inputs,
            observation=True,
            previous_message=previous_message,
            previous_token=previous_token,
        )


def _sanitize_output_tokens(tokens: list[int], tokenizer: Any, processor: Any) -> list[int]:
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        return tokens
    sanitized = tokens
    for token_name in ("image_token_id", "audio_token_id", "video_token_id"):
        special_token_id = getattr(tokenizer, token_name, None)
        if special_token_id is not None:
            sanitized = [pad_token_id if token == special_token_id else token for token in sanitized]
    if processor is not None:
        from relax.utils.data.processing_utils import sanitize_kimi_k25_response_tokens

        sanitized = sanitize_kimi_k25_response_tokens(processor, sanitized)
    return sanitized


def _is_context_length_error(error: httpx.HTTPStatusError) -> bool:
    if error.response.status_code != 400:
        return False
    response_text = error.response.text or ""
    return "maximum context length" in response_text or "Requested token count exceeds" in response_text


def _is_duplicate_request(error: httpx.HTTPStatusError, wire_id: str) -> bool:
    if error.response.status_code != 400:
        return False
    try:
        body = error.response.json()
    except ValueError:
        return False
    detail = body.get("error") if isinstance(body, dict) else None
    return isinstance(detail, dict) and detail.get("message") == f"Duplicate request ID detected: {wire_id}"


@dataclass
class _BackendAttempt:
    wire_id: str
    targets: set[str]
    send_done: asyncio.Event = field(default_factory=asyncio.Event)
    abort_requested: bool = False
    pending_dispatch: bool = False
    require_abort_ack: bool = False


class SGLangBackendAdapter:
    """Shard-owned SGLang compiler and HTTP capability."""

    def __init__(self, args: Namespace) -> None:
        self._args = args
        init_http_client(args)
        self._native_replay = None
        if replay_dir := args.agentic_native_replay_dir:
            from relax.agentic.native_replay import NativeReplayRecorder

            self._native_replay = NativeReplayRecorder(replay_dir)
        self._resources = load_agentic_compiler_resources(args)
        if score_centering_enabled(args):
            resolve_score_centering_vocab_size(args)
        # None reserves a rejected logical ID while its replay cleanup finishes.
        self._requests: dict[str, _BackendAttempt | None] = {}
        # Worker discovery and cleanup must not queue behind routed generation.
        # Managed generation also uses this client and is already bounded by request permits.
        self._managed_http = httpx.AsyncClient(
            timeout=None, limits=httpx.Limits(max_connections=None), trust_env=False
        )
        self.tokenizer = self._resources.tokenizer
        self.compiler = SGLangMessageCompiler(
            tokenizer=self._resources.tokenizer,
            processor=self._resources.processor,
            processor_pool=self._resources.processor_pool,
            apply_chat_template_kwargs=args.apply_chat_template_kwargs,
            reasoning_parser=getattr(args, "agentic_reasoning_parser", None),
            use_audio_in_video=args.use_audio_in_video,
            multimodal_config=MultimodalConfig.from_args(args),
            cpu_executor=self._resources.cpu_executor,
        )
        self.template_adapter = self.compiler.template_adapter
        self.tool_parser_adapter = self.compiler.tool_parser_adapter

    @property
    def _router_url(self) -> str:
        return f"http://{self._args.sglang_router_ip}:{self._args.sglang_router_port}"

    async def generate(
        self,
        *,
        input_ids: list[int],
        sampling_params: dict[str, Any],
        session_id: str | None,
        request_id: str,
        image_data: list[str] | None = None,
        audio_data: list[str] | None = None,
        video_data: list[str] | None = None,
        return_logprob: bool = True,
        collect_score_centering: bool = True,
        evaluation: bool = False,
        routed_experts_start_len: int = 0,
        fail_fast_no_workers: bool = False,
        lora_path: str | None = None,
        engine_url: str | None = None,
        can_resample: Callable[[], bool] | None = None,
        headers: dict[str, str] | None = None,
    ) -> BackendGenerateResult:
        if (lora_path is None) != (engine_url is None):
            raise ValueError("managed generation requires both a version and an engine endpoint")
        # Registration below is synchronous up to the first await. Keep the original
        # owner until its send or abort has settled, including after a lost response.
        if request_id in self._requests:
            raise BackendRequestConflictError(f"Backend request ID is still in use: {request_id}")
        producer = replay_data_manager.register_producer(rollout_kinds(self._args))
        payload = {
            "input_ids": input_ids,
            "sampling_params": sampling_params,
            **producer.request_options(evaluation=evaluation, request_id=request_id),
            "return_logprob": return_logprob,
        }
        sc_sampling_mode = (
            configure_score_centering_request(self._args, payload)
            if return_logprob and collect_score_centering
            else None
        )
        if payload.get("return_routed_experts") and routed_experts_start_len:
            payload["routed_experts_start_len"] = routed_experts_start_len
        if image_data:
            payload["image_data"] = image_data
        if audio_data:
            payload["audio_data"] = list(audio_data)
        if video_data:
            payload["video_data"] = video_data
        if lora_path is not None:
            payload["lora_path"] = lora_path
        if session_id and any(
            policy in ("consistent_hashing", "manual", "session_least_load")
            for policy in router_routing_policies(self._args)
        ):
            headers = {**(headers or {}), "X-SMG-Routing-Key": session_id}
        recorder = getattr(self, "_native_replay", None)
        send = self._managed_post if engine_url else post

        async def post_once(url: str, payload: dict, **kwargs: Any) -> dict:
            if recorder is None:
                return await send(url, payload, **kwargs)
            # A resample has its own wire RID and terminal response or error.
            seq = recorder.record_request(
                payload, session_id=session_id, routing_key=(headers or {}).get("X-SMG-Routing-Key")
            )
            sent_at = time.monotonic()
            try:
                output = await send(url, payload, **kwargs)
            except BaseException as error:
                recorder.record_exception(seq, error, elapsed_s=time.monotonic() - sent_at)
                raise
            recorder.record_response(seq, output, elapsed_s=time.monotonic() - sent_at)
            return output

        started = time.monotonic()
        attempt = _BackendAttempt(payload["rid"], {engine_url} if engine_url else set())
        self._requests[request_id] = attempt
        previous_failure: httpx.HTTPStatusError | None = None
        upstream_failure: httpx.HTTPStatusError | None

        def resample_allowed() -> bool:
            return not attempt.abort_requested and (can_resample is None or can_resample())

        async def post_to_router(url: str, payload: dict, **kwargs: Any) -> dict:
            nonlocal upstream_failure
            # Opening a replay attempt can yield after registering the replacement.
            if attempt.pending_dispatch:
                if not resample_allowed():
                    assert previous_failure is not None
                    raise previous_failure
                attempt.pending_dispatch = False
            # A lost response may already have produced tokens on a worker.
            kwargs["max_retries"] = 1
            try:
                return await post_once(url, payload, **kwargs)
            except httpx.HTTPStatusError as error:
                if is_router_no_available_workers(error):
                    # Pause can race replay cleanup. The router confirmed there is no worker to abort.
                    self._requests[request_id] = None
                    if previous_failure is not None:
                        # The Session's no-worker recovery would restart the original RID.
                        raise previous_failure from error
                elif _is_duplicate_request(error, attempt.wire_id) and not router_uses_pd_disaggregation(self._args):
                    # This submission owns no work on the worker. A concurrent pause
                    # must not abort the earlier generation that actually owns the RID.
                    self._requests[request_id] = None
                    raise BackendDuplicateRequestError(
                        f"SGLang rejected /generate: Duplicate request ID detected: {attempt.wire_id}",
                        request=error.request,
                        response=error.response,
                    ) from error
                elif is_router_upstream_failure(error) and not router_uses_pd_disaggregation(self._args):
                    upstream_failure = error
                raise

        max_resamples = getattr(self._args, "agentic_max_resamples", 1)
        failed_rids: list[str] = []
        try:
            while True:
                upstream_failure = None
                try:
                    output = await post_generation_request(
                        replay_data_manager,
                        post_once if engine_url else post_to_router,
                        f"{engine_url or self._router_url}/generate",
                        payload,
                        headers=headers,
                        fail_fast_no_workers=fail_fast_no_workers,
                    )
                    break
                except httpx.HTTPStatusError as error:
                    if error is not upstream_failure or not attempt.wire_id or not resample_allowed():
                        raise
                    # Replay cleanup preserves the original HTTP failure if its caller
                    # is cancelled while abandoning the failed generation.
                    caller = asyncio.current_task()
                    if caller is not None and caller.cancelling():
                        raise asyncio.CancelledError from error
                    if len(failed_rids) >= max_resamples:
                        raise
                    # Keep the logical ID reserved until every registered worker ACKs.
                    attempt.require_abort_ack = True
                    try:
                        await asyncio.wait_for(
                            self._abort_attempt(request_id, attempt, retain_request=True), _RESAMPLE_ABORT_TIMEOUT_S
                        )
                    except Exception as cleanup_error:
                        error.add_note(f"Cannot confirm cleanup of {attempt.wire_id}: {cleanup_error!r}")
                        raise error from cleanup_error
                    if self._requests.get(request_id) is not attempt or not resample_allowed():
                        raise
                    previous_failure = error

                failed_rids.append(attempt.wire_id)
                # SGLang aborts by prefix. A late abort must match none of the other attempts.
                while True:
                    options = producer.request_options(evaluation=evaluation, request_id=uuid.uuid4().hex)
                    rid = options["rid"]
                    if not any(rid.startswith(old) or old.startswith(rid) for old in failed_rids):
                        break
                logger.warning(
                    "Resampling uncommitted generation %s (%d/%d): old RID=%s new RID=%s",
                    request_id,
                    len(failed_rids),
                    max_resamples,
                    attempt.wire_id,
                    rid,
                )
                payload = {**payload, **options}
                attempt.send_done.set()
                attempt = _BackendAttempt(rid, set(), pending_dispatch=True, require_abort_ack=True)
                self._requests[request_id] = attempt
        except httpx.HTTPStatusError as error:
            aborted = is_expected_sglang_499(error)
            if not aborted:
                pd_cleanup, backend_code = _http_failure_metadata(error)
                logger.warning(
                    "Agentic HTTP generation failed session_id=%s backend_request_id=%s wire_rid=%s "
                    "http_status=%s error_type=%s backend_code=%s pd_cleanup=%s",
                    session_id,
                    request_id,
                    attempt.wire_id,
                    error.response.status_code,
                    type(error).__name__,
                    backend_code,
                    pd_cleanup,
                )
            if aborted or error.response.status_code == 400:
                self._requests.pop(request_id, None)
            if isinstance(error, BackendDuplicateRequestError):
                raise
            if _is_context_length_error(error):
                raise BackendContextLengthExceededError(error.response.text) from error
            if aborted:
                return BackendGenerateResult(
                    new_tokens=[],
                    new_log_probs=[],
                    finish_type="abort",
                    meta_info={},
                    elapsed=time.monotonic() - started,
                )
            raise
        finally:
            attempt.send_done.set()
            if self._requests.get(request_id) is None or attempt.pending_dispatch:
                self._requests.pop(request_id, None)
        self._requests.pop(request_id, None)
        elapsed = time.monotonic() - started
        meta_info = dict(output["meta_info"])
        # A sealed body must survive parsing only if its manifest reaches the Session.
        with producer.response(meta_info, evaluation=evaluation):
            return self._parse_result(
                output,
                meta_info,
                elapsed,
                sc_sampling_mode,
                has_multimodal_inputs=bool(image_data or audio_data or video_data),
            )

    def _parse_result(
        self,
        output: dict,
        meta_info: dict,
        elapsed: float,
        sc_sampling_mode: str | None,
        *,
        has_multimodal_inputs: bool,
    ) -> BackendGenerateResult:
        if output.get("output_ids") is None:
            raise ValueError("SGLang generation response requires independent output_ids")
        raw_output_ids = list(output["output_ids"])
        tokens = raw_output_ids.copy()
        sampled_logprobs = []
        topk_token_ids = topk_log_probs = support_complete = None
        if sc_sampling_mode is not None:
            sc_result = parse_score_centering_response(
                meta_info,
                self._args.rollout_top_logprobs_num,
                sampling_mode=sc_sampling_mode,
                expected_tokens=raw_output_ids,
                vocab_size=self._args.score_centering_vocab_size,
                return_support_complete=True,
            )
            tokens, sampled_logprobs, topk_token_ids, topk_log_probs, support_complete = sc_result
        elif meta_info.get("output_token_logprobs") is not None:
            token_logprobs = list(meta_info["output_token_logprobs"])
            if any(
                not isinstance(row, (list, tuple))
                or len(row) < 2
                or not isinstance(row[1], (int, np.integer))
                or row[1] < 0
                for row in token_logprobs
            ):
                raise ValueError("SGLang output_token_logprobs contains a malformed token row")
            if [row[1] for row in token_logprobs] != raw_output_ids:
                raise ValueError("SGLang output_token_logprobs token IDs do not match generated output IDs")
            sampled_logprobs = [float(row[0]) for row in token_logprobs]
        elif "output_token_logprobs_val_b64" in meta_info:
            values, sampled_ids = _decode_logprob_arrays(meta_info, "output_token_logprobs")
            if sampled_ids.tolist() != raw_output_ids:
                raise ValueError("SGLang output_token_logprobs token IDs do not match generated output IDs")
            sampled_logprobs = values.tolist()
        elif "output_token_logprobs_idx_b64" in meta_info:
            raise ValueError("SGLang output_token_logprobs is present without probabilities")
        # Reserved vocabulary IDs are ordinary sampled text tokens when this
        # request has no media. Keep their behavior probabilities aligned with
        # the original IDs; processor presence alone does not imply media input.
        sanitized_tokens = (
            tokens
            if sc_sampling_mode is not None and not has_multimodal_inputs
            else _sanitize_output_tokens(tokens, self.tokenizer, self.compiler.processor)
        )
        if sc_sampling_mode is not None and sanitized_tokens != tokens:
            raise ValueError(
                "Score Centering requires the original sampled token IDs; token sanitization changed them."
            )
        return BackendGenerateResult(
            new_tokens=sanitized_tokens,
            new_log_probs=sampled_logprobs,
            finish_type=str(meta_info["finish_reason"]["type"]),
            meta_info=meta_info,
            elapsed=elapsed,
            new_topk_token_ids=topk_token_ids,
            new_topk_log_probs=topk_log_probs,
            new_topk_support_complete=support_complete,
            raw_output_ids=raw_output_ids,
        )

    async def _managed_post(self, url: str, payload: dict, *, headers: dict | None, **_kwargs: Any) -> dict:
        # The general post helper may resend through a local client after a
        # distributed transport error. That is ambiguous for generation.
        response = await self._managed_http.post(url, json=payload, headers=headers)
        response.raise_for_status()
        return response.json()

    async def _abort_control_headers(self, targets: set[str]) -> dict[str, dict[str, str]]:
        control_headers = get_engine_admin_headers(self._args)
        if not os.environ.get("RELAX_HICACHE_ADMIN_KEY_FILE"):
            return {url: control_headers for url in targets} if control_headers else {}

        # The admin credential is only for confirmed P control endpoints. The
        # legacy URL-only discovery cannot establish a worker's role.
        response = await get(f"{self._router_url}/workers", client=self._managed_http)
        workers = response.get("workers") if isinstance(response, dict) else None
        if not isinstance(workers, list):
            raise RuntimeError("Cannot authenticate backend abort without worker roles")
        roles: dict[str, str] = {}
        for worker in workers:
            if not isinstance(worker, dict) or not isinstance(worker.get("url"), str):
                raise RuntimeError("Invalid worker identity for authenticated backend abort")
            role = worker.get("worker_type")
            if role not in {"prefill", "decode"}:
                raise RuntimeError("Unknown worker role for authenticated backend abort")
            url = router_worker_base_urls([worker["url"]])[0]
            if url in roles and roles[url] != role:
                raise RuntimeError("Conflicting worker roles for authenticated backend abort")
            roles[url] = role
        if any(url not in roles for url in targets):
            raise RuntimeError("Cannot authenticate backend abort for an unknown worker")

        prefill_targets = {url for url in targets if roles[url] == "prefill"}
        result = {url: control_headers for url in targets - prefill_targets} if control_headers else {}
        if not prefill_targets:
            return result
        headers = getattr(self, "_hicache_abort_headers", None)
        if headers is None:
            from relax.backends.sglang.hicache_weight_namespace import load_hicache_admin_key

            headers = admin_request_headers(load_hicache_admin_key())
            self._hicache_abort_headers = headers
        return result | {url: headers for url in prefill_targets}

    async def abort_request(self, request_id: str, *, retain_request: bool = False) -> None:
        attempt = self._requests.get(request_id)
        if attempt is None:
            return
        # Latch before discovery or worker I/O so recovery cannot launch a replacement.
        attempt.abort_requested = True
        if attempt.pending_dispatch:
            return
        await self._abort_attempt(request_id, attempt, retain_request=retain_request)

    async def _abort_attempt(self, request_id: str, attempt: _BackendAttempt, *, retain_request: bool) -> None:
        targets = attempt.targets
        if not targets:
            targets.update(await self._worker_urls())
            if self._requests.get(request_id) is not attempt:
                return
            if not targets:
                raise RuntimeError("Cannot confirm backend abort without any worker targets")

        control_headers = await self._abort_control_headers(targets)
        if self._requests.get(request_id) is not attempt:
            return

        async def abort(url: str, *, final: bool) -> None:
            if self._requests.get(request_id) is not attempt:
                return
            kwargs: dict[str, Any] = {"client": self._managed_http}
            if url in control_headers:
                kwargs["headers"] = control_headers[url]
            reply = await post(f"{url}/abort_request", {"rid": attempt.wire_id}, **kwargs)
            if attempt.require_abort_ack and not is_abort_acknowledged(reply):
                raise RuntimeError(f"SGLang worker {url} did not acknowledge the abort for {attempt.wire_id}")
            if final:
                targets.discard(url)

        while self._requests.get(request_id) is attempt:
            # The worker also ACKs an unknown RID. An ACK sent before /generate settled
            # cannot rule out later dispatch, even when every discovered worker replied.
            final = attempt.send_done.is_set() and not retain_request
            outcomes = await asyncio.gather(
                *(abort(url, final=final) for url in sorted(targets)), return_exceptions=True
            )
            if self._requests.get(request_id) is not attempt:
                return
            for outcome in outcomes:
                if isinstance(outcome, BaseException):
                    raise outcome
            if retain_request:
                return
            if final:
                self._requests.pop(request_id)
                return
            try:
                await asyncio.wait_for(attempt.send_done.wait(), timeout=0.25)
            except asyncio.TimeoutError:
                pass

    async def release_routing_key(self, session_id: str, *, timeout_s: float) -> None:
        """Seal a sticky Router binding without touching engine KV caches.

        Only session_least_load owns persistent bindings. Its seal ACK is a
        routing receipt, not confirmation of request or physical cleanup.
        """
        if getattr(self._args, "router_decode_policy", None) != "session_least_load":
            return
        receipt = await asyncio.wait_for(
            post(
                f"{self._router_url}/session_routes/close",
                {"session_id": session_id},
                max_retries=1,
                client=self._managed_http,
            ),
            timeout=timeout_s,
        )
        if not isinstance(receipt, dict) or receipt.get("sealed") is not True:
            raise RuntimeError("Router did not confirm the session routing seal")

    async def _worker_urls(self) -> list[str]:
        """Include unhealthy workers: health is not proof that a request
        ended."""
        try:
            response = await get(f"{self._router_url}/workers", client=self._managed_http)
            urls = [worker["url"] for worker in response["workers"] if worker["url"]]
        except Exception:
            response = await get(f"{self._router_url}/list_workers", client=self._managed_http)
            urls = response["urls"]
        return router_worker_base_urls(urls)

    def record_session_outcome(self, session_id: str, metadata: dict[str, Any]) -> None:
        recorder = getattr(self, "_native_replay", None)
        if recorder is not None:
            recorder.record_session(session_id, metadata)

    async def shutdown(self) -> None:
        try:
            await self._managed_http.aclose()
        finally:
            try:
                self._resources.shutdown()
            finally:
                recorder = getattr(self, "_native_replay", None)
                if recorder is not None:
                    await asyncio.to_thread(recorder.close)


def _normalize_prompt(prompt: Any) -> list[dict[str, Any]]:
    if prompt is None or (isinstance(prompt, (dict, list)) and not prompt):
        return []
    if isinstance(prompt, str):
        if not prompt.strip():
            return []
        return check_messages([{"role": "user", "content": prompt}])
    if isinstance(prompt, dict):
        messages = [prompt]
    elif isinstance(prompt, list):
        messages = prompt
    else:
        raise TypeError(f"prompt must be a string, dict, list, or None, got {type(prompt)}")
    if len(messages) == 1 and isinstance(messages[0], dict):
        message = messages[0]
        content = message.get("content")
        if message.get("role") == "user" and (
            content in (None, []) or (isinstance(content, str) and not content.strip())
        ):
            return []
    return check_messages(messages)


def _transport_image_payload(payload: Any) -> str:
    if isinstance(payload, str) and payload.startswith(("data:image/", "http://", "https://")):
        return payload

    from PIL import Image

    from relax.utils.multimodal.image_utils import load_image

    if isinstance(payload, dict):
        if isinstance(payload.get("bytes"), bytes):
            payload = payload["bytes"]
        elif isinstance(payload.get("path"), str) and payload["path"]:
            payload = payload["path"]
    image = payload if isinstance(payload, Image.Image) else load_image(payload)
    buffer = BytesIO()
    if image.mode != "RGB":
        image = image.convert("RGB")
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def _transport_dataset_message_media(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rendered_messages: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            rendered_messages.append(message)
            continue
        rendered_content: list[dict[str, Any]] = []
        for item in content:
            if item.get("type") == "image":
                rendered_content.append(
                    {"type": "image_url", "image_url": {"url": _transport_image_payload(item.get("image"))}}
                )
                continue
            rendered_content.append(item)
        rendered_message = dict(message)
        rendered_message["content"] = rendered_content
        rendered_messages.append(rendered_message)
    return rendered_messages


def _sample_messages(sample: Sample) -> list[dict[str, Any]]:
    return _transport_dataset_message_media(_normalize_prompt(sample.prompt))


def _build_session_specs(
    samples: Sequence[Sample],
    *,
    session_ids: Sequence[str],
    include_input_payload: bool,
) -> Tuple[SessionSpec, ...]:
    shared_messages = _sample_messages(samples[0]) if include_input_payload else []
    session_specs = []
    for sample, session_id in zip(samples, session_ids, strict=True):
        metadata = sample.metadata
        input_payload: dict[str, Any] = {}
        if include_input_payload:
            input_payload["messages"] = shared_messages
            if metadata:
                input_payload["metadata"] = metadata
        sampling_params = getattr(sample, "sampling_params", None)
        session_specs.append(
            SessionSpec(
                metadata=metadata,
                input_payload=input_payload,
                sampling_params=sampling_params,
                session_id=session_id,
                group_index=sample.group_index,
                index=sample.index,
                label=sample.label,
                train_metadata=sample.train_metadata,
            )
        )
    return tuple(session_specs)


@dataclass(eq=False)
class _SessionShardBinding:
    """One borrowed SessionShard handle and its Runtime-local observer
    state."""

    actor_name: str
    handle: Any
    node_id: str = ""
    group_streams: Dict[str, RuntimeGroupStream] = field(default_factory=dict)
    observed_revision: int = 0
    revision_changed: asyncio.Event = field(default_factory=asyncio.Event)
    observer_task: asyncio.Task[None] | None = None
    state_change_ref: Any | None = None
    first_request_cursor: dict[str, Any] | None = None


@dataclass(eq=False)
class _SessionResultRef:
    """Driver-local completion ref addressed by the Session token."""

    session_id: str
    completion: asyncio.Future[SessionExport | None]
    take_task: asyncio.Task[None] | None = None


@dataclass(eq=False)
class _GroupShardReservation:
    """One pending or resident Group's placement and deferred-Prepare
    handoff."""

    shard: _SessionShardBinding
    launch_decision: asyncio.Future[bool] | None
    released: asyncio.Event = field(default_factory=asyncio.Event)
    session_capacity: SessionReservation | None = None
    missing_release_receipt: bool = False


@dataclass(eq=False)
class RuntimeGroupStream:
    """Driver capability for one group owned wholly by one SessionShard.

    It binds group identity, Shard ownership, the first-request barrier, and
    terminal Session export refs.
    """

    group_id: str
    shard: _SessionShardBinding
    first_request_barrier: asyncio.Future[bool]
    session_results: Tuple[_SessionResultRef, ...]
    interrupted: bool = False
    protected: bool = False
    dropping: bool = False
    stop_reason: tuple[str, str, str] | None = None
    eager_session_generation: bool = False
    preparation_task: asyncio.Task[None] | None = None
    closing: bool = False
    runtime_admitted: bool = False
    recoverable_infra_failed: bool = False
    task_cpu_sessions: set[str] | None = None
    pending_cpu_receipts: set[str] = field(default_factory=set)
    missing_cpu_receipts: set[str] = field(default_factory=set)
    cpu_release_task: asyncio.Future[None] | None = None


def agentic_eval_concurrency_from_args(args: Namespace, eval_group_size: int) -> int:
    """Resolve the resident Eval Group capacity for one dataset."""
    if args.agentic_eval_concurrency is not None:
        return args.agentic_eval_concurrency
    train_session_capacity = args.agentic_concurrency * args.n_samples_per_prompt
    return (train_session_capacity + eval_group_size - 1) // eval_group_size


class TaskCpuCleanupFailures:
    """Wake CPU waiters across resident training and standalone Eval loops."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._waiters: dict[asyncio.Event, asyncio.AbstractEventLoop] = {}
        # Unstarted groups have no registered stream. Their unique session
        # IDs identify a withdrawal even if the group is later requeued.
        self._groups: set[RuntimeGroupStream | tuple[str, ...]] = set()

    def is_set(self) -> bool:
        with self._lock:
            return bool(self._groups)

    async def wait(self) -> None:
        ready = asyncio.Event()
        with self._lock:
            if self._groups:
                return
            self._waiters[ready] = asyncio.get_running_loop()
        try:
            await ready.wait()
        finally:
            with self._lock:
                del self._waiters[ready]

    def record(self, owner: RuntimeGroupStream | tuple[str, ...]) -> None:
        with self._lock:
            self._groups.add(owner)
            for ready, loop in self._waiters.items():
                loop.call_soon_threadsafe(ready.set)

    def resolve(self, owner: RuntimeGroupStream | tuple[str, ...]) -> None:
        with self._lock:
            self._groups.discard(owner)


class RuntimeDomain:
    """Sole adapter between pipeline group refs and their Session owner."""

    def __init__(
        self,
        args: Namespace,
        rollout_mode: Literal["train", "eval"],
        shards: List[_SessionShardBinding],
        concurrency: int,
        admission_coordinator: Any | None = None,
        *,
        task_cpu_failure: TaskCpuCleanupFailures | None = None,
        standalone_eager_session_generation: bool = False,
    ) -> None:
        self.args = args
        # This per-agent release contract is independent of SessionCapacity.
        # Read only explicit command settings, never ambient process environment.
        release_intent = "0"
        for setting in args.agent_env:
            key, separator, value = setting.partition("=")
            if key.strip() == "AGENT_REQUIRE_RESOURCE_RELEASE":
                if not separator or value not in ("0", "1"):
                    raise ValueError("AGENT_REQUIRE_RESOURCE_RELEASE must be 0 or 1")
                release_intent = value
        self._budget_task_cpus = bool(AgenticConfig.from_args(args).task_cpu_budget)
        self._task_cpu_mode = (
            "prelaunch" if rollout_mode == "train" and getattr(args, "agentic_prelaunch", False) else rollout_mode
        )
        self._require_resource_release = release_intent == "1" or self._budget_task_cpus
        self.rollout_mode = rollout_mode
        self._startup_metrics_scope = f"{rollout_mode}:{uuid.uuid4().hex}"
        self._startup_metrics_read_lock = asyncio.Lock()
        self.teacher_routing_enabled = rollout_mode == "train" and opd.is_teacher_routing_enabled(args)
        self._shards = shards
        self.concurrency = concurrency
        self._admission_coordinator = admission_coordinator
        self._resident_group_permits = asyncio.Semaphore(concurrency)
        self._infra_failed_groups = 0
        per_node = getattr(args, "agentic_session_capacity_per_node", None)
        incremental = getattr(args, "agentic_incremental_session_start", False)
        if type(standalone_eager_session_generation) is not bool:
            raise ValueError("Standalone eager generation must be an explicit boolean")
        self._standalone_eager_session_generation = standalone_eager_session_generation
        self._eager_generation_open = False
        self._eager_closing = False
        if standalone_eager_session_generation:
            if (
                rollout_mode != "train"
                or args.n_samples_per_prompt != 16
                or per_node not in (64, 68, 72)
                or incremental is not True
                or concurrency != 32
                or any(getattr(args, name, False) for name in ("partial_rollout", "fully_async", "agentic_prelaunch"))
            ):
                raise ValueError(
                    "Standalone eager generation requires fixed-step train n16/R32/host64-or68-or72/incremental"
                )
        if incremental and per_node is None:
            raise ValueError("Incremental startup requires confirmed Session resource accounting")
        self._session_capacity = (
            SessionCapacity({shard.node_id for shard in shards}, per_node, incremental=incremental)
            if per_node is not None
            else None
        )
        # Include Prepare calls that are still building Session specs. Reserve
        # synchronously so concurrent callers cannot all choose an idle node.
        self._reserved_group_shards: Dict[str, _GroupShardReservation] = {}
        self._progress_callback: Callable[[], None] = lambda: None
        self._state_changed = asyncio.Event()
        self._inventory = InventoryRecorder(args, rollout_mode)
        self._cleanup_tasks: set[asyncio.Future[Any]] = set()
        self._pending_capacity_cleanup: dict[str, tuple[RuntimeGroupStream, bool]] = {}
        self._group_cleanup_tasks: dict[str, asyncio.Future[Any]] = {}
        self._capacity_cleanup_error: RuntimeGroupError | None = None
        # Both runtimes live on the same resident loop. A terminal CPU
        # cleanup error must wake the other side even if the coordinator
        # cannot be reached, including between training steps.
        self._task_cpu_failures = task_cpu_failure or TaskCpuCleanupFailures()
        self._pending_cpu_withdrawals: dict[tuple[str, ...], asyncio.Future[str]] = {}

    def set_progress_callback(self, callback: Callable[[], None]) -> None:
        """Connect actor-local changes to the resident control loop."""
        self._progress_callback = callback

    @classmethod
    async def connect(
        cls,
        args: Namespace,
        rollout_mode: Literal["train", "eval"],
        concurrency: int,
        *,
        task_cpu_failure: TaskCpuCleanupFailures | None = None,
        standalone_eager_session_generation: bool = False,
    ) -> RuntimeDomain:
        """Borrow Shard handles from the named Ray Serve deployment.

        Frequent control and terminal-data RPCs go directly to their Shard
        owners.
        """
        from ray import serve

        service = serve.get_app_handle(AGENTIC_CHAT_API_SERVICE_NAME)
        shard_entries, admission_coordinator = await service.runtime_resources.remote()
        node_ids = await asyncio.wait_for(
            asyncio.gather(*(handle.runtime_node_id.remote() for _name, handle in shard_entries)),
            timeout=args.rollout_engine_init_timeout,
        )
        if not shard_entries or any(not isinstance(node_id, str) or not node_id for node_id in node_ids):
            raise RuntimeGroupError("SessionShard node identity is required before starting groups")
        return cls(
            args,
            rollout_mode,
            [
                _SessionShardBinding(actor_name=actor_name, handle=handle, node_id=node_id)
                for (actor_name, handle), node_id in zip(shard_entries, node_ids, strict=True)
            ],
            concurrency,
            admission_coordinator,
            task_cpu_failure=task_cpu_failure,
            standalone_eager_session_generation=standalone_eager_session_generation,
        )

    @property
    def resident_group_count(self) -> int:
        """Derive Runtime residency from Shard group capabilities."""
        return sum(len(shard.group_streams) for shard in self._shards)

    @property
    def runtime_group_count(self) -> int:
        """Count admitted unfinished groups, excluding Prepare and Reward."""
        return sum(
            stream.runtime_admitted
            and not stream.closing
            and not all(result.completion.done() for result in stream.session_results)
            for shard in self._shards
            for stream in shard.group_streams.values()
        )

    async def bind_router(self, router_ip: str, router_port: int) -> None:
        """Wait until all Session owners can use the verified endpoint."""
        handles = [shard.handle for shard in self._shards]
        if self._admission_coordinator is not None:
            handles.append(self._admission_coordinator)
        await asyncio.wait_for(
            asyncio.gather(*(handle.set_router_address.remote(router_ip, router_port) for handle in handles)),
            timeout=self.args.rollout_engine_init_timeout,
        )

    async def bind_lora_runtime(self, handle: Any) -> None:
        """Configure the shared train/Eval Session owners before launch."""
        outcomes = await asyncio.gather(
            *(shard.handle.set_lora_runtime.remote(handle, shard.actor_name) for shard in self._shards),
            return_exceptions=True,
        )
        if any(isinstance(outcome, BaseException) for outcome in outcomes):
            # A mixed fleet must never accept a group on the unmanaged path.
            await asyncio.gather(*(shard.handle.shutdown.remote() for shard in self._shards), return_exceptions=True)
            raise RuntimeError("failed to configure the managed LoRA Session fleet") from next(
                outcome for outcome in outcomes if isinstance(outcome, BaseException)
            )

    @property
    def interrupted_group_ids(self) -> Tuple[str, ...]:
        """Derive close credit from current handles and Shard tokens."""
        return tuple(
            stream.group_id for shard in self._shards for stream in shard.group_streams.values() if stream.interrupted
        )

    async def prepare_group(
        self,
        group_input: GroupInput,
        launch_decision: asyncio.Future[bool] | None = None,
    ) -> RuntimeGroupStream | None:
        """Register every member and return a leaseable Group capability.

        Members may reach their first IR independently after registration.
        """
        prepare_started_at = time.monotonic()
        prepare_started_at_utc = utc_now()
        group_id = group_input.group_id
        session_ids: tuple[str, ...] = ()
        reservation: _GroupShardReservation | None = None
        if self._standalone_eager_session_generation:
            if launch_decision is not None or not self._eager_generation_open or self._eager_closing:
                raise RuntimeGroupError("Eager preparation requires the open fixed rollout and no Prepare handoff")
            if len(group_input.samples) != 16:
                raise RuntimeGroupError("Eager preparation requires every n16 member")
        try:
            if self.teacher_routing_enabled:
                for sample in group_input.samples:
                    opd.bind_teacher(self.args, sample)
            self._inventory.record_group(group_id, group_input.samples)
            await self._resident_group_permits.acquire()
        except BaseException as error:
            self._inventory.record_group(group_id, group_input.samples, session_ids, started_at=prepare_started_at_utc)
            self._inventory.preparation_failed(group_id, session_ids, error, started_at=prepare_started_at)
            raise
        try:
            if self._standalone_eager_session_generation and self._eager_closing:
                raise RuntimeGroupError("Standalone eager Runtime is closing")
            reservation = await self._reserve_group_shard(group_id, launch_decision, len(group_input.samples))
            shard = reservation.shard
            self._start_shard_observers()
            session_ids = tuple(f"{shard.actor_name}.session-{uuid.uuid4().hex}" for _ in group_input.samples)
            if reservation.session_capacity is not None:
                self._session_capacity.bind(reservation.session_capacity, session_ids)
            loop = asyncio.get_running_loop()
            session_specs = await loop.run_in_executor(
                None,
                partial(
                    _build_session_specs,
                    group_input.samples,
                    session_ids=session_ids,
                    include_input_payload=self.args.rollout_global_dataset,
                ),
            )
            if self._session_capacity is not None or self._require_resource_release:
                for spec in session_specs:
                    spec.require_resource_release = True
            stream = RuntimeGroupStream(
                group_id=group_id,
                shard=shard,
                first_request_barrier=loop.create_future(),
                session_results=tuple(
                    _SessionResultRef(session_spec.session_id, loop.create_future()) for session_spec in session_specs
                ),
                eager_session_generation=self._standalone_eager_session_generation,
            )
            # The reservation above already excludes duplicate pending Groups.
            if group_id in shard.group_streams:
                raise RuntimeGroupError(f"group token is already resident: {group_id}")
            if self._budget_task_cpus:
                costs = {spec.session_id: (spec.metadata or {}).get("task_cpus") for spec in session_specs}
                pool = await self._acquire_task_cpus(group_id, costs, launch_decision, shard.observer_task)
                if pool is not None:
                    stream.task_cpu_sessions = set(costs)
                    for spec in session_specs:
                        spec.task_cpu_pool = pool
            if launch_decision is not None:
                if not launch_decision.done():
                    launch_decision.set_result(True)
                if not launch_decision.result():
                    self._release_group_reservation(group_id, reservation)
                    self._resident_group_permits.release()
                    return None
            for sample_position, session_id in enumerate(session_ids):
                group_input.samples[sample_position].session_id = session_id
        except BaseException as error:
            if reservation is not None:
                self._release_group_reservation(group_id, reservation)
            self._resident_group_permits.release()
            self._inventory.record_group(group_id, group_input.samples, session_ids, started_at=prepare_started_at_utc)
            self._inventory.preparation_failed(group_id, session_ids, error, started_at=prepare_started_at)
            raise
        self._inventory.record_group(group_id, group_input.samples, session_ids, started_at=prepare_started_at_utc)
        trace_headers = tracing.current_headers()
        for spec in session_specs:
            spec.trace_headers = trace_headers
            spec.observation_stage_id = f"session:{spec.session_id}:rollout"
            spec.observation_started_at = prepare_started_at_utc
        shard.group_streams[group_id] = stream
        if reservation.session_capacity is not None:
            reservation.session_capacity.submitted = True
        try:
            start_options = {"startup_metrics_scope": self._startup_metrics_scope}
            if stream.eager_session_generation:
                start_options["standalone_eager_session_generation"] = True
            if self._session_capacity is not None and self._session_capacity.incremental:
                start_options["start_session_ids"] = tuple(
                    sid for sid in session_ids if sid in reservation.session_capacity.allocated_ids
                )
            registration = asyncio.ensure_future(
                shard.handle.start_group.remote(self.rollout_mode, group_id, session_specs, **start_options)
            )
        except BaseException as error:
            self._inventory.preparation_failed(
                group_id, session_ids, error, uncertain=True, started_at=prepare_started_at
            )
            await finish_before_cancellation(
                self._release_shard_group(stream),
                f"start-group-submit-cleanup:{group_id}",
            )
            self._schedule_group_cleanup(stream, drop=True)
            raise
        try:
            await finish_before_cancellation(
                registration,
                f"start-group:{group_id}",
            )
        except BaseException as error:
            if registration.cancelled() or registration.exception() is not None:
                self._inventory.preparation_failed(
                    group_id, session_ids, error, uncertain=True, started_at=prepare_started_at
                )
                await self._release_shard_group(stream)
                self._schedule_group_cleanup(stream, drop=True)
            else:
                if isinstance(error, asyncio.CancelledError):
                    stream.stop_reason = ("prepare_cancelled", "selection", "session preparation cancelled")
                await self._drop_prepared_group(stream, f"prepare-group-cleanup:{group_id}")
            raise

        if self._session_capacity is not None and self._session_capacity.incremental:
            stream.preparation_task = asyncio.create_task(
                self._fill_session_capacity(stream, reservation.session_capacity),
                name=f"capacity-prepare:{group_id}",
            )
            stream.preparation_task.add_done_callback(lambda task: self._session_preparation_done(stream, task))
        return stream

    def observe_group_input(self, group_input: GroupInput) -> None:
        """Keep fetched Groups visible even if shutdown precedes
        preparation."""
        self._inventory.record_group(group_input.group_id, group_input.samples)

    def _session_preparation_done(self, stream: RuntimeGroupStream, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            error = None if stream.closing else RuntimeGroupError("Session preparation cancelled without its owner")
        else:
            error = task.exception()
        if error is not None:
            reservation = self._reserved_group_shards.get(stream.group_id)
            if reservation is not None and reservation.session_capacity is not None:
                self._session_capacity.close(reservation.session_capacity)
            for ref in (stream.first_request_barrier, *(result.completion for result in stream.session_results)):
                if not ref.done():
                    ref.set_exception(error)
        self._state_changed.set()
        self._progress_callback()

    async def _fill_session_capacity(self, stream: RuntimeGroupStream, reservation: SessionReservation) -> None:
        """Fill the host's one partial Group before admitting another partial
        owner."""
        while reservation.pending_ids:
            self._raise_capacity_cleanup_error()
            self._state_changed.clear()
            if reservation.closing:
                raise RuntimeGroupError("Group closed while waiting for Session startup credits")
            if stream.first_request_barrier.done():
                if stream.first_request_barrier.result():
                    raise RuntimeGroupError("First-IR barrier crossed before all Sessions were granted")
                return
            for shard in self._shards:
                if shard.observer_task is not None and shard.observer_task.done():
                    shard.observer_task.result()
            if self._session_capacity.available(reservation.node_id):
                ids = self._session_capacity.grant(reservation)
                # The debit precedes the RPC. An unknown response never refunds
                # it; cleanup must obtain the same identity-bound receipts.
                started = await finish_before_cancellation(
                    stream.shard.handle.start_group_sessions.remote(stream.group_id, ids),
                    f"start-group-sessions:{stream.group_id}",
                )
                if started is False:
                    if not stream.first_request_barrier.done():
                        stream.first_request_barrier.set_result(False)
                    return
                self._state_changed.set()
            else:
                await self._state_changed.wait()

    async def _reserve_group_shard(
        self, group_id: str, launch_decision: asyncio.Future[bool] | None, session_count: int = 0
    ) -> _GroupShardReservation:
        """Keep one Group owner while balancing pending and resident Groups by
        node."""
        self._raise_capacity_cleanup_error()
        while previous := self._reserved_group_shards.get(group_id):
            decision = previous.launch_decision
            if (
                decision is None
                or not decision.done()
                or decision.cancelled()
                or decision.result() is not False
                or group_id in previous.shard.group_streams
            ):
                raise RuntimeGroupError(f"group token is already resident: {group_id}")
            # close_step can requeue a declined Prepare while its specs executor
            # is still running. Join only that explicitly deferred predecessor.
            await previous.released.wait()
        candidates = self._shards
        if self._session_capacity is not None:
            if not 0 < session_count <= self._session_capacity.per_node:
                raise RuntimeGroupError("A complete Group must fit within one host's Session capacity")
            while True:
                self._raise_capacity_cleanup_error()
                self._state_changed.clear()
                candidates = [
                    shard for shard in self._shards if self._session_capacity.can_reserve(shard.node_id, session_count)
                ]
                if candidates:
                    break
                if self._reserved_group_shards and all(
                    owner.missing_release_receipt for owner in self._reserved_group_shards.values()
                ):
                    raise RuntimeGroupError("Cannot admit the Group because of missing release receipts")
                for shard in self._shards:
                    if shard.observer_task is not None and shard.observer_task.done():
                        shard.observer_task.result()
                await self._state_changed.wait()
        node_load: Dict[str, int] = {}
        shard_load: Dict[str, int] = {}
        for previous in self._reserved_group_shards.values():
            shard = previous.shard
            node_id = getattr(shard, "node_id", "") or shard.actor_name
            node_load[node_id] = node_load.get(node_id, 0) + 1
            shard_load[shard.actor_name] = shard_load.get(shard.actor_name, 0) + 1
        shard = min(
            candidates,
            key=lambda item: (
                self._session_capacity.used[item.node_id]
                if self._session_capacity is not None
                else node_load.get(getattr(item, "node_id", "") or item.actor_name, 0),
                shard_load.get(item.actor_name, 0),
            ),
        )
        reservation = _GroupShardReservation(shard, launch_decision)
        if self._session_capacity is not None:
            reservation.session_capacity = self._session_capacity.reserve(group_id, shard.node_id, session_count)
        self._reserved_group_shards[group_id] = reservation
        return reservation

    def _release_group_reservation(self, group_id: str, reservation: _GroupShardReservation) -> None:
        if self._reserved_group_shards.get(group_id) is reservation:
            if reservation.session_capacity is not None:
                self._session_capacity.retire(reservation.session_capacity)
            self._reserved_group_shards.pop(group_id)
            reservation.released.set()
            self._state_changed.set()

    async def _acquire_task_cpus(
        self,
        group_id: str,
        costs: dict[str, int],
        launch_decision: asyncio.Future[bool] | None,
        observer: asyncio.Task[None] | None = None,
    ) -> str | None:
        """Withdraw an unstarted group if Prepare closes the step during
        admission."""
        if launch_decision is not None and launch_decision.done() and not launch_decision.result():
            return None
        self._raise_capacity_cleanup_error()
        acquire = asyncio.ensure_future(
            self._admission_coordinator.acquire_task_cpus.remote(group_id, costs, mode=self._task_cpu_mode)
        )
        granted = False
        try:
            while not acquire.done() and (observer is None or not observer.done()):
                failed = asyncio.create_task(self._task_cpu_failures.wait())
                waiters = [acquire, failed]
                if observer is not None:
                    waiters.append(observer)
                if launch_decision is not None and not launch_decision.done():
                    waiters.append(launch_decision)
                try:
                    await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    failed.cancel()
                self._raise_capacity_cleanup_error()
                if launch_decision is not None and launch_decision.done() and not launch_decision.result():
                    return None

                # Replay can resolve a failure before this waiter runs. In
                # that case keep watching for later failures and step close.
            # Groups waiting for CPUs are not registered yet, so the observer
            # cannot fail their result refs if its transport breaks.
            if observer is not None and observer.done():
                observer.result()
                raise RuntimeGroupError("SessionShard observer stopped during CPU admission")
            pool = await acquire
            granted = True
            return pool
        finally:
            if not granted:
                # No process started. Retire even a grant whose reply was lost.
                await finish_before_cancellation(
                    self._withdraw_task_cpus(tuple(costs), acquire),
                    f"cancel-task-cpus:{group_id}",
                )

    async def _withdraw_task_cpus(self, session_ids: tuple[str, ...], acquire: asyncio.Future[str]) -> None:
        # Cancelling a local ObjectRef waiter cannot prove a delayed RPC
        # will never run. Withdraw first, then join the single acquire RPC
        # before retiring its cancellation record.
        try:
            async with asyncio.timeout(_CLEANUP_GRACE_S):
                pending = await self._admission_coordinator.release_task_cpus.remote(session_ids, cancelled=True)
                if pending:
                    await asyncio.wait([acquire])
                    # A transport error can precede execution on the actor.
                    # In that case only the actor can retire the guard.
                    if not acquire.cancelled():
                        error = acquire.exception()
                        if not isinstance(error, ray.exceptions.RayError) or isinstance(
                            error, ray.exceptions.RayTaskError
                        ):
                            await self._admission_coordinator.confirm_task_cpu_withdrawal.remote(session_ids)
        except Exception as error:
            self._pending_cpu_withdrawals[session_ids] = acquire
            self._task_cpu_failures.record(session_ids)
            self._state_changed.set()
            self._progress_callback()
            raise RuntimeGroupError("Task CPU cleanup failed to confirm admission withdrawal") from error
        if not acquire.done():
            acquire.cancel()
        elif not acquire.cancelled():
            acquire.exception()
        self._pending_cpu_withdrawals.pop(session_ids, None)
        self._task_cpu_failures.resolve(session_ids)

    async def _release_task_cpus(self, stream: RuntimeGroupStream, receipt: tuple[str, ...]) -> None:
        # Shards keep the original member ID across retries. Progress and
        # final cleanup can deliver the same receipt, even after a lost ACK.
        outstanding = stream.task_cpu_sessions
        if outstanding and outstanding.intersection(receipt):
            released = tuple(sid for sid in receipt if sid in outstanding)
            async with asyncio.timeout(_CLEANUP_GRACE_S):
                await self._admission_coordinator.release_task_cpus.remote(released)
            outstanding.difference_update(released)

    async def _release_early_task_cpus(self, stream: RuntimeGroupStream) -> None:
        """Retry receipts independently of shard progress and final group
        cleanup."""
        # A paused group may emit no further revisions until Eval gets these
        # credits. Coalesce new receipts while one release RPC is in flight.
        pending = stream.pending_cpu_receipts
        while pending and not stream.closing:
            # Keep the batch stable so receipts arriving mid-retry get an
            # independent retry budget, even when the last ACK was lost.
            receipt = tuple(pending)
            for attempt in range(3):
                if stream.closing:
                    return  # Final cleanup now owns the remaining receipts.
                try:
                    await self._release_task_cpus(stream, receipt)
                except (TimeoutError, ray.exceptions.RayError) as error:
                    if stream.closing:
                        return
                    if attempt < 2:
                        await asyncio.sleep(0.1 * (attempt + 1))
                        continue
                    if pending.difference(receipt):
                        break
                    logger.warning("Early CPU release failed for group_id=%s: %s", stream.group_id, error)
                    self._task_cpu_failures.record(stream)
                    self._state_changed.set()
                    self._progress_callback()
                    self._schedule_cleanup(
                        self._mark_unconfirmed_task_cpus(tuple(pending)), f"unconfirmed-task-cpus:{stream.group_id}"
                    )
                    return
                pending.difference_update(receipt)
                if not pending and not stream.closing and not stream.missing_cpu_receipts:
                    self._task_cpu_failures.resolve(stream)
                break

    def _confirm_session_resources(self, stream: RuntimeGroupStream, session_ids: Tuple[str, ...]) -> None:
        if self._session_capacity is None:
            return
        reservation = self._reserved_group_shards.get(stream.group_id)
        if reservation is None or reservation.shard is not stream.shard:
            raise RuntimeGroupError("Resource receipt owner differs from the Group reservation")
        self._session_capacity.confirm(reservation.session_capacity, session_ids)
        self._state_changed.set()

    def _raise_capacity_cleanup_error(self) -> None:
        if self._capacity_cleanup_error is not None:
            raise self._capacity_cleanup_error
        if self._task_cpu_failures.is_set():
            raise RuntimeGroupError("Task CPU cleanup failed in a concurrent rollout")

    def session_capacity_snapshot(self) -> dict[str, Any] | None:
        return self._session_capacity.snapshot() if self._session_capacity is not None else None

    async def lease_group(self, stream: RuntimeGroupStream, rollout_id: int) -> None:
        """Move one prepared group into Runtime and release its IR gate."""
        try:
            if stream.eager_session_generation:
                if rollout_id != 0 or stream.closing or self._eager_closing or not self._eager_generation_open:
                    raise RuntimeGroupError("Eager lease requires the live fixed rollout 0")
                if stream.preparation_task is not None and stream.preparation_task.done():
                    stream.preparation_task.result()
            await stream.shard.handle.lease_group.remote(stream.group_id, rollout_id)
            if stream.task_cpu_sessions and self._task_cpu_mode == "prelaunch":
                await self._admission_coordinator.mark_task_cpus_leased.remote(tuple(stream.task_cpu_sessions))
            stream.runtime_admitted = True
            self._progress_callback()
        except BaseException:
            await finish_before_cancellation(
                self.drop_group(stream),
                f"lease-group-cleanup:{stream.group_id}",
            )
            raise

    async def resume_generation(self, rollout_id: int) -> None:
        """Release the partial-resume gate for the same requests."""
        if self._standalone_eager_session_generation:
            if rollout_id != 0 or self._eager_closing:
                raise RuntimeGroupError("Standalone eager generation cannot change step or reopen after shutdown")
            if self._eager_generation_open:
                return
        self._start_shard_observers()
        revisions = await asyncio.gather(
            *(shard.handle.resume_generation.remote(rollout_id) for shard in self._shards)
        )
        await self._wait_for_shard_revisions(revisions)
        self._eager_generation_open = self._standalone_eager_session_generation

    async def pause_generation(self) -> None:
        """Seal train IR admission, abort active attempts, and join
        protection."""
        if self._standalone_eager_session_generation:
            raise RuntimeGroupError("Standalone eager generation supports permanent shutdown, not partial pause")
        await self._wait_for_no_protected_groups()
        revisions = await asyncio.gather(*(shard.handle.pause_generation.remote() for shard in self._shards))
        await self._wait_for_shard_revisions(revisions)
        await self._wait_for_no_protected_groups()

    def _start_shard_observers(self) -> None:
        """Start the sole progress observer for each Ray Shard."""
        for shard in self._shards:
            if shard.observer_task is None:
                shard.observer_task = asyncio.create_task(
                    self._watch_shard_progress(shard),
                    name="session-shard-observer",
                )
            elif shard.observer_task.done():
                # A failed observer is a failed Runtime transport. Re-raising
                # preserves one owner instead of silently creating a new stream.
                shard.observer_task.result()

    async def _watch_shard_progress(self, shard: _SessionShardBinding) -> None:
        """Bridge one Shard event stream into local group refs."""

        def fail_group_stream(stream: RuntimeGroupStream, error: BaseException) -> None:
            for local_ref in (
                stream.first_request_barrier,
                *(result.completion for result in stream.session_results),
            ):
                if not local_ref.done():
                    local_ref.set_exception(error)

        try:
            while True:
                state_change_ref = shard.handle.wait_for_state_change.remote(shard.observed_revision)
                shard.state_change_ref = state_change_ref
                try:
                    progress = await state_change_ref
                finally:
                    if shard.state_change_ref is state_change_ref:
                        shard.state_change_ref = None
                self._apply_shard_progress(shard, progress)
                if self._budget_task_cpus:
                    for group in progress.groups:
                        stream = shard.group_streams.get(group.group_id)
                        if stream is not None and stream.task_cpu_sessions and not stream.closing:
                            missing = stream.task_cpu_sessions.intersection(group.resource_release_failed_session_ids)
                            if missing - stream.missing_cpu_receipts:
                                stream.missing_cpu_receipts.update(missing)
                                self._task_cpu_failures.record(stream)
                                self._state_changed.set()
                                self._schedule_cleanup(
                                    self._mark_unconfirmed_task_cpus(tuple(missing)),
                                    f"missing-task-cpus:{stream.group_id}",
                                )
                            released = stream.task_cpu_sessions.intersection(group.resource_released_session_ids)
                            if released:
                                stream.missing_cpu_receipts.difference_update(released)
                                stream.pending_cpu_receipts.update(released)
                                if stream.cpu_release_task is None or stream.cpu_release_task.done():
                                    stream.cpu_release_task = self._schedule_cleanup(
                                        self._release_early_task_cpus(stream), f"early-task-cpus:{stream.group_id}"
                                    )
                self._progress_callback()
        except asyncio.CancelledError:
            pass
        except BaseException as error:
            for stream in tuple(shard.group_streams.values()):
                fail_group_stream(stream, error)
            shard.revision_changed.set()
            self._state_changed.set()
            self._progress_callback()
            raise

    def _apply_shard_progress(self, shard: _SessionShardBinding, progress: SessionShardProgress) -> None:
        """Apply control progress and dispatch terminal-data takes."""
        shard.observed_revision = progress.revision
        for group_progress in progress.groups:
            stream = shard.group_streams.get(group_progress.group_id)
            if stream is None:
                continue
            self._confirm_session_resources(stream, getattr(group_progress, "resource_released_session_ids", ()))
            # The step close predicate reads interrupted Group IDs as Fully-async credit.
            stream.interrupted = group_progress.interrupted
            stream.protected = group_progress.protected
            if stream.dropping:
                continue
            # Preserve the first-IR milestone independently of the lease gate.
            if group_progress.all_first_ir_arrived and not stream.first_request_barrier.done():
                stream.first_request_barrier.set_result(True)
            # Group execution and ordinary RM await these terminal Session refs.
            results = []
            takeable_session_ids = set(group_progress.takeable_session_ids)
            for result in stream.session_results:
                if (
                    result.session_id in takeable_session_ids
                    and not result.completion.done()
                    and result.take_task is None
                ):
                    results.append(result)
            if results:
                take_task = asyncio.create_task(
                    _take_session_results(stream, tuple(results)),
                    name=f"shard-take:{stream.group_id}",
                )
                for result in results:
                    result.take_task = take_task
        shard.revision_changed.set()
        self._state_changed.set()

    async def _wait_for_no_protected_groups(self) -> None:
        """Join every protected Session around a train gate transition."""
        self._start_shard_observers()
        while any(stream.protected for shard in self._shards for stream in shard.group_streams.values()):
            self._state_changed.clear()
            if not any(stream.protected for shard in self._shards for stream in shard.group_streams.values()):
                break
            for shard in self._shards:
                observer_task = cast("asyncio.Task[None]", shard.observer_task)
                if observer_task.done():
                    observer_task.result()
            await self._state_changed.wait()

    async def _wait_for_shard_revisions(self, target_revisions: List[int]) -> None:
        """Join control RPCs with their event-stream observations."""

        async def wait_for_revision(shard: _SessionShardBinding, target_revision: int) -> None:
            while shard.observed_revision < target_revision:
                shard.revision_changed.clear()
                if shard.observed_revision >= target_revision:
                    break
                observer_task = cast("asyncio.Task[None]", shard.observer_task)
                if observer_task.done():
                    observer_task.result()
                await shard.revision_changed.wait()

        await asyncio.gather(
            *(
                wait_for_revision(shard, target_revision)
                for shard, target_revision in zip(self._shards, target_revisions)
            )
        )

    async def _stop_shard_observers(self) -> None:
        """Stop Shard observers during Runtime shutdown."""
        tasks = tuple(shard.observer_task for shard in self._shards if shard.observer_task is not None)
        remote_waiters = tuple(
            (shard, shard.state_change_ref)
            for shard in self._shards
            if isinstance(shard.state_change_ref, ray.ObjectRef)
        )
        for task in tasks:
            task.cancel()
        wake_outcomes = await asyncio.gather(
            *(shard.handle.wake_state_change_waiters.remote() for shard, _ref in remote_waiters),
            return_exceptions=True,
        )
        await asyncio.gather(*(ref for _shard, ref in remote_waiters), return_exceptions=True)
        task_outcomes = await asyncio.gather(*tasks, return_exceptions=True)
        for shard in self._shards:
            shard.observer_task = None
            shard.state_change_ref = None
        for outcome in (*wake_outcomes, *task_outcomes):
            if isinstance(outcome, BaseException) and not isinstance(outcome, asyncio.CancelledError):
                raise outcome

    async def collect_group(self, stream: RuntimeGroupStream) -> GroupExport | None:
        """Gather original Session exports into one complete Group export.

        A controlled drop can complete the group early.
        """
        try:
            session_export_refs = tuple(result.completion for result in stream.session_results)
            pending = set(session_export_refs)
            while pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                # Read the whole completion batch so a controlled drop cannot hide a Runtime failure.
                outcomes = [session_export_ref.result() for session_export_ref in done]
                if any(outcome is None for outcome in outcomes):
                    logger.info(format_agentic_status("Dropped 1 group"))
                    await self.drop_group(stream)
                    return None

            group = GroupExport(
                group_id=stream.group_id,
                sessions=tuple(
                    cast("SessionExport", session_export_ref.result()) for session_export_ref in session_export_refs
                ),
            )
            try:
                await self._release_shard_group(stream)
            except BaseException:
                # The local slot can disappear before the await returns. The
                # caller never received the exports, so the shard still owns them.
                if stream.shard.group_streams.get(stream.group_id) is not stream:
                    self._schedule_group_cleanup(stream, drop=True)
                raise
            self._schedule_group_cleanup(stream, drop=False)
            self._progress_callback()
            return group
        except BaseException:
            await finish_before_cancellation(
                self.drop_group(stream),
                f"wait-group-cleanup:{stream.group_id}",
            )
            raise

    async def drop_group(self, stream: RuntimeGroupStream) -> None:
        """Retire the logical Group while physical resource cleanup runs
        separately."""
        await self._drop_group_once(stream)

    async def _drop_group_once(self, stream: RuntimeGroupStream) -> None:
        if stream.shard.group_streams.get(stream.group_id) is not stream:
            return
        await finish_before_cancellation(self._drop_group_and_release(stream), f"runtime-drop:{stream.group_id}")

    def collect_infra_failure_metrics(self) -> dict[str, int]:
        count, self._infra_failed_groups = self._infra_failed_groups, 0
        return {"agentic/recovery/infra_failed_groups": count}

    async def _drop_group_and_release(self, stream: RuntimeGroupStream) -> None:
        if stream.recoverable_infra_failed and not stream.dropping:
            self._infra_failed_groups += 1
        stream.dropping = True
        # Keep announced exports attributable while their logical transfer ends.
        # Logical Group capacity is released before joining driver-local transfers.
        stream.closing = True
        reservation = self._reserved_group_shards.get(stream.group_id)
        if reservation is not None:
            if reservation.session_capacity is None:
                self._release_group_reservation(stream.group_id, reservation)
            else:
                self._session_capacity.close(reservation.session_capacity)
                self._state_changed.set()
        if stream.preparation_task is not None and not stream.preparation_task.done():
            stream.preparation_task.cancel()
        if stream.shard.group_streams.get(stream.group_id) is stream:
            stream.shard.group_streams.pop(stream.group_id)
            self._resident_group_permits.release()
            self._state_changed.set()
        take_tasks = {result.take_task for result in stream.session_results if result.take_task is not None}
        if take_tasks:
            await asyncio.wait(take_tasks, timeout=_CLEANUP_GRACE_S)
        if not stream.first_request_barrier.done():
            stream.first_request_barrier.set_result(False)
        for result in stream.session_results:
            if not result.completion.done():
                result.completion.set_result(None)
        await self._release_shard_group(stream)
        self._schedule_group_cleanup(stream, drop=True)

    def _schedule_cleanup(self, work: Awaitable[Any], name: str) -> asyncio.Future[Any]:
        task = asyncio.ensure_future(work)
        if isinstance(task, asyncio.Task):
            task.set_name(name)
        self._cleanup_tasks.add(task)

        def completed(finished: asyncio.Future[Any]) -> None:
            self._cleanup_tasks.discard(finished)
            if not finished.cancelled() and (error := finished.exception()) is not None:
                logger.warning("Agentic cleanup failed task=%s: %s", name, error)

        task.add_done_callback(completed)
        return task

    def _schedule_group_cleanup(self, stream: RuntimeGroupStream, *, drop: bool) -> None:
        if self._session_capacity is not None or stream.task_cpu_sessions is not None:
            self._pending_capacity_cleanup[stream.group_id] = (stream, drop)
        previous = self._group_cleanup_tasks.get(stream.group_id)
        if previous is not None and not previous.done():
            return
        task = self._schedule_cleanup(self._cleanup_group_rpc(stream, drop=drop), f"group-cleanup:{stream.group_id}")
        self._group_cleanup_tasks[stream.group_id] = task
        task.add_done_callback(
            lambda done: (
                self._group_cleanup_tasks.pop(stream.group_id, None)
                if self._group_cleanup_tasks.get(stream.group_id) is done
                else None
            )
        )

    async def _cleanup_group_rpc(self, stream: RuntimeGroupStream, *, drop: bool) -> None:
        """Replay resource receipts on transport failure; never silently lose
        credits."""
        tracked = self._session_capacity is not None or stream.task_cpu_sessions is not None
        attempts = 3 if tracked else 1
        attempt = 0
        unconfirmed_retry_delay = 1.0
        while attempt < attempts:
            try:
                ref = (
                    stream.shard.handle.drop_group.remote(stream.group_id, reason=stream.stop_reason)
                    if drop
                    else stream.shard.handle.release_group.remote(stream.group_id)
                )
                # Closing is sent before joining an in-flight capacity grant. Its
                # debit remains owned until both RPCs and their receipts settle.
                tasks = (stream.preparation_task, ref) if stream.preparation_task is not None else (ref,)
                outcomes = await asyncio.gather(*tasks, return_exceptions=True)
                receipt = outcomes[-1]
                if isinstance(receipt, BaseException):
                    if stream.task_cpu_sessions:
                        await self._release_task_cpus(stream, getattr(receipt, "released_session_ids", ()))
                    raise receipt
                if stream.task_cpu_sessions is not None:
                    await self._release_task_cpus(stream, receipt or ())
                    if stream.task_cpu_sessions:
                        raise MissingSessionResourceReceipt(f"Incomplete CPU release receipt for {stream.group_id}")
                reservation = self._reserved_group_shards.get(stream.group_id)
                if reservation is not None and reservation.shard is stream.shard:
                    self._confirm_session_resources(stream, receipt or ())
                    self._release_group_reservation(stream.group_id, reservation)
                if self._session_capacity is not None or self._require_resource_release:
                    # The local credit may already be retired when this ACK is retried.
                    await stream.shard.handle.forget_resource_receipt.remote(stream.group_id)
                self._pending_capacity_cleanup.pop(stream.group_id, None)
                if stream.task_cpu_sessions is not None:
                    self._task_cpu_failures.resolve(stream)
                if not self._pending_capacity_cleanup:
                    self._capacity_cleanup_error = None
                return
            except Exception as error:
                if (
                    stream.recoverable_infra_failed
                    and isinstance(error, MissingSessionResourceReceipt)
                    and not stream.task_cpu_sessions
                ):
                    # No join can supply new proof. Keep the debit and the final
                    # shutdown check, but do not poll a retired process forever.
                    reservation = self._reserved_group_shards.get(stream.group_id)
                    if reservation is not None:
                        reservation.missing_release_receipt = True
                        self._state_changed.set()
                    logger.error("Retaining unresolved Session capacity for group_id=%s: %s", stream.group_id, error)
                    return
                if stream.recoverable_infra_failed and isinstance(error, UnconfirmedSessionResources):
                    # Keep the physical debit and this single cleanup owner. Other
                    # Groups can continue while real release receipts are pending.
                    logger.warning("Retaining unconfirmed Group resources group_id=%s: %s", stream.group_id, error)
                    await asyncio.sleep(unconfirmed_retry_delay)
                    unconfirmed_retry_delay = min(2 * unconfirmed_retry_delay, 30.0)
                    continue
                attempt += 1
                if attempt < attempts:
                    await asyncio.sleep(0.1 * attempt)
                    continue
                if tracked:
                    self._capacity_cleanup_error = RuntimeGroupError(
                        f"Session resource cleanup failed after {attempts} attempts for {stream.group_id}: {error}"
                    )
                    if stream.task_cpu_sessions is not None:
                        self._task_cpu_failures.record(stream)
                    self._state_changed.set()
                    self._progress_callback()
                    if stream.task_cpu_sessions:
                        await self._mark_unconfirmed_task_cpus(tuple(stream.task_cpu_sessions))
                logger.warning("Remote Group cleanup failed for group_id=%s: %s", stream.group_id, error)

    async def _mark_unconfirmed_task_cpus(self, session_ids: tuple[str, ...]) -> None:
        async with asyncio.timeout(_CLEANUP_GRACE_S):
            for retry in range(3):
                try:
                    await self._admission_coordinator.mark_task_cpus_unconfirmed.remote(session_ids)
                    return
                except ray.exceptions.ActorUnavailableError:
                    if retry == 2:
                        raise
                    await asyncio.sleep(0.1 * (retry + 1))

    async def trim_memory(self) -> None:
        """Run allocator maintenance on every borrowed SessionShard."""
        await asyncio.gather(
            *(shard.handle.trim_memory.remote() for shard in self._shards),
            return_exceptions=True,
        )

    async def debug_state(self) -> dict[str, Any]:
        """Project Shard refs into one debug dictionary."""
        shard_snapshots = tuple(await asyncio.gather(*(shard.handle.debug_state.remote() for shard in self._shards)))
        return {
            "session_capacity": self.session_capacity_snapshot(),
            "shards": shard_snapshots,
            "group_count": sum(snapshot["group_count"] for snapshot in shard_snapshots),
            "session_count": sum(snapshot["session_count"] for snapshot in shard_snapshots),
            "retained_request_count": sum(snapshot["retained_request_count"] for snapshot in shard_snapshots),
            "backend_request_count": sum(snapshot["backend_request_count"] for snapshot in shard_snapshots),
            "live_process_count": sum(snapshot["live_process_count"] for snapshot in shard_snapshots),
        }

    async def collect_first_request_metrics(self) -> dict[str, float]:
        lock = getattr(self, "_startup_metrics_read_lock", None)
        if lock is None:
            self._startup_metrics_read_lock = lock = asyncio.Lock()
        scope = getattr(self, "_startup_metrics_scope", self.rollout_mode)

        async def read(shard: _SessionShardBinding) -> dict[str, Any]:
            return await asyncio.wait_for(
                shard.handle.read_first_request_metrics.remote(
                    scope, after=getattr(shard, "first_request_cursor", None)
                ),
                timeout=2.0,
            )

        async with lock:
            snapshots = await asyncio.gather(*(read(shard) for shard in self._shards), return_exceptions=True)
            available = [snapshot for snapshot in snapshots if isinstance(snapshot, dict)]
            metrics = aggregate_first_request_metrics(available)
            # A lost/timed-out response never advances that Shard's cursor.
            for shard, snapshot in zip(self._shards, snapshots, strict=True):
                if isinstance(snapshot, dict):
                    shard.first_request_cursor = snapshot["cursor"]
            metrics["agentic/startup/reporting_shard_count"] = float(len(available))
            metrics["agentic/startup/missing_shard_count"] = float(len(snapshots) - len(available))
            return metrics

    async def _retire_first_request_metrics(self, shards: tuple[_SessionShardBinding, ...]) -> None:
        scope = getattr(self, "_startup_metrics_scope", None)
        if scope is None:
            return

        async def retire(shard: _SessionShardBinding) -> None:
            await asyncio.wait_for(shard.handle.retire_first_request_metrics.remote(scope), timeout=2.0)

        outcomes = await asyncio.gather(*(retire(shard) for shard in shards), return_exceptions=True)
        if any(isinstance(outcome, BaseException) for outcome in outcomes):
            logger.warning("Some Shards did not acknowledge startup metrics scope retirement")

    async def collect_agentic_kv_metrics(self) -> dict[str, float]:
        if not self.args.agentic_program_admission:
            return {}
        metrics: dict[str, float] = {}
        if self._admission_coordinator is not None:
            try:
                metrics.update(await self._admission_coordinator.metrics.remote(True))
            except Exception:
                pass
        return {f"agentic_kv/{key}": value for key, value in metrics.items()}

    async def shutdown(self) -> None:
        """Release local ownership and give remote cleanup a bounded grace."""
        metric_shards = tuple(self._shards)
        try:
            await self._shutdown_runtime()
        finally:
            try:
                await self._retire_first_request_metrics(metric_shards)
            finally:
                await finish_before_cancellation(self._inventory.aclose(), "agentic-inventory-close")

    async def _shutdown_runtime(self) -> None:
        self._eager_closing = True
        if self._session_capacity is not None:
            for reservation in self._reserved_group_shards.values():
                self._session_capacity.close(reservation.session_capacity)
            self._state_changed.set()
        self._schedule_cleanup(self._stop_shard_observers(), "shard-observer-stop")
        streams = tuple(stream for shard in self._shards for stream in shard.group_streams.values())
        for stream in streams:
            if stream.stop_reason is None:
                stream.stop_reason = ("shutdown", "selection", "runtime shut down")
        for stream in streams:
            stream.dropping = True
            await self._release_shard_group(stream)
            self._schedule_group_cleanup(stream, drop=True)
        for stream, drop in tuple(self._pending_capacity_cleanup.values()):
            self._schedule_group_cleanup(stream, drop=drop)
        self._schedule_cleanup(self.trim_memory(), "shard-trim-memory")
        if self._cleanup_tasks:
            grace = (
                _RESOURCE_CLEANUP_GRACE_S
                if self._session_capacity is not None or self._budget_task_cpus
                else _CLEANUP_GRACE_S
            )
            _, pending = await asyncio.wait(tuple(self._cleanup_tasks), timeout=grace)
            for task in pending:
                task.cancel()
            if pending:
                logger.warning("Runtime shutdown leaving %s unfinished cleanup tasks", len(pending))
        # Timeout cancellation bypasses the cleanup RPC's exception path.
        # Wake the peer before any network I/O or shutdown error.
        if self._budget_task_cpus and self._pending_capacity_cleanup:
            outstanding = []
            for stream, _ in self._pending_capacity_cleanup.values():
                if stream.task_cpu_sessions:
                    self._task_cpu_failures.record(stream)
                    outstanding.extend(stream.task_cpu_sessions)
            if outstanding:
                try:
                    await self._mark_unconfirmed_task_cpus(tuple(outstanding))
                except (TimeoutError, ray.exceptions.RayError) as error:
                    raise RuntimeGroupError("Runtime shutdown has unconfirmed task CPU reservations") from error
        if self._budget_task_cpus and self._pending_cpu_withdrawals:
            # Cancelled prepare tasks have no shard receipt to replay. Retry
            # their idempotent withdrawals concurrently within one grace period.
            outcomes = await asyncio.gather(
                *(self._withdraw_task_cpus(ids, rpc) for ids, rpc in self._pending_cpu_withdrawals.items()),
                return_exceptions=True,
            )
            for outcome in outcomes:
                if isinstance(outcome, BaseException):
                    raise outcome
        capacity = self.session_capacity_snapshot()
        if capacity is not None and capacity["outstanding"]:
            raise RuntimeGroupError(f"Runtime shutdown has unconfirmed task resources: {capacity}")
        if self._budget_task_cpus and self._pending_capacity_cleanup:
            raise RuntimeGroupError("Runtime shutdown has unconfirmed task CPU reservations")
        self._shards.clear()

    async def _release_shard_group(self, stream: RuntimeGroupStream) -> None:
        """Release driver refs after Shard export/drop commits."""
        stream.closing = True
        reservation = self._reserved_group_shards.get(stream.group_id)
        if reservation is not None:
            if reservation.session_capacity is None:
                self._release_group_reservation(stream.group_id, reservation)
            else:
                self._session_capacity.close(reservation.session_capacity)
                self._state_changed.set()
        if stream.preparation_task is not None and not stream.preparation_task.done():
            stream.preparation_task.cancel()
        if stream.shard.group_streams.get(stream.group_id) is stream:
            stream.shard.group_streams.pop(stream.group_id)
            self._resident_group_permits.release()
            self._state_changed.set()
        take_tasks = {result.take_task for result in stream.session_results if result.take_task is not None}
        for task in take_tasks:
            if not task.done():
                task.cancel()
            self._schedule_cleanup(task, f"session-result-take-cleanup:{stream.group_id}")
        local_refs = (
            stream.first_request_barrier,
            *(result.completion for result in stream.session_results),
        )
        for local_ref in local_refs:
            if not local_ref.done():
                local_ref.cancel()
        await asyncio.gather(*local_refs, return_exceptions=True)

    async def _drop_prepared_group(self, stream: RuntimeGroupStream, task_name: str) -> None:
        """Drop a registered Prepare group and release its local stream."""
        if stream.shard.group_streams.get(stream.group_id) is not stream:
            return
        await finish_before_cancellation(self._drop_group_and_release(stream), task_name)


async def _take_session_results(
    stream: RuntimeGroupStream,
    results: Tuple[_SessionResultRef, ...],
) -> None:
    """Take one Group's announced results into stable local refs."""
    session_ids = tuple(result.session_id for result in results)
    try:
        session_results = await stream.shard.handle.take_session_results.remote(stream.group_id, session_ids)
        result_pairs = tuple(zip(results, session_results, strict=True))
        group_error = next(
            (
                session_result
                for _result, session_result in result_pairs
                if isinstance(session_result, RuntimeGroupError)
            ),
            None,
        )
        export_error: Exception | None = None
        for result, session_result in result_pairs:
            if isinstance(session_result, RecoverableSessionFailure):
                stream.recoverable_infra_failed = True
                session_result = None
            try:
                _resolve_session_export(result, session_result)
            except Exception as error:
                result.completion.set_exception(error)
                if export_error is None:
                    export_error = error
        if not stream.first_request_barrier.done():
            if group_error is not None:
                stream.first_request_barrier.set_exception(group_error)
            elif export_error is not None:
                stream.first_request_barrier.set_exception(export_error)
            elif stream.recoverable_infra_failed or any(
                session_result is None for _result, session_result in result_pairs
            ):
                stream.first_request_barrier.set_result(False)
    except Exception as error:
        for result in results:
            completion = result.completion
            if not completion.done():
                completion.set_exception(error)
        if not stream.first_request_barrier.done():
            stream.first_request_barrier.set_exception(error)


def _resolve_session_export(
    result: _SessionResultRef,
    session_result: SessionExportTransport | RuntimeGroupError | None,
) -> None:
    """Resolve one terminal result into its driver-owned ref."""
    completion = result.completion
    if completion.done():
        return
    if isinstance(session_result, RuntimeGroupError):
        completion.set_exception(session_result)
        return
    if session_result is None:
        completion.set_result(None)
        return
    exports = []
    for export_payload in session_result.exports:
        sample = TrainingFieldArtifact(sample_payload=export_payload["sample_payload"]).to_sample()
        mark_sample_agentic_event(sample, "sample_export_collected_at")
        exports.append(
            SampleExport(
                name=export_payload["name"],
                sample=sample,
            )
        )
    completion.set_result(SessionExport(exports=tuple(exports)))


__all__ = ["RuntimeDomain", "RuntimeGroupError", "RuntimeGroupStream"]
