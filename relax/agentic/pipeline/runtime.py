# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Runtime control plane over group-affine Ray SessionShards."""

from __future__ import annotations

import asyncio
import base64
import json
import time
import uuid
import zlib
from argparse import Namespace
from concurrent.futures import Executor
from dataclasses import dataclass, field
from functools import partial
from io import BytesIO
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional, Sequence, Tuple, cast

import httpx
import numpy as np
import ray
import torch

from relax.agentic import AGENTIC_CHAT_API_SERVICE_NAME, format_agentic_status
from relax.agentic.inventory import InventoryRecorder
from relax.agentic.pipeline import (
    GroupExport,
    GroupInput,
    RuntimeGroupError,
    SampleExport,
    SessionExport,
    SessionExportTransport,
    SessionShardProgress,
    SessionSpec,
    TrainingFieldArtifact,
)
from relax.agentic.profile import mark_sample_agentic_event
from relax.agentic.session.state import check_messages
from relax.distributed.replay_manager import replay_data_manager, rollout_kinds
from relax.distributed.replay_manager.backend.sglang import post_generation_request
from relax.engine.rollout import on_policy_distillation as opd
from relax.utils.agentic_obs.records import utc_now
from relax.utils.async_utils import finish_before_cancellation
from relax.utils.http_utils import _post as post_with_client
from relax.utils.http_utils import (
    get,
    init_http_client,
    is_expected_sglang_499,
    is_router_no_available_workers,
    post,
    router_routing_policies,
    router_worker_base_url,
    router_worker_base_urls,
)
from relax.utils.logging_utils import get_logger
from relax.utils.multimodal.config import MultimodalConfig
from relax.utils.s3_model_loader import prepare_model_maybe_update_args
from relax.utils.score_centering import (
    configure_score_centering_request,
    parse_score_centering_response,
    resolve_score_centering_vocab_size,
    score_centering_enabled,
)
from relax.utils.types import Sample


logger = get_logger(__name__)
_CLEANUP_GRACE_S = 5.0


# Compiler calibration messages used to measure the chat-template prefix. Their
# exact roles and text affect prefix subtraction, so changes require tokenizer
# and template coverage rather than cosmetic editing.
_DUMMY_MESSAGES = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "I am a user."},
]


# OpenAI stores historical function.arguments as JSON text, while current
# Hugging Face tool-use templates such as Qwen3.5 expect a mapping. Match
# SGLang serving_chat by decoding arguments only in this rendering copy.
def _messages_for_chat_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rendered_messages = list(messages)
    for message_index, message in enumerate(messages):
        tool_calls = message.get("tool_calls") or ()
        rendered_tool_calls = list(tool_calls)
        changed = False
        for call_index, tool_call in enumerate(tool_calls):
            function = tool_call["function"]
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError as exc:
                    raise ValueError("Assistant tool call function.arguments must be valid JSON.") from exc
                if not isinstance(arguments, dict):
                    raise ValueError("Assistant tool call function.arguments must be a JSON object.")
                rendered_function = dict(function)
                rendered_function["arguments"] = arguments
                rendered_tool_call = dict(tool_call)
                rendered_tool_call["function"] = rendered_function
                rendered_tool_calls[call_index] = rendered_tool_call
                changed = True
        if changed:
            rendered_message = dict(message)
            rendered_message["tool_calls"] = rendered_tool_calls
            rendered_messages[message_index] = rendered_message
    return rendered_messages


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


class SGLangMessageCompiler:
    """Message compiler used by the Shard-owned SGLang adapter."""

    def __init__(
        self,
        *,
        tokenizer: Any,
        processor: Any,
        processor_pool: Any | None = None,
        apply_chat_template_kwargs: dict[str, Any] | None = None,
        use_audio_in_video: bool = False,
        multimodal_config: Any | None = None,
        cpu_executor: Executor,
    ) -> None:
        self.tokenizer = tokenizer
        self.processor = processor
        self.processor_pool = processor_pool
        self.apply_chat_template_kwargs = apply_chat_template_kwargs or {}
        self.use_audio_in_video = use_audio_in_video
        self.multimodal_config = multimodal_config
        self.cpu_executor = cpu_executor

    def _build_prompt_sync(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any] | None,
    ) -> tuple[str, list[int], int, dict[str, float]]:
        template_started_at = time.monotonic()
        prompt_text = self.tokenizer.apply_chat_template(
            _messages_for_chat_template(messages),
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            **(chat_template_kwargs or {}),
        )
        template_elapsed_s = time.monotonic() - template_started_at

        tokenize_started_at = time.monotonic()
        backend_prompt_ids = list(self.tokenizer.encode(prompt_text, add_special_tokens=False))
        tokenize_elapsed_s = time.monotonic() - tokenize_started_at
        return (
            prompt_text,
            backend_prompt_ids,
            0,
            {
                "apply_chat_template_elapsed_s": template_elapsed_s,
                "tokenizer_encode_elapsed_s": tokenize_elapsed_s,
            },
        )

    def _build_observation_prompt_sync(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any] | None,
    ) -> tuple[str, list[int], int, dict[str, float]]:
        template_kwargs = chat_template_kwargs or {}
        rendered_messages = _messages_for_chat_template(messages)
        template_started_at = time.monotonic()
        dummy_prompt = self.tokenizer.apply_chat_template(
            _DUMMY_MESSAGES,
            tools=tools,
            tokenize=False,
            add_generation_prompt=False,
            **template_kwargs,
        ).rstrip("\n")
        formatted_prompt = self.tokenizer.apply_chat_template(
            _DUMMY_MESSAGES + rendered_messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            **template_kwargs,
        )
        template_elapsed_s = time.monotonic() - template_started_at

        tokenize_started_at = time.monotonic()
        trim_length = len(self.tokenizer.encode(dummy_prompt, add_special_tokens=False))
        backend_prompt_ids = list(self.tokenizer.encode(formatted_prompt, add_special_tokens=False))
        tokenize_elapsed_s = time.monotonic() - tokenize_started_at
        if trim_length:
            backend_prompt_ids = backend_prompt_ids[trim_length:]
        return (
            formatted_prompt,
            backend_prompt_ids,
            trim_length,
            {
                "apply_chat_template_elapsed_s": template_elapsed_s,
                "tokenizer_encode_elapsed_s": tokenize_elapsed_s,
            },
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
                prompt_ids = list(processor_output["input_ids"][0])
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

    async def _encode_with_prompt_builder(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any] | None,
        multimodal_inputs: dict[str, Any] | None,
        prompt_builder: Callable[
            [list[dict[str, Any]], list[dict[str, Any]] | None, dict[str, Any] | None],
            tuple[str, list[int], int, dict[str, float]],
        ],
    ) -> EncodedMessages:
        total_started_at = time.monotonic()
        loop = asyncio.get_running_loop()
        prompt_future = loop.run_in_executor(
            self.cpu_executor,
            prompt_builder,
            messages,
            tools,
            chat_template_kwargs,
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
            prompt_text, backend_prompt_ids, trim_length, prompt_timing = await prompt_future
        else:
            prompt_result, multimodal_result = await asyncio.gather(prompt_future, multimodal_future)
            prompt_text, backend_prompt_ids, trim_length, prompt_timing = prompt_result
            normalized_multimodal_inputs, multimodal_timing = multimodal_result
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
        )

    async def encode_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any] | None = None,
        multimodal_inputs: dict[str, Any] | None = None,
    ) -> EncodedMessages:
        return await self._encode_with_prompt_builder(
            messages,
            tools=tools,
            chat_template_kwargs=chat_template_kwargs,
            multimodal_inputs=multimodal_inputs,
            prompt_builder=self._build_prompt_sync,
        )

    async def encode_observation_delta(
        self,
        messages_delta: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any] | None = None,
        multimodal_inputs: dict[str, Any] | None = None,
    ) -> EncodedMessages:
        return await self._encode_with_prompt_builder(
            messages_delta,
            tools=tools,
            chat_template_kwargs=chat_template_kwargs,
            multimodal_inputs=multimodal_inputs,
            prompt_builder=self._build_observation_prompt_sync,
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


class _UnconfirmedAbort(RuntimeError):
    """The responding worker cannot confirm another receiver's request."""


@dataclass
class _WorkerOwners:
    """Each observed receiver needs its own exit or final ACK.

    Anonymous replies cannot be matched.
    """

    exited: dict[str | None, bool] = field(default_factory=dict)
    final_acks: set[str | None] = field(default_factory=set)

    def confirmed(self) -> bool:
        return bool(self.exited or self.final_acks) and all(
            dead or (actor is not None and actor in self.final_acks) for actor, dead in self.exited.items()
        )

    async def send(self, client: httpx.AsyncClient, final: bool, url: str, **kwargs: Any) -> httpx.Response:
        try:
            response = await client.post(url, **kwargs)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
            raise  # No worker received this POST.
        except (httpx.RequestError, asyncio.CancelledError):
            self.exited[None] = False  # Dispatch was possible, even if response decoding failed.
            raise
        actor = response.headers.get("X-Relax-Actor-Id") or None
        if final and response.is_success:
            self.final_acks.add(actor)
            if not self.confirmed():
                raise _UnconfirmedAbort(f"Final abort at {url} still has unconfirmed receivers")
        else:
            self.exited.setdefault(actor, False)
        return response


@dataclass
class _BackendAttempt:
    wire_id: str
    targets: set[str]
    send_done: asyncio.Event = field(default_factory=asyncio.Event)
    owners: dict[str, _WorkerOwners] = field(default_factory=dict)
    pauses: set[asyncio.Event] = field(default_factory=set)


class SGLangBackendAdapter:
    """Shard-owned SGLang compiler and HTTP capability."""

    rollout_manager: Any = None

    def __init__(self, args: Namespace) -> None:
        init_http_client(args)
        self._args = args
        self._resources = load_agentic_compiler_resources(args)
        if score_centering_enabled(args):
            resolve_score_centering_vocab_size(args)
        self._session_lifecycle = args.agentic_session_lifecycle
        self._requests: dict[str, _BackendAttempt] = {}
        self._session_endpoints: dict[str, set[str]] = {}
        # Worker discovery and cleanup must not queue behind routed generation.
        # Managed generation also uses this client and is already bounded by request permits.
        self._managed_http = httpx.AsyncClient(timeout=None, limits=httpx.Limits(max_connections=None))
        self.tokenizer = self._resources.tokenizer
        self.compiler = SGLangMessageCompiler(
            tokenizer=self._resources.tokenizer,
            processor=self._resources.processor,
            processor_pool=self._resources.processor_pool,
            apply_chat_template_kwargs=args.apply_chat_template_kwargs,
            use_audio_in_video=args.use_audio_in_video,
            multimodal_config=MultimodalConfig.from_args(args),
            cpu_executor=self._resources.cpu_executor,
        )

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
    ) -> BackendGenerateResult:
        if (lora_path is None) != (engine_url is None):
            raise ValueError("managed generation requires both a version and an engine endpoint")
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
        if session_id and self._session_lifecycle:
            # The full input_ids remain authoritative; session_id only tags
            # the resulting radix leaves for terminal cleanup.
            payload["session_id"] = session_id
        if lora_path is not None:
            payload["lora_path"] = lora_path
            if session_id:
                self._session_endpoints.setdefault(session_id, set()).add(engine_url)
        headers = None
        if session_id and any(
            policy in ("consistent_hashing", "manual") for policy in router_routing_policies(self._args)
        ):
            headers = {"X-SMG-Routing-Key": session_id}
        started = time.monotonic()
        attempt = _BackendAttempt(payload["rid"], {engine_url} if engine_url else set())
        self._requests[request_id] = attempt

        async def post_to_router(url: str, payload: dict, **kwargs: Any) -> dict:
            # A lost response may already have produced tokens on a worker.
            kwargs["max_retries"] = 1
            try:
                return await post(url, payload, **kwargs)
            except httpx.HTTPStatusError as error:
                if is_router_no_available_workers(error):
                    # Pause can race replay cleanup. The router confirmed there is no worker to abort.
                    self._requests.pop(request_id, None)
                raise

        try:
            output = await post_generation_request(
                replay_data_manager,
                self._managed_post if engine_url else post_to_router,
                f"{engine_url or self._router_url}/generate",
                payload,
                headers=headers,
                fail_fast_no_workers=fail_fast_no_workers,
            )
        except httpx.HTTPStatusError as error:
            aborted = is_expected_sglang_499(error)
            if aborted or error.response.status_code == 400:
                self._requests.pop(request_id, None)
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
        self._requests.pop(request_id, None)
        elapsed = time.monotonic() - started
        meta_info = dict(output["meta_info"])
        # A sealed body must survive parsing only if its manifest reaches the Session.
        with producer.response(meta_info, evaluation=evaluation):
            return self._parse_result(output, meta_info, elapsed, sc_sampling_mode)

    def _parse_result(
        self, output: dict, meta_info: dict, elapsed: float, sc_sampling_mode: str | None
    ) -> BackendGenerateResult:
        token_logprobs = list(meta_info.get("output_token_logprobs") or ())
        tokens = [int(item[1]) for item in token_logprobs] if token_logprobs else list(output["output_ids"])
        sampled_logprobs = [float(item[0]) for item in token_logprobs]
        topk_token_ids = topk_log_probs = support_complete = None
        if sc_sampling_mode is not None:
            sc_result = parse_score_centering_response(
                meta_info,
                self._args.rollout_top_logprobs_num,
                sampling_mode=sc_sampling_mode,
                expected_tokens=tokens,
                vocab_size=self._args.score_centering_vocab_size,
                return_support_complete=True,
            )
            tokens, sampled_logprobs, topk_token_ids, topk_log_probs, support_complete = sc_result
        sanitized_tokens = _sanitize_output_tokens(tokens, self.tokenizer, self.compiler.processor)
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
            raw_output_ids=tokens,
        )

    async def _managed_post(self, url: str, payload: dict, *, headers: dict | None, **_kwargs: Any) -> dict:
        # The general post helper may resend through a local client after a
        # distributed transport error. That is ambiguous for generation.
        response = await self._managed_http.post(url, json=payload, headers=headers)
        response.raise_for_status()
        return response.json()

    async def abort_request(self, request_id: str, *, retain_request: bool = False) -> None:
        attempt = self._requests.get(request_id)
        if attempt is None:
            return

        async def abort(url: str, final: bool) -> None:
            endpoint, payload = f"{url}/abort_request", {"rid": attempt.wire_id}
            if self.rollout_manager is None:
                await post(endpoint, payload, client=self._managed_http)
                if final:
                    attempt.targets.discard(url)
                return

            owners = attempt.owners.setdefault(url, _WorkerOwners())
            if final and owners.final_acks and owners.confirmed():
                return

            async def confirm_receivers(error: Exception) -> bool:
                if not isinstance(error, (httpx.ConnectError, _UnconfirmedAbort)):
                    return False
                snapshot = await self.rollout_manager.agentic_worker_exit_status.remote(self._router_url, url)
                if snapshot is None:
                    return False
                owners.exited.update(snapshot)
                for worker_url, actor in await self._listed_workers():
                    if worker_url == url:
                        owners.exited.setdefault(actor, False)
                return owners.confirmed()

            await post_with_client(
                self._managed_http,
                endpoint,
                payload,
                recover=confirm_receivers,
                send_request=partial(owners.send, self._managed_http, final),
            )

        while self._requests.get(request_id) is attempt:
            final = attempt.send_done.is_set() and not retain_request
            # Register before discovery or any POST. A concurrent final may send
            # its own abort, but cannot retire the RID before earlier pauses report who replied.
            pause = asyncio.Event() if not final and self.rollout_manager is not None else None
            if pause is not None:
                attempt.pauses.add(pause)
            try:
                if not attempt.targets:
                    owners = attempt.owners if self.rollout_manager is not None else None
                    attempt.targets.update(await self._worker_urls(owners))
                    if self._requests.get(request_id) is not attempt:
                        return
                    if not attempt.targets:
                        raise RuntimeError("Cannot confirm backend abort without any worker targets")
                urls = sorted(attempt.targets)
                outcomes = await asyncio.gather(*(abort(url, final) for url in urls), return_exceptions=True)
            finally:
                if pause is not None:
                    attempt.pauses.remove(pause)
                    pause.set()
            if self._requests.get(request_id) is not attempt:
                return
            for outcome in outcomes:
                if isinstance(outcome, BaseException):
                    raise outcome
            if final:
                while attempt.pauses:
                    await asyncio.gather(*(pending.wait() for pending in tuple(attempt.pauses)))
                if self._requests.get(request_id) is not attempt:
                    return
                if attempt.targets.difference(urls) or any(not owner.confirmed() for owner in attempt.owners.values()):
                    continue
                self._requests.pop(request_id)
                return
            if retain_request:
                return
            try:
                await asyncio.wait_for(attempt.send_done.wait(), timeout=0.25)
            except asyncio.TimeoutError:
                pass

    async def close_session(self, session_id: str, *, timeout_s: float) -> bool:
        """Release one terminal Session from every engine radix cache."""

        if not self._session_lifecycle:
            self._session_endpoints.pop(session_id, None)
            return True

        async def close_all_workers() -> list[Any]:
            urls = self._session_endpoints.get(session_id) or await self._worker_urls()
            if not urls:
                raise RuntimeError("Cannot close a backend session without any worker targets")
            return await asyncio.gather(
                *(post(f"{url}/close_session", {"session_id": session_id}, client=self._managed_http) for url in urls),
                return_exceptions=True,
            )

        try:
            outcomes = await asyncio.wait_for(close_all_workers(), timeout=timeout_s)
        except Exception:
            return False
        finally:
            # Cache-close completion is not acknowledgement of a request abort.
            self._session_endpoints.pop(session_id, None)
        return all(not isinstance(outcome, BaseException) for outcome in outcomes)

    async def _listed_workers(self) -> list[tuple[str, str | None]]:
        response = await get(f"{self._router_url}/workers", client=self._managed_http)
        if not isinstance(response["workers"], list):
            raise ValueError("Invalid Router worker listing")
        return [
            (router_worker_base_url(row["url"]), row.get("metadata", {}).get("relax_actor_id") or None)
            for row in response["workers"]
            if row["url"]
        ]

    async def _worker_urls(self, owners: dict[str, _WorkerOwners] | None = None) -> list[str]:
        """Include unhealthy workers: health is not proof that a request
        ended."""
        try:
            workers = await self._listed_workers()
        except Exception:
            response = await get(f"{self._router_url}/list_workers", client=self._managed_http)
            workers = [(url, None) for url in router_worker_base_urls(response["urls"])]
        if owners is not None:
            for url, actor in workers:
                owners.setdefault(url, _WorkerOwners()).exited.setdefault(actor, False)
        return list(dict.fromkeys(url for url, _ in workers))

    async def shutdown(self) -> None:
        await self._managed_http.aclose()
        self._resources.shutdown()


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
    group_streams: Dict[str, "RuntimeGroupStream"] = field(default_factory=dict)
    observed_revision: int = 0
    revision_changed: asyncio.Event = field(default_factory=asyncio.Event)
    observer_task: Optional["asyncio.Task[None]"] = None
    state_change_ref: Optional[Any] = None


@dataclass(eq=False)
class _SessionResultRef:
    """Driver-local completion ref addressed by the Session token."""

    session_id: str
    completion: "asyncio.Future[SessionExport | None]"
    take_task: Optional["asyncio.Task[None]"] = None


@dataclass(eq=False)
class RuntimeGroupStream:
    """Driver capability for one group owned wholly by one SessionShard.

    It binds group identity, Shard ownership, the first-request barrier, and
    terminal Session export refs.
    """

    group_id: str
    shard: _SessionShardBinding
    first_request_barrier: "asyncio.Future[bool]"
    session_results: Tuple[_SessionResultRef, ...]
    interrupted: bool = False
    protected: bool = False
    dropping: bool = False
    stop_reason: tuple[str, str, str] | None = None


def agentic_eval_concurrency_from_args(args: Namespace, eval_group_size: int) -> int:
    """Resolve the resident Eval Group capacity for one dataset."""

    if args.agentic_eval_concurrency is not None:
        return args.agentic_eval_concurrency
    train_session_capacity = args.agentic_concurrency * args.n_samples_per_prompt
    return (train_session_capacity + eval_group_size - 1) // eval_group_size


class RuntimeDomain:
    """Sole adapter between pipeline group refs and their Session owner."""

    def __init__(
        self,
        args: Namespace,
        rollout_mode: Literal["train", "eval"],
        shards: List[_SessionShardBinding],
        concurrency: int,
        admission_coordinator: Any | None = None,
    ) -> None:
        self.args = args
        self.rollout_mode = rollout_mode
        self.teacher_routing_enabled = rollout_mode == "train" and opd.is_teacher_routing_enabled(args)
        self._shards = shards
        self.concurrency = concurrency
        self._admission_coordinator = admission_coordinator
        self._resident_group_permits = asyncio.Semaphore(concurrency)
        self._progress_callback: Callable[[], None] = lambda: None
        self._state_changed = asyncio.Event()
        self._inventory = InventoryRecorder(args, rollout_mode)
        self._cleanup_tasks: set[asyncio.Future[Any]] = set()

    def set_progress_callback(self, callback: Callable[[], None]) -> None:
        """Connect actor-local changes to the resident control loop."""

        self._progress_callback = callback

    @classmethod
    async def connect(
        cls,
        args: Namespace,
        rollout_mode: Literal["train", "eval"],
        concurrency: int,
    ) -> "RuntimeDomain":
        """Borrow Shard handles from the named Ray Serve deployment.

        Frequent control and terminal-data RPCs go directly to their Shard
        owners.
        """

        from ray import serve

        service = serve.get_app_handle(AGENTIC_CHAT_API_SERVICE_NAME)
        shard_entries, admission_coordinator = await service.runtime_resources.remote()
        return cls(
            args,
            rollout_mode,
            [_SessionShardBinding(actor_name=actor_name, handle=handle) for actor_name, handle in shard_entries],
            concurrency,
            admission_coordinator,
        )

    @property
    def resident_group_count(self) -> int:
        """Derive Runtime residency from Shard group capabilities."""

        return sum(len(shard.group_streams) for shard in self._shards)

    async def bind_router(self, router_ip: str, router_port: int, rollout_manager: Any = None) -> None:
        """Wait until all Session owners can use the verified endpoint."""
        manager = (rollout_manager,) if rollout_manager is not None else ()
        bindings = [shard.handle.set_router_address.remote(router_ip, router_port, *manager) for shard in self._shards]
        if self._admission_coordinator is not None:
            bindings.append(self._admission_coordinator.set_router_address.remote(router_ip, router_port))
        await asyncio.wait_for(
            asyncio.gather(*bindings),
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
        launch_decision: Optional[asyncio.Future[bool]] = None,
    ) -> Optional[RuntimeGroupStream]:
        """Register every member and return a leaseable Group capability.

        Members may reach their first IR independently after registration.
        """

        prepare_started_at = time.monotonic()
        prepare_started_at_utc = utc_now()
        group_id = group_input.group_id
        shard = self._shards[zlib.crc32(group_id.encode("utf-8")) % len(self._shards)]
        session_ids = tuple(f"{shard.actor_name}.session-{uuid.uuid4().hex}" for _ in group_input.samples)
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
            self._start_shard_observers()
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
            if launch_decision is not None:
                if not launch_decision.done():
                    launch_decision.set_result(True)
                if not launch_decision.result():
                    self._resident_group_permits.release()
                    return None
            for sample_position, session_id in enumerate(session_ids):
                group_input.samples[sample_position].session_id = session_id
            stream = RuntimeGroupStream(
                group_id=group_id,
                shard=shard,
                first_request_barrier=loop.create_future(),
                session_results=tuple(
                    _SessionResultRef(session_spec.session_id, loop.create_future()) for session_spec in session_specs
                ),
            )
            # Register before the first await so concurrent Prepare calls observe
            # one Shard binding for this stable Group token.
            if group_id in shard.group_streams:
                raise RuntimeGroupError(f"group token is already resident: {group_id}")
        except BaseException as error:
            self._resident_group_permits.release()
            self._inventory.record_group(group_id, group_input.samples, session_ids, started_at=prepare_started_at_utc)
            self._inventory.preparation_failed(group_id, session_ids, error, started_at=prepare_started_at)
            raise
        self._inventory.record_group(group_id, group_input.samples, session_ids, started_at=prepare_started_at_utc)
        for spec in session_specs:
            spec.observation_stage_id = f"session:{spec.session_id}:rollout"
            spec.observation_started_at = prepare_started_at_utc
        shard.group_streams[group_id] = stream
        try:
            registration = asyncio.ensure_future(
                shard.handle.start_group.remote(self.rollout_mode, group_id, session_specs)
            )
        except BaseException as error:
            self._inventory.preparation_failed(
                group_id, session_ids, error, uncertain=True, started_at=prepare_started_at
            )
            await finish_before_cancellation(
                self._release_shard_group(stream),
                f"start-group-submit-cleanup:{group_id}",
            )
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

        return stream

    def observe_group_input(self, group_input: GroupInput) -> None:
        """Keep fetched Groups visible even if shutdown precedes
        preparation."""
        self._inventory.record_group(group_input.group_id, group_input.samples)

    async def lease_group(self, stream: RuntimeGroupStream, rollout_id: int) -> None:
        """Move one prepared group into Runtime and release its IR gate."""

        try:
            await stream.shard.handle.lease_group.remote(stream.group_id, rollout_id)
        except BaseException:
            await finish_before_cancellation(
                self.drop_group(stream),
                f"lease-group-cleanup:{stream.group_id}",
            )
            raise

    async def resume_generation(self, rollout_id: int) -> None:
        """Release the partial-resume gate for the same requests."""

        self._start_shard_observers()
        revisions = await asyncio.gather(
            *(shard.handle.resume_generation.remote(rollout_id) for shard in self._shards)
        )
        await self._wait_for_shard_revisions(revisions)

    async def pause_generation(self) -> None:
        """Seal train IR admission, abort active attempts, and join
        protection."""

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

    async def collect_group(self, stream: RuntimeGroupStream) -> Optional[GroupExport]:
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
                    cast(SessionExport, session_export_ref.result()) for session_export_ref in session_export_refs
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
            return group
        except BaseException:
            await finish_before_cancellation(
                self.drop_group(stream),
                f"wait-group-cleanup:{stream.group_id}",
            )
            raise

    async def drop_group(self, stream: RuntimeGroupStream) -> None:
        """Release Prepare, Runtime, and runner state with one group RPC."""

        if stream.shard.group_streams.get(stream.group_id) is not stream:
            return
        await finish_before_cancellation(self._drop_group_and_release(stream), f"runtime-drop:{stream.group_id}")

    async def _drop_group_and_release(self, stream: RuntimeGroupStream) -> None:
        stream.dropping = True
        # Keep announced exports attributable while their logical transfer ends.
        # Capacity is released before joining these driver-local transfers.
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

    def _schedule_cleanup(self, work: Awaitable[Any], name: str) -> None:
        task = asyncio.ensure_future(work)
        if isinstance(task, asyncio.Task):
            task.set_name(name)
        self._cleanup_tasks.add(task)

        def completed(finished: asyncio.Future[Any]) -> None:
            self._cleanup_tasks.discard(finished)
            if not finished.cancelled() and (error := finished.exception()) is not None:
                logger.warning("Agentic cleanup failed task=%s: %s", name, error)

        task.add_done_callback(completed)

    def _schedule_group_cleanup(self, stream: RuntimeGroupStream, *, drop: bool) -> None:
        self._schedule_cleanup(self._cleanup_group_rpc(stream, drop=drop), f"group-cleanup:{stream.group_id}")

    async def _cleanup_group_rpc(self, stream: RuntimeGroupStream, *, drop: bool) -> None:
        """Best-effort remote retirement after releasing the local Group
        slot."""

        try:
            ref = (
                stream.shard.handle.drop_group.remote(stream.group_id, reason=stream.stop_reason)
                if drop
                else stream.shard.handle.release_group.remote(stream.group_id)
            )
            await ref
        except Exception as error:
            logger.warning("Remote Group cleanup failed for group_id=%s: %s", stream.group_id, error)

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
            "shards": shard_snapshots,
            "group_count": sum(snapshot["group_count"] for snapshot in shard_snapshots),
            "session_count": sum(snapshot["session_count"] for snapshot in shard_snapshots),
            "retained_request_count": sum(snapshot["retained_request_count"] for snapshot in shard_snapshots),
            "backend_request_count": sum(snapshot["backend_request_count"] for snapshot in shard_snapshots),
            "live_process_count": sum(snapshot["live_process_count"] for snapshot in shard_snapshots),
        }

    async def collect_agentic_kv_metrics(self) -> dict[str, float]:
        if not getattr(self.args, "agentic_program_admission", False) and not getattr(
            self.args, "agentic_session_lifecycle", False
        ):
            return {}
        shard_metrics = await asyncio.gather(
            *(shard.handle.agentic_kv_metrics.remote(reset=True) for shard in self._shards),
            return_exceptions=True,
        )
        metrics: dict[str, float] = {}
        for snapshot in shard_metrics:
            if isinstance(snapshot, BaseException):
                continue
            for key, value in snapshot.items():
                if key == "session/lifecycle_enabled":
                    metrics[key] = max(metrics.get(key, 0.0), float(value))
                else:
                    metrics[key] = metrics.get(key, 0.0) + float(value)
        if self._admission_coordinator is not None:
            try:
                metrics.update(await self._admission_coordinator.metrics.remote(True))
            except Exception:
                pass
        return {f"agentic_kv/{key}": value for key, value in metrics.items()}

    async def shutdown(self) -> None:
        """Release local ownership and give remote cleanup a bounded grace."""

        try:
            await self._shutdown_runtime()
        finally:
            await finish_before_cancellation(self._inventory.aclose(), "agentic-inventory-close")

    async def _shutdown_runtime(self) -> None:
        self._schedule_cleanup(self._stop_shard_observers(), "shard-observer-stop")
        streams = tuple(stream for shard in self._shards for stream in shard.group_streams.values())
        for stream in streams:
            if stream.stop_reason is None:
                stream.stop_reason = ("shutdown", "selection", "runtime shut down")
        for stream in streams:
            stream.dropping = True
            await self._release_shard_group(stream)
            self._schedule_group_cleanup(stream, drop=True)
        self._schedule_cleanup(self.trim_memory(), "shard-trim-memory")
        if self._cleanup_tasks:
            _, pending = await asyncio.wait(tuple(self._cleanup_tasks), timeout=_CLEANUP_GRACE_S)
            for task in pending:
                task.cancel()
            if pending:
                logger.warning("Runtime shutdown leaving %s unfinished cleanup tasks", len(pending))
        self._shards.clear()

    async def _release_shard_group(self, stream: RuntimeGroupStream) -> None:
        """Release driver refs after Shard export/drop commits."""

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
            elif any(session_result is None for _result, session_result in result_pairs):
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
