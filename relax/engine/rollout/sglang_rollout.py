# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import contextvars
import copy
import inspect
import uuid
from argparse import Namespace
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, ExitStack, contextmanager, nullcontext
from enum import Enum
from itertools import groupby
from time import monotonic
from typing import Any

import httpx
import numpy as np
import pybase64
import ray
import torch
from tqdm import tqdm

from relax.backends.sglang.admin_auth import get_engine_admin_headers
from relax.distributed.ray.rollout import _EngineInitRecord, _log_rollout_data, get_local_rollout_manager
from relax.distributed.replay_manager import references_enabled, replay_data_manager, rollout_kinds
from relax.distributed.replay_manager.backend.sglang import (
    discard_failed_generation,
    generation_retry_payload,
    post_generation_request,
    track_custom_replay_outputs,
)
from relax.engine.filters.base_types import MetricGatherer, call_dynamic_filter
from relax.engine.rewards import async_rm, batched_async_rm
from relax.engine.rewards.async_eval import (
    eval_judge_errors,
    is_eval_reward_pending,
    observe_eval_task,
    prefer_eval_judge_error,
)
from relax.engine.rollout import on_policy_distillation as opd
from relax.engine.rollout.base_types import RolloutFnEvalOutput, RolloutFnTrainOutput, request_slots
from relax.engine.rollout.dispatch import abort_rollout_workers, rollout_dispatch_gate
from relax.engine.rollout.eval_overlap import eval_progress, overlaps_eval, wait_for_scheduled_eval
from relax.engine.rollout.partial_genrm import PartialGenRM, PartialGenRMAborted
from relax.engine.rollout.replica_metrics import ReplicaMetrics
from relax.engine.rollout.request_permit import GenerationAborted, InferencePermitManager
from relax.engine.rollout.transfer_tasks import _await_with_transfers, _cancel_after_error, _settle_after_error
from relax.hot_tune.rollout import requires_weight_reload
from relax.utils import tracing
from relax.utils.async_utils import run
from relax.utils.data.data import Dataset
from relax.utils.data.data_utils import get_preencoded_text_prompt_ids
from relax.utils.data.image_capture import (
    get_image_token_id,
    image_inputs,
    validate_image_features,
    validate_image_input_ids,
    validate_prompt_token_ids,
)
from relax.utils.data.processing_utils import (
    async_encode_audio_for_rollout_engine,
    async_encode_image_for_rollout_engine,
    async_encode_video_tensor_for_rollout_engine,
    configure_encode_executor,
    load_processor,
    load_tokenizer,
)
from relax.utils.data.processor_pool import ProcessorPool, prepare_mm_inputs_for_ipc, process_sample_in_worker
from relax.utils.genrm_metrics import GenRMMetrics, collect_genrm_metrics, collect_step, current_step, observe_reward
from relax.utils.http_utils import (
    get,
    get_router_worker_urls,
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
from relax.utils.misc import SingletonMeta, load_function
from relax.utils.multimodal.config import MultimodalConfig
from relax.utils.profile_utils import (
    dump_sglang_memory_snapshots,
    start_sglang_profile,
    stop_sglang_profile,
)
from relax.utils.s3_model_loader import prepare_model_maybe_update_args
from relax.utils.sampling_mask import RolloutSamplingMask
from relax.utils.sampling_replay import (
    configure_sampling_replay_request,
    parse_sampling_replay_response,
    sampling_replay_prefix,
)
from relax.utils.scale_utils import is_sync_colocate
from relax.utils.score_centering import (
    append_score_centering_candidates,
    configure_score_centering_request,
    parse_score_centering_response,
    resolve_score_centering_vocab_size,
    score_centering_enabled,
)
from relax.utils.timer import Timer
from relax.utils.tq.lifecycle import clear_training_partition
from relax.utils.tracing.decorators import trace_filter_function
from relax.utils.tracing.rollout import record_sample_mode, trace_rollout_sample
from relax.utils.training.eval_config import EvalDatasetConfig
from relax.utils.training.train_dump_utils import save_debug_rollout_data
from relax.utils.types import Sample
from relax.utils.utils import CURRENT_ROLLOUT_BATCH, compute_dp_size, transfer_batch_to_data_system


__all__ = ["generate_rollout"]

logger = get_logger(__name__)


# Misuse guard for the per-request permit contract. Set while the session-level
# lock (GenerateState.semaphore) is held so that a legacy custom function that
# wrongly calls inference_permit()/post_generate() fails loudly instead of
# deadlocking on the same non-reentrant semaphore. A ContextVar is task-local
# and propagates down the await chain (including create_task children).
_holding_session_lock: contextvars.ContextVar[bool] = contextvars.ContextVar("holding_session_lock", default=False)
_dispatch_evaluation = contextvars.ContextVar("dispatch_evaluation", default=False)


def _ensure_not_holding_session_lock() -> None:
    if _holding_session_lock.get():
        raise RuntimeError(
            "inference_permit()/post_generate() was called while the session-level lock is held. "
            "A custom generate function must declare `manages_inference_permit = True` to use "
            "per-request permits; without it the function runs under the session lock (the same "
            "non-reentrant semaphore) and acquiring a permit would deadlock. "
            "See docs/{zh,en}/guide/customize-training.md."
        )


class GenerateState(metaclass=SingletonMeta):
    """The global state for the generation process."""

    def __init__(self, args: Namespace) -> None:
        # persistent state for the generation process
        prepare_model_maybe_update_args(args, completeness="metadata")
        self.tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        self.processor = load_processor(args.hf_checkpoint, trust_remote_code=True)
        if score_centering_enabled(args):
            resolve_score_centering_vocab_size(args)

        # OPD manager (singleton — one OpdManager per GenerateState)
        self.opd_manager = opd.OpdManager(args) if opd.is_opd_enabled(args) else None

        # Media-encoding thread pool for this rollout worker process, sized by
        # --encode-max-workers (falls back to $RELAX_ENCODE_MAX_WORKERS, then an
        # affinity-aware default). Held on state so consumers use it explicitly.
        self.encode_executor = configure_encode_executor(args.encode_max_workers)

        # Process pool for running HuggingFace processor without GIL contention.
        # Controlled by --mm-processor-pool-size (0 = disabled).
        self.processor_pool = None
        if self.processor is not None:
            pool_size = args.mm_processor_pool_size
            if pool_size > 0:
                try:
                    self.processor_pool = ProcessorPool(
                        model_path=args.hf_checkpoint,
                        pool_size=pool_size,
                        trust_remote_code=True,
                    )
                except Exception as e:
                    logger.warning(f"Failed to create ProcessorPool, falling back to ThreadPoolExecutor: {e}")

        capacity = args.sglang_server_concurrency * args.rollout_num_gpus // args.rollout_num_gpus_per_engine
        self.eval_abort_lock = asyncio.Lock()
        self.permit_manager = InferencePermitManager(capacity)
        # Backward-compatible alias: same underlying semaphore, so the session-level
        # lock path behaves exactly as before. Custom multi-turn rollouts should use
        # inference_permit()/post_generate() instead (see docs customize-training).
        self.semaphore = self.permit_manager.semaphore
        self.sampling_params: dict[str, Any] = dict(
            temperature=args.rollout_temperature,
            top_p=args.rollout_top_p,
            top_k=args.rollout_top_k,
            max_new_tokens=args.rollout_max_response_len,
            stop=args.rollout_stop,
            stop_token_ids=args.rollout_stop_token_ids,
            skip_special_tokens=args.rollout_skip_special_tokens,
            no_stop_trim=True,
            spaces_between_special_tokens=False,
        )

        if args.sglang_enable_deterministic_inference:
            sampling_seed_base = args.rollout_seed
            self.group_sampling_seeds = [sampling_seed_base + i for i in range(args.n_samples_per_prompt)]

        # dp rank balancing
        self.dp_counts = [0] * (args.sglang_dp_size or 1)
        self.dp_rank = 0

        self.partial_genrm = PartialGenRM.from_args(args, self)
        self.reset()

    @contextmanager
    def dp_rank_context(self):
        candidates = [i for i, count in enumerate(self.dp_counts) if count == min(self.dp_counts)]
        dp_rank = int(np.random.choice(candidates))
        self.dp_counts[dp_rank] += 1
        self.dp_rank = dp_rank
        try:
            yield dp_rank
        finally:
            self.dp_counts[dp_rank] -= 1
            assert self.dp_counts[dp_rank] >= 0

    def inference_permit(self) -> AbstractAsyncContextManager[None]:
        """Per-request permit for custom multi-turn rollouts.

        Acquire one permit per model request and release it right after; do not
        hold it during env/tool execution. Only for custom generate functions
        that declare ``manages_inference_permit = True`` -- see
        docs/{zh,en}/guide/customize-training.md.
        """
        _ensure_not_holding_session_lock()
        return self.permit_manager.permit(abort_check=lambda: self.aborted and not _dispatch_evaluation.get())

    async def post_generate(self, url: str, payload: dict, headers: dict | None = None) -> dict:
        """Acquire a per-request permit, honor abort, then POST to the engine.

        Recommended entry point for custom multi-turn rollouts: it scopes the
        permit to exactly one in-flight request. Raises ``GenerationAborted``
        if rollout abort has been signalled by the time the permit is acquired.
        """
        async with self.inference_permit():
            return await post(url, payload, headers=tracing.inject_context(headers))

    def reset(self) -> None:
        self.remaining_batch_size = 0
        self.pendings = set()
        self.protected_pendings = (
            set()
        )  # tasks that should not be aborted (abort_count >= partial_rollout_max_aborted_count)
        self.aborted = False
        self.abort_event = asyncio.Event()
        if self.partial_genrm is not None:
            self.partial_genrm.reset_step()
        self.evaluating = getattr(self, "evaluating", 0)  # preserve eval state across resets
        # Pre-fetched data ObjectRef for cross-step overlap.
        # Persisted across reset() calls so the ref submitted at the end of
        # step N is consumed at the beginning of step N+1.
        if not hasattr(self, "prefetched_samples_ref"):
            self.prefetched_samples_ref: ray.ObjectRef | None = None
        # How many groups the previous step left short of its transfer-queue target
        # (rollout_batch_size - committed_current). The next step backfills exactly this
        # many into rollout_id-1. Persisted across reset() like prefetched_samples_ref;
        # 0 before the first step / when the previous step met its target. fully_async only.
        if not hasattr(self, "last_step_current_deficit"):
            self.last_step_current_deficit = 0

    def submit_generate_tasks(self, args: Namespace, samples: list[list[Sample]]) -> None:
        max_aborted_count = args.partial_rollout_max_aborted_count
        for group in samples:
            task = asyncio.create_task(
                generate_and_rm_group(
                    args,
                    group,
                    sampling_params=self.sampling_params.copy(),
                    evaluation=False,
                )
            )
            # If any sample in the group has been aborted >= partial_rollout_max_aborted_count,
            # mark this task as protected so it won't be aborted again.
            if max_aborted_count is not None and any(sample.abort_count >= max_aborted_count for sample in group):
                self.protected_pendings.add(task)
            else:
                self.pendings.add(task)
        self.remaining_batch_size += len(samples)


async def _run_image_processor(
    state: GenerateState, args: Namespace, prompt: str | list[dict[str, str]] | None, multimodal_inputs: dict
) -> tuple[list[int], dict | None, float]:
    """Run HF processor and return (prompt_ids, mm_train_inputs,
    elapsed_seconds)."""
    t_start = monotonic()
    loop = asyncio.get_running_loop()
    # The shared media may already hold the OPD transport cache. It is not an
    # HF processor input and must not cross the processor worker boundary.
    multimodal_inputs = {key: value for key, value in multimodal_inputs.items() if key != "_opd_image_b64_cache"}

    if state.processor_pool is not None:
        mm_inputs_ipc = prepare_mm_inputs_for_ipc(multimodal_inputs)
        processor_kwargs = {
            "use_audio_in_video": args.use_audio_in_video,
            "return_mm_token_type_ids": False,
        }
        processor_prompt_ids, mm_train_inputs = await loop.run_in_executor(
            state.processor_pool.executor,
            process_sample_in_worker,
            prompt,
            mm_inputs_ipc,
            processor_kwargs,
        )
    else:
        from relax.utils.data.processing_utils import (
            adapt_processor_kwargs,
            expand_kimi_k25_placeholders,
            extract_processor_input_ids,
            remap_mm_train_inputs,
        )

        def _run_processor():
            adapted = adapt_processor_kwargs(
                state.processor,
                multimodal_inputs,
                {
                    "use_audio_in_video": args.use_audio_in_video,
                    "return_mm_token_type_ids": False,
                },
            )
            processor_output = state.processor(text=prompt, **adapted)
            prompt_ids = extract_processor_input_ids(processor_output)
            train_inputs = {
                k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v)
                for k, v in processor_output.items()
                if k not in ["input_ids", "attention_mask"]
            } or None
            train_inputs = remap_mm_train_inputs(state.processor, train_inputs)
            prompt_ids = expand_kimi_k25_placeholders(state.processor, prompt_ids, train_inputs)
            return prompt_ids, train_inputs

        processor_prompt_ids, mm_train_inputs = await loop.run_in_executor(state.encode_executor, _run_processor)

    return processor_prompt_ids, mm_train_inputs, monotonic() - t_start


async def _encode_multimodal_inputs(multimodal_inputs: dict) -> tuple[dict[str, list], float]:
    """Base64-encode multimodal data and return (encoded_data,
    elapsed_seconds)."""
    t_start = monotonic()
    encode_coros = []

    if image_data := multimodal_inputs["images"]:
        encode_coros.extend(async_encode_image_for_rollout_engine(image) for image in image_data)
    image_count = len(image_data) if multimodal_inputs.get("images") else 0

    if video_data := multimodal_inputs["videos"]:
        encode_coros.extend(async_encode_video_tensor_for_rollout_engine(video) for video in video_data)
    video_count = len(video_data) if multimodal_inputs.get("videos") else 0

    if audio_data := multimodal_inputs["audio"]:
        encode_coros.extend(async_encode_audio_for_rollout_engine(audio) for audio in audio_data)

    encoded: dict[str, list] = {}
    if encode_coros:
        results = await asyncio.gather(*encode_coros)
        offset = 0
        if image_count:
            encoded["image_data"] = list(results[offset : offset + image_count])
            offset += image_count
        if video_count:
            encoded["video_data"] = list(results[offset : offset + video_count])
            offset += video_count
        if offset < len(results):
            encoded["audio_data"] = list(results[offset:])

    return encoded, monotonic() - t_start


def _decode_rollout_indexer_topk(meta_info: dict[str, Any], num_rows: int) -> np.ndarray:
    """Decode SGLang's shape-less DSV4 indexer payload.

    SGLang returns one int32 row for every input token except the final one.
    The remaining width is ``num_c4_layers * index_topk`` and is intentionally
    kept flat here. Megatron's concrete model config validates and selects the
    C4 columns that are built on this PP rank.
    """
    encoded = meta_info.get("indexer_topk")
    if encoded is None:
        raise RuntimeError(
            "SGLang did not return meta_info['indexer_topk'] while --use-rollout-indexer-replay is enabled."
        )
    if num_rows <= 0:
        raise ValueError(f"indexer replay requires at least one captured row, got {num_rows}")

    values = np.frombuffer(pybase64.b64decode(encoded.encode("ascii")), dtype=np.int32)
    if values.size == 0 or values.size % num_rows != 0:
        raise ValueError(
            "Invalid SGLang indexer_topk payload: "
            f"num_values={values.size} is not a positive multiple of num_rows={num_rows}."
        )
    return values.reshape(num_rows, values.size // num_rows)


class _RetryableNetworkError(Enum):
    """Response failures that require aborting the old RID before resampling."""

    READ = httpx.ReadError
    REMOTE_PROTOCOL = httpx.RemoteProtocolError


_RETRYABLE_NETWORK_ERRORS = tuple(error.value for error in _RetryableNetworkError)


def _elastic_worker_records(router: str) -> dict[tuple[str, str], _EngineInitRecord]:
    records = {}
    for server in get_local_rollout_manager().servers.values():
        for group in list(server.engine_groups):
            if router != f"http://{group.router_ip}:{group.router_port}":
                continue
            if not group.uses_elastic_registry_cleanup() and not (
                is_sync_colocate(group.args)
                and group.is_scaled_out
                and group.pg is not None
                and group.has_single_router_url()
            ):
                continue
            for record in list(group.engine_init_records.values()):
                if record.router_url and record.router_cleanup is not None:
                    records[record.router_url, record.router_cleanup.actor_id] = record
    return records


async def _abort_for_resample(
    args: Namespace, router: str, rid: str, *, allow_elastic_recovery: bool
) -> list[_EngineInitRecord]:
    # Use a separate control connection even when all generation slots are busy.
    async with httpx.AsyncClient(trust_env=False) as client:
        # A replica may retire while the Router response is in flight.
        records = _elastic_worker_records(router) if allow_elastic_recovery else {}
        rows = (await get(f"{router}/workers", client=client))["workers"]
        workers = router_worker_base_urls(row["url"] for row in rows)
        if not workers:
            raise RuntimeError(f"No SGLang workers to confirm abort for {rid}")
        if allow_elastic_recovery:
            # Include replicas published during the GET, still keyed by URL and actor ID.
            records.update(_elastic_worker_records(router))
        # Resolving a shared admin key may block on ray.get or file I/O.
        headers = await asyncio.to_thread(get_engine_admin_headers, args)
        replies = await asyncio.gather(
            *(
                post(f"{worker}/abort_request", {"rid": rid}, headers=headers, client=client, max_retries=1)
                for worker in workers
            ),
            return_exceptions=True,
        )
        disconnected = []
        for worker, reply in zip(workers, replies, strict=True):
            if isinstance(reply, (httpx.ConnectError, httpx.ConnectTimeout)) and records:
                matches = [row for row in rows if row["url"] == worker]
                if len(matches) == 1 and (actor_id := matches[0].get("metadata", {}).get("relax_actor_id")):
                    record = records.get((worker, actor_id))
                    if record is not None:
                        disconnected.append(record)
                        continue
            if isinstance(reply, BaseException):
                raise reply
            if not is_abort_acknowledged(reply):
                raise RuntimeError(f"SGLang worker {worker} did not acknowledge the abort for {rid}")
        return disconnected


async def _wait_for_dead_elastic_workers(records: list[_EngineInitRecord], abort_event: asyncio.Event | None) -> None:
    # A connection failure alone does not establish that the old RID has stopped.
    while not all(record.actor_confirmed_dead and record.router_removed for record in records):
        if abort_event is not None and abort_event.is_set():
            return  # The caller checks cancellation before opening another attempt.
        await asyncio.sleep(0.1)


async def _post_generation(
    args: Namespace, state: "GenerateState", url: str, payload: dict, headers: dict | None, evaluation: bool
) -> Any:
    if "rid" not in payload:
        payload = {**payload, "rid": uuid.uuid4().hex}
    headers = tracing.inject_context(headers)
    router_recovery_enabled = not evaluation and args.fully_async
    gate = rollout_dispatch_gate.get()
    max_resamples = getattr(args, "rollout_max_resamples", 1)
    resamples = 0
    waited_for_workers = False
    abort_event = getattr(state, "abort_event", None)
    cancelling = getattr(asyncio.current_task(), "cancelling", None)

    def check_cancelled() -> None:
        if cancelling is not None and cancelling():
            raise asyncio.CancelledError
        if not evaluation and abort_event is not None and abort_event.is_set():
            raise GenerationAborted

    async def send(url, payload, **kwargs):
        # Opening a Replay attempt may have yielded to a weight sync.
        if resamples or waited_for_workers:
            check_cancelled()
        return await post(url, payload, **kwargs)

    while True:
        try:
            if gate is not None and not await gate.acquire(None if evaluation else state.abort_event):
                raise GenerationAborted
            try:
                return await post_generation_request(
                    replay_data_manager,
                    send,
                    url,
                    payload,
                    headers=headers,
                    fail_fast_no_workers=router_recovery_enabled,
                )
            finally:
                if gate is not None:
                    gate.release()
        except (httpx.HTTPStatusError, *_RETRYABLE_NETWORK_ERRORS) as error:
            if isinstance(error, httpx.HTTPStatusError) and not evaluation and is_expected_sglang_499(error):
                raise GenerationAborted from error
            if isinstance(error, _RETRYABLE_NETWORK_ERRORS) or is_router_upstream_failure(error):
                rid = payload["rid"]
                if (
                    resamples >= max_resamples
                    or not rid
                    or router_uses_pd_disaggregation(args)
                    or getattr(error, "__notes__", ())
                ):
                    # A failed Replay close leaves a note on the original HTTP error.
                    raise
                check_cancelled()
                try:
                    router = url.removesuffix("/generate")
                    allow_elastic_recovery = (
                        not evaluation
                        and not getattr(args, "inference_recovery", False)
                        and (
                            is_sync_colocate(args)
                            or (args.fully_async and getattr(args, "use_fault_tolerance", False))
                        )
                    )
                    async with gate.worker_abort_lock if gate is not None else nullcontext():
                        check_cancelled()
                        disconnected = await asyncio.wait_for(
                            _abort_for_resample(args, router, rid, allow_elastic_recovery=allow_elastic_recovery),
                            timeout=10.0,
                        )
                    if disconnected:
                        # Allow the first probe or next periodic check, then DCS and Router cleanup.
                        probe_wait = max(
                            args.rollout_health_check_interval, getattr(args, "rollout_health_check_first_wait", 0)
                        )
                        await asyncio.wait_for(
                            _wait_for_dead_elastic_workers(disconnected, abort_event),
                            timeout=probe_wait + 3.0 + 10.0,
                        )
                except Exception as cleanup:
                    if hasattr(error, "add_note"):
                        error.add_note(f"Cannot confirm SGLang abort for {rid}: {cleanup!r}")
                    raise error from cleanup
                check_cancelled()
                payload = generation_retry_payload(payload, after_no_workers=False)
                resamples += 1
                logger.warning(
                    "SGLang generation failed (%s), resampling %d/%d after abort: %s -> %s",
                    type(error).__name__,
                    resamples,
                    max_resamples,
                    rid,
                    payload["rid"],
                )
                continue
            if not router_recovery_enabled or abort_event is None or not is_router_no_available_workers(error):
                raise
            check_cancelled()
            if waited_for_workers:
                raise RuntimeError("SGLang router still has no available workers after recovery wait") from error
            wait_s = float(getattr(args, "router_cb_timeout_duration_secs", 60)) + 2
            logger.warning("SGLang router has no available workers; retrying generation once after %.1fs", wait_s)
            try:
                await asyncio.wait_for(abort_event.wait(), timeout=wait_s)
            except asyncio.TimeoutError:
                waited_for_workers = True
                payload = generation_retry_payload(payload, after_no_workers=True)
            else:
                raise GenerationAborted from error


async def generate(
    args: Namespace, sample: Sample, sampling_params: dict[str, Any], evaluation: bool = False
) -> Sample:
    """Generate using traditional SGLang router with token-based workflow."""
    with ExitStack() as response_scope:
        return await _generate(args, sample, sampling_params, evaluation or _dispatch_evaluation.get(), response_scope)


def _is_valid_token_id(value: Any, unk_token_id: Any = None) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value != unk_token_id


def _resolve_pad_token_id(tokenizer: Any) -> int | None:
    pad = getattr(tokenizer, "pad_token_id", None)
    if isinstance(pad, int) and not isinstance(pad, bool):
        return pad
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int) and not isinstance(eos, bool):
        return eos
    if isinstance(eos, (list, tuple)):
        for item in eos:
            if isinstance(item, int) and not isinstance(item, bool):
                return item
    return None


def _collect_media_token_ids(processor: Any, tokenizer: Any) -> dict[str, set[int]]:
    """Collect valid per-modality placeholder token IDs without raising on text-only models."""
    unk_id = getattr(tokenizer, "unk_token_id", None)
    collected: dict[str, set[int]] = {}
    for attr in ("image_token_id", "audio_token_id", "video_token_id"):
        ids: set[int] = set()
        for src in (tokenizer, processor):
            if src is None:
                continue
            tok_id = getattr(src, attr, None)
            if _is_valid_token_id(tok_id, unk_id):
                ids.add(tok_id)
        if attr == "image_token_id" and processor is not None:
            image_token = getattr(processor, "image_token", None)
            convert_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
            if isinstance(image_token, str) and callable(convert_fn):
                mapped = convert_fn(image_token)
                if _is_valid_token_id(mapped, unk_id):
                    ids.add(mapped)
        collected[attr] = ids
    return collected


def _find_response_media_tokens(
    new_response_tokens: list[int], tokenizer: Any, processor: Any
) -> list[tuple[str, str, int]]:
    """Return stray sampled media placeholder tokens present in ``new_response_tokens``."""
    if not new_response_tokens:
        return []
    pad_token_id = _resolve_pad_token_id(tokenizer)
    response_token_set = set(new_response_tokens)
    media_by_attr = _collect_media_token_ids(processor, tokenizer)
    found: list[tuple[str, str, int]] = []
    for media_label, attr in (("Image", "image_token_id"), ("Audio", "audio_token_id"), ("Video", "video_token_id")):
        for media_token_id in sorted(media_by_attr.get(attr, ())):
            if media_token_id == pad_token_id:
                continue
            if media_token_id in response_token_set:
                found.append((media_label, attr, media_token_id))
    return found


def _sanitize_response_media_tokens(new_response_tokens: list[int], tokenizer: Any, processor: Any) -> None:
    """Replace stray sampled media placeholder tokens (tokenizer or processor IDs) with pad_token_id."""
    if not new_response_tokens:
        return
    pad_token_id = _resolve_pad_token_id(tokenizer)
    if pad_token_id is None:
        return
    for media_label, attr, media_token_id in _find_response_media_tokens(new_response_tokens, tokenizer, processor):
        while media_token_id in new_response_tokens:
            index = new_response_tokens.index(media_token_id)
            new_response_tokens[index] = pad_token_id
            logger.warning(
                f"{media_label} token found in output tokens, replaced with pad_token_id. "
                f"Consider updating the model's stop condition to stop at {attr} if you want to avoid this."
            )


async def _generate(
    args: Namespace, sample: Sample, sampling_params: dict[str, Any], evaluation: bool, response_scope: ExitStack
) -> Sample:
    if args.ci_test:
        assert isinstance(sample.prompt, str)

    preencoded_prompt_ids = None if sample.prompt_token_ids is not None else get_preencoded_text_prompt_ids(sample)
    state = GenerateState(args)
    sr_enabled = not evaluation and getattr(args, "use_rollout_sampling_replay", False)
    if sr_enabled and state.partial_genrm is not None:
        raise ValueError("sampling replay does not support Partial GenRM token rewriting")
    prefix = sampling_replay_prefix(sample) if sr_enabled else None
    opd_enabled = opd.is_opd_enabled(args, evaluation=evaluation)
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

    assert sample.status == Sample.Status.PENDING or sample.status == Sample.Status.ABORTED, (
        f"Sample status is {sample.status}"
    )

    _t_image_processor: float | None = None
    # K2.x ships a multimodal AutoProcessor even for text-only fine-tunes; the
    # data loader always populates multimodal_inputs with empty-list placeholders
    # in that case, so check for actual media content before routing through the
    # image processor (which would otherwise raise on text-only K2.x) — and use
    # the same gate downstream so SGLang's payload doesn't get empty media fields.
    _has_media = sample.multimodal_inputs is not None and any(
        sample.multimodal_inputs.get(k) for k in ("images", "videos", "audio")
    )
    image_policy = _has_media and not evaluation and (sr_enabled or score_centering_enabled(args))
    if image_policy and (not args.multimodal_keys or state.processor is None):
        raise ValueError("Image policy capture requires image keys and a training processor")
    verify_image_prefix = (opd_enabled and _has_media) or image_policy
    if verify_image_prefix:
        image_inputs(sample.multimodal_inputs)
    from relax.utils.data.processing_utils import encode_rollout_prompt

    if sample.prompt_token_ids is not None:
        tokenizer_prompt_ids = sample.prompt_token_ids.copy()
    elif preencoded_prompt_ids is not None:
        tokenizer_prompt_ids = preencoded_prompt_ids
    else:
        tokenizer_prompt_ids = encode_rollout_prompt(
            state.tokenizer, sample.prompt, len((sample.multimodal_inputs or {}).get("images") or [])
        )
    if state.processor and _has_media:
        text, inputs = sample.prompt, sample.multimodal_inputs
        if sample.prompt_token_ids is not None:
            text, inputs = None, {**inputs, "input_ids": sample.prompt_token_ids}
        processor_prompt_ids, sample.multimodal_train_inputs, _t_image_processor = await _run_image_processor(
            state, args, text, inputs
        )
    else:
        processor_prompt_ids = tokenizer_prompt_ids
    if image_policy or sr_enabled:
        validate_image_features(sample.multimodal_inputs, sample.multimodal_train_inputs)

    # Generated tokens count even when detokenization produces no text.
    prior_response_length = sample.response_length
    sampling_params["max_new_tokens"] -= prior_response_length

    assert sampling_params["max_new_tokens"] >= 0, (
        f"max_new_tokens: {sampling_params['max_new_tokens']} should not be less than 0"
    )
    if sampling_params["max_new_tokens"] == 0:
        if sr_enabled:
            sample.tokens = sample.tokens or processor_prompt_ids
            sample.rollout_tokens = sample.rollout_tokens or tokenizer_prompt_ids
            sample.rollout_log_probs = sample.rollout_log_probs or []
            sample.rollout_sampling_mask = prefix
        sample.status = Sample.Status.TRUNCATED
        return sample

    # Prepare payload for sglang server
    payload = {
        "sampling_params": sampling_params,
        "return_logprob": not evaluation,
    }

    replay_producer = replay_data_manager.register_producer(rollout_kinds(args))
    payload.update(replay_producer.request_options(evaluation=evaluation))
    if args.use_rollout_indexer_replay and not evaluation:
        payload["return_indexer_topk"] = True

    if opd_enabled:
        state.opd_manager.before_rollout(payload)
    sc_sampling_mode = configure_score_centering_request(args, payload) if not evaluation else None
    if sr_enabled:
        configure_sampling_replay_request(args, payload)
    # LoRA adapter mode: route generation through the trained adapter registered on the engine
    # (see UpdateWeightFromTensor._push_lora_adapter). Without lora_path the engine serves the
    # base model only and rollouts would not reflect the trained policy.
    if args.lora_rank > 0 and args.lora_adapter_mode:
        from relax.utils.megatron_peft_utils import LORA_ADAPTER_NAME

        payload["lora_path"] = LORA_ADAPTER_NAME

    _t_mm_encode: float | None = None
    if _has_media:
        # Use pre-encoded data from group-level de-dup if available; otherwise encode inline.
        pre_encoded = getattr(sample, "_pre_encoded_mm", None)
        if pre_encoded is not None:
            encoded_mm = pre_encoded
            _t_mm_encode = getattr(sample, "_pre_encoded_mm_elapsed", 0.0)
            del sample._pre_encoded_mm
            if hasattr(sample, "_pre_encoded_mm_elapsed"):
                del sample._pre_encoded_mm_elapsed
        else:
            encoded_mm, _t_mm_encode = await _encode_multimodal_inputs(sample.multimodal_inputs)
        payload.update(encoded_mm)

    # Resume with the exact rollout prefix, including any tokens that decoded to empty text.
    if prior_response_length > 0:
        payload["input_ids"] = sample.rollout_tokens
    else:
        payload["input_ids"] = tokenizer_prompt_ids
        # Initialize sample.tokens for the first turn
        if preencoded_prompt_ids is not None or not sample.tokens:
            sample.tokens = processor_prompt_ids
        if preencoded_prompt_ids is not None or not sample.rollout_tokens:
            sample.rollout_tokens = tokenizer_prompt_ids

    if verify_image_prefix:
        validate_image_input_ids(
            payload["input_ids"],
            sample.tokens,
            sample.response_length,
            len(image_inputs(sample.multimodal_inputs)),
            get_image_token_id(state.processor, state.tokenizer),
        )
        payload["return_prompt_token_ids"] = True

    # Provide a routing key so cache-affinity routers pin related requests to the same
    # engine and reuse its prefix/KV cache.
    headers = None
    routing_policies = router_routing_policies(args)
    if "manual" in routing_policies:
        # Pin all samples of one prompt group to the same engine so the shared prompt
        # prefix is prefilled once and reused across the group.
        routing_key = str(sample.group_index) if sample.group_index is not None else sample.session_id
        if routing_key:
            headers = {"X-SMG-Routing-Key": routing_key}
    elif "consistent_hashing" in routing_policies and sample.session_id:
        headers = {"X-SMG-Routing-Key": sample.session_id}

    _t_generate_start = monotonic()
    output = await _post_generation(args, state, url, payload, headers, evaluation)
    _t_generate = monotonic() - _t_generate_start

    meta_info = output["meta_info"]
    if not evaluation and (step := current_step.get()) is not None:
        step.record_policy(meta_info)
    # An interrupted request can lack replay data and complete logprobs.
    # Reuse the 499 path so the current prompt can be generated again.
    if not evaluation and replay_producer.kinds and meta_info.get("finish_reason", {}).get("type") == "abort":
        replay_producer.discard_response(meta_info)
        raise GenerationAborted

    response_scope.enter_context(replay_producer.response(meta_info, evaluation=evaluation))
    sc_result = None
    if sc_sampling_mode is not None:
        sc_result = parse_score_centering_response(
            output["meta_info"],
            args.rollout_top_logprobs_num,
            sampling_mode=sc_sampling_mode,
            expected_tokens=output.get("output_ids"),
            vocab_size=resolve_score_centering_vocab_size(args),
            return_support_complete=True,
        )
    if verify_image_prefix:
        validate_prompt_token_ids(output, sample.tokens)

    captured_replay_tokens = None
    _t_post_generate_start = monotonic()
    if sr_enabled:
        sampled_tokens, new_response_log_probs, support = parse_sampling_replay_response(
            output, top_k=args.rollout_top_k
        )
        new_response_tokens = sampled_tokens.copy()
    elif "output_token_logprobs" in output["meta_info"]:
        new_response_tokens = [item[1] for item in output["meta_info"]["output_token_logprobs"]]
        new_response_log_probs = [item[0] for item in output["meta_info"]["output_token_logprobs"]]
    else:
        new_response_tokens = output["output_ids"]
        new_response_log_probs = []

    if opd_enabled:
        new_response_tokens, new_response_log_probs = state.opd_manager.parse_rollout_logprobs(
            output["meta_info"], new_response_tokens, new_response_log_probs
        )

    if sc_result is not None:
        new_response_tokens, new_response_log_probs, *_ = sc_result
        # Keep an independent copy to detect in-place token sanitization.
        sc_tokens_before_sanitization = list(new_response_tokens)

    if verify_image_prefix:
        media_by_attr = _collect_media_token_ids(state.processor, state.tokenizer)
        media_token_ids = set().union(*media_by_attr.values())
        media_token_ids.add(get_image_token_id(state.processor, state.tokenizer))
        if any(token in media_token_ids for token in new_response_tokens):
            raise ValueError("Image rollout cannot replace sampled media tokens; configure a stop token.")

    captured_replay_tokens = replay_producer.capture_tokens_before_normalization(
        sample.tokens, new_response_tokens, state.tokenizer, state.processor, evaluation=evaluation
    )

    found_media_tokens = _find_response_media_tokens(new_response_tokens, state.tokenizer, state.processor)
    if found_media_tokens:
        if evaluation:
            _sanitize_response_media_tokens(new_response_tokens, state.tokenizer, state.processor)
        elif sc_result is not None:
            raise ValueError(
                "Score Centering requires unchanged generated token IDs to preserve behavior probabilities"
            )
        elif sr_enabled:
            raise ValueError("sampling replay requires unchanged generated token IDs")
        else:
            # Mutating sampled media tokens to pad_token_id in-place would leave rollout_log_probs
            # attached to a different token (breaking TIS / importance ratios). Abort for resampling.
            labels = ", ".join(f"{label}({attr}={tid})" for label, attr, tid in found_media_tokens)
            logger.warning(
                f"Sampled media placeholder token(s) [{labels}] in training rollout output; "
                "aborting sample for resampling to preserve token/logprob alignment. "
                "Consider configuring stop_token_ids for these media tokens."
            )
            replay_producer.discard_response(meta_info, evaluation=evaluation)
            sample.metadata["_media_token_abort_labels"] = labels
            sample.status = Sample.Status.ABORTED
            return sample

    # K2.x tokenizers don't expose image_token_id but reserve <|media_pad|>
    # for vision input slots. A hallucinated <|media_pad|> in the response
    # inflates num_placeholders past sum(feature_lengths) in the bridge,
    # forcing dynamic expansion → broadcast → 233 GiB OOM. Replace in-place
    # so positional accounting matches sglang's per-token logprobs.
    if state.processor is not None:
        from relax.utils.data.processing_utils import sanitize_kimi_k25_response_tokens

        sanitized = sanitize_kimi_k25_response_tokens(state.processor, new_response_tokens)
        if sanitized is not new_response_tokens:
            replaced = sum(1 for a, b in zip(new_response_tokens, sanitized, strict=True) if a != b)
            if replaced:
                logger.warning(
                    f"K2.x: replaced {replaced} stray <|media_pad|> token(s) in rollout response with pad_token_id."
                )
            new_response_tokens = sanitized

    if captured_replay_tokens is not None:
        normalized_replay_tokens = sample.tokens + new_response_tokens

    # Update sample with tokens directly - avoiding re-tokenization
    if sc_result is not None and new_response_tokens != sc_tokens_before_sanitization:
        raise ValueError("Score Centering requires unchanged generated token IDs to preserve behavior probabilities")
    if sr_enabled:
        if new_response_tokens != sampled_tokens:
            raise ValueError("sampling replay requires unchanged generated token IDs")
        sample.rollout_sampling_mask = RolloutSamplingMask.concatenate([prefix, support]) if len(prefix) else support
    sample.tokens = sample.tokens + new_response_tokens
    sample.rollout_tokens = sample.rollout_tokens + new_response_tokens
    sample.response_length += len(new_response_tokens)
    sample.response += output["text"]

    # When partial rollout and masking off policy is enabled, update the loss mask
    if sample.loss_mask is not None:
        assert args.partial_rollout and args.mask_offpolicy_in_partial_rollout
        sample.loss_mask += [1] * len(new_response_tokens)

    if sample.rollout_log_probs is None:
        sample.rollout_log_probs = []
    sample.rollout_log_probs += new_response_log_probs
    if sc_result is not None:
        append_score_centering_candidates(sample, *sc_result[2:])

    if opd_enabled:
        state.opd_manager.after_rollout(sample, output)

    if captured_replay_tokens is not None and sample.tokens != normalized_replay_tokens:
        raise ValueError("Replay tokens changed after media normalization")
    replay_producer.accept_response(
        sample, output["meta_info"], args, evaluation=evaluation, captured_tokens=captured_replay_tokens
    )

    if args.use_rollout_indexer_replay and not evaluation:
        sample.rollout_indexer_topk = _decode_rollout_indexer_topk(output["meta_info"], len(sample.tokens) - 1)

    sample.update_from_meta_info(args, output["meta_info"])
    _t_post_generate = monotonic() - _t_post_generate_start

    _timing: dict[str, float] = {"generate": _t_generate, "post_generate": _t_post_generate}
    if _t_image_processor is not None:
        _timing["image_processor"] = _t_image_processor
    if _t_mm_encode is not None:
        _timing["mm_encode"] = _t_mm_encode
    sample.metadata["_timing"] = _timing

    if sample.rollout_replay_refs and not evaluation:
        await replay_producer.adopt_native_response(sample, args, meta_info)
    return sample


async def _dispatch_generate(
    state: "GenerateState",
    args: Namespace,
    sample: Sample,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> Sample | list[Sample]:
    """Run the selected generator with an inference permit.

    By default, hold a permit until generation returns. Custom generators with
    manages_inference_permit=True manage permits for individual requests.
    Return an ABORTED sample on GenerationAborted so callers can handle an
    unfinished response without failing the group call.
    """
    custom_func_path = getattr(sample, "generate_function_path", None) or args.custom_generate_function_path
    if custom_func_path and not evaluation and getattr(args, "use_rollout_sampling_replay", False):
        raise ValueError("sampling replay requires standard SGLang generation")
    custom_generate_func = load_function(custom_func_path) if custom_func_path is not None else None
    manages_permit = bool(getattr(custom_generate_func, "manages_inference_permit", False))

    async def _run() -> Sample | list[Sample]:
        if state.aborted and not evaluation:
            sample.status = Sample.Status.ABORTED
            return sample
        with state.dp_rank_context() as _:
            record_sample_mode("resume_generate" if sample.response_length > 0 else "generate")
            if custom_generate_func is None:
                return await generate(args, sample, sampling_params, evaluation=evaluation)
            if "evaluation" in inspect.signature(custom_generate_func).parameters:
                return await custom_generate_func(args, sample, sampling_params, evaluation=evaluation)
            return await custom_generate_func(args, sample, sampling_params)

    # Three-argument custom generators can delegate to generate() without passing evaluation.
    mode_token = _dispatch_evaluation.set(evaluation)
    try:
        if manages_permit or (custom_generate_func is None and rollout_dispatch_gate.get() is not None):
            return await _run()
        waiting = monotonic()
        async with state.semaphore:
            if not evaluation and (step := current_step.get()) is not None:
                step.policy_waits.append(monotonic() - waiting)
            token = _holding_session_lock.set(True)
            try:
                return await _run()
            finally:
                _holding_session_lock.reset(token)
    except GenerationAborted:
        sample.status = Sample.Status.ABORTED
        return sample
    finally:
        _dispatch_evaluation.reset(mode_token)


@trace_rollout_sample(args_arg="args", sample_arg="sample")
@track_custom_replay_outputs
async def generate_and_rm(
    args: Namespace,
    sample: Sample,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> Sample | list[Sample]:
    # mask previous off-policy generation for partial rollout
    if args.partial_rollout and args.mask_offpolicy_in_partial_rollout and sample.response_length > 0:
        sample.loss_mask = [0] * sample.response_length

    state = GenerateState(args)
    partial_genrm = getattr(state, "partial_genrm", None)
    resume_judge_only = partial_genrm is not None and not evaluation and partial_genrm.restore(sample)
    if sample.status in (Sample.Status.COMPLETED, Sample.Status.TRUNCATED) and not resume_judge_only:
        if not evaluation and (step := current_step.get()) is not None:
            step.reused += 1
        assert sample.response is not None
        if not args.group_rm:
            assert sample.reward is not None
        record_sample_mode("reuse")
        return sample

    if resume_judge_only:
        record_sample_mode("resume_reward")
    teacher_routing_enabled = opd.is_teacher_routing_enabled(args, evaluation=evaluation)
    if teacher_routing_enabled and not args.group_rm:
        state.opd_manager.response_stats.admit(sample.response_key, sample.metadata["teacher_id"])

    generated = (
        sample
        if resume_judge_only
        else await _dispatch_generate(state, args, sample, sampling_params, evaluation=evaluation)
    )
    # Group reward and Teacher scoring run in generate_and_rm_group.
    if args.group_rm:
        return generated

    results = generated if isinstance(generated, list) else [generated]
    if any(result.status == Sample.Status.ABORTED for result in results):
        if teacher_routing_enabled:
            state.opd_manager.response_stats.finish(sample.response_key)
        return generated

    # Custom generation may already have assigned rewards to some outputs.
    if isinstance(generated, list):
        samples_need_reward = [sample for sample in generated if sample.reward is None]
        rewards = await batched_async_rm(args, samples_need_reward, evaluation=evaluation)
        for sample, reward in zip(samples_need_reward, rewards, strict=False):
            sample.reward = reward
    elif generated.reward is None:
        reward_kwargs = {"evaluation": evaluation}
        if partial_genrm is not None and not evaluation:
            reward_kwargs["genrm_generate"] = partial_genrm.bind(generated)
        try:
            with observe_reward(generated, resume_judge_only):
                generated.reward = await async_rm(args, generated, **reward_kwargs)
        except PartialGenRMAborted:
            generated.status = Sample.Status.ABORTED
            if teacher_routing_enabled:
                state.opd_manager.response_stats.finish(sample.response_key)
            return generated
        if partial_genrm is not None:
            partial_genrm.clear(generated)

    if opd.is_opd_enabled(args, evaluation=evaluation):
        await state.opd_manager.prefill(generated, _encode_multimodal_inputs)

    return generated


def _collect_timing_from_samples(samples: list[Sample]) -> dict[str, list[float]]:
    """Extract per-phase timing lists from sample metadata written by
    generate()."""
    collected: dict[str, list[float]] = {}
    for sample in samples:
        timing = sample.metadata.get("_timing")
        if not timing:
            continue
        for key, value in timing.items():
            collected.setdefault(key, []).append(value)
    return collected


def _aggregate_rollout_timing(all_samples: list[Sample], get_samples_times: list[float]) -> dict[str, float]:
    if (step := current_step.get()) is not None:
        # Previous steps' generation timings survive on carried samples.
        all_samples = [s for s in all_samples if step.generated_here(s)]
    timing_data = _collect_timing_from_samples(all_samples)
    metrics: dict[str, float] = {}

    for phase in ("image_processor", "mm_encode", "generate", "post_generate"):
        values = timing_data.get(phase, [])
        if not values:
            continue
        metrics[f"perf_detail/rollout/{phase}_time/mean"] = sum(values) / len(values)
        metrics[f"perf_detail/rollout/{phase}_time/max"] = max(values)
        if phase == "generate" and step is not None:
            metrics["perf_detail/rollout/generate_time/p95"] = float(np.percentile(values, 95))

    if get_samples_times:
        metrics["perf_detail/rollout/get_samples_time/total"] = sum(get_samples_times)
        metrics["perf_detail/rollout/get_samples_time/mean"] = sum(get_samples_times) / len(get_samples_times)

    return metrics


_REWARD_TIMING: list[tuple[float, float]] = []


def _reset_reward_timing() -> None:
    _REWARD_TIMING.clear()


def _record_reward_timing(start: float, end: float) -> None:
    _REWARD_TIMING.append((start, end))


def _aggregate_reward_timing() -> dict[str, float]:
    intervals = _REWARD_TIMING
    if not intervals:
        return {}
    durations = [end - start for start, end in intervals]
    last_end = max(end for _, end in intervals)
    return {
        "perf/reward_time/groups": float(len(intervals)),
        "perf/reward_time/sum": sum(durations),
        "perf/reward_time/mean": sum(durations) / len(durations),
        "perf/reward_time/max": max(durations),
        "perf/reward_time/wall": last_end - min(start for start, _ in intervals),
        # Parallel work is not additive wall time: only this tail extends generation.
        "perf/reward_time/critical": max(0.0, last_end - max(start for start, _ in intervals)),
    }


async def generate_and_rm_group(
    args: Namespace, group: list[Sample], sampling_params: dict[str, Any], evaluation: bool = False
) -> list[Sample]:
    state = GenerateState(args)

    # eval requests should not be affected by abort state; only skip for training rollout
    if state.aborted and not evaluation:
        return group

    # Generate a unique session_id for each sample in the group
    for sample in group:
        if sample.session_id is None:
            sample.session_id = str(uuid.uuid4())

    # Group-level multimodal encoding de-duplication: when samples in the same
    # group share the same multimodal_inputs object (e.g. after shallow-copy in
    # data_source), encode once and attach the result to every sample so that
    # generate() picks up the pre-encoded data instead of re-encoding per sample.
    first_mm = getattr(group[0], "multimodal_inputs", None)
    if first_mm is not None and all(getattr(s, "multimodal_inputs", None) is first_mm for s in group[1:]):
        encoded_mm, t_enc = await _encode_multimodal_inputs(first_mm)
        for sample in group:
            sample._pre_encoded_mm = encoded_mm
            sample._pre_encoded_mm_elapsed = t_enc

    teacher_routing_enabled = opd.is_teacher_routing_enabled(args, evaluation=evaluation)
    if teacher_routing_enabled:
        for sample in group:
            opd.bind_teacher(args, sample)

    if teacher_routing_enabled and args.group_rm:
        for sample in group:
            state.opd_manager.response_stats.admit(sample.response_key, sample.metadata["teacher_id"])

    tasks = []
    generate_sample = observe_eval_task(generate_and_rm) if evaluation else generate_and_rm
    for slot, sample in zip(request_slots(group), group, strict=True):
        current_sampling_params = sampling_params.copy()
        if args.sglang_enable_deterministic_inference:
            seed = state.group_sampling_seeds[slot]
            current_sampling_params["sampling_seed"] = seed
        tasks.append(
            asyncio.create_task(generate_sample(args, sample, current_sampling_params, evaluation=evaluation))
        )

    try:
        results = await asyncio.gather(*tasks)
        rows = []
        for source, result in zip(group, results, strict=True):
            outputs = result if isinstance(result, list) else [result]
            if not outputs:
                raise ValueError("A custom generator must return at least one Sample per request")
            if not evaluation and len(outputs) > 1 and not args.use_dynamic_batch_size:
                raise ValueError("Multiple training rows per request require --use-dynamic-batch-size")
            for row in outputs:
                row.index, row.group_index = source.index, source.group_index
                if len(outputs) > 1 or getattr(source, "_multirow_request", False):
                    row._multirow_request = True
            rows.extend(outputs)
        if not evaluation and getattr(args, "_pool_defer_genrm", False):
            return rows
        return await _score_generated_group(args, state, rows, evaluation, teacher_routing_enabled)
    except BaseException as error:
        try:
            await _cancel_after_error(error, tasks)
        finally:
            if references_enabled() and not evaluation:
                await discard_failed_generation(replay_data_manager, tasks, group, error)
        raise


async def _score_deferred_pool(args, state, groups):
    """Wake judges only after all requests and the release of Rollout memory
    have completed."""
    from relax.distributed.ray.rollout import get_local_rollout_manager

    manager = get_local_rollout_manager()
    started = monotonic()
    await asyncio.to_thread(manager._offload_local)
    await manager._pool_genrm.begin_deferred_scoring.remote()
    logger.info("Deferred GenRM handoff completed in %.2fs for %d groups", monotonic() - started, len(groups))
    tasks = [asyncio.create_task(_score_generated_group(args, state, group, False, False)) for group in groups]
    try:
        await asyncio.gather(*tasks)
    except BaseException as error:
        await _cancel_after_error(error, tasks)
        raise
    logger.info("Deferred GenRM scoring and handoff completed in %.2fs", monotonic() - started)


async def _score_generated_group(
    args: Namespace, state: GenerateState, group: list[Sample], evaluation: bool, teacher_routing_enabled: bool
) -> list[Sample]:
    # Group rewards require complete trajectories, including during evaluation.
    group_aborted = any(sample.status == Sample.Status.ABORTED for sample in group)
    if not args.group_rm:
        return group
    if (state.aborted and not evaluation) or group_aborted:
        if teacher_routing_enabled:
            for sample in group:
                state.opd_manager.response_stats.finish(sample.response_key)
        return group

    reward_start = monotonic()
    rewards = await batched_async_rm(args, group, evaluation=evaluation)
    if not evaluation:
        _record_reward_timing(reward_start, monotonic())
    for sample, reward in zip(group, rewards, strict=False):
        sample.reward = reward

    if opd.is_opd_enabled(args, evaluation=evaluation):
        await state.opd_manager.prefill(group, _encode_multimodal_inputs)

    return group


async def abort(args: Namespace, rollout_id: int) -> tuple[list[list[Sample]], list[list[Sample]]]:
    aborted_samples = []
    completed_protected_samples = []

    state = GenerateState(args)
    assert not state.aborted

    # Wait for any in-progress eval to finish before aborting.
    # Aborting during eval would send abort_all to SGLang workers and kill eval requests.
    if state.evaluating > 0:
        logger.info(
            f"Abort deferred: {state.evaluating} eval task(s) in progress. "
            f"Waiting for eval to complete before aborting rollout {rollout_id}."
        )
        while state.evaluating > 0:
            await asyncio.sleep(0.5)
        logger.info(f"Eval completed. Proceeding with abort for rollout {rollout_id}.")

    # Step 1: Wait for protected tasks (abort_count >= partial_rollout_max_aborted_count) to finish naturally.
    if state.protected_pendings:
        logger.info(
            f"Waiting for {len(state.protected_pendings)} protected tasks "
            f"(abort_count >= partial_rollout_max_aborted_count) to complete before aborting others."
        )
        while state.protected_pendings:
            done, state.protected_pendings = await asyncio.wait(
                state.protected_pendings, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                group = task.result()
                completed_protected_samples.append(group)

        logger.info(f"All {len(completed_protected_samples)} protected tasks completed.")

    # Step 2: Now abort the remaining (non-protected) pending tasks.
    state.aborted = True
    state.abort_event.set()
    if getattr(args, "_pool_defer_genrm", False) and not state.pendings:
        return [], completed_protected_samples

    partial_genrm = getattr(state, "partial_genrm", None)
    gate = rollout_dispatch_gate.get()
    # The update executor probes workers directly once native requests drain.
    # Wait to read the worker list and send abort_all until that probe has settled.
    async with gate.worker_abort_lock if gate is not None else nullcontext():
        if abort_workers := abort_rollout_workers.get():
            urls = ["managed rollout engines"]
            abort_tasks = [abort_workers()]
        else:
            urls = await get_router_worker_urls(f"http://{args.sglang_router_ip}:{args.sglang_router_port}")
            logger.info(f"Abort request for {urls}")
            abort_headers = get_engine_admin_headers(args)
            abort_tasks = [post(f"{url}/abort_request", {"abort_all": True}, headers=abort_headers) for url in urls]
        if partial_genrm is not None:
            abort_tasks.append(asyncio.wait_for(partial_genrm.abort_engines(), timeout=60))
        abort_results = await asyncio.gather(*abort_tasks, return_exceptions=True)
    for url, result in zip(urls, abort_results, strict=False):
        if isinstance(result, BaseException):
            logger.warning(f"Failed to abort worker at {url}: {result}")
    if partial_genrm is not None and isinstance(abort_results[-1], BaseException):
        raise abort_results[-1]

    # make sure all the pending tasks are finished
    count = 0
    while state.pendings:
        done, state.pendings = await asyncio.wait(state.pendings, return_when=asyncio.FIRST_COMPLETED)

        if not args.partial_rollout:
            if references_enabled():
                for task in done:
                    if not task.cancelled() and task.exception() is None:
                        await replay_data_manager.discard_async(task.result())
            continue

        # for partial rollout, collect the partial samples into the data buffer
        for task in done:
            group = task.result()
            for sample in group:
                if sample.status == Sample.Status.ABORTED:
                    sample.abort_count += 1
                if sample.response and "start_rollout_id" not in sample.metadata:
                    sample.metadata["start_rollout_id"] = rollout_id
            aborted_samples.append(group)
            count += len(group)

    if args.partial_rollout:
        logger.info(f"Collected {count} partial samples into the data buffer")

    return aborted_samples, completed_protected_samples


def reset_data_window(timeout: float = 30.0) -> None:
    """Discard settled native carryover without rewinding the input cursor."""
    from relax.distributed.settlement import wait_all
    from relax.utils.utils import CURRENT_ROLLOUT_BATCH

    state = GenerateState._instances.get(GenerateState)
    if state is None:
        return
    transfers = getattr(state, "recovery_transfers", [])
    tasks = state.pendings | state.protected_pendings | set(transfers)
    if state.evaluating or any(not task.done() for task in tasks):
        raise RuntimeError("Old generation operations are not terminal")
    if any(task.cancelled() or task.exception() is not None for task in transfers):
        raise RuntimeError("Old storage writes failed or have an unknown result")
    if state.prefetched_samples_ref is not None:
        wait_all([state.prefetched_samples_ref], timeout=timeout)
    state.reset()
    state.prefetched_samples_ref = None
    state.last_step_current_deficit = 0
    CURRENT_ROLLOUT_BATCH.clear()


@tracing.trace_iteration
async def generate_rollout_async(
    args: Namespace, rollout_id: int, data_source: Callable[[int], list[list[Sample]]], data_system_client: Any
) -> tuple[RolloutFnTrainOutput, list[list[Sample]]]:
    state = GenerateState(args)
    recovery = getattr(args, "inference_recovery", False)
    state.recovery_transfers = []
    try:
        with collect_genrm_metrics() as genrm_metrics:
            if getattr(state, "partial_genrm", None) is None:
                return await _generate_rollout_async(args, rollout_id, data_source, data_system_client, genrm_metrics)
            with collect_step():
                replicas = ReplicaMetrics(args)
                sampler = (
                    asyncio.create_task(replicas.run()) if getattr(args, "sglang_enable_metrics", False) else None
                )
                try:
                    return await _generate_rollout_async(
                        args, rollout_id, data_source, data_system_client, genrm_metrics, replicas
                    )
                finally:
                    if sampler is not None:
                        sampler.cancel()
                        await asyncio.gather(sampler, return_exceptions=True)
    except BaseException as error:
        state.aborted = True
        state.abort_event.set()
        owned = list(state.pendings | state.protected_pendings)
        try:
            await _settle_after_error(error, owned, state.recovery_transfers, recovery=recovery)
        finally:
            settled = {task for task in owned if task.done()}
            state.pendings.difference_update(settled)
            state.protected_pendings.difference_update(settled)
            # Successful groups still pending here never reached the training queue.
            if settled and references_enabled():
                await discard_failed_generation(replay_data_manager, list(settled), [], error)
        raise
    finally:
        if (partial_genrm := getattr(state, "partial_genrm", None)) is not None:
            await partial_genrm.aclose()


async def _generate_rollout_async(
    args: Namespace,
    rollout_id: int,
    data_source: Callable[[int], list[list[Sample]]],
    data_system_client: Any,
    genrm_metrics: GenRMMetrics,
    replicas: ReplicaMetrics | None = None,
) -> tuple[RolloutFnTrainOutput, list[list[Sample]]]:
    """An example to implement the generate_rollout function for an rule based
    rm rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        data_source: the data source to fetch
        data_system_client: the data system client to use for transferring batches
        genrm_metrics: per-rollout client-side GenRM metrics collector whose aggregated
            metrics are merged into the rollout output and logged metrics
        replicas: Optional collector for per-step replica counts and request distribution.

    Returns:
        tuple[RolloutFnTrainOutput, list[list[Sample]]]:
            - data: a list of groups of samples generated by the rollout, length equals `rollout_batch_size`
            - aborted_samples: any partial groups collected during abort when partial_rollout is enabled
    """
    timer = Timer()
    timer.start("rollout")
    step = current_step.get()
    assert args.rollout_global_dataset

    state = GenerateState(args)
    teacher_routing_enabled = opd.is_teacher_routing_enabled(args)
    if teacher_routing_enabled:
        state.opd_manager.response_stats.new_window()

    # Start SGLang profiling if enabled
    await start_sglang_profile(args, rollout_id)

    # instantiate data filters
    dynamic_filter = (
        trace_filter_function(load_function(args.dynamic_sampling_filter_path))
        if args.dynamic_sampling_filter_path is not None
        else None
    )

    metric_gatherer = MetricGatherer()

    # Backfill debt for the previous step = the deficit it recorded at close
    # (rollout_batch_size - committed_current), NOT the buffer carryover size. Known up
    # front (no longer derived from how much get_samples returned), so target_data_size
    # is fixed here instead of being mutated mid-loop.
    num_old_samples = state.last_step_current_deficit if args.fully_async else 0
    carry_across_steps = args.fully_async or args.partial_rollout

    is_final_backfill = args.fully_async and rollout_id >= args.num_rollout
    # At the publication limit the next rollout cannot pay a debt until Actor sees a complete partition.
    weight_version = getattr(args, "_rollout_weight_version", None)
    strict_fill_current = args.fully_async and (
        args.max_staleness == 0
        or requires_weight_reload(args)
        or wait_for_scheduled_eval(args, rollout_id)
        or (weight_version is not None and rollout_id >= weight_version + args.max_staleness)
    )

    # target_data_size = how many groups this step COMMITS to the transfer queue:
    # current-partition target (rollout_batch_size) + previous-partition backfill
    # (num_old_samples). The final backfill step is special: there is no
    # train_{rollout_id} partition, so it only closes train_{rollout_id-1}.
    target_data_size = num_old_samples if is_final_backfill else args.rollout_batch_size + num_old_samples
    if target_data_size <= 0:
        raise RuntimeError(f"Final rollout backfill requested for rollout_id={rollout_id} without pending deficit")

    # Inner-loop top-up threshold = the commit target. Each submit_generate_tasks call
    # admits a full over_sampling_batch_size of groups, so one round already puts more
    # tasks in flight than target_data_size (the over-sampling envelope). Gating top-up on
    # target_data_size (not over_sampling_batch_size) keeps the over-sample surplus as slack
    # that absorbs aborted/filtered groups; gating on over_sampling_batch_size removes that
    # slack when over_sampling_batch_size == rollout_batch_size and deadlocks the outer loop
    # on an empty pending set once any group aborts.
    submit_target = target_data_size
    # A new group starts with a fresh per-sample abort budget. Bound replacements
    # when a failing Judge prevents delivery, including fully async backfill.
    partial_judge = getattr(state, "partial_genrm", None)
    failed_judge_groups = 0
    failure_limit = 3 * max(1, args.over_sampling_batch_size)

    data = []
    do_print = True
    _reset_reward_timing()
    pbar = tqdm(total=target_data_size * args.n_samples_per_prompt, desc=f"Rollout {rollout_id} generation")
    transfer_tasks = []
    state.recovery_transfers = transfer_tasks
    batch_to_transfer = []
    aborted_samples = []
    # Collect completed surplus until this step ends. Plain synchronous mode
    # discards it before the next weight update; off-policy modes may carry it.
    oversample_surplus = []
    total_transfer_samples = 0
    get_samples_times: list[float] = []

    # is_last bookkeeping: a partition train_X is filled across two steps (step X
    # commits committed_current, step X+1 backfills the deficit). Mark is_last on
    # the transfer that brings a partition's cumulative commits to its final target:
    #   - prev partition (train_{rollout_id-1}): closed by this step's num_old_samples backfill
    #   - cur partition (train_{rollout_id}): only if this step fully meets rollout_batch_size
    #     (no deficit carried); otherwise its tail is backfilled next step.
    committed_prev = 0  # groups committed to train_{rollout_id-1} this step
    committed_curr = 0  # groups committed to train_{rollout_id} this step
    prev_target = num_old_samples
    curr_target = 0 if is_final_backfill else args.rollout_batch_size

    if is_final_backfill:
        logger.info(
            f"Starting final rollout backfill step {rollout_id}: target(prev)={target_data_size}, "
            f"submit_target={submit_target}"
        )
    else:
        logger.info(
            f"Starting rollout step {rollout_id}: target(commit)={target_data_size} "
            f"(rollout_batch={args.rollout_batch_size} + old={num_old_samples}), submit_target={submit_target}"
        )

    loop = asyncio.get_running_loop()

    def target_reached() -> bool:
        if is_final_backfill or strict_fill_current:
            return total_transfer_samples >= target_data_size
        return len(data) >= target_data_size and total_transfer_samples >= num_old_samples

    consecutive_media_aborts = 0
    max_consecutive_media_aborts = max(
        1,
        int(getattr(args, "rollout_max_media_token_aborts", 0) or max(4, min(16, args.rollout_batch_size * 2))),
    )

    # Outer loop stops once we've COMMITTED target_data_size groups; inner loop tops up
    # submissions whenever in-flight admitted groups drop below the commit target, each
    # round admitting a full over_sampling_batch_size so the surplus absorbs aborts.
    while not target_reached():
        while state.remaining_batch_size < submit_target:
            _t_get_samples = monotonic()

            if state.prefetched_samples_ref is not None:
                ref = state.prefetched_samples_ref
                state.prefetched_samples_ref = None
                logger.info(f"Rollout step {rollout_id}: using pre-fetched data from previous step")
            else:
                ref = data_source.get_samples.remote(args.over_sampling_batch_size + num_old_samples)

            samples = await _await_with_transfers(loop.run_in_executor(None, ray.get, ref), transfer_tasks)
            replay_data_manager.receive_buffered_routes(samples)

            get_samples_times.append(monotonic() - _t_get_samples)
            if step is not None:
                step.groups += len(samples)
                step.submitted += sum(len(g) for g in samples)
            state.submit_generate_tasks(args, samples)
        # wait for the generation to finish (from both normal and protected pending sets)
        all_pendings = state.pendings | state.protected_pendings
        deferred = getattr(args, "_pool_defer_genrm", False)
        done, _ = await _await_with_transfers(
            asyncio.wait(all_pendings, return_when=asyncio.ALL_COMPLETED if deferred else asyncio.FIRST_COMPLETED),
            transfer_tasks,
        )
        if deferred:
            # Keep successful groups pending while replacing any pre-dispatch aborts.
            aborted = {t for t in done if any(s.status == Sample.Status.ABORTED for s in t.result())}
            if aborted:
                done = aborted
            else:
                await _score_deferred_pool(args, state, [t.result() for t in done])
        committed_before = total_transfer_samples
        batch_media_abort_labels: list[str] = []
        batch_had_non_media = False
        batch_media_aborts = 0
        for task in done:
            group: list[Sample] = task.result()
            state.pendings.discard(task)
            state.protected_pendings.discard(task)

            if weight_version is not None:
                # A buffered group may still fit the previous partition but be too old for this one.
                target_step = rollout_id - 1 if total_transfer_samples < num_old_samples else rollout_id
                if any(
                    target_step - s.metadata.get("_buffer_weight_version", weight_version) > args.max_staleness
                    for s in group
                ):
                    await replay_data_manager.discard_async(group)
                    state.remaining_batch_size -= 1
                    continue

            if do_print:
                sample = group[0]
                logger.info(
                    f"First rollout sample: {[str(sample.prompt) + sample.response]}, label: {str(sample.label)[:100]}, reward: {sample.reward}",
                )
                do_print = False

            assert len(set(request_slots(group))) == args.n_samples_per_prompt

            # An aborted group (e.g. a weight-sync pre-dispatch 499) is incomplete:
            # recognize it BEFORE the dynamic filter so it is never dropped as
            # "filtered out". Explicit off-policy modes retain partial groups;
            # plain synchronous mode replaces them within the current step.
            group_aborted = any(sample.status == Sample.Status.ABORTED for sample in group)
            if not group_aborted:
                batch_had_non_media = True
                dynamic_filter_output = call_dynamic_filter(dynamic_filter, args, group)
                if not dynamic_filter_output.keep:
                    await replay_data_manager.discard_async(group)
                    metric_gatherer.on_dynamic_filter_drop(reason=dynamic_filter_output.reason)
                    state.remaining_batch_size -= 1
                    continue
                metric_gatherer.on_group_accepted()

            # Commit completed groups up to the target. Surplus and aborted
            # groups may survive this step only in explicit off-policy modes.
            should_commit = (
                total_transfer_samples < target_data_size
                if is_final_backfill or strict_fill_current
                else (total_transfer_samples < num_old_samples or len(data) < target_data_size)
            )
            if group_aborted:
                if partial_judge is not None and partial_judge.transport_failed(group):
                    failed_judge_groups += 1
                media_abort_labels = [
                    sample.metadata.pop("_media_token_abort_labels", None)
                    for sample in group
                    if sample.status == Sample.Status.ABORTED
                ]
                media_abort_labels = [lbl for lbl in media_abort_labels if lbl]
                for sample in group:
                    if sample.status == Sample.Status.ABORTED:
                        sample.abort_count += 1
                    if sample.response and "start_rollout_id" not in sample.metadata:
                        sample.metadata["start_rollout_id"] = rollout_id
                if carry_across_steps:
                    aborted_samples.append(group)
                else:
                    await replay_data_manager.discard_async(group)
                state.remaining_batch_size -= 1
                if media_abort_labels:
                    batch_media_aborts += 1
                    batch_media_abort_labels.extend(media_abort_labels)
                else:
                    batch_had_non_media = True
            elif should_commit:
                batch_to_transfer.append(group)
                total_transfer_samples += 1
            else:
                # Apply the mode-specific carry/discard policy after draining tasks.
                oversample_surplus.append(group)

            if not args.fully_async or is_final_backfill or strict_fill_current:
                append_to_data = should_commit and not group_aborted
            else:
                append_to_data = len(data) < target_data_size
            if append_to_data:
                data.append(group)
                pbar.update(args.n_samples_per_prompt)

        # asyncio.wait returns an unordered set. Account for all completed
        # groups before judging progress, outside the custom reward fallback.
        if total_transfer_samples > committed_before:
            failed_judge_groups = 0
        elif failed_judge_groups >= failure_limit and not target_reached():
            pbar.close()
            timer.end("rollout", keep=False)
            raise RuntimeError(
                f"GenRM transport failed for {failed_judge_groups} groups without a complete group "
                f"in rollout {rollout_id}. Check Judge connectivity."
            )

        if batch_had_non_media:
            consecutive_media_aborts = 0
        elif batch_media_aborts > 0:
            consecutive_media_aborts += batch_media_aborts
            if not target_reached() and consecutive_media_aborts >= max_consecutive_media_aborts:
                for buffered in (*aborted_samples, *oversample_surplus, *batch_to_transfer):
                    await replay_data_manager.discard_async(buffered)
                aborted_samples.clear()
                oversample_surplus.clear()
                batch_to_transfer.clear()
                unique_labels = ", ".join(dict.fromkeys(batch_media_abort_labels))
                raise RuntimeError(
                    f"Rollout step {rollout_id} aborted {consecutive_media_aborts} consecutive groups due to "
                    f"sampled media placeholder token(s) [{unique_labels}]. "
                    "Configure stop_token_ids for these media tokens or verify the model/chat template."
                )

        # Only spawn a transfer task when there are samples to transfer.
        transfer_batch_size = (
            args.global_batch_size // args.num_iters_per_train_update // args.n_samples_per_prompt
            if args.fully_async
            else args.rollout_batch_size
        )  # Samples per batch to transfer
        # in fully async mode, we transfer all remaining samples when we reach the target size
        if len(batch_to_transfer) >= transfer_batch_size:
            if total_transfer_samples <= num_old_samples:
                n = len(batch_to_transfer)
                # is_last: this backfill closes the previous partition's debt.
                prev_is_last = args.fully_async and (committed_prev + n >= prev_target)
                transfer_task = asyncio.create_task(
                    transfer_batch_to_data_system(
                        args,
                        batch_to_transfer,
                        n,
                        rollout_id - 1,
                        data_system_client,
                        is_last=prev_is_last,
                    )
                )
                committed_prev += n
                transfer_tasks.append(transfer_task)
                batch_to_transfer = []
                logger.info(f"Total yielded: {total_transfer_samples}/{num_old_samples} for step: {rollout_id - 1}")
            else:
                if len(batch_to_transfer) > total_transfer_samples - num_old_samples:
                    cutoff_batch = len(batch_to_transfer) - total_transfer_samples + num_old_samples
                    n_prev = len(batch_to_transfer[:cutoff_batch])
                    # This split sends the remaining backfill to the previous partition;
                    # it always closes the debt, so it is the previous partition's last.
                    prev_is_last = args.fully_async and (committed_prev + n_prev >= prev_target)
                    transfer_task = asyncio.create_task(
                        transfer_batch_to_data_system(
                            args,
                            batch_to_transfer[:cutoff_batch],
                            n_prev,
                            rollout_id - 1,
                            data_system_client,
                            is_last=prev_is_last,
                        )
                    )
                    committed_prev += n_prev
                    transfer_tasks.append(transfer_task)
                    batch_to_transfer = batch_to_transfer[cutoff_batch:]
                    logger.info(
                        f"{num_old_samples} old samples completed! Total yielded: {num_old_samples}/{num_old_samples} for step: {rollout_id - 1}"
                    )
                else:
                    n = len(batch_to_transfer)
                    # is_last for the current partition ONLY if this step fully meets its
                    # target (no deficit carried) — otherwise the tail is backfilled next step.
                    curr_is_last = (args.fully_async or getattr(args, "inference_recovery", False)) and (
                        committed_curr + n >= curr_target
                    )
                    transfer_task = asyncio.create_task(
                        transfer_batch_to_data_system(
                            args,
                            batch_to_transfer,
                            n,
                            rollout_id,
                            data_system_client,
                            is_last=curr_is_last,
                        )
                    )
                    committed_curr += n
                    transfer_tasks.append(transfer_task)
                    batch_to_transfer = []
                    logger.info(
                        f"Total yielded: {total_transfer_samples - num_old_samples}/{args.rollout_batch_size} for step: {rollout_id}"
                    )

    if len(batch_to_transfer) > 0:
        n = len(batch_to_transfer)
        if is_final_backfill:
            prev_is_last = args.fully_async and (committed_prev + n >= prev_target)
            transfer_task = asyncio.create_task(
                transfer_batch_to_data_system(
                    args,
                    batch_to_transfer,
                    n,
                    rollout_id - 1,
                    data_system_client,
                    is_last=prev_is_last,
                )
            )
            committed_prev += n
            transfer_tasks.append(transfer_task)
            batch_to_transfer = []
            logger.info(f"Total yielded: {committed_prev}/{num_old_samples} for step: {rollout_id - 1}")
        else:
            n_prev = min(n, num_old_samples - committed_prev)
            if n_prev:
                transfer_tasks.append(
                    asyncio.create_task(
                        transfer_batch_to_data_system(
                            args,
                            batch_to_transfer[:n_prev],
                            n_prev,
                            rollout_id - 1,
                            data_system_client,
                            is_last=args.fully_async and committed_prev + n_prev >= prev_target,
                        )
                    )
                )
                committed_prev += n_prev
                batch_to_transfer = batch_to_transfer[n_prev:]
                n -= n_prev
            if n:
                transfer_tasks.append(
                    asyncio.create_task(
                        transfer_batch_to_data_system(
                            args,
                            batch_to_transfer,
                            n,
                            rollout_id,
                            data_system_client,
                            is_last=(args.fully_async or getattr(args, "inference_recovery", False))
                            and committed_curr + n >= curr_target,
                        )
                    )
                )
                committed_curr += n
            batch_to_transfer = []

    logger.info(f"Generator exhausted. Waiting for {len(transfer_tasks)} transfer tasks to complete...")
    # Wait for all transfer tasks to complete
    if transfer_tasks:
        # Cancellation must not cancel writes already dispatched to storage.
        await asyncio.shield(asyncio.gather(*transfer_tasks))
    pbar.close()

    # Stop SGLang profiling if enabled (no-op if num_steps was set — SGLang auto-stops)
    await stop_sglang_profile(args, rollout_id)

    # Dump the SGLang engines' memory snapshots once the requested number of
    # rollout steps has finished (no-op when --record-memory-history is off).
    await dump_sglang_memory_snapshots(args, rollout_id)

    sample = data[-1][0]
    logger.info(
        f"Finish rollout: {[str(sample.prompt) + sample.response]}, label: {str(sample.label)[:100]}, reward: {sample.reward}",
    )

    rollout_time = timer.end("rollout")
    if replicas is not None and step is not None:
        step.cutoff = monotonic()
        replicas.stopped = True

    all_samples = [sample for group in data for sample in (group if isinstance(group, list) else [group])]
    timing_metrics = _aggregate_rollout_timing(all_samples, get_samples_times)
    timing_metrics |= _aggregate_reward_timing()

    # there are still some unfinished requests, abort them
    # abort() returns (aborted_samples, completed_protected_samples)
    if overlaps_eval(args):
        # abort_all affects every request on the worker, including eval.
        async with state.eval_abort_lock:
            new_aborted, completed_protected = await abort(args, rollout_id)
    else:
        new_aborted, completed_protected = await abort(args, rollout_id)
    for group in new_aborted + completed_protected:
        if not carry_across_steps:
            await replay_data_manager.discard_async(group)
            continue
        # Groups completed during abort have not passed the main-loop filter.
        if (
            args.partial_rollout
            and args.use_dynamic_global_batch_size
            and all(s.status in (Sample.Status.COMPLETED, Sample.Status.TRUNCATED) for s in group)
        ):
            dynamic_filter_output = call_dynamic_filter(dynamic_filter, args, group)
            if not dynamic_filter_output.keep:
                await replay_data_manager.discard_async(group)
                metric_gatherer.on_dynamic_filter_drop(reason=dynamic_filter_output.reason)
                continue
            metric_gatherer.on_group_accepted()
        aborted_samples.append(group)
    if aborted_samples:
        logger.info(
            f"Rollout not completed for rollout_id: {rollout_id}, have {len(aborted_samples)} samples aborted."
        )
    else:
        logger.info(f"Rollout fully completed for rollout_id: {rollout_id}.")

    # Record this step's current-partition deficit for the next step's backfill debt.
    # committed_current = groups committed to rollout_id (current partition); the first
    # num_old_samples committed went to rollout_id-1 (previous-partition backfill).
    committed_current = 0 if is_final_backfill else max(total_transfer_samples - num_old_samples, 0)
    if is_final_backfill:
        state.last_step_current_deficit = 0
    elif args.fully_async:
        state.last_step_current_deficit = max(args.rollout_batch_size - committed_current, 0)
    else:
        state.last_step_current_deficit = 0

    # Plain synchronous updates must generate every batch with the current
    # weights. Only explicitly off-policy modes may reuse completed surplus.
    carried_surplus = oversample_surplus if carry_across_steps else []
    if not carry_across_steps:
        for group in oversample_surplus:
            await replay_data_manager.discard_async(group)
    aborted_samples.extend(carried_surplus)
    if weight_version is not None:
        for group in aborted_samples:
            for sample in group:
                sample.metadata.setdefault("_buffer_weight_version", weight_version)
    logger.info(
        f"Rollout step {rollout_id} carry-over: committed_current={committed_current} "
        f"next_step_deficit={state.last_step_current_deficit} "
        f"oversample_surplus={len(carried_surplus)} "
        f"discarded_surplus={len(oversample_surplus) - len(carried_surplus)} "
        f"aborted={len(aborted_samples) - len(carried_surplus)}"
    )

    delivered_groups = total_transfer_samples

    # When dynamic global batch size is enabled, extract fully-completed groups
    # from aborted_samples and send them to training instead of carrying over.
    if args.partial_rollout and args.use_dynamic_global_batch_size:
        extra_completed = [
            group
            for group in aborted_samples
            if all(s.status in (Sample.Status.COMPLETED, Sample.Status.TRUNCATED) for s in group)
        ]
        if extra_completed:
            aborted_samples = [
                group
                for group in aborted_samples
                if not all(s.status in (Sample.Status.COMPLETED, Sample.Status.TRUNCATED) for s in group)
            ]
            # Trim so total groups in TQ is divisible by dp_size (required by SeqlenBalancedSampler)
            dp_size = compute_dp_size(args)
            max_total = len(data) + len(extra_completed)
            max_extra = max_total - (max_total % dp_size) - len(data)
            accepted = extra_completed[:max_extra]
            surplus = extra_completed[max_extra:]
            aborted_samples.extend(surplus)
            for group in accepted:
                data.append(group)
            if accepted:
                transfer_task = asyncio.create_task(
                    transfer_batch_to_data_system(args, accepted, len(accepted), rollout_id, data_system_client)
                )
                transfer_tasks.append(transfer_task)
                await asyncio.shield(transfer_task)
                delivered_groups += len(accepted)
            logger.info(f"Transferred {len(accepted)} extra completed groups to training ")

    global CURRENT_ROLLOUT_BATCH
    filter_metrics = metric_gatherer.collect()
    filter_metrics["rollout/groups_delivered"] = delivered_groups
    if step is not None and replicas is not None:
        step.aborted = sum(s.status == Sample.Status.ABORTED for group in aborted_samples for s in group)
        filter_metrics.update(step.metrics(CURRENT_ROLLOUT_BATCH))
        await replicas.finish()
        filter_metrics.update(replicas.metrics(step.request_counts()))
    filter_metrics.update(genrm_metrics.metrics())
    if teacher_routing_enabled:
        filter_metrics.update(state.opd_manager.response_stats.metrics())
    if CURRENT_ROLLOUT_BATCH:
        save_debug_rollout_data(
            args, CURRENT_ROLLOUT_BATCH, rollout_id=rollout_id, evaluation=False, tokenizer=state.tokenizer
        )
        rollout_metrics = {**timing_metrics, **filter_metrics}
        if args.partial_rollout and not args.fully_async:
            assert len(CURRENT_ROLLOUT_BATCH) == sum(len(group) for group in data)
        _log_rollout_data(rollout_id, args, CURRENT_ROLLOUT_BATCH, rollout_metrics, rollout_time)
        if args.debug_rollout_only:
            logger.info("Debug rollout only mode - data system cleanup")
            await clear_training_partition(data_system_client, f"train_{rollout_id}")
        # Cleanup
        CURRENT_ROLLOUT_BATCH.clear()

    state.reset()

    output = RolloutFnTrainOutput(
        samples=data,
        metrics=filter_metrics,
        partition_complete=(committed_prev >= prev_target and committed_curr >= curr_target)
        if args.fully_async
        else None,
    )
    return output, aborted_samples


EVAL_PROMPT_DATASET = {}


async def eval_rollout(args: Namespace, rollout_id: int) -> tuple[RolloutFnEvalOutput, list[list[Sample]]]:
    state = GenerateState(args)
    if overlaps_eval(args):
        async with state.eval_abort_lock:
            return await _eval_datasets(args, rollout_id, state)
    return await _eval_datasets(args, rollout_id, state)


async def _eval_datasets(
    args: Namespace, rollout_id: int, state: GenerateState
) -> tuple[RolloutFnEvalOutput, list[list[Sample]]]:
    # Increment evaluating counter so that abort() knows to wait for eval to finish.
    # This prevents abort_all from killing in-flight eval requests on SGLang workers.
    state.evaluating += 1
    try:
        with prefer_eval_judge_error(getattr(args, "inference_recovery", False)):
            evaluate_dataset = observe_eval_task(eval_rollout_single_dataset)
            coros = [evaluate_dataset(args, rollout_id, cfg) for cfg in getattr(args, "eval_datasets", []) or []]
            results_list = await asyncio.gather(*coros)
        results = {}
        for r in results_list:
            results.update(r)
        return RolloutFnEvalOutput(data=results), []
    finally:
        state.evaluating -= 1


async def eval_rollout_single_dataset(
    args: Namespace, rollout_id: int, dataset_cfg: EvalDatasetConfig
) -> dict[str, dict[str, Any]]:
    """An example to implement the eval_rollout function for an rule based rm
    rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        dataset_cfg: configuration of the dataset
    """
    global EVAL_PROMPT_DATASET

    prepare_model_maybe_update_args(args, completeness="metadata")
    cache_key = (*dataset_cfg.cache_key, args.hf_checkpoint, args.apply_chat_template)
    if cache_key not in EVAL_PROMPT_DATASET:
        tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        processor = load_processor(args.hf_checkpoint, trust_remote_code=True)
        EVAL_PROMPT_DATASET[cache_key] = Dataset(
            path=dataset_cfg.path,
            tokenizer=tokenizer,
            processor=processor,
            max_length=args.eval_max_prompt_len,
            prompt_key=dataset_cfg.input_key,
            label_key=dataset_cfg.label_key,
            multimodal_keys=args.multimodal_keys,
            metadata_key=dataset_cfg.metadata_key,
            tool_key=dataset_cfg.tool_key,
            apply_chat_template=args.apply_chat_template,
            apply_chat_template_kwargs=args.apply_chat_template_kwargs,
            use_audio_in_video=args.use_audio_in_video,
            system_prompt=args.system_prompt,
            multimodal_config=MultimodalConfig.from_args(args),
        )
    dataset = EVAL_PROMPT_DATASET[cache_key]
    admission = eval_progress.get()
    if admission is not None:
        admission.register(len(dataset.samples) * dataset_cfg.n_samples_per_eval_prompt)

    base_sampling_params = dict(
        temperature=dataset_cfg.temperature,
        top_p=dataset_cfg.top_p,
        top_k=dataset_cfg.top_k,
        max_new_tokens=dataset_cfg.max_response_len,
        stop=args.rollout_stop,
        stop_token_ids=args.rollout_stop_token_ids,
        skip_special_tokens=args.rollout_skip_special_tokens,
        no_stop_trim=True,
        spaces_between_special_tokens=False,
    )

    sample_index = 0

    if args.group_rm:
        # group_rm mode: group samples by prompt and use generate_and_rm_group
        # so that the RM can see all responses for the same prompt together.
        generate_group = observe_eval_task(generate_and_rm_group)
        tasks = []
        for _i, prompt_sample in enumerate(dataset.samples):
            group = []
            for j in range(dataset_cfg.n_samples_per_eval_prompt):
                sample = copy.deepcopy(prompt_sample)
                sample.index = sample_index
                sample_index += 1
                sample.metadata = dataset_cfg.inject_metadata(getattr(sample, "metadata", None))
                sample.generate_function_path = getattr(dataset_cfg, "custom_generate_function_path", None)
                group.append(sample)
            sampling_params = base_sampling_params
            if args.sglang_enable_deterministic_inference:
                sampling_params = base_sampling_params.copy()
                sampling_params["sampling_seed"] = args.rollout_seed
            tasks.append(
                asyncio.create_task(generate_group(args, group, sampling_params=sampling_params, evaluation=True))
            )

        data = []
        do_print = True
        pbar = tqdm(total=len(tasks), desc=f"Eval {dataset_cfg.name}", disable=not do_print)
        for coro in asyncio.as_completed(tasks):
            group = await coro
            if admission is not None:
                admission.advance(dataset_cfg.n_samples_per_eval_prompt)
            pbar.update(1)
            if do_print and group:
                sample = group[0]
                logger.info(
                    "eval_rollout_single_dataset example data: "
                    f"{[str(sample.prompt) + sample.response]} "
                    f"reward={sample.reward}"
                )
                do_print = False
            data.extend(group)
        pbar.close()
    else:
        generate_sample = observe_eval_task(generate_and_rm)
        tasks = []
        for _i, prompt_sample in enumerate(dataset.samples):
            for j in range(dataset_cfg.n_samples_per_eval_prompt):
                sample = copy.deepcopy(prompt_sample)
                sample.index = sample_index
                sample_index += 1
                sample.metadata = dataset_cfg.inject_metadata(getattr(sample, "metadata", None))
                sample.generate_function_path = getattr(dataset_cfg, "custom_generate_function_path", None)
                sampling_params = base_sampling_params
                if args.sglang_enable_deterministic_inference:
                    sampling_params = base_sampling_params.copy()
                    sampling_params["sampling_seed"] = args.rollout_seed + j
                tasks.append(
                    asyncio.create_task(
                        generate_sample(args, sample, sampling_params=sampling_params, evaluation=True)
                    )
                )

        data = []
        do_print = True
        pbar = tqdm(total=len(tasks), desc=f"Eval {dataset_cfg.name}", disable=not do_print)
        for coro in asyncio.as_completed(tasks):
            sample = await coro
            if admission is not None:
                admission.advance()
            if do_print:
                logger.info(
                    "eval_rollout_single_dataset example data: "
                    f"{[str(sample.prompt) + sample.response]} "
                    f"reward={sample.reward}"
                )
                do_print = False
            if isinstance(sample, list):
                data.extend(sample)
            else:
                data.append(sample)
            pbar.update(1)
        pbar.close()

    data.sort(key=lambda sample: sample.index)

    # Preserve original prompt boundaries for pass@k, including missing samples.
    group_size = dataset_cfg.n_samples_per_eval_prompt
    valid_data = []
    for prompt_index, samples in groupby(data, key=lambda sample: sample.index // group_size):
        group = list(samples)
        expected_indices = range(prompt_index * group_size, (prompt_index + 1) * group_size)
        if (
            0 <= prompt_index < len(dataset.samples)
            and [sample.index for sample in group] == list(expected_indices)
            and all(
                (sample.reward is not None or is_eval_reward_pending(sample))
                and sample.status != Sample.Status.ABORTED
                for sample in group
            )
        ):
            valid_data.extend(group)
    num_valid_prompts = len(valid_data) // group_size
    if num_valid_prompts != len(dataset.samples):
        logger.warning(
            "eval_rollout_single_dataset: partial evaluation, retaining %d/%d complete prompts",
            num_valid_prompts,
            len(dataset.samples),
        )
    data = valid_data
    with eval_judge_errors(getattr(args, "inference_recovery", False)):
        reward_key = args.eval_reward_key or args.reward_key
        rewards = [
            sample.reward if not reward_key or sample.reward is None else sample.reward[reward_key] for sample in data
        ]
    return {
        dataset_cfg.name: {
            "rewards": rewards,
            "truncated": [sample.status == Sample.Status.TRUNCATED for sample in data],
            "samples": data,
            "group_size": group_size,
            "num_prompts": len(dataset.samples),
            "num_valid_prompts": num_valid_prompts,
        }
    }


def generate_rollout(
    args: Namespace, rollout_id: int, data_buffer: Any, data_system_client: Any, evaluation: bool = False
) -> RolloutFnTrainOutput | RolloutFnEvalOutput:
    """An example to implement the generate_rollout function for an rule based
    rm rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        data_buffer: the data buffer to store the generated samples
        data_system_client: the data system client to use for transferring batches
        evaluation: bool, whether the rollout is for evaluation or not

    Returns:
        RolloutFnTrainOutput | RolloutFnEvalOutput: the output of the rollout
    """
    assert args.rollout_global_dataset
    if evaluation:
        output, _ = run(eval_rollout(args, rollout_id))
        return output

    output, aborted_samples = run(generate_rollout_async(args, rollout_id, data_buffer, data_system_client))
    if aborted_samples:
        replay_data_manager.handoff_buffered_routes(aborted_samples)
        ray.get(data_buffer.add_samples.remote(aborted_samples))
    # LoRA adapter mode disables next-step prefetch: the per-step adapter update is ~1s, so a
    # prefetched generation is almost always aborted by the next step's pause_generation and its
    # truncated samples would pollute the next rollout. Other modes keep the optimization.
    _lora_adapter_mode = args.lora_rank > 0 and args.lora_adapter_mode
    # Match Rollout._maybe_save_data: prefetch advances the saved data cursor, but its
    # ObjectRef is not checkpointed. Leave the next batch unread at save boundaries.
    _save_data = (
        args.save is not None
        and args.save_interval is not None
        and (args.rotate_ckpt or (rollout_id + 1) % args.save_interval == 0 or rollout_id + 1 == args.num_rollout)
    )
    if not args.fully_async and not _lora_adapter_mode and not _save_data:
        state = GenerateState(args)
        state.prefetched_samples_ref = data_buffer.get_samples.remote(args.over_sampling_batch_size)
        logger.info(f"Rollout step {rollout_id}: pre-submitted data fetch for next step")
    return output
