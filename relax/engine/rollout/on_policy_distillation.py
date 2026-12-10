# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Sequence
from contextlib import nullcontext
from typing import Any

import aiohttp
import numpy as np

from relax.utils.http_utils import aiohttp_json_post_kwargs
from relax.utils.logging_utils import get_logger
from relax.utils.opd import opd_main_worker, opd_opsd_worker
from relax.utils.opd.opd_multimodal import (
    encode_image_inputs,
    get_image_token_id,
    image_inputs,
    validate_image_input_ids,
)
from relax.utils.types import Sample


logger = get_logger(__name__)


async def _acquire_teacher_slot(slots: asyncio.Semaphore, timeout: float) -> None:
    if timeout <= 0:
        raise asyncio.TimeoutError
    if not slots.locked():
        await slots.acquire()
        return
    acquire = asyncio.create_task(slots.acquire())
    try:
        # wait_for can swallow an external cancellation racing with completion on Python 3.10/3.11.
        done, _ = await asyncio.wait((acquire,), timeout=timeout)
        if not done:
            raise asyncio.TimeoutError
    except (asyncio.CancelledError, asyncio.TimeoutError):
        if acquire.cancel():
            await asyncio.gather(acquire, return_exceptions=True)
        elif not acquire.cancelled() and acquire.result():
            slots.release()
        raise
    acquire.result()


EncodeMultimodalInputs = Callable[[dict], Awaitable[tuple[dict, float]]]


def _replace_response_eos_for_teacher(
    input_ids: Sequence[int],
    *,
    prompt_length: int,
    response_length: int,
    student_eos_token_id: int | None,
    teacher_eos_token_id: int | None,
) -> list[int]:
    teacher_input_ids = list(input_ids)
    if (
        response_length <= 0
        or student_eos_token_id is None
        or teacher_eos_token_id is None
        or student_eos_token_id == teacher_eos_token_id
    ):
        return teacher_input_ids

    response_start = max(int(prompt_length), 0)
    response_end = min(response_start + int(response_length), len(teacher_input_ids))
    for token_index in range(response_start, response_end):
        if teacher_input_ids[token_index] == student_eos_token_id:
            teacher_input_ids[token_index] = teacher_eos_token_id
            break
    return teacher_input_ids


def _insert_teacher_response_prefix(
    input_ids: Sequence[int],
    *,
    prompt_length: int,
    prefix_token_ids: Sequence[int],
) -> tuple[list[int], int]:
    teacher_input_ids = list(input_ids)
    prefix_token_ids = list(prefix_token_ids)
    if not prefix_token_ids:
        return teacher_input_ids, int(prompt_length)

    insertion_index = min(max(int(prompt_length), 0), len(teacher_input_ids))
    teacher_input_ids[insertion_index:insertion_index] = prefix_token_ids
    return teacher_input_ids, insertion_index + len(prefix_token_ids)


def is_opd_enabled(args, evaluation: bool = False) -> bool:
    return not evaluation and args.use_opd and args.opd_type == "sglang"


def is_teacher_routing_enabled(args, evaluation: bool = False) -> bool:
    return is_opd_enabled(args, evaluation=evaluation) and bool(args.opd_teacher_routes_map)


def _create_teacher_client_session(args) -> aiohttp.ClientSession:
    connector_limit = int(getattr(args, "opd_teacher_connector_limit", 256))
    connector = aiohttp.TCPConnector(limit=connector_limit)
    timeout = aiohttp.ClientTimeout(total=float(args.opd_teacher_timeout_s))
    return aiohttp.ClientSession(connector=connector, timeout=timeout)


# --- Teacher URL selection: MOPD routing (by data_source) x replica round-robin ---
# Two layers:
#   1. Routing (MOPD): when ``args.opd_teacher_routes_map`` is set, pick the
#      teacher bound before generation in ``sample.metadata["teacher_id"]``.
#      Each route value is a LIST of that teacher's replica URLs.
#   2. Replica round-robin: spread requests across a teacher's replicas with a
#      per-teacher in-process counter (single-threaded asyncio makes ``+= 1`` safe).
#      The counter advances once per GRPO *group*, not once per sample, so that a
#      group's shared prompt prefix is prefilled by one replica -- see
#      ``_pick_replica``.
# Single-teacher path falls back to ``args.opd_teacher_urls`` / ``opd_teacher_url``.
_TEACHER_URL_RR: dict[str, int] = {}
# (teacher key, group_index) -> replica ordinal. Bounded by clearing wholesale:
# this is a pure cache-locality heuristic, so a dropped entry only costs prefix
# reuse for a group still in flight, never correctness.
_TEACHER_GROUP_REPLICA: dict[tuple[str, int], int] = {}
_MAX_TEACHER_GROUP_REPLICA = 1 << 16


def _pick_replica(replicas: list[str], sample: Sample, rr_key: str) -> str:
    if len(replicas) == 1:
        return replicas[0]
    return replicas[_replica_ordinal(sample, rr_key) % len(replicas)]


def _replica_ordinal(sample: Sample, rr_key: str) -> int:
    """Load-balance across ONE teacher's replicas at GRPO-group granularity.

    ``rr_key`` already identifies the teacher — the caller resolved
    the replica list first — so this only decides which copy of
    that same model serves the request. Text/VL teacher routing is unaffected.

    The ``n_samples_per_prompt`` samples of a prompt share ``group_index``
    (assigned in ``engine/rollout/data_source.py``) and therefore share the whole
    prompt prefix, which for multi-image data is tens of thousands of tokens.
    Advancing the per-teacher cursor once per group instead of once per sample
    keeps a group on one replica, so that replica's radix cache serves the prefix
    once rather than every replica re-prefilling it.

    Deliberately NOT ``group_index % len(replicas)``: ``group_index`` is a global
    counter that does not restart per ``data_source``, so with an interleaved
    multi-source dataset one teacher sees only every k-th index and the modulo
    collapses onto a subset of its replicas (e.g. an alternating text/VL dataset
    gives one teacher only even indices, which all map to replica 0).
    """
    group_index = sample.group_index
    if group_index is None:
        idx = _TEACHER_URL_RR.get(rr_key, 0)
        _TEACHER_URL_RR[rr_key] = idx + 1
        return idx
    key = (rr_key, int(group_index))
    idx = _TEACHER_GROUP_REPLICA.get(key)
    if idx is None:
        if len(_TEACHER_GROUP_REPLICA) > _MAX_TEACHER_GROUP_REPLICA:
            _TEACHER_GROUP_REPLICA.clear()
        idx = _TEACHER_URL_RR.get(rr_key, 0)
        _TEACHER_URL_RR[rr_key] = idx + 1
        _TEACHER_GROUP_REPLICA[key] = idx
    return idx


def bind_teacher(args, sample: Sample) -> None:
    field = args.opd_teacher_key
    teacher_id = sample.metadata[field]
    if not args.opd_teacher_routes_map.get(teacher_id):
        raise KeyError(f"MOPD routing: no teacher route for {field}={teacher_id!r}.")
    sample.metadata["teacher_id"] = teacher_id


def _pick_teacher_url(args, sample: Sample) -> str:
    routes_map = args.opd_teacher_routes_map
    if routes_map:
        teacher_id = sample.metadata["teacher_id"]
        return _pick_replica(routes_map[teacher_id], sample, teacher_id)
    # Single-teacher path: round-robin over replicas if configured.
    urls = getattr(args, "opd_teacher_urls", None)
    if urls and len(urls) > 1:
        return _pick_replica(urls, sample, "__single__")
    return args.opd_teacher_url


class TeacherResponseStats:
    """Track each Student response once per rollout window, including those
    still awaiting Teacher submission."""

    def __init__(self, teacher_ids: Iterable[str]) -> None:
        self._teacher_ids = tuple(teacher_ids)
        self._teacher_by_response: dict[int | str, str] = {}
        self._awaiting_submission: set[int | str] = set()

    def admit(self, key: int | str | None, teacher_id: str) -> None:
        if key is None:
            raise ValueError("A response must have an index or session_id before admission.")
        self._teacher_by_response[key] = teacher_id
        self._awaiting_submission.add(key)

    def finish(self, key: int | str | None) -> None:
        self._awaiting_submission.discard(key)

    def new_window(self) -> None:
        self._teacher_by_response = {key: self._teacher_by_response[key] for key in self._awaiting_submission}

    def metrics(self) -> dict[str, int]:
        responses = Counter(self._teacher_by_response.values())
        awaiting = Counter(self._teacher_by_response[key] for key in self._awaiting_submission)
        metrics = {}
        for teacher_id in self._teacher_ids:
            prefix = f"mopd/by_teacher/{teacher_id}"
            metrics[f"{prefix}/responses"] = responses[teacher_id]
            metrics[f"{prefix}/awaiting_submission"] = awaiting[teacher_id]
        return metrics


class OpdManager:
    def __init__(self, args):
        self.args = args
        self.use_shared_teacher = bool(args.opd_teacher_delta_dir)
        routes = args.opd_teacher_routes_map
        self.response_stats = TeacherResponseStats(routes) if routes else None
        self.student_eos_token_id = args.opd_student_eos_token_id
        self.teacher_eos_token_id = args.opd_teacher_eos_token_id
        self.teacher_response_prefix_token_ids = tuple(args.opd_teacher_response_prefix_token_ids or ())
        self.topk_worker: opd_main_worker.TopkWorker | None = None
        self.sampled_worker: opd_main_worker.SampledTokenWorker | None = None  # 仅 student_sampled
        self.opsd_worker: opd_opsd_worker.OpsdWorker | None = None

        token_selection = args.opd_token_selection
        if token_selection != "student_sampled":
            self.topk_worker = opd_main_worker.TopkWorker.from_args(args)
            if bool(args.opd_fkl_entropy_gate):
                # EOPD: sampled-token reverse-KL advantages ride alongside the
                # entropy-gated top-k forward-KL loss; both workers are active.
                self.sampled_worker = opd_main_worker.SampledTokenWorker.from_args(args)
        else:
            self.sampled_worker = opd_main_worker.SampledTokenWorker.from_args(args)

        opsd_worker = opd_opsd_worker.OpsdWorker.from_args(args)
        self.opsd_worker = opsd_worker if opsd_worker.is_opsd else None

    @property
    def is_topk(self) -> bool:
        return self.topk_worker is not None

    @property
    def is_opsd(self) -> bool:
        return self.opsd_worker is not None

    def schema_opd_transfer_data(self) -> list[str]:
        fields: list[str] = []
        if self.topk_worker is not None:
            fields.extend(self.topk_worker.topk_transfer_fields())
        if self.sampled_worker is not None:
            fields.extend(self.sampled_worker.sampled_transfer_fields())
        return fields

    def produce_opd_transfer_data(self, samples: list[Sample], train_data: dict) -> None:
        if self.topk_worker is not None:
            for field_name in opd_main_worker.TopkWorker.TRANSFER_FIELDS:
                if not any(getattr(s, field_name, None) is not None for s in samples):
                    continue
                flat: list = []
                for s in samples:
                    v = getattr(s, field_name, None)
                    if v is None:
                        flat.append([])
                    else:
                        flat.append(v.reshape(-1).tolist())
                train_data[field_name] = flat
            kl_field = opd_main_worker.TopkWorker.TRANSFER_K_LENGTHS
            if self.topk_worker.spec.name == "union" and any(getattr(s, kl_field, None) is not None for s in samples):
                train_data[kl_field] = [
                    getattr(s, kl_field).tolist() if getattr(s, kl_field, None) is not None else [] for s in samples
                ]
        if self.sampled_worker is not None:
            train_data[opd_main_worker.SampledTokenWorker.TRANSFER_TEACHER_LOG_PROBS] = [
                s.teacher_log_probs if s.teacher_log_probs is not None else [] for s in samples
            ]

    def before_rollout(self, payload: dict) -> None:
        if self.topk_worker is None:
            return
        fields = self.topk_worker.student_rollout_payload()
        if fields:
            payload.update(fields)

    def parse_rollout_logprobs(self, meta_info: dict, tokens: list, log_probs: list) -> tuple[list, list]:
        val_b64 = meta_info.get("output_token_logprobs_val_b64")
        if val_b64 is None:
            return tokens, log_probs
        import numpy as np
        import pybase64

        val = np.frombuffer(pybase64.b64decode(val_b64), dtype=np.float32)
        idx_b64 = meta_info.get("output_token_logprobs_idx_b64")
        idx = np.frombuffer(pybase64.b64decode(idx_b64), dtype=np.int32) if idx_b64 else np.array([], dtype=np.int32)
        n_expected = len(tokens)
        if idx.size == n_expected and val.size == n_expected:
            out_tokens = idx.tolist()
            out_log_probs = val.tolist()
        else:
            out_tokens = tokens
            out_log_probs = log_probs
        return out_tokens, out_log_probs

    def after_rollout(self, sample: Sample, output: dict) -> None:
        native = bool(image_inputs(sample.multimodal_inputs) or image_inputs(sample.teacher_multimodal_inputs))
        response_ids = output.get("output_ids")
        if native:
            if response_ids is None:
                raise ValueError("Native image OPD requires output_ids from student rollout.")
            n_new = len(response_ids)
            if n_new and (
                sample.tokens[-n_new:] != response_ids
                or sample.rollout_tokens[-n_new:] != response_ids
                or len(sample.rollout_log_probs or []) != sample.response_length
                or not np.isfinite(sample.rollout_log_probs[-n_new:]).all()
            ):
                raise ValueError("Native image OPD student rollout IDs/logprobs do not match the sampled response.")
            if not n_new:
                return
        if self.topk_worker is None or not self.topk_worker.spec.student_self_topk:
            return
        response = opd_main_worker.LogprobResponse(output)
        pair = (
            response.strict_topk("output_top_logprobs", len(response_ids), self.topk_worker.top_k)
            if native
            else response.self_topk("rollout", self.topk_worker.top_k)
        )
        if pair is None:
            return
        token_ids, log_probs = pair
        if sample.student_topk_token_ids is None:
            sample.student_topk_token_ids = token_ids
            sample.student_topk_log_probs = log_probs
        else:  # multi-turn
            sample.student_topk_token_ids = np.vstack([sample.student_topk_token_ids, token_ids])
            sample.student_topk_log_probs = np.vstack([sample.student_topk_log_probs, log_probs])

    @property
    def needs_student_prefill(self) -> bool:
        """Whether this token selection needs a second pass on the student."""
        return self.topk_worker is not None and self.topk_worker.spec.student_at_teacher

    async def prepare_teacher_inputs(self, samples: Sequence[Sample]) -> None:
        """Build the teacher-side inputs OPSD expands before any request."""
        if self.opsd_worker is not None:
            await asyncio.gather(*[self.opsd_worker.build_teacher_inputs(self.args, s) for s in samples])

    async def score_teacher(
        self, samples: Sequence[Sample], session: aiohttp.ClientSession | None = None
    ) -> list[bool]:
        """Run teacher prefill for ``samples`` and report per-sample success.

        Separated from :meth:`prefill` so a deferred pipeline can run this
        stage inside the teacher's activation phase and the student stage in
        another, instead of holding both models resident at once.
        """
        if self.use_shared_teacher:
            # Queued delta scores must settle before the Teacher can release its GPUs.
            results = await asyncio.gather(
                *(self._teacher_prefill(sample, session) for sample in samples), return_exceptions=True
            )
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            if not all(results):
                raise RuntimeError("Shared Teacher failed to produce complete logprobs for this batch")
            return results
        if session is not None:
            return list(await asyncio.gather(*[self._teacher_prefill(s, session) for s in samples]))
        async with _create_teacher_client_session(self.args) as owned:
            return list(await asyncio.gather(*[self._teacher_prefill(s, owned) for s in samples]))

    async def score_student_at_teacher(
        self,
        samples: Sequence[Sample],
        session: aiohttp.ClientSession | None = None,
        encode_multimodal_inputs: EncodeMultimodalInputs | None = None,
    ) -> None:
        """Second pass on the student, for token selections that need it."""
        if not self.needs_student_prefill:
            return
        if session is not None:
            await asyncio.gather(*[self._student_prefill(s, session, encode_multimodal_inputs) for s in samples])
            return
        async with _create_teacher_client_session(self.args) as owned:
            await asyncio.gather(*[self._student_prefill(s, owned, encode_multimodal_inputs) for s in samples])

    def assemble_transfer(self, samples: Sequence[Sample]) -> None:
        """Assemble the per-sample training channels from the scored fields."""
        self._assemble_transfer(list(samples))

    async def prefill(
        self,
        samples: Sample | Sequence[Sample],
        encode_multimodal_inputs: EncodeMultimodalInputs | None = None,
    ) -> None:
        sample_list = list(samples) if isinstance(samples, Sequence) else [samples]

        await self.prepare_teacher_inputs(sample_list)

        needs_http = self.needs_student_prefill or not self.use_shared_teacher
        async with _create_teacher_client_session(self.args) if needs_http else nullcontext() as session:
            fetch_results = await self.score_teacher(sample_list, session)
            self._raise_if_all_failed(sample_list, fetch_results)
            await self.score_student_at_teacher(sample_list, session, encode_multimodal_inputs)

        self._assemble_transfer(sample_list)

    async def _post_managed_teacher(
        self, manager: Any, payload: dict, sample: Sample, source: str = "default"
    ) -> dict:
        from relax.engine.inference.executor import InferenceRequestExecutor
        from relax.utils import http_utils

        cursor = _replica_ordinal(sample, source) if sample.group_index is not None else None
        if not hasattr(self, "_teacher_executors"):
            self._teacher_executors = {}
            limit = int(getattr(self.args, "opd_teacher_connector_limit", 256))
            self._teacher_slots = asyncio.Semaphore(limit) if limit > 0 else None

        cached = self._teacher_executors.get(source)
        if cached is None or cached.manager_handle is not manager:
            cached = InferenceRequestExecutor("teacher", manager, http_utils._http_client, model_id=source)
            self._teacher_executors[source] = cached

        timeout = float(self.args.opd_teacher_timeout_s)
        if self._teacher_slots is None:
            return await asyncio.wait_for(cached.generate_json(payload, replica_cursor=cursor), timeout)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        await _acquire_teacher_slot(self._teacher_slots, timeout)
        try:
            return await asyncio.wait_for(
                cached.generate_json(payload, replica_cursor=cursor), max(0, deadline - loop.time())
            )
        finally:
            self._teacher_slots.release()

    async def _post_managed_student(self, manager: Any, payload: dict, sample: Sample) -> dict:
        from relax.engine.inference.executor import InferenceRequestExecutor
        from relax.utils import http_utils

        executor = getattr(self, "_student_executor", None)
        if executor is None or executor.manager_handle is not manager:
            executor = InferenceRequestExecutor("rollout", manager, http_utils._http_client)
            self._student_executor = executor
        return await asyncio.wait_for(
            executor.generate_json(payload, replica_cursor=sample.group_index),
            timeout=float(self.args.opd_teacher_timeout_s),
        )

    async def _post_logprob(
        self,
        session: aiohttp.ClientSession,
        url: str | None,
        payload: dict,
        sample: Sample,
        err_tag: str,
        expected_input_ids: list[int] | None = None,
    ) -> opd_main_worker.LogprobResponse | None:
        try:
            manager = getattr(self.args, "_teacher_inference_manager_handle", None)
            source = "default"
            managers = getattr(self.args, "_teacher_inference_managers", None)
            if managers and manager is None and err_tag == "teacher prefill":
                metadata = sample.metadata or {}
                source = metadata.get("teacher_id", metadata.get(getattr(self.args, "opd_teacher_key", "data_source")))
                if source not in managers:
                    raise KeyError(f"MOPD routing: no managed teacher for source={source!r}")
                manager = managers[source]
            student_manager = getattr(self.args, "_inference_manager_handle", None)
            if manager is not None and err_tag == "teacher prefill":
                data = await self._post_managed_teacher(manager, payload, sample, source)
            elif student_manager is not None and err_tag == "student-at-teacher-topk":
                data = await self._post_managed_student(student_manager, payload, sample)
            else:
                async with session.post(url, **aiohttp_json_post_kwargs(payload)) as resp:
                    if resp.status >= 400:
                        body = await resp.text()
                        logger.error(
                            "OPD %s failed: status=%s, url=%s, body=%s", err_tag, resp.status, url, body[:2048]
                        )
                        resp.raise_for_status()
                    data = await resp.json()
        except Exception as exc:
            logger.error(
                "OPD %s fetch failed for sample_index=%s, error=%s",
                err_tag,
                getattr(sample, "index", None),
                f"{type(exc).__name__}: {str(exc)[:256]}",
            )
            if expected_input_ids is not None:
                raise RuntimeError(f"Native image OPD {err_tag} failed for sample_index={sample.index}") from exc
            return None

        response = opd_main_worker.LogprobResponse(data)
        if expected_input_ids is not None:
            response.validate_native_prefill(expected_input_ids, int(sample.response_length))
        return response

    async def _score_shared_teacher(
        self, sample: Sample, payload: dict, expected_input_ids: list[int] | None
    ) -> opd_main_worker.LogprobResponse:
        import ray

        budget = {"token_count": len(expected_input_ids)} if expected_input_ids is not None else {}
        teacher = sample.metadata["teacher_id"]
        pool_id = self.args._opd_delta_pool_id
        score_ref = self.args._teacher_inference_managers[pool_id].dispatch.remote(
            "teacher", pool_id, "score", teacher, payload, **budget
        )
        try:
            data = await score_ref
        except asyncio.CancelledError:
            # Cancel this caller's queued score; the manager drains already dispatched HTTP work.
            try:
                ray.cancel(score_ref, recursive=False)
            except Exception:
                logger.warning("Could not cancel shared Teacher score for sample %s", sample.index, exc_info=True)
            raise
        response = opd_main_worker.LogprobResponse(data)
        if expected_input_ids is not None:
            response.validate_native_prefill(expected_input_ids, int(sample.response_length))
        return response

    def _validate_image_request(
        self, input_ids: list[int], expanded_ids: list[int], response_length: int, images: list
    ) -> None:
        if not images:
            return
        from relax.engine.rollout.sglang_rollout import GenerateState

        state = GenerateState(self.args)
        validate_image_input_ids(
            input_ids,
            expanded_ids,
            response_length,
            len(images),
            get_image_token_id(state.processor, state.tokenizer),
        )

    def _validate_query_ids(self, ids: np.ndarray | None, response_length: int) -> None:
        if ids is None or ids.shape != (response_length, self.topk_worker.top_k) or np.any(ids < 0):
            raise ValueError("Native image OPD requires complete R x K query IDs before cross-topk prefill.")

    async def _teacher_prefill(self, sample: Sample, session: aiohttp.ClientSession) -> bool:
        if self.response_stats is not None:
            self.response_stats.finish(sample.response_key)

        response_length = int(sample.response_length or 0)
        if response_length <= 0:
            return True

        teacher_mm = sample.teacher_multimodal_inputs
        if teacher_mm is None:
            teacher_mm = sample.multimodal_inputs
        images = image_inputs(teacher_mm)
        native = bool(images or image_inputs(sample.multimodal_inputs))
        expanded_ids = list(sample.teacher_tokens if sample.teacher_tokens is not None else sample.tokens)
        if self.opsd_worker is not None:
            teacher_input_ids = self.opsd_worker.teacher_input_ids(sample, response_length)
            prompt_length = self.opsd_worker.teacher_prompt_len(sample, response_length)
        else:
            prompt_length = len(sample.tokens) - response_length
            collapsed_ids = sample.rollout_tokens or ([] if images else sample.tokens)
            teacher_input_ids = _replace_response_eos_for_teacher(
                collapsed_ids,
                prompt_length=len(collapsed_ids) - response_length,
                response_length=response_length,
                student_eos_token_id=self.student_eos_token_id,
                teacher_eos_token_id=self.teacher_eos_token_id,
            )
            if native and teacher_input_ids[-response_length:] != sample.tokens[-response_length:]:
                raise ValueError(
                    "Native image OPD requires identical response token IDs; EOS remapping is unsupported."
                )
            teacher_input_ids, _ = _insert_teacher_response_prefix(
                teacher_input_ids,
                prompt_length=len(teacher_input_ids) - response_length,
                prefix_token_ids=self.teacher_response_prefix_token_ids,
            )
            expanded_ids, prompt_length = _insert_teacher_response_prefix(
                expanded_ids,
                prompt_length=prompt_length,
                prefix_token_ids=self.teacher_response_prefix_token_ids,
            )
        if native and (prompt_length <= 0 or prompt_length != len(expanded_ids) - response_length):
            raise ValueError("Native image OPD requires a nonempty, correctly measured expanded teacher prompt.")
        self._validate_image_request(teacher_input_ids, expanded_ids, response_length, images)
        logprob_start_len = max(prompt_length - 1, 0)

        mm_fields = await encode_image_inputs(teacher_mm)
        if self.topk_worker is not None:
            if native and self.topk_worker.spec.teacher_at_student:
                self._validate_query_ids(sample.student_topk_token_ids, response_length)
            payload = self.topk_worker.build_teacher_payload(
                input_ids=teacher_input_ids,
                logprob_start_len=logprob_start_len,
                student_topk_ids=sample.student_topk_token_ids,
                response_length=response_length,
                mm_fields=mm_fields,
            )
        else:
            payload = opd_main_worker.build_prefill_payload_base(teacher_input_ids, logprob_start_len)
            if mm_fields:
                payload.update(mm_fields)
        if native:
            payload["return_prompt_token_ids"] = True

        expected_ids = expanded_ids if native else None
        if self.use_shared_teacher:
            resp_obj = await self._score_shared_teacher(sample, payload, expected_ids)
        else:
            managed = getattr(self.args, "_teacher_inference_manager_handle", None) is not None or getattr(
                self.args, "_teacher_inference_managers", None
            )
            teacher_url = None if managed else _pick_teacher_url(self.args, sample)
            resp_obj = await self._post_logprob(session, teacher_url, payload, sample, "teacher prefill", expected_ids)
        if resp_obj is None:
            return False

        token_logprobs = resp_obj.base_logprobs_1d()
        if token_logprobs is None or len(token_logprobs) == 0:
            logger.error(
                "Invalid OPD teacher response for sample_index=%s: missing input_token_logprobs.",
                getattr(sample, "index", None),
            )
            return False

        if len(token_logprobs) != response_length + 1:
            logger.error(
                "Teacher log-prob length mismatch for sample_index=%s: got=%s expected=%s",
                getattr(sample, "index", None),
                len(token_logprobs) - 1,
                response_length,
            )
            return False

        fields = {}
        if self.sampled_worker is not None:
            fields["teacher_log_probs"] = [float(v) for v in token_logprobs[1 : 1 + response_length]]
        if self.topk_worker is not None:
            if self.topk_worker.spec.teacher_self_topk:
                pair = (
                    resp_obj.strict_topk("input_top_logprobs", response_length, self.topk_worker.top_k)
                    if native
                    else self.topk_worker.parse_prefill_self_topk(resp_obj, response_length)
                )
                fields["teacher_topk_token_ids"] = pair[0] if pair else None
                fields["teacher_topk_log_probs"] = pair[1] if pair else None
            if self.topk_worker.spec.teacher_at_student:
                fields["teacher_at_student_topk_log_probs"] = (
                    resp_obj.strict_topk(
                        "input_token_ids_logprobs",
                        response_length,
                        self.topk_worker.top_k,
                        sample.student_topk_token_ids,
                    )[1]
                    if native
                    else self.topk_worker.parse_prefill_other_topk(resp_obj, response_length)
                )
        if self.use_shared_teacher and (missing := [name for name, value in fields.items() if value is None]):
            raise RuntimeError(f"Missing shared Teacher fields for sample_index={sample.index}: {', '.join(missing)}")
        for name, value in fields.items():
            setattr(sample, name, value)

        return True

    async def _student_prefill(
        self, sample: Sample, session: aiohttp.ClientSession, encode_mm_fn: EncodeMultimodalInputs | None
    ) -> None:

        response_length = int(sample.response_length or 0)
        if response_length <= 0:
            return
        teacher_topk_ids = sample.teacher_topk_token_ids

        prompt_length = len(sample.tokens) - response_length
        logprob_start_len = max(prompt_length - 1, 0)

        images = image_inputs(sample.multimodal_inputs)
        native = bool(images or image_inputs(sample.teacher_multimodal_inputs))
        student_input_ids = sample.rollout_tokens or ([] if images else sample.tokens)
        self._validate_image_request(student_input_ids, sample.tokens, response_length, images)
        mm_fields = await encode_image_inputs(sample.multimodal_inputs)
        if native:
            self._validate_query_ids(teacher_topk_ids, response_length)

        payload = self.topk_worker.build_student_payload(
            input_ids=student_input_ids,
            logprob_start_len=logprob_start_len,
            teacher_topk_ids=teacher_topk_ids,
            response_length=response_length,
            mm_fields=mm_fields,
        )
        if native:
            payload["return_prompt_token_ids"] = True

        student_url = f"http://{self.args.sglang_router_ip}:{self.args.sglang_router_port}/generate"
        resp_obj = await self._post_logprob(
            session, student_url, payload, sample, "student-at-teacher-topk", sample.tokens if native else None
        )
        if resp_obj is not None:
            sample.student_at_teacher_topk_log_probs = (
                resp_obj.strict_topk(
                    "input_token_ids_logprobs", response_length, self.topk_worker.top_k, teacher_topk_ids
                )[1]
                if native
                else self.topk_worker.parse_prefill_other_topk(resp_obj, response_length)
            )
        if self.use_shared_teacher and (resp_obj is None or sample.student_at_teacher_topk_log_probs is None):
            raise RuntimeError(f"Missing Student scores at Teacher top-k IDs for sample_index={sample.index}")

    def _assemble_transfer(self, samples: list[Sample]) -> None:
        if self.topk_worker is None:
            return
        for sample in samples:
            student_self = (
                (sample.student_topk_token_ids, sample.student_topk_log_probs)
                if sample.student_topk_token_ids is not None
                else None
            )
            teacher_self = (
                (sample.teacher_topk_token_ids, sample.teacher_topk_log_probs)
                if sample.teacher_topk_token_ids is not None
                else None
            )
            channels = self.topk_worker.build_transfer_channels(
                student_self_topk=student_self,
                teacher_self_topk=teacher_self,
                teacher_at_student_lp=sample.teacher_at_student_topk_log_probs,
                student_at_teacher_lp=sample.student_at_teacher_topk_log_probs,
            )
            sample.opd_topk_token_ids = channels.get(opd_main_worker.TopkWorker.TRANSFER_TOKEN_IDS)
            sample.opd_topk_student_log_probs = channels.get(opd_main_worker.TopkWorker.TRANSFER_STUDENT_LOG_PROBS)
            sample.opd_topk_teacher_log_probs = channels.get(opd_main_worker.TopkWorker.TRANSFER_TEACHER_LOG_PROBS)
            sample.opd_topk_ksz = channels.get(opd_main_worker.TopkWorker.TRANSFER_K_LENGTHS)

    @staticmethod
    def _raise_if_all_failed(samples: list[Sample], fetch_results: list[bool]) -> None:
        eligible = [(s, ok) for s, ok in zip(samples, fetch_results) if int(getattr(s, "response_length", 0) or 0) > 0]
        if not eligible or any(ok for _, ok in eligible):
            return
        raise RuntimeError(
            f"All OPD teacher fetches failed for {len(eligible)} non-empty samples "
            f"(total={len(samples)}); url={getattr(samples[0], 'opd_teacher_url', None) if samples else None}"
        )


def produce_opd_transfer_data(args, samples: list[Sample], train_data: dict) -> None:
    if not is_opd_enabled(args):
        return
    OpdManager(args).produce_opd_transfer_data(samples, train_data)
