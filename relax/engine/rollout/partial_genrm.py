# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Opt-in, per-sample Judge checkpoints for the standard SGLang rollout."""

import asyncio
import hashlib
import inspect
import json
from argparse import Namespace
from collections.abc import Callable
from typing import Any
from uuid import uuid4

import httpx
import ray

from relax.backends.sglang.admin_auth import get_engine_admin_headers
from relax.backends.sglang.genrm_router import GenRMRoute
from relax.core.node_group_affinity import genrm_elastic_enabled
from relax.utils.chat_template import encode_generation_ids
from relax.utils.genrm_client import (
    GENRM_KEEPALIVE_EXPIRY,
    GenRMInterrupted,
    GenRMLease,
    genrm_manager_names,
    genrm_request_lease,
    trace_genrm_request,
)
from relax.utils.genrm_metrics import begin_request, observe_genrm_invocation
from relax.utils.http_utils import _post, is_expected_sglang_499
from relax.utils.logging_utils import get_logger
from relax.utils.misc import load_function
from relax.utils.types import Sample


logger = get_logger(__name__)
_CHECKPOINT_KEY = "_partial_genrm"
_SCORE_TIMEOUT = 1800.0


class PartialGenRMAborted(asyncio.CancelledError):
    """Unfinished scoring; must not be converted to a reward by except
    Exception."""


class PartialGenRM:
    def __init__(self, args: Namespace, state: Any) -> None:
        self.args = args
        self.state = state
        self.tokenizers: dict[str, Any] = {}
        self.routes: dict[str, GenRMRoute] = {}
        self._discovery: dict[str, asyncio.Lock] = {}
        self.managers: dict[str, Any] = {}
        self.active: dict[str, tuple[str, ...]] = {}
        self._transport_aborts: set[int] = set()
        self._elastic = genrm_elastic_enabled(args)
        self._client: httpx.AsyncClient | None = None

    @classmethod
    def from_args(cls, args: Namespace, state: Any) -> "PartialGenRM | None":
        """An explicit callback parameter opts an async custom reward in."""
        if not args.partial_rollout or not args.custom_rm_path:
            return None
        reward = load_function(args.custom_rm_path)
        parameter = inspect.signature(reward).parameters.get("genrm_generate")
        if parameter is None:
            return None
        if parameter.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            raise ValueError("genrm_generate must accept a keyword argument")
        if parameter.default is not None:
            raise ValueError("genrm_generate must default to None for evaluation and non-partial rollout")
        if not inspect.iscoroutinefunction(reward):
            raise ValueError("Partial GenRM requires an async custom reward")
        if not (args.genrm_model_path or getattr(args, "_genrm_instances_resolved", None)):
            raise ValueError("Partial GenRM requires a configured local GenRM")
        if (
            args.group_rm
            or args.custom_generate_function_path
            or args.defer_reward_to_post_process
            or getattr(reward, "supports_async_eval", False)
        ):
            raise ValueError("Partial GenRM requires inline per-sample rewards and the default generation function")
        return cls(args, state)

    def reset_step(self) -> None:
        self.routes.clear()
        self.managers.clear()
        self._transport_aborts.clear()

    def transport_failed(self, group: list[Sample]) -> bool:
        """Only count transport failures from this step, never a replayed checkpoint."""
        return any(id(sample) in self._transport_aborts for sample in group)

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            try:
                await client.aclose()
            except Exception as error:
                logger.warning(f"Failed to close partial GenRM HTTP client: {error}")

    @staticmethod
    def restore(sample: Sample) -> bool:
        checkpoint = sample.metadata.get(_CHECKPOINT_KEY)
        if checkpoint is None:
            return False
        sample.status = Sample.Status(checkpoint["policy_status"])
        return True

    @staticmethod
    def clear(sample: Sample) -> None:
        sample.metadata.pop(_CHECKPOINT_KEY, None)

    def bind(self, sample: Sample) -> Callable:
        cursor = 0
        busy = False
        checkpoint = sample.metadata.get(_CHECKPOINT_KEY, {})

        async def generate(
            messages: list[dict], sampling_params: dict | None = None, route_key: str | None = None
        ) -> str:
            nonlocal cursor, busy
            if busy:
                raise RuntimeError("Partial GenRM calls for one sample must be awaited sequentially")
            busy = True
            try:
                if not checkpoint:
                    checkpoint.update(policy_status=sample.status.value, calls=[])
                    sample.metadata[_CHECKPOINT_KEY] = checkpoint
                index = cursor
                cursor += 1
                return await self._generate(checkpoint["calls"], index, messages, sampling_params, route_key)
            except PartialGenRMAborted as error:
                # A confirmed eviction raises GenRMInterrupted, even when the
                # original failure was a disconnect. Only count direct failures.
                if isinstance(error.__cause__, httpx.TransportError):
                    self._transport_aborts.add(id(sample))
                raise
            finally:
                busy = False

        return generate

    def _resolve_instance(self, route_key: str | None) -> tuple[str, dict]:
        instances = getattr(self.args, "_genrm_instances_resolved", None) or {
            "__default__": {
                "model_path": self.args.genrm_model_path,
                "sampling_config": self.args.genrm_sampling_config or {},
            }
        }
        key = next(iter(instances)) if route_key is None and len(instances) == 1 else route_key or "__default__"
        if key not in instances:
            raise ValueError(f"Unknown GenRM route_key={key!r}; available={list(instances)}")
        return key, instances[key]

    def _get_tokenizer(self, key: str, spec: dict) -> Any:
        if key not in self.tokenizers:
            from relax.utils.data.processing_utils import load_tokenizer

            self.tokenizers[key] = load_tokenizer(spec["model_path"], trust_remote_code=True)
        return self.tokenizers[key]

    async def _get_route(self, key: str) -> GenRMRoute:
        async with self._discovery.setdefault(key, asyncio.Lock()):
            if key not in self.routes:
                self.routes[key] = await self._get_manager(key).get_genrm_route.remote()
            return self.routes[key]

    def _get_manager(self, key: str) -> Any:
        if key not in self.managers:
            self.managers[key] = ray.get_actor(genrm_manager_names(self.args)[key])
        return self.managers[key]

    async def _send(self, target: GenRMRoute | GenRMLease, payload: dict) -> dict:
        lease = target if isinstance(target, GenRMLease) else None
        request_id = lease.request_id if lease else uuid4().hex
        url = target.url
        self._check_abort()
        if self._client is None:
            concurrency = self.args.reward_max_concurrency or 64
            self._client = httpx.AsyncClient(
                # A stale socket can fence an entire replica. Keep the concurrency
                # limit, but never reuse an idle connection for a leased POST.
                limits=httpx.Limits(
                    max_connections=concurrency,
                    max_keepalive_connections=0 if self._elastic else None,
                    keepalive_expiry=GENRM_KEEPALIVE_EXPIRY,
                ),
                timeout=None,
                trust_env=False,
                event_hooks={"request": [trace_genrm_request]},
            )
        # Only the native router knows which head accepted a non-leased request.
        self.active[request_id] = target.engine_urls if isinstance(target, GenRMRoute) else (url,)
        headers = target.headers() if isinstance(target, GenRMRoute) else {}
        headers["x-relax-genrm-rid"] = request_id
        request = begin_request(url, lease.rank if lease else None)
        result = None
        try:
            # Judge traffic has its own HTTP connection pool.
            if lease is not None:
                lease.dispatched = True
            # Replayed checkpoints perform no request.
            with observe_genrm_invocation() as invocation:
                if invocation is not None:
                    invocation.attempts += 1
                post = _post(
                    self._client,
                    f"{url}/generate",
                    {**payload, "rid": request_id},
                    max_retries=1,
                    headers=headers,
                )
                if lease is None:
                    result = await post
                    return result
                try:
                    result = await asyncio.wait_for(post, timeout=_SCORE_TIMEOUT)
                except asyncio.TimeoutError as error:
                    # Let lease release classify confirmed evictions before the
                    # scoring timeout becomes a resumable transport failure.
                    logger.warning("Partial GenRM request timed out rid=%s", request_id)
                    raise httpx.TimeoutException("GenRM scoring request timed out") from error
                lease.observe_response(result)
            return result
        except httpx.HTTPStatusError as error:
            if lease is not None:
                lease.observe_error(error)
            if is_expected_sglang_499(error):
                raise PartialGenRMAborted from error
            raise
        finally:
            del self.active[request_id]
            if request is not None:
                request.finish(result)

    async def _score(self, key: str, payload: dict) -> dict:
        if self._elastic:
            try:
                async with genrm_request_lease(self._get_manager(key), with_rank=True) as lease:
                    return await self._send(lease, payload)
            except (GenRMInterrupted, httpx.NetworkError, httpx.RemoteProtocolError, httpx.TimeoutException) as error:
                # An eviction can break the connection before the manager's next
                # poll. The lease has already fenced any uncertain delivery.
                raise PartialGenRMAborted from error
        route = await self._get_route(key)
        try:
            return await self._send(route, payload)
        except (httpx.TransportError, httpx.HTTPStatusError) as error:
            if isinstance(error, httpx.HTTPStatusError) and not route.inactive(error.response):
                raise
            if self.routes.get(key) is route:
                del self.routes[key]
            raise

    def _check_abort(self) -> None:
        if self.state.abort_event.is_set():
            raise PartialGenRMAborted

    async def _generate(
        self,
        calls: list[dict],
        index: int,
        messages: list[dict],
        sampling_params: dict | None,
        route_key: str | None,
    ) -> str:
        key, spec = self._resolve_instance(route_key)
        config = spec.get("sampling_config") or {}
        params = {
            "temperature": config.get("temperature", 0.2),
            "top_p": config.get("top_p", 1.0),
            "top_k": config.get("top_k", -1),
            "max_new_tokens": config.get("max_response_len", 1024),
        }
        params.update(sampling_params or {})
        if params.get("stop") or params.get("stop_regex"):
            raise ValueError(
                "Partial GenRM does not support stop/stop_regex across rollout steps; use EOS or stop_token_ids"
            )
        fingerprint = hashlib.sha256(json.dumps([key, messages, params], sort_keys=True).encode()).hexdigest()
        if index < len(calls):
            call = calls[index]
            if call["fingerprint"] != fingerprint:
                raise ValueError(
                    "Resumed GenRM calls must keep the same order, route, messages and sampling parameters"
                )
        else:
            call = {"fingerprint": fingerprint, "output_ids": [], "response": "", "terminal": False}
            calls.append(call)
        if call["terminal"]:
            return call["response"].strip()
        self._check_abort()
        tokenizer = self._get_tokenizer(key, spec)
        if "prompt_ids" not in call:
            call["prompt_ids"] = await asyncio.to_thread(
                encode_generation_ids, tokenizer, messages, **(config.get("chat_template_kwargs") or {})
            )
        params["max_new_tokens"] = max(0, params["max_new_tokens"] - len(call["output_ids"]))
        if params["max_new_tokens"] == 0:
            call["terminal"] = True
            return call["response"].strip()
        payload = {
            "input_ids": call["prompt_ids"] + call["output_ids"],
            "sampling_params": params,
            "return_logprob": True,
        }
        output = await self._score(key, payload)
        meta = output.get("meta_info", {})
        token_ids = output.get("output_ids")
        if token_ids is None:
            token_ids = [item[1] for item in meta.get("output_token_logprobs", [])]
        text = output.get("text", "")
        if text and not token_ids:
            raise RuntimeError("Partial GenRM requires output token IDs to checkpoint generated text")
        resumed = bool(call["output_ids"])
        call["output_ids"].extend(token_ids)
        finish_reason = meta.get("finish_reason") or {}
        reason = finish_reason.get("type")
        stop_ids = set()
        if not params.get("ignore_eos", False):
            stop_ids.update(params.get("stop_token_ids") or [])
            for attribute in ("eos_token_id", "eos_token_ids", "additional_stop_token_ids"):
                value = getattr(tokenizer, attribute, None)
                stop_ids.update([value] if isinstance(value, int) else value or [])
        if reason == "abort" and token_ids and token_ids[-1] in stop_ids:
            reason = "stop"
            finish_reason = {"type": "stop", "matched": token_ids[-1]}
        # A request-local decoded chunk can end in a partial UTF-8 character.
        # On resume, decode the complete prefix rather than concatenate text.
        if resumed:
            ids = call["output_ids"]
            matched = finish_reason.get("matched")
            if not params.get("no_stop_trim", False) and isinstance(matched, int) and ids and ids[-1] == matched:
                ids = ids[:-1]
            text = await asyncio.to_thread(
                tokenizer.decode,
                ids,
                skip_special_tokens=params.get("skip_special_tokens", True),
                spaces_between_special_tokens=params.get("spaces_between_special_tokens", True),
                clean_up_tokenization_spaces=False,
            )
            if isinstance(matched, str) and matched:
                before, stop, _ = text.partition(matched)
                text = before + stop if params.get("no_stop_trim", False) else before
        call["response"] = text
        if reason in {"stop", "length"}:
            call["terminal"] = True
            return call["response"].strip()
        if reason == "abort":
            raise PartialGenRMAborted
        raise RuntimeError(f"Unexpected GenRM finish_reason={reason!r}")

    async def abort_engines(self) -> None:
        # Repeat until drained: abort may reach a worker before an in-flight
        # HTTP generate has reached its scheduler. No new training requests can
        # enter after the rollout abort event is set.
        abort_headers = get_engine_admin_headers(self.args)
        async with httpx.AsyncClient(timeout=10, trust_env=False) as control_client:
            while self.active:
                requests = [(rid, url) for rid, urls in self.active.items() for url in urls]
                results = await asyncio.gather(
                    *(
                        _post(
                            control_client,
                            f"{url}/abort_request",
                            {"rid": request_id},
                            max_retries=1,
                            headers=abort_headers,
                        )
                        for request_id, url in requests
                    ),
                    return_exceptions=True,
                )
                for (_, url), result in zip(requests, results, strict=True):
                    if isinstance(result, BaseException):
                        logger.warning(f"Failed to abort GenRM worker at {url}: {result}")
                if self.active:
                    await asyncio.sleep(0.5)
