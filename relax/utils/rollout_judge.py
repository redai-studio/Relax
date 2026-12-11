# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Generation-only judging against a versioned training Rollout."""

import asyncio
from typing import Any

import httpx
import ray

from relax.utils.http_utils import is_expected_sglang_499


class JudgeWeightState:
    """Run-owned publication state.

    Only a completed update can mark it ready.
    """

    def __init__(self) -> None:
        self.epoch = 0
        self.version: str | None = None
        self.ready = False

    def begin_update(self) -> int:
        self.epoch += 1
        self.ready = False
        return self.epoch

    def publish(self, epoch: int, version: str, expected: set[str], recipients: list[str]) -> None:
        if epoch <= 0 or epoch != self.epoch or self.ready or not version:
            raise RuntimeError("Invalid rollout judge weight publication")
        if not expected or not expected.issubset(recipients):
            raise RuntimeError("Rollout Judge weights did not reach every default engine")
        self.version = version
        self.ready = True

    def snapshot(self) -> dict[str, Any]:
        return {"epoch": self.epoch, "version": self.version, "ready": self.ready}


_STATE_NAMESPACE = "relax-rollout-judge"


def create_judge_weight_state(state_name: str) -> Any:
    return (
        ray.remote(JudgeWeightState)
        .options(name=state_name, namespace=_STATE_NAMESPACE, num_cpus=0, get_if_exists=True)
        .remote()
    )


def get_judge_weight_state(state_name: str) -> Any:
    return ray.get_actor(state_name, namespace=_STATE_NAMESPACE)


def _is_rollout_control_abort(error: httpx.HTTPError) -> bool:
    if not isinstance(error, httpx.HTTPStatusError) or error.response.status_code != 499:
        return False
    if is_expected_sglang_499(error):
        return True
    # Rollout's FastAPI proxy nests the original SGLang response text.
    try:
        body = error.response.json()
    except ValueError:
        return False
    detail = body.get("detail") if isinstance(body, dict) else None
    if not isinstance(detail, str):
        return False
    upstream_response = httpx.Response(499, text=detail)
    return is_expected_sglang_499(httpx.HTTPStatusError(str(error), request=error.request, response=upstream_response))


class JudgeGenerationError(RuntimeError):
    """Rollout failed to produce a completion on a stable weight epoch."""


class RolloutJudgeBackend:
    """Forward non-streaming, multimodal chat to the job's own Rollout
    service."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        state: Any,
        rollout_url: str,
        model: str,
        sampling_config: dict[str, Any],
        *,
        attempts: int,
        timeout: float,
    ) -> None:
        self.client = client
        self.state = state
        self.url = rollout_url.rstrip("/") + "/v1/chat/completions"
        self.model = model
        self.sampling_config = sampling_config
        self.attempts = attempts
        self.timeout = timeout

    def generation_payload(self, messages: list[dict], sampling_params: dict | None) -> dict:
        defaults = {
            "temperature": self.sampling_config.get("temperature", 0.2),
            "top_p": self.sampling_config.get("top_p", 1.0),
            "top_k": self.sampling_config.get("top_k", -1),
            "max_new_tokens": self.sampling_config.get("max_response_len", 1024),
        }
        unsupported = (sampling_params or {}).keys() - defaults.keys()
        if unsupported:
            raise ValueError(f"Unsupported rollout Judge sampling parameters: {sorted(unsupported)}")
        sampling = {**defaults, **(sampling_params or {})}
        sampling["max_tokens"] = sampling.pop("max_new_tokens")
        return {
            "messages": messages,
            "chat_template_kwargs": self.sampling_config.get("chat_template_kwargs") or {},
            **sampling,
        }

    async def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
            raise ValueError("Rollout Judge requires a messages list")
        if payload.get("stream"):
            raise ValueError("Rollout Judge requires non-streaming requests")
        if payload.get("lora_path"):
            raise ValueError("Rollout Judge forwards only the published policy model")
        request = {**payload, "model": self.model, "stream": False}
        return await asyncio.wait_for(self._chat(request), timeout=self.timeout)

    async def _chat(self, request: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(self.attempts):
            before = await self.state.snapshot.remote()
            while not before["ready"]:
                # Await locally so blocked callers cannot consume all slots in
                # the control actor that publishes readiness.
                await asyncio.sleep(0.1)
                before = await self.state.snapshot.remote()
            try:
                response = await self.client.post(self.url, json=request)
                response.raise_for_status()
            except httpx.HTTPError as error:
                status = getattr(getattr(error, "response", None), "status_code", 0)
                if 400 <= status < 500 and not _is_rollout_control_abort(error):
                    raise
                if attempt + 1 == self.attempts:
                    raise JudgeGenerationError("Rollout Judge retry budget exhausted") from error
                await asyncio.sleep(0.3 * (attempt + 1))
                continue

            try:
                result = response.json()
            except ValueError as error:
                raise JudgeGenerationError("Rollout Judge returned an invalid completion") from error
            choices = result.get("choices") if isinstance(result, dict) else None
            if not isinstance(choices, list) or not choices or not all(isinstance(choice, dict) for choice in choices):
                raise JudgeGenerationError("Rollout Judge returned an invalid completion")
            after = await self.state.snapshot.remote()
            aborted = any(choice.get("finish_reason") in {"abort", "aborted", "cancelled"} for choice in choices)
            if after["ready"] and after["epoch"] == before["epoch"] and not aborted:
                return {
                    **result,
                    "relax_judge_weight_version": before["version"],
                    "relax_judge_weight_epoch": before["epoch"],
                }
        raise JudgeGenerationError("Rollout Judge crossed a weight update or was aborted on each attempt")
