# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

from relax.components.base import Base
from relax.components.genrm import GenerateRequest, GenRM
from relax.utils.rollout_judge import JudgeWeightState, RolloutJudgeBackend


class _StateHandle:
    """A local double for Ray's remote invocation boundary."""

    def __init__(self, state):
        self.state = state
        self.observed = asyncio.Event()
        self.snapshot = SimpleNamespace(remote=self._snapshot)

    async def _snapshot(self):
        self.observed.set()
        return self.state.snapshot()


def _publish(state, version):
    epoch = state.begin_update()
    state.publish(epoch, version, {"engine"}, ["engine"])


def _completion(text):
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}


def _backend(client, state):
    return RolloutJudgeBackend(client, state, "http://rollout.test", "policy", {}, attempts=2, timeout=2)


def test_weight_publication_requires_current_epoch_and_every_recipient():
    state = JudgeWeightState()
    old_epoch = state.begin_update()
    current_epoch = state.begin_update()

    with pytest.raises(RuntimeError, match="Invalid rollout judge weight publication"):
        state.publish(old_epoch, "old", {"one", "two"}, ["one", "two"])
    with pytest.raises(RuntimeError, match="did not reach every"):
        state.publish(current_epoch, "incomplete", {"one", "two"}, ["one"])
    assert not state.snapshot()["ready"]

    state.publish(current_epoch, "complete", {"one", "two"}, ["one", "two"])
    assert state.snapshot() == {"epoch": current_epoch, "version": "complete", "ready": True}


@pytest.mark.asyncio
async def test_generate_waits_for_weight_publication_and_forwards_images():
    state = JudgeWeightState()
    handle = _StateHandle(state)
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://image.test/a"}}]}]
    seen = []

    def respond(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=_completion("judged"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        replica = object.__new__(GenRM.func_or_class)
        Base.__init__(replica)
        replica.rollout_backend = _backend(client, handle)
        task = asyncio.create_task(replica.generate(GenerateRequest(messages=messages)))
        await asyncio.wait_for(handle.observed.wait(), timeout=1)
        assert not seen
        _publish(state, "v7")
        result = await asyncio.wait_for(task, timeout=1)

    assert seen[0]["messages"] == messages
    assert seen[0]["model"] == "policy"
    assert (result.response, result.weight_version, result.weight_epoch) == ("judged", "v7", 1)


@pytest.mark.asyncio
async def test_chat_discards_successful_completion_that_crosses_an_update():
    state = JudgeWeightState()
    _publish(state, "v1")
    seen = []

    def respond(request):
        seen.append(request.content)
        if len(seen) == 1:
            _publish(state, "v2")
            return httpx.Response(200, json=_completion("old completion"))
        return httpx.Response(200, json=_completion("current completion"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        output = await _backend(client, _StateHandle(state)).chat({"messages": [{"role": "user", "content": "text"}]})

    assert seen[0] == seen[1]
    assert output["choices"][0]["message"]["content"] == "current completion"
    assert output["relax_judge_weight_version"] == "v2"
    assert output["relax_judge_weight_epoch"] == 2


@pytest.mark.parametrize("status", [422, 499])
@pytest.mark.asyncio
async def test_genrm_shared_judge_preserves_validation_status_and_does_not_retry(status):
    state = JudgeWeightState()
    _publish(state, "v1")
    calls = 0

    def respond(request):
        nonlocal calls
        calls += 1
        return httpx.Response(status, json={"error": "original message data"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        replica = object.__new__(GenRM.func_or_class)
        Base.__init__(replica)
        replica.rollout_backend = _backend(client, _StateHandle(state))
        with pytest.raises(HTTPException) as error:
            await replica.generate(GenerateRequest(messages=[{"role": "user", "content": "text"}]))

    assert error.value.status_code == status
    assert "original message data" not in error.value.detail
    assert calls == 1


@pytest.mark.asyncio
async def test_caller_cancellation_does_not_retry_an_inflight_judge():
    state = JudgeWeightState()
    _publish(state, "v1")
    requested = asyncio.Event()
    calls = 0

    async def respond(request):
        nonlocal calls
        calls += 1
        requested.set()
        await asyncio.Future()

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        backend = _backend(client, _StateHandle(state))
        task = asyncio.create_task(backend.chat({"messages": [{"role": "user", "content": "text"}]}))
        await asyncio.wait_for(requested.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
    assert calls == 1


@pytest.mark.asyncio
async def test_rollout_proxied_control_abort_retries_original_request():
    state = JudgeWeightState()
    _publish(state, "v1")
    seen = []

    def respond(request):
        seen.append(request.content)
        if len(seen) == 1:
            return httpx.Response(499, json={"detail": json.dumps({"error": {"message": "Request id was aborted"}})})
        return httpx.Response(200, json=_completion("retried"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        output = await _backend(client, _StateHandle(state)).chat({"messages": [{"role": "user", "content": "text"}]})

    assert seen[0] == seen[1]
    assert output["choices"][0]["message"]["content"] == "retried"


@pytest.mark.parametrize(
    ("backend", "router_host"),
    [("rollout", "policy-router"), ("model", "default-router")],
)
@pytest.mark.asyncio
async def test_rollout_judge_proxy_resolves_named_policy_router(backend, router_host):
    from relax.components.rollout import Rollout
    from relax.distributed.ray.rollout import RolloutManager

    manager = object.__new__(RolloutManager.__ray_metadata__.modified_class)
    manager.servers = {
        "actor": SimpleNamespace(router_ip="policy-router", router_port=8000),
        "default": SimpleNamespace(router_ip="default-router", router_port=8000),
    }

    async def get_router_address(*args, **kwargs):
        return manager.get_router_address(*args, **kwargs)

    rollout = object.__new__(Rollout.func_or_class)
    Base.__init__(rollout)
    rollout.config = SimpleNamespace(genrm_backend=backend)
    rollout.rollout_manager = SimpleNamespace(get_router_address=SimpleNamespace(remote=get_router_address))
    rollout._sglang_base_url = None

    url = await rollout._get_sglang_url("/v1/chat/completions")
    assert url == f"http://{router_host}:8000/v1/chat/completions"
    assert manager.get_router_address(model_name="default") == {"router_ip": "default-router", "router_port": 8000}
