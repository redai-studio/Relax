# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI

from relax.components.base import Base
from relax.components.genrm import GenerateRequest, GenRM
from relax.components.rollout_judge_backend import RolloutJudgeBackend
from relax.utils.genrm_client import GenRMClient


@pytest.mark.asyncio
@pytest.mark.parametrize("elastic", [False, True])
async def test_genrm_generate_forwards_image_messages_to_judge(elastic):
    messages = [
        {"role": "system", "content": "Judge the comparison."},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "https://example.org/before.png"}},
                {"type": "text", "text": "Compare with the next image."},
                {"type": "image_url", "image_url": {"url": "https://example.org/after.png"}},
            ],
        },
    ]
    replica = object.__new__(GenRM.func_or_class)
    replica._elastic = elastic
    if elastic:
        manager = SimpleNamespace(
            admit_genrm_request=SimpleNamespace(remote=AsyncMock(return_value=("judge.example.org", 80))),
            finish_genrm_request=SimpleNamespace(remote=AsyncMock(return_value=False)),
        )
        replica.genrm_managers = {"vision": manager}
    else:
        replica._pick_engine = lambda key: (key, 0, "judge.example.org", 80)
    replica.instance_specs = {
        "vision": {
            "sampling_config": {"max_response_len": 128, "chat_template_kwargs": {"enable_thinking": False}},
        },
    }
    replica.tokenizers = {"vision": Mock(apply_chat_template=Mock(return_value=[1]))}
    requests = []

    def engine(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "PASS"}, "finish_reason": "stop"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(engine)) as replica._http_client:
        result = await replica.generate(
            GenerateRequest(messages=messages, sampling_params={"max_new_tokens": 17}, route_key="vision")
        )

    (sent,) = requests
    assert sent.url.path == "/v1/chat/completions"
    payload = json.loads(sent.content)
    assert payload["messages"] == messages
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload.get("max_completion_tokens", payload.get("max_tokens")) == 17
    assert result.response == "PASS"
    if elastic:
        assert sent.headers["x-relax-genrm-rid"] == payload["rid"]
        manager.admit_genrm_request.remote.assert_awaited_once_with(payload["rid"])
        manager.finish_genrm_request.remote.assert_awaited_once_with(payload["rid"], False)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 422])
async def test_invalid_image_reaches_client_without_retry(status: int):
    replica = object.__new__(GenRM.func_or_class)
    Base.__init__(replica)
    replica._pick_engine = lambda key: (key, 0, "judge.example.org", 80)
    replica.instance_specs = {"vision": {"sampling_config": {}}}
    app = FastAPI()
    app.post("/generate")(replica.generate)

    engine = Mock(return_value=httpx.Response(status, json={"error": {"message": "Missing image URL"}}))
    client = object.__new__(GenRMClient)
    client.service_url = "http://genrm.example.org"
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(engine)) as replica._http_client,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False)) as client._async_client,
    ):
        with pytest.raises(httpx.HTTPStatusError) as error:
            await client.generate(messages, route_key="vision")

    assert (error.value.response.status_code, engine.call_count) == (status, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_key", "status"),
    [(None, 200), ("__default__", 200), ("quality", 422), ("safety", 422)],
)
async def test_rollout_genrm_generate_accepts_only_the_default_route(route_key: str | None, status: int):
    replica = object.__new__(GenRM.func_or_class)
    Base.__init__(replica)
    backend = Mock(spec=RolloutJudgeBackend)
    replica.rollout_backend = backend
    messages = [{"role": "user", "content": "Score this response."}]
    backend.generation_payload.return_value = {"messages": messages}
    backend.chat.return_value = {
        "choices": [{"message": {"content": "PASS"}}],
        "relax_judge_weight_version": "7",
        "relax_judge_weight_epoch": 2,
    }
    app = FastAPI()
    app.post("/generate")(replica.generate)
    body = {"messages": messages}
    if route_key is not None:
        body["route_key"] = route_key

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://genrm.test") as client:
        response = await client.post("/generate", json=body)

    assert response.status_code == status
    if status == 422:
        assert "route_key" in response.json()["detail"]
        backend.generation_payload.assert_not_called()
        backend.chat.assert_not_awaited()
    else:
        backend.chat.assert_awaited_once_with({"messages": messages})
        assert response.json() == {"response": "PASS", "weight_version": "7", "weight_epoch": 2}
