# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from ray.exceptions import RayError, RayTaskError

from relax.components.base import Base
from relax.components.genrm import GenerateRequest, GenRM
from relax.utils.genrm_client import GenRMClient


@pytest.mark.asyncio
async def test_genrm_generate_forwards_image_messages_to_judge():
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
        return httpx.Response(200, json={"choices": [{"message": {"content": "PASS"}}]})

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
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]
    with GenRMClient(service_url="http://genrm.example.org") as client:
        async with (
            client._async_client,
            httpx.AsyncClient(transport=httpx.MockTransport(engine)) as replica._http_client,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, raise_app_exceptions=False)
            ) as client._async_client,
        ):
            with pytest.raises(httpx.HTTPStatusError) as error:
                await client.generate(messages, route_key="vision")

    assert (error.value.response.status_code, engine.call_count) == (status, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("unsupported_sampling", [False, True], ids=["engine_rejection", "sampling_rejection"])
async def test_genrm_generate_rejection_survives_ray_serialization(unsupported_sampling: bool):
    replica = object.__new__(GenRM.func_or_class)
    Base.__init__(replica)
    replica._pick_engine = lambda key: (key, 0, "judge.example.org", 80)
    replica.instance_specs = {"vision": {"sampling_config": {}}}
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]
    request = GenerateRequest(
        messages=messages,
        sampling_params={"unsupported": True} if unsupported_sampling else None,
        route_key="vision",
    )
    engine = Mock(return_value=httpx.Response(400, json={"error": {"message": "Missing image URL"}}))

    async with httpx.AsyncClient(transport=httpx.MockTransport(engine)) as replica._http_client:
        with pytest.raises(HTTPException) as rejected:
            await replica.generate(request)

    # Exercise Ray's actual exception wire format, including the exception constructor on decode.
    remote_error = RayTaskError("GenRM.generate", "", rejected.value, ip="test-worker")
    restored = RayError.from_bytes(remote_error.to_bytes())
    assert isinstance(restored, RayTaskError)
    assert isinstance(restored.cause, HTTPException)
    assert restored.cause.status_code == (422 if unsupported_sampling else 400)
    assert engine.call_count == (0 if unsupported_sampling else 1)
