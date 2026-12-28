# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise the GenRM HTTP adapters with controlled router and engine peers."""

import secrets

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from relax.backends.sglang.genrm_router import create_gateway, create_relay


pytestmark = pytest.mark.asyncio
CHAT = "/v1/chat/completions"
MODEL = "test-judge"
REQUEST = {"model": MODEL, "messages": [{"role": "user", "content": "score this"}]}


async def test_chat_preserves_image_and_effort_and_delivers_only_the_assigned_rank():
    client_key, router_key, engine_key = (secrets.token_hex() for _ in range(3))
    seen = []
    completion = {"model": MODEL, "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

    async def engine(request):
        seen.append((request.headers, await request.json()))
        return web.json_response(completion)

    backend = web.Application()
    backend.router.add_post(CHAT, engine)
    async with TestServer(backend) as server:
        relay = create_relay(str(server.make_url("/")), dp_size=2, api_key=router_key, engine_key=engine_key)
        async with TestClient(TestServer(relay)) as worker:
            received = []

            async def native(request):
                # Capture the gateway wire request and supply a fixed router assignment.
                data = await request.json()
                received.append((request.headers, data))
                async with worker.post(
                    CHAT, json={**data, "data_parallel_rank": 1}, headers={"Authorization": f"Bearer {router_key}"}
                ) as response:
                    return web.Response(body=await response.read(), status=response.status)

            router = web.Application()
            router.router.add_post(CHAT, native)
            async with TestServer(router) as upstream:
                gateway = create_gateway(
                    str(upstream.make_url("/")),
                    worker_urls=[str(worker.make_url("/"))],
                    dp_size=2,
                    model=MODEL,
                    api_key=client_key,
                    router_key=router_key,
                )
                async with TestClient(TestServer(gateway)) as client:
                    image = {"type": "image_url", "image_url": {"url": "https://example.org/test.png"}}
                    payload = {
                        "model": MODEL,
                        "messages": [{"role": "user", "content": [image]}],
                        "reasoning_effort": 0.25,
                        "max_completion_tokens": 500,
                    }
                    headers = {"api-key": client_key, "X-Data-Parallel-Rank": "0", "X-SMG-Routing-Key": "rubric"}
                    response = await client.post(CHAT, json=payload, headers=headers)
                    assert response.status == 200 and await response.json() == completion

    [(to_router, encoded)] = received
    assert encoded == {**payload, "reasoning_effort": "0.25"}
    assert to_router["Authorization"] == f"Bearer {router_key}"
    assert to_router["X-SMG-Routing-Key"] == "rubric"
    assert "X-Data-Parallel-Rank" not in to_router and "api-key" not in to_router
    [(to_engine, decoded)] = seen
    assert decoded == payload
    assert to_engine["Authorization"] == f"Bearer {engine_key}"
    assert to_engine["X-Data-Parallel-Rank"] == "1"
    assert "X-SMG-Routing-Key" not in to_engine and "api-key" not in to_engine


async def test_relay_filters_discovery_and_rejects_invalid_rank_before_forwarding():
    key = secrets.token_hex()
    forwarded = []

    async def discover(request):
        return web.json_response({"dp_size": 1, "attn_dp_size": 2, "served_model_name": MODEL, "api_key": key})

    async def engine(request):
        forwarded.append(request.headers["X-Data-Parallel-Rank"])
        return web.json_response({"model": "different"})

    backend = web.Application()
    backend.router.add_get("/server_info", discover)
    backend.router.add_post(CHAT, engine)
    async with TestServer(backend) as server:
        relay = create_relay(str(server.make_url("/")), dp_size=2, api_key=key)
        async with TestClient(TestServer(relay)) as client:
            assert (await client.get("/server_info")).status == 403
            headers = {"Authorization": f"Bearer {key}"}
            response = await client.get("/server_info", headers=headers)
            assert await response.json() == {"dp_size": 1, "attn_dp_size": 2, "served_model_name": MODEL}
            for fields in (
                {},
                {"data_parallel_rank": True},
                {"routed_dp_rank": 2},
                {"data_parallel_rank": 0, "routed_dp_rank": 1},
            ):
                assert (await client.post(CHAT, json={**REQUEST, **fields}, headers=headers)).status == 400
            valid = {**REQUEST, "routed_dp_rank": 0}
            assert (await client.post(CHAT, json=valid)).status == 403
            assert (await client.post(CHAT, json=valid, headers=headers)).status == 502
    assert forwarded == ["0"]


async def test_gateway_requires_complete_registry_and_only_groups_opted_in_requests():
    key = secrets.token_hex()
    url = "http://worker.example.org:9999"
    pool = [{"url": f"{url}@{rank}", "model_id": MODEL, "is_healthy": True} for rank in range(2)]
    keys = []

    async def workers(request):
        return web.json_response({"workers": pool})

    async def reject(request):
        keys.append(request.headers["X-SMG-Routing-Key"])
        return web.json_response({"error": "busy"}, status=429)

    router = web.Application()
    router.router.add_get("/workers", workers)
    router.router.add_post(CHAT, reject)
    async with TestServer(router) as server:
        gateway = create_gateway(
            str(server.make_url("/")),
            worker_urls=[url],
            model=MODEL,
            dp_size=2,
            api_key=key,
            router_key=secrets.token_hex(),
            prefix_chars=5,
            prefix_limit=100,
        )
        async with TestClient(TestServer(gateway)) as client:
            assert (await client.get("/health")).status == 200
            pool[0]["is_healthy"] = False
            assert (await client.get("/health")).status == 503
            pool[0].update(is_healthy=True, model_id="other")
            assert (await client.get("/health")).status == 503
            pool[0].update(model_id=MODEL, url=pool[1]["url"])
            assert (await client.get("/health")).status == 503
            headers = {"api-key": key}
            for fields in ({"stream": True}, {"routed_dp_rank": 1}, {"model": "other"}):
                assert (await client.post(CHAT, json={**REQUEST, **fields}, headers=headers)).status == 400
            for limit, suffix in [(100, "a"), (100, "b"), (10, "a"), (10, "a")]:
                data = {
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "score " + suffix}],
                    "max_completion_tokens": limit,
                }
                response = await client.post(CHAT, json=data, headers=headers)
                assert response.status == 429 and await response.json() == {"error": "busy"}
    assert len(keys) == 4
    assert keys[0] == keys[1] and "score" not in keys[0]
    assert keys[2] != keys[3]
