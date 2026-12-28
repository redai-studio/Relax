# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Verify per-instance router discovery, retry and recovery without a Serve cluster."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import HTTPException


try:
    import relax.components.genrm as genrm_module

    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False


pytestmark = pytest.mark.skipif(not HAS_DEPS, reason="requires ray[serve] + relax deps")


def _route(name, port=8000):
    return genrm_module.GenRMRoute(
        f"http://{name}.example.org:{port}", name, (f"http://head.example.org:{port + 1}",), "test"
    )


def _replica(**routes):
    replica = object.__new__(genrm_module.GenRM.func_or_class)
    replica.genrm_managers = {
        key: SimpleNamespace(get_genrm_route=SimpleNamespace(remote=AsyncMock(return_value=route)))
        for key, route in routes.items()
    }
    replica._routes = {key: genrm_module._RouteCache() for key in routes}
    replica.instance_specs = {key: {"sampling_config": {}} for key in routes}
    replica._encode_text_messages = AsyncMock(return_value=[4, 5])
    return replica


@pytest.mark.asyncio
async def test_text_and_chat_select_the_same_instance_router():
    replica = _replica(quality=_route("quality"), safety=_route("safety"))
    requests = []

    def receive(request):
        requests.append(request)
        return httpx.Response(200, json={"text": request.url.host})

    async with httpx.AsyncClient(transport=httpx.MockTransport(receive)) as replica._http_client:
        messages = [{"role": "user", "content": "evaluate"}]
        assert await replica._call_engine("safety", messages) == "safety.example.org"
        assert await replica._call_engine("quality", messages) == "quality.example.org"
        chat = SimpleNamespace(
            json=AsyncMock(return_value={"route_key": "safety", "messages": messages, "reasoning_effort": 0.5}),
            headers={"X-SMG-Routing-Key": "sample-1"},
        )
        assert await replica.chat_completions(chat) == {"text": "safety.example.org"}

    text, other, completion = requests
    assert text.url.path == other.url.path == "/generate"
    assert json.loads(text.content)["input_ids"] == [4, 5]
    assert text.headers["X-SMG-Routing-Key"] != other.headers["X-SMG-Routing-Key"]
    assert completion.headers["Authorization"] == "Bearer test"
    assert completion.headers["X-SMG-Routing-Key"] == "sample-1"
    assert completion.url.path == "/v1/chat/completions"
    assert json.loads(completion.content) == {"model": "safety", "messages": messages, "reasoning_effort": "0.5"}
    for manager in replica.genrm_managers.values():
        manager.get_genrm_route.remote.assert_awaited_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "override", [{"route_key": "other"}, {"model": "other"}, {"routed_dp_rank": 0}, {"stream": True}]
)
async def test_rejects_invalid_chat_before_dispatch(override):
    replica = _replica(quality=_route("quality"))
    request = SimpleNamespace(json=AsyncMock(return_value={"messages": [], **override}), headers={})
    with pytest.raises(HTTPException) as exc:
        await replica.chat_completions(request)
    assert exc.value.status_code == (422 if "route_key" in override else 400)


@pytest.mark.asyncio
async def test_transport_failure_refreshes_once_even_for_late_failures(monkeypatch):
    monkeypatch.setenv("GENRM_ENGINE_RETRY_ATTEMPTS", "2")
    replica = _replica(quality=_route("quality"))
    discover = replica.genrm_managers["quality"].get_genrm_route.remote
    discover.side_effect = [_route("quality"), _route("quality", 9000)]
    pending, recovered = asyncio.Event(), asyncio.Event()
    old, new = [], []

    async def receive(request):
        if request.url.port == 8000:
            old.append(request)
            if len(old) == 1:
                pending.set()
                await asyncio.wait_for(recovered.wait(), timeout=5)
            raise httpx.ConnectError("retired", request=request)
        new.append(request)
        recovered.set()
        return httpx.Response(200, json={"text": "ok"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(receive)) as replica._http_client:
        first = asyncio.create_task(replica._call_engine(None, []))
        await asyncio.wait_for(pending.wait(), timeout=5)
        assert await replica._call_engine(None, []) == "ok"
        assert await first == "ok"
    assert len(old) == len(new) == 2
    assert {req.url.port for req in new} == {9000}
    assert discover.await_count == 2


@pytest.mark.asyncio
async def test_empty_pool_throttles_discovery_and_recovers(monkeypatch):
    monkeypatch.setenv("GENRM_ENGINE_CACHE_REFRESH_COOLDOWN_S", "5")
    now = 100.0
    monkeypatch.setattr(genrm_module, "time", SimpleNamespace(monotonic=lambda: now))
    replica = _replica(quality=_route("quality"))
    cache = replica._routes["quality"]
    manager = replica.genrm_managers["quality"]
    discover = manager.get_genrm_route.remote
    discover.side_effect = [RuntimeError("no engines"), _route("quality")]

    errors = await asyncio.gather(*(cache.get(manager) for _ in range(50)), return_exceptions=True)
    assert all(isinstance(err, RuntimeError) for err in errors)
    discover.assert_awaited_once_with()
    now += 6
    assert await asyncio.gather(*(cache.get(manager) for _ in range(50))) == [_route("quality")] * 50
    assert discover.await_count == 2


@pytest.mark.asyncio
async def test_retryable_status_reenters_load_balancer_without_rediscovery(monkeypatch):
    monkeypatch.setenv("GENRM_ENGINE_RETRY_ATTEMPTS", "2")
    replica = _replica(quality=_route("quality"))
    keys = []

    def receive(request):
        keys.append(request.headers["X-SMG-Routing-Key"])
        return httpx.Response(503 if len(keys) == 1 else 200, json={"text": "ok"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(receive)) as replica._http_client:
        assert await replica._call_engine(None, []) == "ok"
    assert len(set(keys)) == 2
    replica.genrm_managers["quality"].get_genrm_route.remote.assert_awaited_once_with()


class TestManagerLookup:
    def test_selects_manager_by_route_key(self):
        cls = genrm_module.GenRM.func_or_class
        replica = object.__new__(cls)
        quality_manager = object()
        safety_manager = object()
        replica.genrm_managers = {"quality": quality_manager, "safety": safety_manager}

        assert replica.get_genrm_manager("quality") is quality_manager
        assert replica.get_genrm_manager("safety") is safety_manager

    def test_omitted_route_key_requires_exactly_one_instance(self):
        cls = genrm_module.GenRM.func_or_class
        replica = object.__new__(cls)
        manager = object()
        replica.genrm_managers = {"quality": manager}

        assert replica.get_genrm_manager() is manager

        replica.genrm_managers["safety"] = object()
        with pytest.raises(RuntimeError, match="route_key"):
            replica.get_genrm_manager()
