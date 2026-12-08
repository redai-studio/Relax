# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import importlib.util
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import ray


@pytest.fixture
def genrm_client_class(monkeypatch):
    monkeypatch.delenv("GENRM_USE_RAY_HANDLE", raising=False)
    # Isolate Ray Serve discovery and the training imports pulled in by the utility module.
    monkeypatch.setitem(
        sys.modules, "relax.utils.utils", SimpleNamespace(get_serve_url=lambda route: f"http://head:8000/{route}")
    )
    path = Path(__file__).resolve().parents[3] / "relax/utils/genrm_client.py"
    spec = importlib.util.spec_from_file_location("_genrm_client_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GenRMClient


@pytest.mark.parametrize(
    ("use_local", "explicit_url", "expected"),
    [
        (None, None, "http://head:8000/genrm"),
        ("0", None, "http://head:8000/genrm"),
        ("1", "https://judge.example/genrm/", "https://judge.example/genrm"),
    ],
)
def test_genrm_client_default_and_explicit_urls(monkeypatch, genrm_client_class, use_local, explicit_url, expected):
    if use_local is None:
        monkeypatch.delenv("GENRM_USE_NODE_LOCAL_PROXY", raising=False)
    else:
        monkeypatch.setenv("GENRM_USE_NODE_LOCAL_PROXY", use_local)
    if explicit_url is not None:
        monkeypatch.setenv("GENRM_USE_RAY_HANDLE", "1")
    monkeypatch.setattr(ray, "is_initialized", lambda: False)

    client = genrm_client_class(service_url=explicit_url)

    assert client.service_url == expected


@pytest.mark.parametrize(
    ("local_status", "local_response", "expected", "probed_hosts"),
    [
        ("HEALTHY", "genrm", "http://[2001:db8::2]:8000/genrm", ["2001:db8::2"]),
        (None, "genrm", "http://192.0.2.3:8000/genrm", ["192.0.2.3"]),
        ("DRAINING", "genrm", "http://192.0.2.3:8000/genrm", ["192.0.2.3"]),
        ("HEALTHY", "other", "http://192.0.2.3:8000/genrm", ["2001:db8::2", "192.0.2.3"]),
        ("HEALTHY", None, "http://192.0.2.3:8000/genrm", ["2001:db8::2", "192.0.2.3"]),
        (None, None, None, ["192.0.2.3"]),
    ],
)
def test_genrm_client_selects_reachable_worker_proxy(
    monkeypatch, genrm_client_class, local_status, local_response, expected, probed_hosts
):
    monkeypatch.setenv("GENRM_USE_NODE_LOCAL_PROXY", "1")
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(ray.util, "get_node_ip_address", lambda: "2001:db8::2")
    monkeypatch.setattr(
        ray,
        "nodes",
        lambda: [
            {
                "Alive": True,
                "NodeID": "head",
                "NodeManagerAddress": "192.0.2.1",
                "Resources": {"node:__internal_head__": 1},
            },
            {"Alive": True, "NodeID": "local", "NodeManagerAddress": "2001:db8::2", "Resources": {}},
            {"Alive": True, "NodeID": "peer", "NodeManagerAddress": "192.0.2.3", "Resources": {}},
        ],
    )
    proxies = {"head": "HEALTHY", "peer": "HEALTHY"}
    if local_status is not None:
        proxies["local"] = local_status
    monkeypatch.setitem(ray.__dict__, "serve", SimpleNamespace(status=lambda: SimpleNamespace(proxies=proxies)))
    requested_hosts = []

    def respond(request):
        assert request.method == "GET"
        assert request.url.path == "/genrm/metrics"
        requested_hosts.append(request.url.host)
        if request.url.host == "2001:db8::2":
            if local_response is None:
                raise httpx.ReadTimeout("no response", request=request)
            return httpx.Response(200, json={"service": local_response})
        if request.url.host == "192.0.2.3" and expected is None:
            return httpx.Response(503)
        return httpx.Response(200, json={"service": "genrm"})

    monkeypatch.setattr(httpx, "Client", partial(httpx.Client, transport=httpx.MockTransport(respond)))
    if expected is None:
        with pytest.raises(RuntimeError, match="No healthy non-head Ray Serve proxy"):
            genrm_client_class()
    else:
        assert genrm_client_class().service_url == expected
    assert requested_hosts == probed_hosts


@dataclass
class _GenerateRequest:
    messages: list[dict]
    sampling_params: dict | None = None
    route_key: str | None = None


class _DeploymentResponse:
    def __init__(self):
        self.result = asyncio.get_running_loop().create_future()

    def __await__(self):
        # Cancelling the awaiter leaves the remote response alive until cancel() is called.
        return asyncio.shield(self.result).__await__()

    def cancel(self):
        self.result.cancel()


@pytest.fixture
def ray_transport(monkeypatch, genrm_client_class):
    monkeypatch.setenv("GENRM_USE_RAY_HANDLE", "1")
    monkeypatch.setenv("GENRM_USE_NODE_LOCAL_PROXY", "1")
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setitem(sys.modules, "relax.components.genrm", SimpleNamespace(GenerateRequest=_GenerateRequest))
    calls = []
    lookups = []

    def make(transport):
        class Handle:
            def options(self, *, method_name):
                assert method_name == "generate"
                return self

            def remote(self, request):
                assert isinstance(request, _GenerateRequest)
                calls.append(request)
                return transport()

        def lookup(deployment_name, *, app_name):
            lookups.append((deployment_name, app_name))
            return Handle()

        monkeypatch.setitem(ray.__dict__, "serve", SimpleNamespace(get_deployment_handle=lookup))
        return genrm_client_class(), calls, lookups

    return make


def test_genrm_client_ray_reuses_typed_generate_handle(ray_transport):
    async def check():
        def respond():
            response = _DeploymentResponse()
            response.result.set_result(SimpleNamespace(response="judge result"))
            return response

        client, calls, lookups = ray_transport(respond)
        assert lookups == []
        messages = [{"role": "user", "content": "example"}]
        params = {"temperature": 0.3, "top_p": 1.0, "max_new_tokens": 8192}

        assert await client.generate(messages, params, "quality") == "judge result"
        assert await client.generate(messages) == "judge result"
        assert lookups == [("GenRM", "genrm")]
        assert calls == [_GenerateRequest(messages, params, "quality"), _GenerateRequest(messages)]
        client.close()

    asyncio.run(check())


def test_genrm_client_ray_times_out_cancels_and_retries(monkeypatch, ray_transport):
    monkeypatch.setenv("GENRM_RAY_REQUEST_TIMEOUT_S", "0.01")
    monkeypatch.setenv("GENRM_RAY_MAX_CONCURRENCY", "1")

    async def check():
        replies = []

        def respond():
            response = _DeploymentResponse()
            replies.append(response)
            if len(replies) >= 2:
                response.result.set_result(SimpleNamespace(response="retry result"))
            return response

        client, calls, lookups = ray_transport(respond)
        assert await asyncio.wait_for(client.generate([]), timeout=3) == "retry result"
        assert replies[0].result.cancelled()
        assert len(calls) == 2
        assert len(lookups) == 1

    asyncio.run(check())


def test_genrm_client_ray_releases_slot_on_caller_cancellation(monkeypatch, ray_transport):
    monkeypatch.setenv("GENRM_RAY_MAX_CONCURRENCY", "1")

    async def check():
        first_sent = asyncio.Event()
        replies = []

        def respond():
            response = _DeploymentResponse()
            replies.append(response)
            if len(replies) == 1:
                first_sent.set()
            else:
                response.result.set_result(SimpleNamespace(response="other request"))
            return response

        client, calls, _ = ray_transport(respond)
        first = asyncio.create_task(client.generate([]))
        await asyncio.wait_for(first_sent.wait(), timeout=1)
        second = asyncio.create_task(client.generate([]))
        await asyncio.sleep(0)
        assert len(calls) == 1

        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert replies[0].result.cancelled()
        assert await asyncio.wait_for(second, timeout=1) == "other request"
        assert len(calls) == 2

    asyncio.run(check())
