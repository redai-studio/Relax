# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import importlib.util
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import ray
from fastapi import HTTPException
from ray.exceptions import RayError, RaySystemError, RayTaskError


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


def test_genrm_client_prefers_explicit_url_over_ray_handle(monkeypatch, genrm_client_class):
    monkeypatch.setenv("GENRM_USE_RAY_HANDLE", "1")
    client = genrm_client_class(service_url="https://judge.example/genrm/")
    assert client.service_url == "https://judge.example/genrm"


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


@pytest.mark.parametrize("transport_error", [False, True], ids=["timeout", "ray_error"])
def test_genrm_client_ray_retries_transient_failure(monkeypatch, ray_transport, transport_error):
    monkeypatch.setenv("GENRM_RAY_REQUEST_TIMEOUT_S", "0.01")
    monkeypatch.setenv("GENRM_RAY_MAX_CONCURRENCY", "1")

    async def check():
        replies = []

        def respond():
            response = _DeploymentResponse()
            replies.append(response)
            if len(replies) >= 2:
                response.result.set_result(SimpleNamespace(response="retry result"))
            elif transport_error:
                response.result.set_exception(RaySystemError("disconnected"))
            return response

        client, calls, lookups = ray_transport(respond)
        assert await asyncio.wait_for(client.generate([]), timeout=3) == "retry result"
        assert replies[0].result.cancelled() == (not transport_error)
        assert len(calls) == 2
        assert len(lookups) == 1

    asyncio.run(check())


def test_genrm_client_ray_rejects_remote_4xx_without_retry(ray_transport):
    async def check():
        private_detail = "private request detail"

        def respond():
            response = _DeploymentResponse()
            error = RayTaskError(
                "generate", private_detail, HTTPException(422, detail=private_detail), ip="test-worker"
            )
            response.result.set_exception(RayError.from_bytes(error.to_bytes()).as_instanceof_cause())
            return response

        client, calls, _ = ray_transport(respond)
        with pytest.raises(HTTPException) as error:
            await client.generate([])

        assert error.value.status_code == 422
        assert private_detail not in "".join(traceback.format_exception(error.value))
        assert len(calls) == 1

    asyncio.run(check())


@pytest.mark.parametrize("cleanup_fails", [False, True], ids=["cancel_succeeds", "cancel_disconnects"])
def test_genrm_client_ray_releases_slot_on_caller_cancellation(monkeypatch, ray_transport, cleanup_fails):
    monkeypatch.setenv("GENRM_RAY_MAX_CONCURRENCY", "1")

    async def check():
        first_sent = asyncio.Event()
        replies = []

        def respond():
            response = _DeploymentResponse()
            replies.append(response)
            if len(replies) == 1:
                if cleanup_fails:
                    response.cancel = Mock(side_effect=RaySystemError("disconnected"))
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
        assert first.cancelled()
        if cleanup_fails:
            replies[0].cancel.assert_called_once_with()
        else:
            assert replies[0].result.cancelled()
        assert await asyncio.wait_for(second, timeout=1) == "other request"
        assert len(calls) == 2

    asyncio.run(check())
