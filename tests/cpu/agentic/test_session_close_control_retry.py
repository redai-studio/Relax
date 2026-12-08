# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Actual adapter + HTTP helper, with only the network transport controlled."""

import asyncio
from argparse import Namespace
from collections import Counter

import httpx
import pytest


SID = "agentic_session_shard_11.session-control-test"
SECRET = "NEVER_LOG_RESPONSE_BODY_TOKEN"


@pytest.fixture
def runtime(monkeypatch):
    import relax.agentic.pipeline.runtime as module

    lines = []

    class Logger:
        def info(self, message, *args, **kwargs):
            lines.append(message % args if args else str(message))

        warning = info

    monkeypatch.setattr(module, "logger", Logger())
    import relax.utils.http_utils as http_utils

    monkeypatch.setattr(http_utils, "logger", Logger())
    return module, lines


def make_backend(module, client, targets=None):
    backend = module.SGLangBackendAdapter.__new__(module.SGLangBackendAdapter)
    backend._session_lifecycle = True
    backend._session_endpoints = {} if targets is None else {SID: set(targets)}
    backend._session_route_seals = set()
    backend._managed_http = client
    backend._args = Namespace(sglang_router_ip="router", sglang_router_port=80)
    backend._requests = {"keep": object()}
    return backend


def test_all_success_deduplicates_workers_and_preserves_body_semantics(runtime):
    module, lines = runtime

    async def run():
        calls = Counter()

        async def transport(request):
            calls[(request.method, request.url.host)] += 1
            if request.method == "GET":
                return httpx.Response(
                    200,
                    json={"workers": [{"url": f"http://{host}:8000@{dp}"} for host in ("a", "b") for dp in (0, 1)]},
                )
            if request.url.host == "a":
                return httpx.Response(200, json={"success": False, "body": SECRET})
            return httpx.Response(200, content=b"")

        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            backend = make_backend(module, client)
            assert await backend.close_session(SID, timeout_s=0.1) is True
            assert calls == {("GET", "router"): 1, ("POST", "a"): 1, ("POST", "b"): 1}
            assert SID not in backend._session_endpoints
            assert list(backend._requests) == ["keep"]
            assert await backend.close_session(SID, timeout_s=0.1) is True
            assert calls == {("GET", "router"): 2, ("POST", "a"): 2, ("POST", "b"): 2}

    asyncio.run(run())
    assert SECRET not in "\n".join(lines)


def test_partial_ack_survives_timeout_and_only_pending_target_retries(runtime):
    module, lines = runtime

    async def run():
        calls = Counter()
        cancelled = []
        never = asyncio.Event()

        async def transport(request):
            host = request.url.host
            calls[host] += 1
            if host == "b" and calls[host] == 1:
                try:
                    await never.wait()
                finally:
                    cancelled.append(host)
            if host == "c" and calls[host] == 1:
                return httpx.Response(503, json={"error": SECRET})
            return httpx.Response(200, json={"body": SECRET})

        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            backend = make_backend(module, client, ["http://a:8000", "http://b:8000", "http://c:8000"])
            assert await backend.close_session(SID, timeout_s=0.03) is True
            assert calls == {"a": 1, "b": 2, "c": 2}
            assert cancelled == ["b"]
            assert SID not in backend._session_endpoints

    asyncio.run(run())
    text = "\n".join(lines)
    assert "http_success" in text and "TimeoutError" in text and "recovered" in text
    assert "'http_status': 503" in text
    assert SECRET not in text


def test_all_http_failures_are_bounded_and_safe(runtime):
    module, lines = runtime

    async def run():
        calls = Counter()

        async def transport(request):
            calls[request.url.host] += 1
            return httpx.Response(503, json={"error": SECRET})

        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            backend = make_backend(module, client, ["http://a:8000", "http://b:8000"])
            assert await backend.close_session(SID, timeout_s=0.1) is False
            assert calls == {"a": 3, "b": 3}
            assert backend._session_endpoints[SID] == {"http://a:8000", "http://b:8000"}
            assert list(backend._requests) == ["keep"]

    asyncio.run(run())
    text = "\n".join(lines)
    assert "'http_status': 503" in text and "HTTPStatusError" in text and "attempt=3/3" in text
    assert SECRET not in text


def test_failed_close_retains_original_targets_for_later_retry(runtime):
    module, _ = runtime

    async def run():
        calls = Counter()
        recovered = False

        async def transport(request):
            assert request.method == "POST", "A retry must retain the original failed endpoint"
            calls[request.url.host] += 1
            status = 503 if request.url.host == "b" and not recovered else 200
            return httpx.Response(status)

        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            backend = make_backend(module, client, ["http://a:8000", "http://b:8000"])
            assert await backend.close_session(SID, timeout_s=0.1) is False
            assert backend._session_endpoints.get(SID) == {"http://b:8000"}
            recovered = True
            assert await backend.close_session(SID, timeout_s=0.1) is True
            assert calls == {"a": 1, "b": 4}
            assert SID not in backend._session_endpoints

    asyncio.run(run())


def test_external_cancellation_awaits_all_children_without_retry(runtime):
    module, lines = runtime

    async def run():
        started = asyncio.Event()
        active, finished, calls = set(), set(), Counter()
        never = asyncio.Event()

        async def transport(request):
            host = request.url.host
            active.add(host)
            calls[host] += 1
            if len(active) == 2:
                started.set()
            try:
                await never.wait()
            finally:
                await asyncio.sleep(0)
                active.remove(host)
                finished.add(host)

        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            backend = make_backend(module, client, ["http://a:8000", "http://b:8000"])
            task = asyncio.create_task(backend.close_session(SID, timeout_s=10))
            await asyncio.wait_for(started.wait(), timeout=1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not active and finished == {"a", "b"}
            assert calls == {"a": 1, "b": 1}
            assert backend._session_endpoints[SID] == {"http://a:8000", "http://b:8000"}

    asyncio.run(run())


def test_discovery_failure_retries_without_changing_public_result(runtime):
    module, lines = runtime

    async def run():
        calls = Counter()

        async def transport(request):
            calls[request.url.path] += 1
            if request.url.path == "/workers":
                if calls[request.url.path] == 1:
                    return httpx.Response(404, json={"error": SECRET})
                return httpx.Response(200, json={"workers": [{"url": "http://a:8000@0"}]})
            if request.url.path == "/list_workers":
                return httpx.Response(404, json={"error": SECRET})
            return httpx.Response(200)

        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            backend = make_backend(module, client)
            assert await backend.close_session(SID, timeout_s=0.1) is True
            assert calls == {"/workers": 2, "/list_workers": 1, "/close_session": 1}

    asyncio.run(run())
    text = "\n".join(lines)
    assert "stage=discovery" in text and "HTTPStatusError" in text
    assert SECRET not in text


def test_discovery_deadline_and_empty_targets_stay_false(runtime):
    module, lines = runtime

    async def run():
        for empty in (False, True):
            calls = []
            finished = []

            async def transport(request):
                calls.append(request.url.path)
                if empty:
                    return httpx.Response(200, json={"workers": []})
                try:
                    await asyncio.Event().wait()
                finally:
                    finished.append(request.url.path)

            async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
                backend = make_backend(module, client)
                assert await backend.close_session(SID, timeout_s=0.01) is False
                assert calls == ["/workers"] * 3
                if not empty:
                    assert finished == calls
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: pytest.fail("unexpected HTTP"))
        ) as client:
            backend = make_backend(module, client, ["http://a:8000"])
            backend._session_lifecycle = False
            assert await backend.close_session(SID, timeout_s=0.01) is True
            assert SID not in backend._session_endpoints

    asyncio.run(run())
    text = "\n".join(lines)
    assert "stage=discovery" in text and "TimeoutError" in text and "RuntimeError" in text


@pytest.mark.parametrize("seal_status", [202, 503, 200])
def test_session_route_seal_is_required_but_does_not_block_worker_cleanup(runtime, seal_status):
    module, lines = runtime

    async def run():
        calls = Counter()
        order = []

        async def transport(request):
            calls[request.url.path] += 1
            order.append(request.url.path)
            if request.url.path == "/session_routes/close":
                return httpx.Response(
                    seal_status,
                    json={"sealed": seal_status == 202, "binding_released": False, "cleanup_unconfirmed": 1},
                )
            return httpx.Response(200)

        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            backend = make_backend(module, client, ["http://a:8000"])
            backend._args.router_decode_policy = "session_least_load"
            assert await backend.close_session(SID, timeout_s=0.1) is (seal_status == 202)
            assert order[0] == "/session_routes/close"
            assert calls["/session_routes/close"] == (1 if seal_status == 202 else 3)
            assert calls["/close_session"] == 1

    asyncio.run(run())


def test_session_route_seal_runs_even_when_discovery_fails(runtime):
    module, _ = runtime

    async def run():
        calls = Counter()

        async def transport(request):
            calls[request.url.path] += 1
            if request.url.path == "/session_routes/close":
                return httpx.Response(200, json={"sealed": True})
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            backend = make_backend(module, client)
            backend._args.router_decode_policy = "session_least_load"
            assert await backend.close_session(SID, timeout_s=0.1) is False
            assert calls["/session_routes/close"] == 1
            assert calls["/workers"] == calls["/list_workers"] == 3

    asyncio.run(run())


def test_cancel_waits_for_pending_seal_and_worker_controls(runtime):
    module, _ = runtime

    async def run():
        entered = asyncio.Event()
        active = set()
        finished = set()

        async def transport(request):
            path = request.url.path
            active.add(path)
            if len(active) == 2:
                entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                active.remove(path)
                finished.add(path)

        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            backend = make_backend(module, client, ["http://a:8000"])
            backend._args.router_decode_policy = "session_least_load"
            task = asyncio.create_task(backend.close_session(SID, timeout_s=3))
            await asyncio.wait_for(entered.wait(), timeout=1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not active
            assert finished == {"/session_routes/close", "/close_session"}

    asyncio.run(run())


def test_session_policy_requires_lifecycle_before_loading_resources(runtime, monkeypatch):
    module, _ = runtime

    def forbidden_resources(_args):
        raise AssertionError("invalid session policy configuration must fail before resource loading")

    monkeypatch.setattr(module, "load_agentic_compiler_resources", forbidden_resources)
    args = Namespace(agentic_session_lifecycle=False, router_decode_policy="session_least_load")
    with pytest.raises(ValueError, match="agentic_session_lifecycle"):
        module.SGLangBackendAdapter(args)


@pytest.mark.parametrize("failed_control", ["seal", "worker"])
def test_cross_call_retry_preserves_independent_control_acks(runtime, failed_control):
    module, _ = runtime

    async def run():
        calls = Counter()
        recovered = False

        async def transport(request):
            control = "seal" if request.url.path == "/session_routes/close" else "worker"
            assert request.method == "POST", "acknowledged workers must not be rediscovered"
            calls[control] += 1
            if control == failed_control and not recovered:
                return httpx.Response(503)
            return httpx.Response(202, json={"sealed": True}) if control == "seal" else httpx.Response(200)

        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            backend = make_backend(module, client, ["http://a:8000"])
            backend._args.router_decode_policy = "session_least_load"
            assert not await backend.close_session(SID, timeout_s=0.1)
            recovered = True
            assert await backend.close_session(SID, timeout_s=0.1)
            assert calls[failed_control] == 4
            assert calls["worker" if failed_control == "seal" else "seal"] == 1

    asyncio.run(run())


@pytest.mark.parametrize("session_policy", [False, True])
def test_cancel_after_all_acks_preserves_empty_pending_set_for_retry(runtime, session_policy):
    module, _ = runtime

    async def run():
        calls = Counter()
        owner = None
        cancel_once = True
        expected = 2 if session_policy else 1

        async def transport(request):
            nonlocal cancel_once
            assert request.method == "POST", "acknowledged targets must not be rediscovered"
            calls[request.url.path] += 1
            # Cancel the awaiting owner on the next loop turn, after the final
            # child has recorded its successful HTTP ACK.
            if cancel_once and sum(calls.values()) == expected:
                cancel_once = False
                asyncio.get_running_loop().call_soon(owner.cancel)
            return httpx.Response(202, json={"sealed": True})

        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            backend = make_backend(module, client, ["http://a:8000"])
            if session_policy:
                backend._args.router_decode_policy = "session_least_load"
            owner = asyncio.create_task(backend.close_session(SID, timeout_s=1))
            with pytest.raises(asyncio.CancelledError):
                await owner
            assert backend._session_endpoints[SID] == set()
            before = calls.copy()
            assert await backend.close_session(SID, timeout_s=1)
            assert calls == before
            assert SID not in backend._session_endpoints

    asyncio.run(run())
