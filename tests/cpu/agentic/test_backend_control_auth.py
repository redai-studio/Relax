# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from __future__ import annotations

import asyncio
import secrets
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sglang.srt.utils import auth

from relax.agentic.pipeline import runtime as runtime_mod


P_URL = "http://prefill.test:8001"
D_URL = "http://decode.test:8002"
WIRE_RID = "req_cpu_synthetic_2:0"


class RouterAndWorkers(httpx.AsyncBaseTransport):
    """Network boundary only; real SGLang auth middleware handles worker
    requests."""

    def __init__(self, p_key, *, d_key=None, registry_mode="roles", block_prefill=False):
        self.key = p_key
        self.mode = registry_mode
        self.block_prefill = block_prefill
        self.calls = []
        self.accepted = []
        self.entered = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.transports = {}
        router = FastAPI()

        @router.get("/workers")
        async def workers():
            if self.mode == "legacy":
                return JSONResponse({}, status_code=404)
            values = [
                {"url": P_URL + "@0", "worker_type": "prefill", "is_healthy": False},
                {"url": P_URL + "@1", "worker_type": "prefill", "is_healthy": False},
                {"url": D_URL + "@0", "worker_type": "decode", "is_healthy": True},
            ]
            if self.mode == "unknown":
                values[0]["worker_type"] = "mystery"
            if self.mode == "conflicting":
                values[1]["worker_type"] = "decode"
            if self.mode == "missing":
                values = values[2:]
            return {"workers": values}

        @router.get("/list_workers")
        async def legacy_workers():
            return {"urls": [P_URL + "@0", P_URL + "@1", D_URL + "@0"]}

        self.transports["router.test"] = httpx.ASGITransport(app=router)
        for host, key in [("prefill.test", p_key), ("decode.test", d_key)]:
            app = FastAPI()

            async def abort(request: Request, worker_host=host):
                payload = await request.json()
                self.accepted.append((worker_host, payload["rid"]))
                if worker_host == "prefill.test" and self.block_prefill:
                    self.entered.set()
                    try:
                        await asyncio.Event().wait()
                    except asyncio.CancelledError:
                        self.cancelled.set()
                        raise
                return {}

            if hasattr(auth, "AUTH_LEVELS"):
                app.post("/abort_request")(abort)
                auth.add_api_key_middleware(app, get_keys=lambda key=key: (None, key))
            else:
                app.post("/abort_request")(auth.auth_level(auth.AuthLevel.ADMIN_OPTIONAL)(abort))
                auth.add_api_key_middleware(app, api_key=None, admin_api_key=key)
            self.transports[host] = httpx.ASGITransport(app=app)

    async def handle_async_request(self, request):
        bearer = request.headers.get("authorization")
        self.calls.append(
            {
                "host": request.url.host,
                "path": request.url.path,
                "has_auth": bearer is not None,
                "matches_prefill_key": bearer == f"Bearer {self.key}" if self.key else False,
            }
        )
        return await self.transports[request.url.host].handle_async_request(request)

    async def aclose(self):
        for transport in self.transports.values():
            await transport.aclose()


def configure_key(monkeypatch, tmp_path, *, value=None):
    key = value or secrets.token_hex(20)
    path = tmp_path / "admin.key"
    path.write_text(key)
    path.chmod(0o600)
    monkeypatch.setenv("RELAX_HICACHE_ADMIN_KEY_FILE", str(path))
    return key


@asynccontextmanager
async def backend(transport, *, initial_targets=()):
    adapter = object.__new__(runtime_mod.SGLangBackendAdapter)
    adapter._args = SimpleNamespace(sglang_router_ip="router.test", sglang_router_port=8000, train_backend="megatron")
    attempt = runtime_mod._BackendAttempt(WIRE_RID, set(initial_targets))
    attempt.send_done.set()
    adapter._requests = {"logical-ir": attempt}
    async with httpx.AsyncClient(transport=transport, timeout=None) as client:
        adapter._managed_http = client
        yield adapter, attempt


async def test_l3_abort_authenticates_only_confirmed_prefill_and_keeps_wire_id(monkeypatch, tmp_path, caplog):
    key = configure_key(monkeypatch, tmp_path)
    transport = RouterAndWorkers(key)
    async with backend(transport) as (adapter, attempt):
        await adapter.abort_request("logical-ir")
        assert adapter._requests == {}
        assert attempt.targets == set()
    assert sorted(transport.accepted) == [("decode.test", WIRE_RID), ("prefill.test", WIRE_RID)]
    controls = [x for x in transport.calls if x["path"] == "/abort_request"]
    assert len(controls) == 2
    assert [x for x in controls if x["has_auth"]] == [
        {"host": "prefill.test", "path": "/abort_request", "has_auth": True, "matches_prefill_key": True}
    ]
    assert all(not x["has_auth"] for x in transport.calls if x["path"] != "/abort_request")
    assert key not in caplog.text


async def test_l3_abort_uses_separate_decode_control_key(monkeypatch, tmp_path, caplog):
    prefill_key = configure_key(monkeypatch, tmp_path)
    decode_key = secrets.token_hex(20)
    transport = RouterAndWorkers(prefill_key, d_key=decode_key)
    async with backend(transport) as (adapter, _):
        adapter._args._rollout_admin_key = decode_key
        await adapter.abort_request("logical-ir")
    assert sorted(transport.accepted) == [("decode.test", WIRE_RID), ("prefill.test", WIRE_RID)]
    assert all(not x["has_auth"] for x in transport.calls if x["path"] != "/abort_request")
    assert prefill_key not in caplog.text and decode_key not in caplog.text


async def test_non_l3_abort_keeps_legacy_url_discovery_without_admin_headers(monkeypatch):
    monkeypatch.delenv("RELAX_HICACHE_ADMIN_KEY_FILE", raising=False)
    transport = RouterAndWorkers(None, registry_mode="legacy")
    async with backend(transport) as (adapter, _):
        await adapter.abort_request("logical-ir")
        assert adapter._requests == {}
    assert sorted(transport.accepted) == [("decode.test", WIRE_RID), ("prefill.test", WIRE_RID)]
    assert all(not x["has_auth"] for x in transport.calls)


@pytest.mark.parametrize("mode", ["unknown", "conflicting", "missing", "legacy"])
async def test_l3_abort_refuses_unproven_worker_roles_before_control(monkeypatch, tmp_path, mode):
    key = configure_key(monkeypatch, tmp_path)
    transport = RouterAndWorkers(key, registry_mode=mode)
    async with backend(transport, initial_targets={P_URL}) as (adapter, attempt):
        expected = httpx.HTTPStatusError if mode == "legacy" else RuntimeError
        with pytest.raises(expected):
            await adapter.abort_request("logical-ir")
        assert adapter._requests["logical-ir"] is attempt
        assert attempt.targets == {P_URL}
    assert transport.accepted == []
    assert not any(x["path"] == "/abort_request" for x in transport.calls)
    assert all(not x["has_auth"] for x in transport.calls)


async def test_l3_abort_preserves_http_401_and_unconfirmed_target(monkeypatch, tmp_path, caplog):
    key = configure_key(monkeypatch, tmp_path)
    transport = RouterAndWorkers(secrets.token_hex(20))
    async with backend(transport, initial_targets={P_URL}) as (adapter, attempt):
        with pytest.raises(httpx.HTTPStatusError) as caught:
            await adapter.abort_request("logical-ir")
        assert caught.value.response.status_code == 401
        assert adapter._requests["logical-ir"] is attempt
        assert attempt.targets == {P_URL}
    assert transport.accepted == []
    assert len([x for x in transport.calls if x["path"] == "/abort_request"]) == 1
    assert key not in caplog.text


async def test_l3_abort_cancellation_reaches_child_request(monkeypatch, tmp_path):
    key = configure_key(monkeypatch, tmp_path)
    transport = RouterAndWorkers(key, block_prefill=True)
    async with backend(transport, initial_targets={P_URL}) as (adapter, attempt):
        task = asyncio.create_task(adapter.abort_request("logical-ir"))
        try:
            await asyncio.wait_for(transport.entered.wait(), timeout=2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert transport.cancelled.is_set()
            assert adapter._requests["logical-ir"] is attempt
            assert attempt.targets == {P_URL}
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
