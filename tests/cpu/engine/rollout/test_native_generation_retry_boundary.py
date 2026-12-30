# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Native generation recovery boundaries for pre- and post-dispatch
failures."""

import asyncio
import json
from argparse import Namespace
from contextlib import asynccontextmanager
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from relax.distributed.replay_manager.backend.sglang import post_generation_request
from relax.utils import http_utils


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["http", "body"])
async def test_anonymous_generation_never_masks_uncertain_dispatch_with_a_resend(failure):
    sent = []

    async def transport(request):
        sent.append(request)
        if len(sent) == 1:
            if failure == "body":
                raise httpx.ReadError("response lost after dispatch", request=request)
            return httpx.Response(502, headers={"x-sglang-pd-cleanup": "unconfirmed"}, json={"error": "decode failed"})
        return httpx.Response(200, json={"meta_info": {}, "text": "another generation"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        with pytest.raises(httpx.ReadError if failure == "body" else httpx.HTTPStatusError):
            await post_generation_request(
                None,
                partial(http_utils.post, client=client),
                "http://router/generate",
                {"input_ids": [1]},
                headers=None,
                fail_fast_no_workers=False,
            )
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_native_generation_retains_recovery_after_explicit_predispatch_no_workers(monkeypatch):
    from relax.engine.rollout.sglang_rollout import _post_generation

    sent = []

    async def transport(request):
        sent.append(request)
        if len(sent) == 1:
            return httpx.Response(503, json={"error": {"code": "no_available_workers"}})
        return httpx.Response(200, json={"meta_info": {}, "text": "one generation"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        monkeypatch.setattr(http_utils, "_http_client", client)
        monkeypatch.setattr(http_utils, "_distributed_post_enabled", False)
        result = await _post_generation(
            Namespace(fully_async=True, router_cb_timeout_duration_secs=0),
            SimpleNamespace(abort_event=asyncio.Event()),
            "http://router/generate",
            {"input_ids": [1]},
            None,
            False,
        )
    assert result["text"] == "one generation" and len(sent) == 2


@asynccontextmanager
async def _mock_router(monkeypatch, transport):
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(transport)))
    async with httpx.AsyncClient() as client:
        monkeypatch.setattr(http_utils, "_http_client", client)
        monkeypatch.setattr(http_utils, "_distributed_post_enabled", False)
        yield


_UPSTREAM_ERROR = {"error": {"code": "call_upstream_request_error"}}


def _replay_request(monkeypatch):
    from relax.distributed.replay_manager.config import ReplayConfig
    from relax.distributed.replay_manager.core import ReplayInventory, ReplayManager
    from relax.distributed.replay_manager.storage import TQReplayStorage
    from relax.engine.rollout import sglang_rollout as rollout

    config = ReplayConfig(delivery="reference", run_id="a")
    inventory = ReplayInventory(config, lambda _: None)
    store = TQReplayStorage(config, inventory=inventory)
    manager = ReplayManager(config=config, store_factory=lambda: store)
    monkeypatch.setattr(rollout, "replay_data_manager", manager)
    return manager.register_producer({"moe"}).request_options(), inventory


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "network_error,replay,evaluation",
    [
        (None, False, False),
        (None, True, False),
        (None, False, True),
        (httpx.ReadError, False, False),
        (httpx.RemoteProtocolError, False, False),
    ],
)
async def test_resample_cancels_wire_rid_before_opening_new_attempt(monkeypatch, network_error, replay, evaluation):
    from relax.engine.rollout import sglang_rollout as rollout

    state = SimpleNamespace(abort_event=asyncio.Event())
    if evaluation:
        state.abort_event.set()  # A training abort must not cancel evaluation.
    payload = {"input_ids": [1], "sampling_params": {"temperature": 0.8}}
    if replay:
        options, _ = _replay_request(monkeypatch)
        payload.update(options)

    sent, aborted = [], []

    async def transport(request):
        if request.url.path == "/workers":
            assert "authorization" not in request.headers
            return httpx.Response(
                200,
                json={
                    "workers": [
                        {"url": "http://a:80@0"},
                        {"url": "http://a:80@1"},
                        {"url": "http://b:80", "healthy": False},
                    ]
                },
            )
        data = json.loads(request.content)
        if request.url.path == "/abort_request":
            assert request.headers["authorization"] == "Bearer test"
            assert data == {"rid": sent[-1]["rid"]}
            aborted.append(request.url.host)
            return httpx.Response(200)
        assert request.url.path == "/generate"
        sent.append(data)
        if replay and len(sent) == 1:
            return httpx.Response(503, json={"error": {"code": "no_available_workers"}})
        if len(sent) == 1 + int(replay):
            if network_error is not None:
                raise network_error("response lost after dispatch", request=request)
            return httpx.Response(500, json=_UPSTREAM_ERROR)
        assert sorted(aborted) == ["a", "b"]
        return httpx.Response(200, json={"meta_info": {}, "text": "success"})

    async with _mock_router(monkeypatch, transport):
        args = Namespace(
            fully_async=replay,
            prefill_num_servers=None,
            router_cb_timeout_duration_secs=0,
            sglang_admin_api_key="test",
        )
        result = await rollout._post_generation(args, state, "http://router/generate", payload, None, evaluation)
    assert result["text"] == "success"
    assert len(sent) == len({data["rid"] for data in sent}) == 2 + int(replay)
    if replay:
        assert sent[0]["rid"] == payload["rid"]
        assert all(data["rid"].startswith("relax-r3-attempt-") for data in sent)
    assert all(data == {**payload, "rid": data["rid"]} for data in sent)


@pytest.mark.asyncio
async def test_resample_preserves_upstream_error_when_replay_cleanup_fails(monkeypatch):
    from relax.engine.rollout import sglang_rollout as rollout

    payload, inventory = _replay_request(monkeypatch)
    close = Mock(side_effect=OSError("Replay registry unavailable"))
    monkeypatch.setattr(inventory, "finish_response_attempt", close)
    requests = []
    upstream = httpx.Response(500, json=_UPSTREAM_ERROR)

    async def transport(request):
        requests.append(request.url.path)
        return upstream

    async with _mock_router(monkeypatch, transport):
        with pytest.raises(httpx.HTTPStatusError) as exc:
            await rollout._post_generation(
                Namespace(fully_async=False), None, "http://router/generate", payload, None, False
            )
    close.assert_called_with(payload["rid"])
    assert exc.value.response is upstream
    assert requests == ["/generate"]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["disabled", "pd", "other-500", "missing-ack", "cancelled", "exhausted"])
async def test_resample_fails_closed(monkeypatch, case):
    from relax.engine.rollout import sglang_rollout as rollout

    state = SimpleNamespace(abort_event=asyncio.Event())
    args = Namespace(
        fully_async=False,
        prefill_num_servers=1 if case == "pd" else None,
        rollout_max_resamples=0 if case == "disabled" else 1,
        sglang_admin_api_key="test",
    )
    sent, aborted = [], []

    async def transport(request):
        if request.url.path == "/workers":
            return httpx.Response(200, json={"workers": [{"url": "http://a:80"}]})
        rid = json.loads(request.content)["rid"]
        if request.url.path == "/abort_request":
            aborted.append(rid)
            if case == "cancelled":
                state.abort_event.set()
            return httpx.Response(200, json={"success": case != "missing-ack"})
        sent.append(rid)
        body = {"error": {"code": "worker_error"}} if case == "other-500" else _UPSTREAM_ERROR
        return httpx.Response(500, json=body)

    async with _mock_router(monkeypatch, transport):
        with pytest.raises(rollout.GenerationAborted if case == "cancelled" else httpx.HTTPStatusError):
            await rollout._post_generation(args, state, "http://router/generate", {}, None, False)
    assert len(sent) == (2 if case == "exhausted" else 1)
    assert aborted == (sent[:1] if case in {"missing-ack", "cancelled", "exhausted"} else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("colocate", [False, True])
@pytest.mark.parametrize("case", ["retired", "different", "cancelled"])
async def test_resample_after_elastic_actor_death_requires_matching_registration(monkeypatch, case, colocate):
    from relax.distributed.ray import rollout as ray_rollout
    from relax.engine.rollout import sglang_rollout as rollout

    args = Namespace(
        fully_async=not colocate,
        colocate=colocate,
        use_fault_tolerance=not colocate,
        _relax_elastic_rollout_enabled=True,
        sglang_dp_size=1,
        sglang_admin_api_key="test",
        rollout_health_check_interval=30,
    )
    state = SimpleNamespace(abort_event=asyncio.Event())
    router_actor = "different" if case == "different" else "lost"
    group = ray_rollout.EngineGroup(
        args,
        (object(), [0], [0]),
        [None],
        1,
        0,
        router_ip="router",
        router_port=80,
        is_scaled_out=True,
        skip_router_registration=True,
    )
    record = ray_rollout._EngineInitRecord(
        {}, router_url="http://lost:80", router_cleanup=ray_rollout.RouterWorkerCleanup("lost")
    )
    group.engine_init_records[0] = record
    manager = SimpleNamespace(servers={"default": ray_rollout.RolloutServer([group])})
    monkeypatch.setattr(ray_rollout, "_LOCAL_ROLLOUT_MANAGER", manager)
    sent, aborted = [], []

    async def transport(request):
        if request.url.path == "/workers":
            if colocate and case == "retired":
                record.router_cleanup.actor_confirmed_dead = True
                record.router_removed = True
                manager.servers["default"].engine_groups.clear()
            return httpx.Response(
                200,
                json={
                    "workers": [
                        {"url": "http://lost:80", "metadata": {"relax_actor_id": router_actor}},
                        {"url": "http://healthy:80"},
                    ]
                },
            )
        rid = json.loads(request.content)["rid"]
        if request.url.path == "/abort_request":
            if request.url.host == "lost":
                error = httpx.ConnectTimeout if colocate else httpx.ConnectError
                raise error("node lost", request=request)
            aborted.append(rid)
            return httpx.Response(200)
        sent.append(rid)
        if len(sent) == 1:
            return httpx.Response(500, json=_UPSTREAM_ERROR)
        assert record.actor_confirmed_dead and record.router_removed
        return httpx.Response(200, json={"text": "resampled"})

    async def retire(_):
        if not record.actor_confirmed_dead:
            record.router_cleanup.actor_confirmed_dead = True
            if case == "cancelled":
                state.abort_event.set()
        else:
            assert case == "retired" and not record.router_removed
            record.router_removed = True

    monkeypatch.setattr(asyncio, "sleep", retire)
    async with _mock_router(monkeypatch, transport):
        result = rollout._post_generation(args, state, "http://router:80/generate", {}, None, False)
        if case != "retired":
            with pytest.raises(rollout.GenerationAborted if case == "cancelled" else httpx.HTTPStatusError):
                await result
            assert len(sent) == 1
        else:
            assert await result == {"text": "resampled"}
            assert len(sent) == 2 and sent[0] != sent[1]
    assert aborted == sent[:1]
