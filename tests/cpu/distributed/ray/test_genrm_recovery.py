# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""GenRM placement and dead-engine classification for recovery.

``_is_engine_dead`` decides whether a failure from an engine means "the process
is gone, retire and rebuild it" or "this is a real bug, let it propagate". Both
directions matter: too broad and a genuine bug is silently swallowed into a
pointless ~1.5 min engine rebuild; too narrow and a dead engine escalates to the
global restart the whole recovery path exists to avoid.

The subtle case is the resume path. ``resume_memory_occupation`` goes through
``GenRMEngine._make_request``, which uses ``requests`` -- and
``requests.exceptions.ConnectionError`` is an ``OSError`` subclass but *not* a
builtin ``ConnectionError``, so it has to be listed explicitly.
"""

from __future__ import annotations

import asyncio
import socket
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import urlsplit

import httpx
import pytest
import ray
import requests
from aiohttp import web
from aiohttp.test_utils import TestServer

from relax.backends.sglang import genrm_router
from relax.backends.sglang.sglang_engine import GenRMEngine
from relax.distributed.ray.genrm import GenRMManager, _is_engine_dead
from relax.distributed.ray.multi_engine_manager import MultiEngineManager


def _ray_task_error(cause: BaseException) -> BaseException:
    """Build what ``ray.get`` actually raises for a failed remote call.

    Ray re-raises as a class inheriting from *both* ``RayTaskError`` and the
    original cause (``ray/exceptions.py::as_instanceof_cause``), so a
    classifier based on ``isinstance`` only works if it survives that wrapping.
    """
    err = ray.exceptions.RayTaskError(
        function_name="release_memory_occupation",
        traceback_str="Traceback (most recent call last):\n" + repr(cause),
        cause=cause,
    )
    return err.as_instanceof_cause()


def test_drain_connection_error_is_dead():
    """``GenRMEngine.release_memory_occupation`` raises builtin ConnectionError
    from its dead-server fast-fail; it must survive the trip through
    ray.get."""
    cause = ConnectionError(
        "GenRM engine unreachable while draining before release "
        "(3 consecutive connection errors) — the server process is most likely dead."
    )
    exc = _ray_task_error(cause)
    assert isinstance(exc, ray.exceptions.RayTaskError), "sanity: still a RayTaskError"
    assert _is_engine_dead(exc)


def test_drain_timeout_is_dead():
    assert _is_engine_dead(_ray_task_error(TimeoutError("Timeout while draining GenRM before release.")))


def test_dead_ray_actor_is_dead():
    assert _is_engine_dead(ray.exceptions.RayActorError())


def test_requests_transport_errors_are_dead():
    """The resume path fails with ``requests`` exceptions, not builtin ones.

    Without these listed, an engine that died during the offloaded window --
    only observable at onload, because offload short-circuits when already
    offloaded -- is misclassified as a real bug and re-raised, taking the whole
    job down.
    """
    assert not issubclass(requests.exceptions.ConnectionError, ConnectionError), "premise of this test"
    assert _is_engine_dead(_ray_task_error(requests.exceptions.ConnectionError("Connection refused")))
    assert _is_engine_dead(_ray_task_error(requests.exceptions.ReadTimeout("read timed out")))


@pytest.mark.parametrize(
    "cause",
    [
        ValueError("bad tags"),
        KeyError("missing"),
        RuntimeError("CUDA error: an illegal memory access was encountered"),
        AssertionError("invariant broken"),
        # A 5xx from a server that answered is a bug in the engine, not a
        # liveness failure -- rebuilding would only hide it.
        requests.exceptions.HTTPError("500 Server Error"),
    ],
)
def test_real_bugs_are_not_swallowed_as_dead_engines(cause):
    assert not _is_engine_dead(cause)
    assert not _is_engine_dead(_ray_task_error(cause))


def test_oserror_does_not_over_match():
    """ConnectionError is an OSError subclass, so the check must not widen to
    OSError -- a disk problem inside a healthy engine is not a dead process."""
    assert not _is_engine_dead(OSError("No space left on device"))
    assert _is_engine_dead(ConnectionResetError("peer reset"))  # is a ConnectionError


def test_genrm_worker_env_is_per_instance():
    manager_cls = GenRMManager.__ray_metadata__.modified_class
    manager = object.__new__(manager_cls)
    manager.args = SimpleNamespace(fp16=True, genrm_engine_config={})
    legacy_env = manager._build_engine_env_vars()
    assert legacy_env["SGLANG_MAMBA_CONV_DTYPE"] == "float16"

    explicit = {"SGLANG_EXTERNAL_MODEL_PACKAGE": "judge.package", "SGLANG_DSV4_FP4_EXPERTS": "1"}
    manager.args.genrm_engine_config = {"inherit_rollout_config": False, "env_vars": explicit}
    judge_env = manager._build_engine_env_vars()
    assert {name: judge_env[name] for name in explicit} == explicit
    assert "SGLANG_MAMBA_CONV_DTYPE" not in judge_env
    assert "SGLANG_EXTERNAL_MODEL_PACKAGE" not in legacy_env


@pytest.mark.parametrize("bundle_offset", [0, 4], ids=["first-instance", "second-instance"])
@pytest.mark.parametrize(
    ("colocate", "fully_async", "shared_with_rollout", "region_start"),
    [
        (False, False, False, 0),
        (False, True, False, 0),
        (True, True, False, 0),
        (True, False, False, 4),
        (True, False, True, 0),
    ],
    ids=["dedicated-sync", "fully-async", "hybrid", "colocate-split", "colocate-shared"],
)
def test_genrm_placement_keeps_engines_inside_their_gpu_region(
    colocate, fully_async, shared_with_rollout, region_start, bundle_offset
):
    manager_cls = GenRMManager.__ray_metadata__.modified_class
    manager = object.__new__(manager_cls)
    # Two TP=2 engines occupy four bundles. A later instance starts after
    # the previous instance's four bundles, within the same GenRM region.
    pg_size = region_start + bundle_offset + 4
    manager.pg = (object(), list(range(pg_size)), list(range(pg_size)))
    manager.args = SimpleNamespace(
        colocate=colocate,
        fully_async=fully_async,
        _genrm_colocate_with_rollout=shared_with_rollout,
        rollout_num_gpus=pg_size if shared_with_rollout else 4,
    )
    manager.num_gpu_per_engine = 2
    manager.bundle_offset = bundle_offset

    for rank, expected_index in enumerate((region_start + bundle_offset, region_start + bundle_offset + 2)):
        pg, owns_pg, gpu_index = manager._resolve_placement(rank)
        assert pg is manager.pg
        assert owns_pg is False
        assert gpu_index == expected_index
        assert gpu_index + manager.num_gpu_per_engine <= len(pg[1])


def test_genrm_sleep_comm_uses_instance_env_before_graph_default(monkeypatch):
    monkeypatch.delenv("SGLANG_MEMORY_SAVER_CUDA_GRAPH", raising=False)
    monkeypatch.setenv("SGLANG_NPU_SLEEP_COMM", "0")
    manager = object.__new__(GenRMManager.__ray_metadata__.modified_class)
    manager.args = SimpleNamespace(fp16=False, genrm_engine_config={"env_vars": {"SGLANG_NPU_SLEEP_COMM": "1"}})
    assert manager._build_engine_env_vars()["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] == "false"
    manager.args.genrm_engine_config["env_vars"]["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] = "true"
    assert manager._build_engine_env_vars()["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] == "true"


def test_genrm_extra_env_vars_scoped_to_genrm_engines(monkeypatch):
    monkeypatch.delenv("SGLANG_MEMORY_SAVER_CUDA_GRAPH", raising=False)
    monkeypatch.setenv("SGLANG_NPU_SLEEP_COMM", "0")
    # Whitespace around the separator is tolerated, like the rollout parser.
    monkeypatch.setenv("RELAX_GENRM_EXTRA_ENV_VARS", "SGLANG_NPU_SLEEP_COMM=1, SGLANG_MEMORY_SAVER_CUDA_GRAPH=0")
    manager = object.__new__(GenRMManager.__ray_metadata__.modified_class)
    manager.args = SimpleNamespace(fp16=False, genrm_engine_config={})
    env = manager._build_engine_env_vars()
    assert env["SGLANG_NPU_SLEEP_COMM"] == "1"
    # SLEEP_COMM makes finalize_engine_env default the graph saver off; the
    # explicit pair above must still win (the comm tag owns the graph
    # lifecycle under SLEEP_COMM).
    assert env["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] == "0"


def test_genrm_extra_env_vars_do_not_shadow_engine_config(monkeypatch):
    monkeypatch.setenv("RELAX_GENRM_EXTRA_ENV_VARS", "SGLANG_NPU_SLEEP_COMM=1")
    manager = object.__new__(GenRMManager.__ray_metadata__.modified_class)
    manager.args = SimpleNamespace(fp16=False, genrm_engine_config={"env_vars": {"SGLANG_NPU_SLEEP_COMM": "0"}})
    # The per-instance config is the more specific intent; the env baseline
    # only fills in knobs the config does not set.
    assert manager._build_engine_env_vars()["SGLANG_NPU_SLEEP_COMM"] == "0"


def test_genrm_extra_env_vars_unset_leaves_engine_env_alone(monkeypatch):
    monkeypatch.delenv("RELAX_GENRM_EXTRA_ENV_VARS", raising=False)
    monkeypatch.delenv("SGLANG_MEMORY_SAVER_CUDA_GRAPH", raising=False)
    monkeypatch.delenv("SGLANG_NPU_SLEEP_COMM", raising=False)
    manager = object.__new__(GenRMManager.__ray_metadata__.modified_class)
    manager.args = SimpleNamespace(fp16=False, genrm_engine_config={})
    env = manager._build_engine_env_vars()
    assert "SGLANG_NPU_SLEEP_COMM" not in env
    assert env["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] == "true"


def _local_manager(monkeypatch):
    manager = object.__new__(GenRMManager.__ray_metadata__.modified_class)
    MultiEngineManager.__init__(
        manager, None, num_slots=4, nodes_per_engine=2, engine_actor_cls=GenRMEngine, skip_init=True
    )
    manager._elastic = None
    manager._maintenance_stop = Event()
    manager._router = genrm_router.ManagedGenRMRouter()
    monkeypatch.setattr(genrm_router, "get_host_info", lambda: ("localhost", "127.0.0.1"))
    monkeypatch.setattr(ray, "get", lambda value, **kwargs: value)
    monkeypatch.setattr(ray, "kill", lambda actor: None)
    return manager


@pytest.mark.parametrize("other_model,other_dp", [("wrong", 2), ("judge", 1)])
def test_router_rejects_incompatible_heads(monkeypatch, other_model, other_dp):
    manager = _local_manager(monkeypatch)
    with pytest.raises(RuntimeError, match="No GenRM engines"):
        manager.get_genrm_route()

    def head(model, dp):
        return SimpleNamespace(get_genrm_worker=SimpleNamespace(remote=lambda key: ("relay", "engine", model, dp)))

    manager.all_engines = [head("judge", 2), object(), head(other_model, other_dp), object()]
    with pytest.raises(RuntimeError, match="must agree"):
        manager.get_genrm_route()
    assert not manager._router.running
    manager._onloaded = False
    with pytest.raises(RuntimeError, match="offloaded"):
        manager.get_genrm_route()


@pytest.mark.asyncio
async def test_native_router_rebuilds_from_live_heads(monkeypatch):
    """Run the native router and real GenRM relays. Only Ray RPCs and inference are local stand-ins."""
    manager = _local_manager(monkeypatch)
    received = []

    def backend():
        async def info(request):
            return web.json_response(
                {
                    "served_model_name": "judge",
                    "model_path": "judge",
                    "dp_size": 2,
                    "tp_size": 2,
                    "is_generation": True,
                }
            )

        async def generate(request):
            received.append((request.path, await request.json(), request.headers))
            return web.json_response({"model": "judge", "text": "ok", "choices": [{"message": {"content": "ok"}}]})

        app = web.Application()
        app.router.add_get("/{info}", info)
        app.router.add_post("/generate", generate)
        app.router.add_post("/v1/chat/completions", generate)
        return TestServer(app)

    def group(server):
        head = object.__new__(GenRMEngine)
        head.args = SimpleNamespace(rollout_external=True)
        head.node_rank = 0
        head.server_host, head.server_port = server.host, server.port
        head._judge_model, head._judge_dp, head._judge_api_key = "judge", 2, "engine-test"
        # Any discovery call on the compute-only follower would fail.
        return [
            SimpleNamespace(
                get_genrm_worker=SimpleNamespace(remote=head.get_genrm_worker),
                shutdown=SimpleNamespace(remote=head.shutdown),
            ),
            SimpleNamespace(shutdown=SimpleNamespace(remote=lambda: None)),
        ]

    async with (
        backend() as first,
        backend() as old,
        backend() as new,
        httpx.AsyncClient(trust_env=False, timeout=10) as client,
    ):
        manager.all_engines = group(first) + group(old)
        try:
            route = await asyncio.to_thread(manager.get_genrm_route)
            assert route is manager.get_genrm_route()
            assert route.engine_urls == (str(first.make_url("/")).rstrip("/"), str(old.make_url("/")).rstrip("/"))
            response = await client.post(
                route.url + "/generate",
                json={
                    "rid": "chunk1",
                    "input_ids": [5, 6],
                    "sampling_params": {"max_new_tokens": 2},
                    "return_logprob": True,
                },
                headers=route.headers(),
            )
            assert response.json()["text"] == "ok"
            path, data, headers = received.pop()
            assert path == "/generate" and data["input_ids"] == [5, 6] and data["return_logprob"]
            assert data["rid"] == "chunk1"
            assert data["routed_dp_rank"] in (0, 1) and "data_parallel_rank" not in data
            assert headers["Authorization"] == "Bearer engine-test"

            await asyncio.to_thread(manager._retire_engines, [3])
            assert not manager._router.running
            degraded = await asyncio.to_thread(manager.get_genrm_route)
            assert degraded.engine_urls == route.engine_urls[:1]

            def rebuild(ranks):
                assert ranks == [2, 3]
                manager.all_engines[2:] = group(new)

            monkeypatch.setattr(manager, "_init_engines", rebuild)
            await asyncio.to_thread(manager.onload)
            restored = manager.get_genrm_route()
            assert restored.url == route.url == degraded.url
            assert restored.engine_urls == (route.engine_urls[0], str(new.make_url("/")).rstrip("/"))
            parts = [
                {"type": "image_url", "image_url": {"url": "https://example.org/sample.png"}},
                {"type": "text", "text": "score"},
            ]
            response = await client.post(
                route.url + "/v1/chat/completions",
                json={"model": "judge", "messages": [{"role": "user", "content": parts}]},
                headers=route.headers(),
            )
            assert response.json()["choices"][0]["message"]["content"] == "ok"
            path, data, headers = received.pop()
            assert path == "/v1/chat/completions" and data["messages"][0]["content"] == parts
            assert headers["X-Data-Parallel-Rank"] in ("0", "1")
            assert "data_parallel_rank" not in data and "routed_dp_rank" not in data
        finally:
            await asyncio.to_thread(manager.shutdown)
        assert not manager._router.running and manager._router.route is None


@pytest.mark.asyncio
async def test_cached_route_isolated_on_offload_and_recovers_after_port_reuse(monkeypatch):
    from fastapi import HTTPException

    from relax.components.genrm import GenRM, _RouteCache

    manager = _local_manager(monkeypatch)
    manager.nodes_per_engine = 1
    generated = []

    async def info(request):
        return web.json_response(
            {"model_path": "judge", "served_model_name": "judge", "dp_size": 1, "tp_size": 1, "is_generation": True}
        )

    async def generate(request):
        data = await request.json()
        generated.append(data["input_ids"])
        return web.json_response({"text": "ok"})

    app = web.Application()
    app.router.add_get("/{info}", info)
    app.router.add_post("/generate", generate)
    async with TestServer(app) as server, httpx.AsyncClient(trust_env=False, timeout=5) as client:
        head = object.__new__(GenRMEngine)
        head.args = SimpleNamespace(rollout_external=True)
        head.node_rank = 0
        head.server_host, head.server_port = server.host, server.port
        head._judge_model, head._judge_dp, head._judge_api_key = "judge", 1, None
        events = []

        def release():
            events.append(("release", manager._router.running))

        manager.all_engines = [
            SimpleNamespace(
                get_genrm_worker=SimpleNamespace(remote=head.get_genrm_worker),
                shutdown=SimpleNamespace(remote=head.shutdown),
                release_memory_occupation=SimpleNamespace(remote=release),
                resume_memory_occupation=SimpleNamespace(
                    remote=lambda **kwargs: events.append(("resume", manager._router.running))
                ),
            )
        ]
        judge = object.__new__(GenRM.func_or_class.__mro__[1])
        judge._routes = {"judge": _RouteCache()}
        judge.genrm_managers = {
            "judge": SimpleNamespace(
                get_genrm_route=SimpleNamespace(remote=AsyncMock(side_effect=manager.get_genrm_route))
            )
        }
        judge._http_client = client

        async def score():
            return await judge._post_generation(
                "judge", "/generate", {"input_ids": [7], "sampling_params": {"max_new_tokens": 1}}
            )

        try:
            route = await asyncio.to_thread(manager.get_genrm_route)
            assert await score() == {"text": "ok"}
            await asyncio.to_thread(manager.offload)
            assert events == [("release", False)]
            assert not manager._router.running
            with pytest.raises(HTTPException) as error:
                await score()
            assert error.value.status_code == 503
            assert generated == [[7]]
            with socket.socket() as occupied:
                occupied.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                occupied.bind(("127.0.0.1", urlsplit(route.url).port))
                occupied.listen()
                await asyncio.to_thread(manager.onload)
                assert manager.get_genrm_route().url != route.url
                assert await score() == {"text": "ok"}
            assert generated == [[7], [7]]
            assert events == [("release", False), ("resume", False)]
        finally:
            await asyncio.to_thread(manager.shutdown)


@pytest.mark.asyncio
async def test_native_router_serves_a_valid_request_after_repeated_bad_inputs(monkeypatch):
    manager = _local_manager(monkeypatch)
    router = manager._router

    async def info(request):
        return web.json_response(
            {"served_model_name": "judge", "model_path": "judge", "dp_size": 1, "tp_size": 1, "is_generation": True}
        )

    async def generate(request):
        if (await request.json())["input_ids"] == [0]:
            return web.json_response({"error": "too long"}, status=400)
        return web.json_response({"text": "ok"})

    app = web.Application()
    app.router.add_get("/{info}", info)
    app.router.add_post("/generate", generate)
    async with TestServer(app) as server, httpx.AsyncClient(trust_env=False, timeout=5) as client:
        url = str(server.make_url("/")).rstrip("/")
        relay, worker = await genrm_router.start_managed_relay(
            "127.0.0.1", url, dp_size=1, api_key=router.api_key, engine_key=None, model="judge"
        )
        try:
            route = await asyncio.to_thread(
                router.start, [worker], model="judge", dp_size=1, engine_urls=(url,), timeout=25
            )
            for token, expected in [(0, 400)] * 11 + [(1, 200)]:
                response = await client.post(
                    route.url + "/generate",
                    json={"input_ids": [token], "sampling_params": {"max_new_tokens": 1}},
                    headers=route.headers(),
                )
                assert response.status_code == expected
            assert response.json()["text"] == "ok"
        finally:
            await asyncio.to_thread(router.stop)
            await relay.cleanup()
