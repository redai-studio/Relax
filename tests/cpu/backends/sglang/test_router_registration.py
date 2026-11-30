# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import importlib
import logging
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import ModuleType, SimpleNamespace

import pytest
from requests import ConnectTimeout, ReadTimeout

from relax.utils.http_utils import router_worker_base_url


@pytest.fixture()
def sglang_engine_module(monkeypatch):
    ray = ModuleType("ray")
    ray.get_runtime_context = lambda: SimpleNamespace(get_actor_id=lambda: "replacement-actor")
    monkeypatch.setitem(sys.modules, "ray", ray)

    sglang_router = ModuleType("sglang_router")
    sglang_router.__version__ = "0.3.2"
    monkeypatch.setitem(sys.modules, "sglang_router", sglang_router)

    sglang = ModuleType("sglang")
    sglang_srt = ModuleType("sglang.srt")
    server_args = ModuleType("sglang.srt.server_args")
    server_args.ServerArgs = object
    sglang_utils = ModuleType("sglang.srt.utils")
    sglang_utils.kill_process_tree = lambda _pid: None
    monkeypatch.setitem(sys.modules, "sglang", sglang)
    monkeypatch.setitem(sys.modules, "sglang.srt", sglang_srt)
    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", server_args)
    monkeypatch.setitem(sys.modules, "sglang.srt.utils", sglang_utils)

    checkpoint_client = ModuleType("relax.distributed.checkpoint_service.client.engine")
    checkpoint_client.create_client = lambda **_kwargs: None
    monkeypatch.setitem(sys.modules, "relax.distributed.checkpoint_service.client.engine", checkpoint_client)

    ray_actor = ModuleType("relax.distributed.ray.ray_actor")
    ray_actor.RayActor = object
    monkeypatch.setitem(sys.modules, "relax.distributed.ray.ray_actor", ray_actor)

    device = ModuleType("relax.utils.device")
    device.get_visible_devices_env_var = lambda: "CUDA_VISIBLE_DEVICES"
    monkeypatch.setitem(sys.modules, "relax.utils.device", device)

    async_utils = ModuleType("relax.utils.async_utils")
    async_utils.run = lambda value: value
    monkeypatch.setitem(sys.modules, "relax.utils.async_utils", async_utils)

    env = ModuleType("relax.utils.env")
    env.Envs = SimpleNamespace(
        RELAX_REPLAY_REFERENCES=False,
        RELAX_MODEL_LOADING_TIMEOUT_S=0,
        RELAX_SCALE_OUT_MAX_REASON_ITEMS=3,
        RELAX_SCALE_OUT_MAX_REASON_ITEM_LEN=120,
        RELAX_SCALE_OUT_MAX_REASON_TOTAL_LEN=512,
    )
    monkeypatch.setitem(sys.modules, "relax.utils.env", env)

    http_utils = ModuleType("relax.utils.http_utils")
    http_utils.get_host_info = lambda: ("worker", "127.0.0.1")
    http_utils.router_worker_base_url = router_worker_base_url
    monkeypatch.setitem(sys.modules, "relax.utils.http_utils", http_utils)

    logging_utils = ModuleType("relax.utils.logging_utils")
    logging_utils.get_logger = logging.getLogger
    monkeypatch.setitem(sys.modules, "relax.utils.logging_utils", logging_utils)

    megatron_peft_utils = ModuleType("relax.utils.megatron_peft_utils")
    megatron_peft_utils.convert_megatron_to_sglang_target_modules = lambda value: value
    megatron_peft_utils.is_lora_enabled = lambda _args: False
    monkeypatch.setitem(sys.modules, "relax.utils.megatron_peft_utils", megatron_peft_utils)

    # Track both import caches before re-importing with the test dependencies.
    # monkeypatch restores their original presence and objects at teardown.
    module_name = "relax.backends.sglang.sglang_engine"
    parent = importlib.import_module("relax.backends.sglang")
    monkeypatch.setattr(parent, "sglang_engine", getattr(parent, "sglang_engine", None), raising=False)
    monkeypatch.setitem(sys.modules, module_name, sys.modules.get(module_name))
    del sys.modules[module_name]
    yield importlib.import_module(module_name)


class _Response:
    def __init__(self, status_code: int, payload: dict | None = None, headers: dict | None = None):
        self.status_code = status_code
        self._payload = payload or {}
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"status {self.status_code}")

    def json(self):
        return self._payload


class _RouterRequests:
    def __init__(
        self,
        delete_status: int = 202,
        worker_lists: list[list[dict]] | None = None,
        worker_id: str | int | None = "physical-worker-id",
        location: str | None = None,
        body_location: str | None = None,
    ):
        self.delete_status = delete_status
        self.worker_lists = worker_lists
        self.worker_id = worker_id
        self.location = location
        self.body_location = body_location
        self.posts: list[str] = []
        self.deletes: list[str] = []
        self.gets: list[str] = []

    def post(self, url, json=None, timeout=None):
        self.posts.append(url)
        headers = {"Location": self.location} if self.location is not None else {}
        payload = {"worker_id": self.worker_id}
        if self.body_location is not None:
            payload["location"] = self.body_location
        return _Response(202, payload, headers)

    def delete(self, url, timeout=None):
        self.deletes.append(url)
        return _Response(self.delete_status)

    def get(self, url, timeout=None):
        if self.worker_lists is None:
            raise AssertionError("registration-level worker_id should avoid listing DP rank workers")
        self.gets.append(url)
        if not url.endswith("/workers"):
            return _Response(200, {})
        workers = self.worker_lists[0] if len(self.worker_lists) == 1 else self.worker_lists.pop(0)
        return _Response(200, {"workers": workers})


class _Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _make_engine(sglang_engine_module):
    engine = sglang_engine_module.SGLangEngine.__new__(sglang_engine_module.SGLangEngine)
    engine.args = SimpleNamespace()
    engine.node_rank = 0
    engine.worker_type = "regular"
    engine.router_ip = "router"
    engine.router_port = 30000
    engine.server_host = "worker"
    engine.server_port = 8000
    engine._router_worker_id = None
    engine._router_unregister_submitted = False
    engine._evicted = threading.Event()
    return engine


def test_registration_rejects_eviction_before_rpc_execution(monkeypatch, sglang_engine_module):
    requests = _RouterRequests()
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    engine = _make_engine(sglang_engine_module)
    engine._evicted.set()
    assert engine.register_to_router() is False
    assert requests.posts == []


@pytest.mark.parametrize("actor_confirmed_dead", [False, True])
def test_dead_worker_cleanup_confirms_removal_and_is_idempotent(
    monkeypatch, sglang_engine_module, actor_confirmed_dead
):
    old = {
        "id": "old",
        "url": "http://worker:8000",
        "is_healthy": actor_confirmed_dead,
        "metadata": {"relax_actor_id": "A"},
    }
    other = {"id": "other", "url": "http://other:8000", "is_healthy": False}
    requests = _RouterRequests(worker_lists=[[old, other]])
    get = requests.get
    delete = requests.delete
    observed_workers = []

    def list_workers(url, timeout=None):
        response = get(url, timeout)
        if url.endswith("/workers"):
            observed_workers.append(response.json()["workers"])
        return response

    def queue_removal(url, timeout=None):
        response = delete(url, timeout)
        # Leave the worker visible for one poll after Router accepts the DELETE.
        requests.worker_lists = [[old, other], [other]]
        return response

    monkeypatch.setattr(requests, "get", list_workers)
    monkeypatch.setattr(requests, "delete", queue_removal)
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    cleanup = sglang_engine_module.remove_dead_router_worker
    state = sglang_engine_module.RouterWorkerCleanup("A", actor_confirmed_dead=actor_confirmed_dead)

    assert cleanup("http://router:30000", old["url"], state)
    assert observed_workers[-1] == [other]
    assert requests.deletes == ["http://router:30000/workers/old"]

    assert cleanup("http://router:30000", old["url"], state)
    assert state.worker_id == "old"
    assert requests.deletes == ["http://router:30000/workers/old"]


@pytest.mark.parametrize(
    "rows",
    [
        [{"id": "live", "url": "http://worker:8000", "is_healthy": True}],
        [{"id": "dp", "url": "http://worker:8000@0", "is_healthy": False}],
        [{"id": "unknown", "url": "http://worker:8000"}],
        [
            {"id": "first", "url": "http://worker:8000", "is_healthy": False},
            {"id": "second", "url": "http://worker:8000", "is_healthy": False},
        ],
    ],
)
def test_dead_worker_cleanup_refuses_ambiguous_or_live_owner(monkeypatch, sglang_engine_module, rows):
    requests = _RouterRequests(worker_lists=[rows])
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    state = sglang_engine_module.RouterWorkerCleanup("A")
    assert not sglang_engine_module.remove_dead_router_worker("http://router:30000", "http://worker:8000", state)
    assert requests.deletes == []


def test_dead_worker_cleanup_timeout_retains_id_and_does_not_delete_replacement(monkeypatch, sglang_engine_module):
    old = {"id": "old", "url": "http://worker:8000", "is_healthy": False, "metadata": {"relax_actor_id": "A"}}
    requests = _RouterRequests(delete_status=503, worker_lists=[[old]])
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    cleanup = sglang_engine_module.remove_dead_router_worker
    state = sglang_engine_module.RouterWorkerCleanup("A")
    assert not cleanup("http://router:30000", old["url"], state)
    assert state.worker_id == "old" and state.delete_requested
    # The DELETE may have taken effect despite the failed response. Another
    # owner, including an unhealthy new generation, must not be selected again.
    replacement = {**old, "id": "new"}
    requests.worker_lists = [[replacement]]
    assert not cleanup("http://router:30000", old["url"], state)
    assert requests.deletes == ["http://router:30000/workers/old"]


def test_dead_worker_cleanup_wait_is_bounded(monkeypatch, sglang_engine_module):
    old = {"id": "old", "url": "http://worker:8000", "is_healthy": False, "metadata": {"relax_actor_id": "A"}}
    requests = _RouterRequests(worker_lists=[[old]])
    clock = _Clock()
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    monkeypatch.setattr(sglang_engine_module, "time", clock)
    state = sglang_engine_module.RouterWorkerCleanup("A")
    assert not sglang_engine_module.remove_dead_router_worker("http://router:30000", old["url"], state, timeout=1)
    assert clock.now <= 1


@pytest.mark.parametrize("worker_id", ["old", "different"])
def test_dead_worker_cleanup_never_selects_another_actor_generation(monkeypatch, sglang_engine_module, worker_id):
    row = {"id": worker_id, "url": "http://worker:8000", "is_healthy": False, "metadata": {"relax_actor_id": "C"}}
    requests = _RouterRequests(worker_lists=[[row]])
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    state = sglang_engine_module.RouterWorkerCleanup("A")
    assert not sglang_engine_module.remove_dead_router_worker("http://router:30000", row["url"], state)
    assert requests.deletes == [] and state.worker_id is None


def test_dead_worker_cleanup_lost_delete_response_is_polled_not_reenqueued(monkeypatch, sglang_engine_module):
    old = {"id": "old", "url": "http://worker:8000", "is_healthy": False, "metadata": {"relax_actor_id": "A"}}
    requests = _RouterRequests(worker_lists=[[old]])
    clock = _Clock()
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    monkeypatch.setattr(sglang_engine_module, "time", clock)

    def lost_response(url, timeout):
        requests.deletes.append(url)
        raise TimeoutError("removal queued by URL; response lost")

    monkeypatch.setattr(requests, "delete", lost_response)
    state = sglang_engine_module.RouterWorkerCleanup("A")
    cleanup = sglang_engine_module.remove_dead_router_worker
    assert not cleanup("http://router:30000", old["url"], state, timeout=1)
    assert not cleanup("http://router:30000", old["url"], state, timeout=1)
    assert len(requests.deletes) == 1
    # Original asynchronous removal finally completes. No second queued
    # removal remains that could later remove a replacement at this URL.
    requests.worker_lists = [[]]
    assert cleanup("http://router:30000", old["url"], state)
    requests.worker_lists = [[{**old, "id": "new", "metadata": {"relax_actor_id": "B"}}]]
    assert not cleanup("http://router:30000", old["url"], state)
    assert len(requests.deletes) == 1


@pytest.mark.parametrize("failure", ["connect_timeout", "router_rejection"])
def test_dead_worker_cleanup_retries_only_definitely_unaccepted_delete(monkeypatch, sglang_engine_module, failure):
    old = {"id": "old", "url": "http://worker:8000", "is_healthy": False, "metadata": {"relax_actor_id": "A"}}
    requests = _RouterRequests(worker_lists=[[old]])
    monkeypatch.setattr(sglang_engine_module, "requests", requests)

    def reject(url, timeout):
        if failure == "connect_timeout":
            raise sglang_engine_module.ConnectTimeout("not connected")
        return _Response(500, {"code": "INTERNAL_SERVER_ERROR", "error": "Job queue not initialized"})

    monkeypatch.setattr(requests, "delete", reject)
    state = sglang_engine_module.RouterWorkerCleanup("A")
    cleanup = sglang_engine_module.remove_dead_router_worker
    assert not cleanup("http://router:30000", old["url"], state)
    assert not state.delete_requested
    monkeypatch.setattr(requests, "delete", lambda url, timeout: _Response(202))
    requests.worker_lists = [[old], []]
    assert cleanup("http://router:30000", old["url"], state)


def test_native_registration_waits_for_owned_worker(monkeypatch, sglang_engine_module):
    requests = _RouterRequests()
    clock = _Clock()
    payloads = []
    details = []
    monkeypatch.setattr(
        requests,
        "post",
        lambda url, json, timeout: payloads.append(json) or _Response(202, {"worker_id": "physical-worker-id"}),
    )

    def get(url, timeout):
        details.append(url)
        worker = {"id": "physical-worker-id", "url": "http://worker:8000", "worker_type": "unknown"}
        if len(details) == 2:
            worker.update(worker_type="regular", is_healthy=True, metadata={"relax_actor_id": "A"})
        return _Response(200, worker)

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    monkeypatch.setattr(sglang_engine_module, "time", clock)
    monkeypatch.setattr(
        sglang_engine_module.ray, "get_runtime_context", lambda: SimpleNamespace(get_actor_id=lambda: "A")
    )
    engine = _make_engine(sglang_engine_module)
    engine._is_scaled_out = True
    assert engine.register_to_router()
    assert payloads == [{"url": "http://worker:8000", "worker_type": "regular", "labels": {"relax_actor_id": "A"}}]
    assert details == ["http://router:30000/workers/physical-worker-id"] * 2


@pytest.mark.parametrize("status", ["pending", "processing", "failed"])
def test_dead_worker_cleanup_does_not_duplicate_actor_shutdown(monkeypatch, sglang_engine_module, status):
    old = {"id": "old", "url": "http://worker:8000", "is_healthy": False, "metadata": {"relax_actor_id": "A"}}
    requests = _RouterRequests(worker_lists=[[old], []])
    original_get = requests.get

    def get(url, timeout):
        if url.endswith("/old"):
            return _Response(200, {"job_status": {"job_type": "RemoveWorker", "status": status}})
        return original_get(url, timeout)

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    state = sglang_engine_module.RouterWorkerCleanup("A")
    assert sglang_engine_module.remove_dead_router_worker("http://router:30000", old["url"], state)
    assert state.delete_requested
    assert requests.deletes == []


def test_missing_load_format_choices_fails_closed(sglang_engine_module):
    with pytest.raises(RuntimeError, match="cannot report whether runai_streamer is supported"):
        sglang_engine_module._preferred_s3_stream_load_format()


@pytest.mark.parametrize(
    ("version", "worker_id", "delete_path"),
    [
        ("0.2.3", None, "http%3A%2F%2Fworker%3A8000"),
        ("0.3.2", "physical-worker-id", "physical-worker-id"),
    ],
)
def test_router_registration_and_removal_follow_versioned_protocol(
    monkeypatch, sglang_engine_module, version, worker_id, delete_path
):
    monkeypatch.setattr(sglang_engine_module.sglang_router, "__version__", version)
    requests = _RouterRequests(worker_id=worker_id)
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    engine = _make_engine(sglang_engine_module)

    assert engine.register_to_router()
    assert engine._router_worker_id == worker_id
    assert engine.unregister_from_router()
    assert engine.unregister_from_router()

    assert requests.posts == ["http://router:30000/workers"]
    assert requests.deletes == [f"http://router:30000/workers/{delete_path}"]


def test_registration_normalizes_numeric_worker_id(monkeypatch, sglang_engine_module):
    requests = _RouterRequests(worker_id=42)
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    engine = _make_engine(sglang_engine_module)

    assert engine.register_to_router()
    assert engine._router_worker_id == "42"
    assert engine.unregister_from_router()

    assert requests.deletes == ["http://router:30000/workers/42"]


@pytest.mark.parametrize(
    ("worker_id", "location", "body_location", "expected_worker_id"),
    [
        (None, "http://router:30000/workers/header-worker-id", None, "header-worker-id"),
        ("", None, "/workers/body-worker-id", "body-worker-id"),
    ],
)
def test_registration_falls_back_to_location_worker_id(
    monkeypatch,
    sglang_engine_module,
    worker_id,
    location,
    body_location,
    expected_worker_id,
):
    requests = _RouterRequests(worker_id=worker_id, location=location, body_location=body_location)
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    engine = _make_engine(sglang_engine_module)

    assert engine.register_to_router()
    assert engine._router_worker_id == expected_worker_id
    assert engine.unregister_from_router()

    assert requests.deletes == [f"http://router:30000/workers/{expected_worker_id}"]
    assert requests.gets == []


def test_unregister_falls_back_to_exact_non_dp_worker(monkeypatch, sglang_engine_module):
    requests = _RouterRequests(worker_lists=[[{"id": "listed-worker-id", "url": "http://worker:8000"}]])
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    engine = _make_engine(sglang_engine_module)

    assert engine.unregister_from_router()

    assert requests.deletes == ["http://router:30000/workers/listed-worker-id"]


def test_unregister_does_not_delete_dp_rank_worker_as_fallback(monkeypatch, sglang_engine_module):
    requests = _RouterRequests(worker_lists=[[{"id": "rank-worker-id", "url": "http://worker:8000@0"}]])
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    engine = _make_engine(sglang_engine_module)

    assert not engine.unregister_from_router()

    assert requests.deletes == []


def test_unregister_rejects_ambiguous_exact_and_dp_rank_workers(monkeypatch, sglang_engine_module):
    requests = _RouterRequests(
        worker_lists=[
            [
                {"id": "exact-worker-id", "url": "http://worker:8000"},
                {"id": "rank-worker-id", "url": "http://worker:8000@0"},
            ]
        ]
    )
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    engine = _make_engine(sglang_engine_module)

    assert not engine.unregister_from_router()

    assert requests.deletes == []


def test_unregister_can_retry_after_worker_is_not_listed_yet(monkeypatch, sglang_engine_module):
    requests = _RouterRequests(
        worker_lists=[
            [],
            [{"id": "listed-worker-id", "url": "http://worker:8000"}],
        ]
    )
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    engine = _make_engine(sglang_engine_module)

    assert not engine.unregister_from_router()
    assert engine._router_unregister_submitted is False
    assert engine.unregister_from_router()

    assert requests.deletes == ["http://router:30000/workers/listed-worker-id"]


def test_unregister_treats_missing_registration_as_complete(monkeypatch, sglang_engine_module):
    requests = _RouterRequests(delete_status=404)
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    engine = _make_engine(sglang_engine_module)
    engine._router_worker_id = "physical-worker-id"

    assert engine.unregister_from_router()
    assert requests.deletes == ["http://router:30000/workers/physical-worker-id"]


def test_unregister_waits_for_all_dp_rank_workers_to_leave(monkeypatch, sglang_engine_module):
    requests = _RouterRequests(
        worker_lists=[
            [{"url": "http://worker:8000@0"}, {"url": "http://worker:8000@1"}],
            [],
        ]
    )
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    monkeypatch.setattr(sglang_engine_module, "time", _Clock())
    engine = _make_engine(sglang_engine_module)
    engine._router_worker_id = "physical-worker-id"

    assert engine.unregister_from_router(wait_for_removal=True, timeout=5.0)
    assert requests.deletes == ["http://router:30000/workers/physical-worker-id"]
    assert requests.gets == [
        "http://router:30000/workers",
        "http://router:30000/workers",
    ]


def test_unregister_wait_timeout_continues_polling_without_another_delete(monkeypatch, sglang_engine_module):
    requests = _RouterRequests(worker_lists=[[{"url": "http://worker:8000@0"}]])
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    monkeypatch.setattr(sglang_engine_module, "time", _Clock())
    engine = _make_engine(sglang_engine_module)
    engine._router_worker_id = "physical-worker-id"

    assert not engine.unregister_from_router(wait_for_removal=True, timeout=1.0)
    requests.worker_lists = [[]]
    assert engine.unregister_from_router(wait_for_removal=True, timeout=1.0)
    assert requests.deletes == ["http://router:30000/workers/physical-worker-id"]


def test_native_registration_reconciles_a_lost_post_response(monkeypatch, sglang_engine_module):
    worker = {
        "id": "physical-worker-id",
        "url": "http://worker:8000",
        "is_healthy": True,
        "metadata": {"relax_actor_id": "replacement-actor"},
    }
    requests = _RouterRequests(worker_lists=[[worker]])
    post = requests.post

    def accept_then_lose_reply(url, json, timeout):
        post(url, json, timeout)
        raise ReadTimeout("Router accepted the Add job")

    monkeypatch.setattr(requests, "post", accept_then_lose_reply)
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    engine = _make_engine(sglang_engine_module)
    engine._is_scaled_out = True

    assert engine.register_to_router()
    assert engine._router_worker_id == worker["id"]
    assert len(requests.posts) == 1


@pytest.mark.parametrize("terminal", [True, False], ids=["registration-failed", "waiter-timeout"])
def test_native_registration_distinguishes_terminal_failure_and_uncertain_reply(
    monkeypatch, sglang_engine_module, terminal
):
    requests = _RouterRequests()
    clock = _Clock()
    engine = _make_engine(sglang_engine_module)
    engine._is_scaled_out = True
    worker_url = engine.get_url()
    worker = {
        "id": "physical-worker-id",
        "url": worker_url,
        "worker_type": "unknown",
        "job_status": {
            "job_type": "AddWorker",
            "worker_url": worker_url,
            "status": "failed",
            "message": (
                "Workflow failed at step detect_connection_mode: HTTP health check failed"
                if terminal
                else f"Workflow timeout after 30s for {worker_url}"
            ),
        },
    }
    monkeypatch.setattr(requests, "get", lambda url, timeout: _Response(200, worker))
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    monkeypatch.setattr(sglang_engine_module, "time", clock)
    assert not engine.register_to_router()
    assert (clock.now < 1) is terminal

    worker.update(worker_type="regular", is_healthy=True, metadata={"relax_actor_id": "replacement-actor"})
    assert engine.register_to_router()
    assert len(requests.posts) == (2 if terminal else 1)


@pytest.mark.parametrize(
    ("status", "message", "owner_match", "retry"),
    [
        ("failed", "Workflow failed at step find_workers_to_remove: no worker", True, True),
        ("failed", "Workflow failed at step find_workers_to_remove: no worker", False, False),
        ("failed", "Workflow timeout after 30s for http://worker:8000", True, False),
        ("processing", None, True, False),
    ],
    ids=["terminal", "other-actor-same-id", "workflow-wait-timeout", "in-flight"],
)
def test_scale_in_retries_only_definitively_failed_delete_for_owned_worker(
    monkeypatch, sglang_engine_module, status, message, owner_match, retry
):
    engine = _make_engine(sglang_engine_module)
    engine._is_scaled_out = True
    engine._router_worker_id = "physical-worker-id"
    worker_url = engine.get_url()
    worker = {"id": engine._router_worker_id, "url": worker_url, "metadata": {"relax_actor_id": "replacement-actor"}}
    requests = _RouterRequests(worker_lists=[[worker]])
    get, delete = requests.get, requests.delete

    def get_worker(url, timeout):
        if url.endswith("/physical-worker-id"):
            return _Response(200, worker)
        return get(url, timeout)

    def queue_delete(url, timeout):
        response = delete(url, timeout)
        if len(requests.deletes) == 2:
            requests.worker_lists = [[]]
        return response

    monkeypatch.setattr(requests, "get", get_worker)
    monkeypatch.setattr(requests, "delete", queue_delete)
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    monkeypatch.setattr(sglang_engine_module, "time", _Clock())

    assert not engine.unregister_from_router(wait_for_removal=True, timeout=1.0)
    assert len(requests.deletes) == 1
    if not owner_match:
        worker["metadata"]["relax_actor_id"] = "new-actor"
    worker["job_status"] = {"job_type": "RemoveWorker", "worker_url": worker_url, "status": status, "message": message}

    assert engine.unregister_from_router(wait_for_removal=True, timeout=1.0) is retry
    assert len(requests.deletes) == 1 + retry


def test_unregister_lost_delete_response_is_polled_across_shutdown(monkeypatch, sglang_engine_module):
    requests = _RouterRequests(worker_lists=[[{"url": "http://worker:8000@0"}, {"url": "http://worker:8000@1"}]])
    delete = requests.delete

    def lose_reply(url, timeout):
        response = delete(url, timeout)
        if len(requests.deletes) == 1:
            raise ReadTimeout("Router queued the removal but the client did not receive the reply")
        return response

    monkeypatch.setattr(requests, "delete", lose_reply)
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    engine = _make_engine(sglang_engine_module)
    engine.args.rollout_external = False
    engine.process = SimpleNamespace(exitcode=1, pid=123, is_alive=lambda: False)
    engine._router_worker_id = "physical-worker-id"

    assert not engine.unregister_from_router(timeout=1.0)
    engine.shutdown()
    assert not engine.unregister_from_router(timeout=1.0)
    requests.worker_lists = [[]]
    assert engine.unregister_from_router(timeout=1.0)
    assert requests.deletes == ["http://router:30000/workers/physical-worker-id"]


@pytest.mark.parametrize("connect_timeout", [True, False])
def test_unregister_can_retry_a_delete_that_was_not_queued(monkeypatch, sglang_engine_module, connect_timeout):
    requests = _RouterRequests()

    def delete(url, timeout):
        requests.deletes.append(url)
        if len(requests.deletes) == 1:
            if connect_timeout:
                raise ConnectTimeout("Router connection was not established")
            return _Response(500, {"code": "INTERNAL_SERVER_ERROR", "error": "Job queue shut down"})
        return _Response(202)

    monkeypatch.setattr(requests, "delete", delete)
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    engine = _make_engine(sglang_engine_module)
    engine._router_worker_id = "physical-worker-id"

    assert not engine.unregister_from_router()
    assert engine.unregister_from_router()
    assert requests.deletes == ["http://router:30000/workers/physical-worker-id"] * 2


def test_unregister_retries_after_router_refused_the_connection(monkeypatch, sglang_engine_module):
    calls = []

    class Router(BaseHTTPRequestHandler):
        def do_DELETE(self):
            calls.append(("DELETE", self.path))
            self.send_response(202)
            self.end_headers()

        def do_GET(self):
            calls.append(("GET", self.path))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"workers": [{"url": "http://worker:8000"}]}')

    monkeypatch.setenv("no_proxy", "127.0.0.1")
    engine = _make_engine(sglang_engine_module)
    engine._router_worker_id = "physical-worker-id"

    with HTTPServer(("127.0.0.1", 0), Router, bind_and_activate=False) as server:
        server.server_bind()
        engine.router_ip, engine.router_port = server.server_address
        assert not engine.unregister_from_router(timeout=1.0)

        server.server_activate()
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        worker.start()
        try:
            assert engine.unregister_from_router(timeout=1.0)
            assert calls == [("DELETE", "/workers/physical-worker-id")]
        finally:
            server.shutdown()
            worker.join(timeout=2)


def _pd_engine(module, worker_type="prefill"):
    engine = _make_engine(module)
    engine.worker_type = worker_type
    engine._router_dp_size = 1
    engine._router_bootstrap_port = 9000 if worker_type == "prefill" else None
    engine._require_router_registration = True
    return engine


def _pd_worker(engine, **changes):
    return {
        **engine.get_pd_router_worker_spec(),
        "id": "physical-worker-id",
        "is_healthy": True,
        **changes,
    }


@pytest.mark.parametrize("registered", [False, True])
def test_pd_init_requires_successful_router_registration(monkeypatch, sglang_engine_module, registered):
    from unittest.mock import Mock

    engine = _pd_engine(sglang_engine_module)
    engine._skip_router_registration = False
    engine.register_to_router = Mock(return_value=registered)
    process = SimpleNamespace(pid=123, is_alive=lambda: False)
    launch = Mock(return_value=process)
    monkeypatch.setattr(sglang_engine_module, "launch_server_process", launch)
    monkeypatch.setattr(sglang_engine_module, "ServerArgs", SimpleNamespace)
    monkeypatch.setattr(sglang_engine_module.Envs, "RELAX_OPD_PER_POS_TOKEN_IDS", False, raising=False)
    server_args = {"host": "worker", "disaggregation_bootstrap_port": 9000, "dp_size": 1}

    if registered:
        engine._init_normal(server_args, apply_policy_load_plan=False)
    else:
        with pytest.raises(RuntimeError, match="Required PD router registration failed"):
            engine._init_normal(server_args, apply_policy_load_plan=False)

    assert engine.process is process
    launch.assert_called_once_with(SimpleNamespace(**server_args), reference_publication=False)
    engine.register_to_router.assert_called_once_with(bootstrap_port=9000)


@pytest.mark.parametrize("worker_type", ["prefill", "decode"])
def test_pd_static_worker_adoption_does_not_post(monkeypatch, sglang_engine_module, worker_type):
    requests = _RouterRequests()
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    engine = _pd_engine(sglang_engine_module, worker_type)
    engine._skip_router_registration = True

    assert engine.bind_registered_pd_worker("new-router", 30001, _pd_worker(engine))

    assert requests.posts == []
    assert engine._router_worker_id == "physical-worker-id"
    assert not engine._skip_router_registration
    assert (engine.router_ip, engine.router_port) == ("new-router", 30001)


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "dp@0"},
        {"id": ""},
        {"url": "http://different:8000"},
        {"worker_type": "decode"},
        {"is_healthy": False},
        {"bootstrap_port": 9001},
    ],
)
def test_pd_adoption_rejects_identity_mismatch(sglang_engine_module, changes):
    engine = _pd_engine(sglang_engine_module)
    with pytest.raises(ValueError, match="does not match"):
        engine.bind_registered_pd_worker("router", 30000, _pd_worker(engine, **changes))
    assert engine._router_worker_id is None


def test_pd_recovery_waits_for_health_and_reuses_effective_bootstrap(monkeypatch, sglang_engine_module):
    from unittest.mock import Mock

    engine = _pd_engine(sglang_engine_module)
    worker = _pd_worker(engine)
    post = Mock(return_value=_Response(202, {"worker_id": worker["id"]}))
    get = Mock(
        side_effect=[
            _Response(200, {"workers": [{**worker, "is_healthy": False}]}),
            _Response(200, {"workers": [worker]}),
        ]
    )
    monkeypatch.setattr(sglang_engine_module.requests, "post", post)
    monkeypatch.setattr(sglang_engine_module.requests, "get", get)
    monkeypatch.setattr(sglang_engine_module, "time", _Clock())

    assert engine.register_to_router()

    assert post.call_count == 1 and get.call_count == 2
    assert post.call_args.kwargs["json"]["bootstrap_port"] == 9000
    assert not engine._router_registration_pending


def test_pd_recovery_retries_readiness_without_duplicate_post(monkeypatch, sglang_engine_module):
    from unittest.mock import Mock

    engine = _pd_engine(sglang_engine_module)
    worker = _pd_worker(engine)
    post = Mock(return_value=_Response(202, {"worker_id": worker["id"]}))
    get = Mock(return_value=_Response(200, {"workers": [{**worker, "is_healthy": False}]}))
    monkeypatch.setattr(sglang_engine_module.requests, "post", post)
    monkeypatch.setattr(sglang_engine_module.requests, "get", get)
    monkeypatch.setattr(sglang_engine_module, "time", _Clock())

    assert not engine.register_to_router()
    assert engine._router_registration_pending
    get.return_value = _Response(200, {"workers": [worker]})
    assert engine.register_to_router()
    assert post.call_count == 1
    assert not engine._router_registration_pending


@pytest.mark.parametrize("invalid", ["duplicate", "wrong_id", "wrong_role", "wrong_bootstrap"])
def test_pd_recovery_never_publishes_mismatched_registration(monkeypatch, sglang_engine_module, invalid):
    from unittest.mock import Mock

    engine = _pd_engine(sglang_engine_module)
    worker = _pd_worker(engine)
    registered = dict(worker)
    if invalid == "wrong_id":
        registered["id"] = "different-registration"
    elif invalid == "wrong_role":
        registered["worker_type"] = "decode"
    elif invalid == "wrong_bootstrap":
        registered["bootstrap_port"] = 9001
    workers = [registered, registered] if invalid == "duplicate" else [registered]
    monkeypatch.setattr(
        sglang_engine_module.requests, "post", Mock(return_value=_Response(202, {"worker_id": worker["id"]}))
    )
    monkeypatch.setattr(sglang_engine_module.requests, "get", Mock(return_value=_Response(200, {"workers": workers})))

    assert not engine.register_to_router()
    assert engine._router_registration_pending
    assert engine._router_worker_id == worker["id"]


def test_required_pd_registration_needs_router(sglang_engine_module):
    engine = _pd_engine(sglang_engine_module)
    engine.router_ip = None
    assert not engine.register_to_router()


def test_pd_shutdown_kills_owned_server_even_if_unregister_raises(monkeypatch, sglang_engine_module):
    from unittest.mock import Mock

    engine = _pd_engine(sglang_engine_module)
    engine.args.rollout_external = False
    engine.process = SimpleNamespace(pid=123)
    unregister = Mock(side_effect=RuntimeError("router is unavailable"))
    killed = Mock()
    monkeypatch.setattr(engine, "unregister_from_router", unregister)
    monkeypatch.setattr(sglang_engine_module, "kill_process_tree", killed)
    with pytest.raises(RuntimeError, match="router is unavailable"):
        engine.shutdown()
    unregister.assert_called_once_with(timeout=5.0)
    killed.assert_called_once_with(123)
    engine.process = None  # Do not exercise the destructor with the fake pid.


@pytest.mark.parametrize(
    "response,pending,post_count",
    [
        pytest.param(ReadTimeout("accepted but response lost"), True, 1, id="lost-response"),
        pytest.param(ConnectTimeout("not connected"), False, 2, id="connect-timeout"),
        pytest.param(_Response(400), False, 2, id="bad-request"),
        pytest.param(
            _Response(500, {"error": "Job queue not initialized", "code": "INTERNAL_SERVER_ERROR"}),
            False,
            2,
            id="queue-rejected",
        ),
        pytest.param(_Response(500), True, 1, id="unknown-server-error"),
        pytest.param(_Response(503), True, 1, id="gateway-unavailable"),
        pytest.param(_Response(408), True, 1, id="gateway-timeout"),
    ],
)
def test_pd_registration_retries_only_unsubmitted_requests(
    monkeypatch, sglang_engine_module, response, pending, post_count
):
    from unittest.mock import Mock

    engine = _pd_engine(sglang_engine_module)
    worker = _pd_worker(engine)
    post = Mock(side_effect=[response, _Response(202, {"worker_id": worker["id"]})])
    monkeypatch.setattr(sglang_engine_module.requests, "post", post)
    monkeypatch.setattr(sglang_engine_module.requests, "get", Mock(return_value=_Response(200, {"workers": [worker]})))

    assert not engine.register_to_router()
    assert engine._router_registration_pending is pending
    assert engine.register_to_router()
    assert post.call_count == post_count
    assert not engine._router_registration_pending
    assert engine._router_worker_id == worker["id"]


def test_pd_dead_static_worker_removal_uses_retained_identity(monkeypatch, sglang_engine_module):
    worker = {
        "id": "static-p",
        "url": "http://worker:8000",
        "worker_type": "prefill",
        "bootstrap_port": 9000,
        "is_healthy": True,
    }
    requests = _RouterRequests(worker_lists=[[worker], []])
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    cleanup = sglang_engine_module.RouterWorkerCleanup(
        "dead-actor",
        worker_id="static-p",
        pd_worker_type="prefill",
        bootstrap_port=9000,
    )
    assert sglang_engine_module.remove_dead_router_worker("http://router:3000", worker["url"], cleanup)
    assert requests.deletes == ["http://router:3000/workers/static-p"]


@pytest.mark.parametrize("mismatch", ["id", "role", "bootstrap", "url"])
def test_pd_dead_static_cleanup_never_removes_another_worker(monkeypatch, sglang_engine_module, mismatch):
    worker = {
        "id": "static-p",
        "url": "http://worker:8000",
        "worker_type": "prefill",
        "bootstrap_port": 9000,
        "is_healthy": False,
    }
    key = {"id": "id", "role": "worker_type", "bootstrap": "bootstrap_port", "url": "url"}[mismatch]
    worker[key] = {"id": "other-id", "role": "decode", "bootstrap": 9001, "url": "http://other:8000"}[mismatch]
    requests = _RouterRequests(worker_lists=[[worker]])
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    cleanup = sglang_engine_module.RouterWorkerCleanup(
        "dead-actor",
        worker_id="static-p",
        pd_worker_type="prefill",
        bootstrap_port=9000,
    )
    assert not sglang_engine_module.remove_dead_router_worker("http://router:3000", "http://worker:8000", cleanup)
    assert requests.deletes == []


def test_pd_replacement_dying_before_init_return_is_removed_by_actor_label(monkeypatch, sglang_engine_module):
    worker = {
        "id": "replacement-p",
        "url": "http://worker:8000",
        "worker_type": "prefill",
        "bootstrap_port": 9000,
        "is_healthy": True,
        "metadata": {"relax_actor_id": "replacement-actor"},
    }
    requests = _RouterRequests(worker_lists=[[worker], []])
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    cleanup = sglang_engine_module.RouterWorkerCleanup(
        "replacement-actor",
        pd_worker_type="prefill",
        bootstrap_port=9000,
    )
    assert sglang_engine_module.remove_dead_router_worker("http://router:3000", worker["url"], cleanup)
    assert cleanup.worker_id == "replacement-p"
    assert requests.deletes == ["http://router:3000/workers/replacement-p"]


@pytest.mark.parametrize("new_url", ["http://worker:8000", "http://worker:8000@0"])
def test_pd_id_cleanup_rejects_url_shared_with_another_generation(monkeypatch, sglang_engine_module, new_url):
    old = {
        "id": "static-p",
        "url": "http://worker:8000",
        "worker_type": "prefill",
        "bootstrap_port": 9000,
        "is_healthy": False,
    }
    requests = _RouterRequests(worker_lists=[[old, {**old, "id": "new-p", "url": new_url}]])
    monkeypatch.setattr(sglang_engine_module, "requests", requests)
    cleanup = sglang_engine_module.RouterWorkerCleanup(
        "dead-actor",
        worker_id="static-p",
        pd_worker_type="prefill",
        bootstrap_port=9000,
    )
    assert not sglang_engine_module.remove_dead_router_worker("http://router:3000", old["url"], cleanup)
    assert requests.deletes == []
