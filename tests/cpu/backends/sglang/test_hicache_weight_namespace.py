# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import socket
import threading
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from requests import HTTPError

from relax.backends.sglang.hicache_weight_namespace import HiCacheWeightNamespace


@pytest.fixture
def endpoint():
    initial = {
        "hicache_storage_backend": "mooncake",
        "hicache_storage_backend_extra_config": json.dumps(
            {
                "master_server_address": "127.0.0.1:1234",
                "global_segment_size": 0,
                "extra_backend_tag": "unique-run-layout-v1",
                "relax_weight_versioned_cache": True,
            }
        ),
    }
    state = SimpleNamespace(workers=[deepcopy(initial), deepcopy(initial)], mode=None, mutations=[], flush_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body, code=200):
            data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            assert self.headers["Authorization"] == "Bearer unit-test-admin"
            if self.path == "/flush_cache":
                state.mutations.append("flush")
                self.reply(
                    "Cache flushed.\n" if state.flush_ok else "A DP rank is busy.", 200 if state.flush_ok else 400
                )
                return
            assert self.path == "/server_info"
            self.reply({"dp_size": 2, "internal_states": state.workers})

        def do_POST(self):
            assert self.headers["Authorization"] == "Bearer unit-test-admin"
            json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.mutations.append(self.path.lstrip("/"))
            self.reply({"success": True})

        def do_DELETE(self):
            assert self.headers["Authorization"] == "Bearer unit-test-admin"
            assert self.path == "/hicache/storage-backend"
            state.mutations.append("detach")
            if state.mode == "detach_error":
                self.reply({"success": False}, 503)
                return
            for worker in state.workers:
                worker["hicache_storage_backend"] = None
                worker["hicache_storage_backend_extra_config"] = None
            if state.mode == "detach_lost_ack":
                self.connection.shutdown(socket.SHUT_RDWR)
                self.connection.close()
            else:
                self.reply("HiCache storage backend detached.\n")

        def do_PUT(self):
            assert self.headers["Authorization"] == "Bearer unit-test-admin"
            assert self.path == "/hicache/storage-backend"
            state.mutations.append("attach")
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            for worker in state.workers[:1] if state.mode == "partial_attach" else state.workers:
                worker["hicache_storage_backend"] = body["hicache_storage_backend"]
                worker["hicache_storage_backend_extra_config"] = body["hicache_storage_backend_extra_config_json"]
            if state.mode == "attach_lost_ack":
                self.connection.shutdown(socket.SHUT_RDWR)
                self.connection.close()
            else:
                self.reply("HiCache storage backend attached.\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield (
            HiCacheWeightNamespace(
                f"http://127.0.0.1:{server.server_port}", admin_api_key="unit-test-admin", timeout=2
            ),
            state,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
        assert not thread.is_alive()


def test_namespace_advances_only_at_weight_update_and_is_idempotent(endpoint):
    client, state = endpoint
    first = client.prepare("1")
    assert state.mutations == ["detach", "attach"]
    assert all(
        json.loads(w["hicache_storage_backend_extra_config"])["extra_backend_tag"] == first["namespace"]
        for w in state.workers
    )
    assert client.prepare("1") == first
    assert state.mutations == ["detach", "attach"]
    second = client.prepare("2")
    assert second["namespace"] != first["namespace"]
    assert len(state.mutations) == 4
    with pytest.raises(ValueError, match="older"):
        client.prepare("1")
    assert len(state.mutations) == 4


@pytest.mark.parametrize("mode", ["attach_lost_ack", "detach_lost_ack"])
def test_lost_ack_is_resolved_by_all_dp_readback_without_replay(endpoint, mode):
    client, state = endpoint
    state.mode = mode
    receipt = client.prepare("1")
    assert receipt["dp_count"] == 2
    assert state.mutations == ["detach", "attach"]


def test_partial_dp_attach_does_not_publish_success(endpoint):
    client, state = endpoint
    state.mode = "partial_attach"
    with pytest.raises(RuntimeError, match="every Attention-DP"):
        client.prepare("1")
    assert state.mutations == ["detach", "attach"]
    state.mode = None
    assert client.prepare("1")["dp_count"] == 2


def test_detach_failure_never_attaches_or_advances(endpoint):
    client, state = endpoint
    state.mode = "detach_error"
    with pytest.raises(HTTPError):
        client.prepare("1")
    assert state.mutations == ["detach"]
    assert all(w["hicache_storage_backend"] == "mooncake" for w in state.workers)


def test_missing_dp_readback_fails_before_any_mutation(endpoint):
    client, state = endpoint
    state.workers.pop()
    with pytest.raises(RuntimeError, match="every HiCache"):
        client.prepare("1")
    assert state.mutations == []


@pytest.mark.parametrize("version", ["", "0", "01", "-1", None])
def test_invalid_version_cannot_mutate_cache(endpoint, version):
    client, state = endpoint
    with pytest.raises(ValueError, match="DCS weight version"):
        client.prepare(version)
    assert state.mutations == []


def test_recreated_client_cannot_roll_back_a_live_namespace(endpoint):
    client, state = endpoint
    client.prepare("2")
    replacement = HiCacheWeightNamespace(client.base_url, admin_api_key="unit-test-admin", timeout=2)
    with pytest.raises(ValueError, match="older"):
        replacement.prepare("1")
    assert state.mutations == ["detach", "attach"]


def test_dcs_proxy_authenticates_flush_and_weight_control(endpoint, tmp_path, monkeypatch):
    from relax.distributed.checkpoint_service.backends.device_direct import RolloutEngine

    client, state = endpoint
    key = tmp_path / "admin.key"
    key.write_text("unit-test-admin")
    key.chmod(0o600)
    monkeypatch.setenv("RELAX_HICACHE_ADMIN_KEY_FILE", str(key))
    host, port = client.base_url.removeprefix("http://").split(":")
    cls = RolloutEngine.__ray_metadata__.modified_class
    engine = cls(0, {"ip": host, "port": int(port), "metadata": {"weight_versioned_hicache": True}})
    engine.make_request("/pause_generation")
    engine.flush_cache(weight_version="1")
    engine.make_request("/update_weights_from_distributed", {"weight_version": "1"})
    engine.make_request("/continue_generation")
    assert state.mutations == [
        "pause_generation",
        "flush",
        "detach",
        "attach",
        "update_weights_from_distributed",
        "continue_generation",
    ]


def test_private_admin_key_is_required(tmp_path, monkeypatch):
    from relax.backends.sglang.hicache_weight_namespace import load_hicache_admin_key

    key = tmp_path / "admin.key"
    key.write_text("private")
    monkeypatch.setenv("RELAX_HICACHE_ADMIN_KEY_FILE", str(key))
    key.chmod(0o644)
    with pytest.raises(ValueError, match="private"):
        load_hicache_admin_key()
    key.chmod(0o600)
    assert load_hicache_admin_key() == "private"


def test_dcs_proxy_uses_sglang_admin_env_for_non_hicache(endpoint, monkeypatch):
    from relax.distributed.checkpoint_service.backends import device_direct

    client, state = endpoint
    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "unit-test-admin")
    host, port = client.base_url.removeprefix("http://").split(":")
    # Keep the production key resolution and HTTP client. Only replace Ray scheduling.
    cls = device_direct.RolloutEngine.__ray_metadata__.modified_class
    local_actor = SimpleNamespace(options=lambda **kwargs: SimpleNamespace(remote=cls))
    monkeypatch.setattr(device_direct, "RolloutEngine", local_actor)
    backend = object.__new__(device_direct.DeviceDirectBackend)
    backend.args = SimpleNamespace(train_backend="megatron", enable_affinity=False)
    backend.rollout_engines = {}
    backend._create_rollout_engines({0: {"ip": host, "port": int(port), "metadata": {}}})
    engine = backend.rollout_engines[0]
    assert engine._admin_request_kwargs == {"headers": {"Authorization": "Bearer unit-test-admin"}}
    engine.make_request("/init_weights_update_group", {})
    assert state.mutations == ["init_weights_update_group"]


def test_engine_control_authenticates_pause_flush_and_resume(endpoint):
    from relax.backends.sglang.sglang_engine import SGLangEngine

    client, state = endpoint
    engine = object.__new__(SGLangEngine)
    engine.node_rank = 0
    engine.server_host, port = client.base_url.removeprefix("http://").split(":")
    engine.server_port = int(port)
    engine._admin_request_kwargs = {"headers": {"Authorization": "Bearer unit-test-admin"}}
    engine.pause_generation(timeout=2)
    engine.flush_cache(timeout_s=2)
    engine._make_request("post_process_weights", {}, timeout=2)
    engine.continue_generation(timeout=2)
    assert state.mutations == ["pause_generation", "flush", "post_process_weights", "continue_generation"]


def test_existing_proxy_cannot_roll_back_a_newer_live_namespace(endpoint):
    client, state = endpoint
    client.prepare("1")
    replacement = HiCacheWeightNamespace(client.base_url, admin_api_key="unit-test-admin", timeout=2)
    replacement.prepare("3")
    with pytest.raises(ValueError, match="older"):
        client.prepare("2")
    assert state.mutations == ["detach", "attach", "detach", "attach"]


def test_dcs_flush_failure_never_rotates_hicache_namespace(endpoint, tmp_path, monkeypatch):
    from relax.distributed.checkpoint_service.backends.device_direct import RolloutEngine

    client, state = endpoint
    state.flush_ok = False
    key = tmp_path / "admin.key"
    key.write_text("unit-test-admin")
    key.chmod(0o600)
    monkeypatch.setenv("RELAX_HICACHE_ADMIN_KEY_FILE", str(key))
    host, port = client.base_url.removeprefix("http://").split(":")
    engine = RolloutEngine.__ray_metadata__.modified_class(
        0, {"ip": host, "port": int(port), "metadata": {"weight_versioned_hicache": True}}
    )
    with pytest.raises(TimeoutError, match="flushing cache"):
        engine.flush_cache(weight_version="1")
    assert state.mutations and set(state.mutations) == {"flush"}
