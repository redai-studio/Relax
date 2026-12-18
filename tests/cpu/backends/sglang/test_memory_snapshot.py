# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Unit tests for the SGLang engine-side memory snapshot recorder.

The recorder runs inside SGLang server/scheduler subprocesses, so these tests
drive it with a fake device module (no GPU / no SGLang install required) and
check the behaviors that matter in production: env-gated recording, one-shot
dump on a request counter, crash-path dump, and the FastAPI dump route.
"""

import asyncio
import sys
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from relax.backends.sglang import memory_snapshot


class _FakeDeviceMemory:
    """Mimics ``torch.cuda/npu.memory``: records calls, dumps to a path."""

    def __init__(self, *, fail_dump=False):
        self.record_calls = []
        self.dump_paths = []
        self.fail_dump = fail_dump

    def _record_memory_history(self, **kwargs):
        self.record_calls.append(kwargs)

    def _dump_snapshot(self, path):
        if self.fail_dump:
            raise RuntimeError("simulated dump failure")
        self.dump_paths.append(path)


def _install_fake_device(monkeypatch, device_memory):
    fake_device = SimpleNamespace(memory=device_memory)
    monkeypatch.setattr(memory_snapshot, "get_torch_device_module", lambda: fake_device)
    return fake_device


def _install_missing_memory_device(monkeypatch):
    monkeypatch.setattr(memory_snapshot, "get_torch_device_module", lambda: SimpleNamespace())


def test_start_skips_backends_without_memory_history_apis(monkeypatch):
    _install_missing_memory_device(monkeypatch)
    recorder = memory_snapshot.SGLangMemoryHistory(dump_dir="unused", tag="t")
    assert recorder.start() is False
    assert not recorder.recording
    assert recorder.dump("oom") == ""


def test_oom_observer_needs_active_usable_cuda_backend(monkeypatch, tmp_path):
    """The CUDA observer attach initializes the CUDA runtime and raises on
    driverless hosts (CPU CI), so it must stay skipped unless the active device
    module really is torch.cuda *and* CUDA is usable."""
    attached = []
    monkeypatch.setattr(
        memory_snapshot.torch._C, "_cuda_attach_out_of_memory_observer", attached.append, raising=False
    )

    # A non-CUDA backend (fake here, NPU in production) must never reach the CUDA observer.
    device_memory = _FakeDeviceMemory()
    _install_fake_device(monkeypatch, device_memory)
    recorder = memory_snapshot.SGLangMemoryHistory(dump_dir=str(tmp_path), tag="t")
    assert recorder.start() is True
    recorder.stop_recording()
    assert attached == []

    # The real torch.cuda backend on a driverless host must skip the attach too.
    monkeypatch.setattr(memory_snapshot, "get_torch_device_module", lambda: memory_snapshot.torch.cuda)
    monkeypatch.setattr(memory_snapshot.torch.cuda.memory, "_record_memory_history", lambda **kwargs: None)
    monkeypatch.setattr(memory_snapshot.torch.cuda, "is_available", lambda: False)
    recorder = memory_snapshot.SGLangMemoryHistory(dump_dir=str(tmp_path), tag="t")
    assert recorder.start() is True
    recorder.stop_recording()
    assert attached == []


def test_start_records_history_and_dumps_to_tagged_file(monkeypatch, tmp_path):
    device_memory = _FakeDeviceMemory()
    _install_fake_device(monkeypatch, device_memory)
    recorder = memory_snapshot.SGLangMemoryHistory(dump_dir=str(tmp_path), tag="SGLangEngine_engine0_host_17500")
    assert recorder.start() is True
    assert recorder.recording
    assert device_memory.record_calls == [{"max_entries": memory_snapshot._MAX_HISTORY_ENTRIES, "stacks": "all"}]

    path = recorder.dump("oom")
    assert path in device_memory.dump_paths
    assert path.startswith(str(tmp_path))
    assert "memory_snapshot_time" in path
    assert "SGLangEngine_engine0_host_17500" in path
    assert "oom" in path

    recorder.stop_recording()
    assert {"enabled": None} in device_memory.record_calls


def test_dump_survives_backend_failure_and_stays_noop_after_stop(monkeypatch, tmp_path):
    device_memory = _FakeDeviceMemory(fail_dump=True)
    _install_fake_device(monkeypatch, device_memory)
    recorder = memory_snapshot.SGLangMemoryHistory(dump_dir=str(tmp_path), tag="t")
    assert recorder.start() is True
    assert recorder.dump("oom") == ""  # a failed diagnostic dump must not raise
    recorder.stop_recording()
    assert recorder.dump("oom") == ""  # no-op once recording stopped
    assert recorder.stop_recording() is None  # idempotent


def test_dump_on_error_lands_history_and_disables_recording(monkeypatch, tmp_path):
    device_memory = _FakeDeviceMemory()
    _install_fake_device(monkeypatch, device_memory)
    recorder = memory_snapshot.SGLangMemoryHistory(dump_dir=str(tmp_path), tag="t")
    assert recorder.start() is True
    recorder.dump_on_error()
    assert len(device_memory.dump_paths) == 1
    assert "on_error" in device_memory.dump_paths[0]
    assert not recorder.recording
    assert {"enabled": None} in device_memory.record_calls


def test_poller_dumps_once_on_request_counter_then_stops(monkeypatch, tmp_path):
    device_memory = _FakeDeviceMemory()
    _install_fake_device(monkeypatch, device_memory)
    recorder = memory_snapshot.SGLangMemoryHistory(dump_dir=str(tmp_path), tag="t", poll_interval_s=0.01)
    assert recorder.start() is True

    trigger = tmp_path / "dump_request_t"
    trigger.write_text(str(time.time_ns()))

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not device_memory.dump_paths:
        time.sleep(0.01)
    assert len(device_memory.dump_paths) == 1
    assert "requested" in device_memory.dump_paths[0]
    assert not recorder.recording
    assert {"enabled": None} in device_memory.record_calls

    recorder._poller.join(timeout=5.0)
    assert not recorder._poller.is_alive()


def test_poller_forwards_requested_step_to_dump_filename(monkeypatch, tmp_path):
    device_memory = _FakeDeviceMemory()
    _install_fake_device(monkeypatch, device_memory)
    recorder = memory_snapshot.SGLangMemoryHistory(dump_dir=str(tmp_path), tag="t", poll_interval_s=0.01)
    assert recorder.start() is True

    (tmp_path / "dump_request_t").write_text(f"{time.time_ns()}:4")

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not device_memory.dump_paths:
        time.sleep(0.01)
    assert len(device_memory.dump_paths) == 1
    assert "step4_" in device_memory.dump_paths[0]
    assert "requested" in device_memory.dump_paths[0]


def test_stale_or_malformed_trigger_content_is_ignored(monkeypatch, tmp_path):
    device_memory = _FakeDeviceMemory()
    _install_fake_device(monkeypatch, device_memory)
    recorder = memory_snapshot.SGLangMemoryHistory(dump_dir=str(tmp_path), tag="t", poll_interval_s=0.01)
    assert recorder.start() is True
    # Malformed content and a *decreasing* counter must not trigger a dump.
    (tmp_path / "dump_request_t").write_text("not-a-counter")
    recorder._last_counter = 10
    (tmp_path / "dump_request_t").write_text("5")
    time.sleep(0.1)
    assert device_memory.dump_paths == []
    assert recorder.recording
    recorder.stop_recording()


def test_from_env_reads_relax_env_vars(monkeypatch, tmp_path):
    monkeypatch.setenv("RELAX_SGLANG_MEMORY_SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setenv("RELAX_SGLANG_MEMORY_SNAPSHOT_TAG", "env-tag")
    recorder = memory_snapshot.SGLangMemoryHistory.from_env()
    assert recorder._dump_dir == str(tmp_path)
    assert recorder._tag == "env-tag"


@pytest.mark.parametrize(
    ("rank_env", "base_env", "tp_rank", "expected"),
    [
        # Unset/empty records every scheduler, regardless of base.
        ("", None, 0, True),
        ("", "8", 7, True),
        # Single engine spanning the node (base=0): card id == tp_rank.
        ("0", "0", 0, True),
        ("0", "0", 7, False),
        ("0,3", "0", 3, True),
        ("0,3", "0", 1, False),
        # Two engines sharing the node (second engine starts at card 8):
        # RELAX_PROFILE_RANKS selects by physical card, not per-engine TP rank.
        ("0", "8", 0, False),  # engine 1's TP0 is on card 8, not card 0
        ("8", "8", 0, True),
        ("15", "8", 7, True),
        ("8", "8", 7, False),  # engine 1's TP7 is on card 15, not card 8
        # Missing base falls back to 0 (card == tp_rank).
        ("0", None, 0, True),
        ("0", None, 3, False),
        # Malformed or empty rank sets fail open.
        ("not-ranks", "8", 0, True),
        (",", "8", 3, True),
    ],
)
def test_scheduler_rank_selected_filters_by_physical_card(monkeypatch, rank_env, base_env, tp_rank, expected):
    monkeypatch.setenv("RELAX_PROFILE_RANKS", rank_env)
    if base_env is None:
        monkeypatch.delenv("RELAX_SGLANG_BASE_GPU_ID", raising=False)
    else:
        monkeypatch.setenv("RELAX_SGLANG_BASE_GPU_ID", base_env)
    assert memory_snapshot.scheduler_rank_selected(tp_rank) is expected


def test_write_dump_request_writes_increasing_counters(monkeypatch, tmp_path):
    monkeypatch.setenv("RELAX_SGLANG_MEMORY_SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setenv("RELAX_SGLANG_MEMORY_SNAPSHOT_TAG", "t")
    first = memory_snapshot.write_dump_request(rollout_id=3)
    second = memory_snapshot.write_dump_request(rollout_id=4)
    assert first is not None and second is not None
    assert second > first
    assert (tmp_path / "dump_request_t").read_text() == f"{second}:4"
    assert not list(tmp_path.glob("dump_request_t.tmp"))
    # Without a rollout id the trigger stays a plain counter.
    plain = memory_snapshot.write_dump_request()
    assert plain is not None and plain > second
    assert (tmp_path / "dump_request_t").read_text() == str(plain)


def test_write_dump_request_without_tag_returns_none(monkeypatch, tmp_path):
    monkeypatch.setenv("RELAX_SGLANG_MEMORY_SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.delenv("RELAX_SGLANG_MEMORY_SNAPSHOT_TAG", raising=False)
    assert memory_snapshot.write_dump_request() is None
    assert not list(tmp_path.glob("dump_request_*"))


def _install_fake_http_server(monkeypatch):
    add_api_route = Mock()
    app = SimpleNamespace(routes=[], add_api_route=add_api_route)
    http_server = ModuleType("sglang.srt.entrypoints.http_server")
    http_server.app = app
    monkeypatch.setitem(sys.modules, http_server.__name__, http_server)
    return app, add_api_route


def test_install_route_adds_post_endpoint_once(monkeypatch):
    app, add_api_route = _install_fake_http_server(monkeypatch)
    assert memory_snapshot.install_dump_memory_snapshot_route() is True
    add_api_route.assert_called_once()
    path, endpoint = add_api_route.call_args.args
    assert path == memory_snapshot._DUMP_ROUTE_PATH
    assert add_api_route.call_args.kwargs["methods"] == ["POST"]
    assert endpoint.__name__ == "relax_dump_memory_snapshot"

    # Idempotent: the route path is already registered.
    app.routes.append(SimpleNamespace(path=memory_snapshot._DUMP_ROUTE_PATH))
    assert memory_snapshot.install_dump_memory_snapshot_route() is True
    assert add_api_route.call_count == 1


def test_install_route_survives_missing_sglang_http_server(monkeypatch):
    monkeypatch.setitem(sys.modules, "sglang.srt.entrypoints.http_server", None)  # None => ImportError on import
    assert memory_snapshot.install_dump_memory_snapshot_route() is False


def test_route_endpoint_writes_dump_request(monkeypatch, tmp_path):
    monkeypatch.setenv("RELAX_SGLANG_MEMORY_SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setenv("RELAX_SGLANG_MEMORY_SNAPSHOT_TAG", "t")
    _app, add_api_route = _install_fake_http_server(monkeypatch)
    assert memory_snapshot.install_dump_memory_snapshot_route() is True
    endpoint = add_api_route.call_args.args[1]

    # FastAPI awaits coroutine endpoints; drive it through a real event loop.
    payload = asyncio.run(endpoint(rollout_id=2))
    assert payload["success"] is True
    counter, step = (tmp_path / "dump_request_t").read_text().split(":")
    assert payload["dump_request"] == int(counter)
    assert step == "2"

    # A missing rollout id (default -1) still records a plain-counter request.
    payload = asyncio.run(endpoint())
    assert payload["success"] is True
    assert ":" not in (tmp_path / "dump_request_t").read_text()
