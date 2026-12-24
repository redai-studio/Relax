# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Unit tests for the SGLang engine-side memory snapshot recorder.

The recorder runs inside SGLang server/scheduler subprocesses, so these tests
drive it with a fake device module (no GPU / no SGLang install required) and
check the behaviors that matter in production: env-gated recording, one-shot
dump on a request counter, crash-path dump, and the FastAPI dump route.
"""

import asyncio
import os
import sys
import threading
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

    # A non-CUDA backend (fake here, NPU in production) must never reach the
    # CUDA observer — even with CUDA usable, so dropping the backend check
    # fails here rather than only on hosts where is_available() coincides
    # with False (CPU CI).
    device_memory = _FakeDeviceMemory()
    _install_fake_device(monkeypatch, device_memory)
    monkeypatch.setattr(memory_snapshot.torch.cuda, "is_available", lambda: True)
    recorder = memory_snapshot.SGLangMemoryHistory(dump_dir=str(tmp_path), tag="t")
    assert recorder.start() is True
    recorder.stop_recording()
    assert attached == []

    # The real torch.cuda backend attaches exactly once when CUDA is usable,
    # so deleting or breaking the attach call fails here.
    monkeypatch.setattr(memory_snapshot, "get_torch_device_module", lambda: memory_snapshot.torch.cuda)
    monkeypatch.setattr(memory_snapshot.torch.cuda.memory, "_record_memory_history", lambda **kwargs: None)
    monkeypatch.setattr(memory_snapshot.torch.cuda, "is_available", lambda: True)
    recorder = memory_snapshot.SGLangMemoryHistory(dump_dir=str(tmp_path), tag="t")
    assert recorder.start() is True
    recorder.stop_recording()
    assert len(attached) == 1

    # A driverless host (is_available False) never attaches, and a second
    # recorder never double-registers.
    monkeypatch.setattr(memory_snapshot.torch.cuda, "is_available", lambda: False)
    recorder = memory_snapshot.SGLangMemoryHistory(dump_dir=str(tmp_path), tag="t")
    assert recorder.start() is True
    recorder.stop_recording()
    assert len(attached) == 1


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


def test_failed_stop_keeps_recording_state_honest_until_accepted(monkeypatch, tmp_path):
    """A failed disable must not report stopped: the allocator is likely still
    recording, so a retry stays possible and dumps keep landing."""
    device_memory = _FakeDeviceMemory()
    _install_fake_device(monkeypatch, device_memory)
    recorder = memory_snapshot.SGLangMemoryHistory(dump_dir=str(tmp_path), tag="t")
    assert recorder.start() is True

    original = device_memory._record_memory_history

    def fail_disable(**_kwargs):
        raise RuntimeError("cannot disable")

    monkeypatch.setattr(device_memory, "_record_memory_history", fail_disable)
    recorder.stop_recording()
    assert recorder.recording is True  # the state stays honest...
    assert recorder.dump("oom") != ""  # ...so the OOM path still dumps
    # Once the backend accepts, the retry drops the flag and clears the marker.
    monkeypatch.setattr(device_memory, "_record_memory_history", original)
    recorder.stop_recording()
    assert recorder.recording is False
    assert {"enabled": None} in device_memory.record_calls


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


def test_poller_publishes_live_and_done_markers(monkeypatch, tmp_path):
    """The dump route holds its response on the live/done handshake, so the
    markers must exist exactly while recording: one live marker per recording
    scheduler, one done marker per consumed request, live removed on stop."""
    device_memory = _FakeDeviceMemory()
    _install_fake_device(monkeypatch, device_memory)
    recorder = memory_snapshot.SGLangMemoryHistory(dump_dir=str(tmp_path), tag="t", poll_interval_s=0.01)
    assert recorder.start() is True
    live_marker = tmp_path / f"dump_live_t_{os.getpid()}"
    assert live_marker.exists()

    (tmp_path / "dump_request_t").write_text("7:2")
    done_marker = tmp_path / f"dump_done_t_{os.getpid()}_7"
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not done_marker.exists():
        time.sleep(0.01)
    assert done_marker.exists()

    recorder._poller.join(timeout=5.0)
    assert not recorder._poller.is_alive()
    assert not live_marker.exists()  # removed once recording stopped


def test_live_markers_of_dead_schedulers_are_not_waited_for(monkeypatch, tmp_path):
    """A crashed-and-restarted engine leaves stale live markers behind; the
    dump route must not burn its whole budget waiting for them."""
    (tmp_path / f"dump_live_t_{os.getpid()}").touch()
    (tmp_path / "dump_live_t_999999999").touch()  # pid of a scheduler that died
    (tmp_path / "dump_live_t_not-a-pid").touch()  # unparsable: waited for
    # No /proc (e.g. Windows): every marker conservatively counts as alive.
    if not os.path.isdir("/proc"):
        expected = {str(os.getpid()), "999999999", "not-a-pid"}
    else:
        expected = {str(os.getpid()), "not-a-pid"}
    assert memory_snapshot._live_recording_marker_ids(str(tmp_path), "t") == expected


def test_dump_confirmation_and_failure_ids_track_this_counter(tmp_path):
    """The dump handshake waits on id sets per counter: an older round's
    markers must not count for the current one, and failed dumps are tracked
    separately from confirmed ones."""
    (tmp_path / "dump_done_t_10_9").touch()
    (tmp_path / "dump_done_t_10_8").touch()  # the previous counter: not this round
    (tmp_path / "dump_done_t_11_9").touch()
    (tmp_path / "dump_failed_t_12_9").touch()
    (tmp_path / "dump_failed_t_13_8").touch()
    assert memory_snapshot._dump_confirmation_ids(str(tmp_path), "t", 9) == {"10", "11"}
    assert memory_snapshot._dump_failure_ids(str(tmp_path), "t", 9) == {"12"}
    assert memory_snapshot._dump_confirmation_ids(str(tmp_path), "t", 8) == {"10"}
    assert memory_snapshot._dump_failure_ids(str(tmp_path), "t", 8) == {"13"}


def test_stale_or_malformed_trigger_content_is_ignored(monkeypatch, tmp_path):
    """A trigger file left by a previous run (e.g. an engine restarted on the
    same host:port) must not read as a fresh request, and neither must
    malformed content nor a counter below the adopted baseline."""
    device_memory = _FakeDeviceMemory()
    _install_fake_device(monkeypatch, device_memory)
    # The poller must actually observe each written value before the next
    # overwrite, otherwise the assertions below prove nothing.
    observed = []
    recorder = memory_snapshot.SGLangMemoryHistory(dump_dir=str(tmp_path), tag="t", poll_interval_s=0.01)
    original_read = recorder._read_dump_request

    def spy_read():
        try:
            observed.append((tmp_path / "dump_request_t").read_text())
        except OSError:
            observed.append(None)
        return original_read()

    monkeypatch.setattr(recorder, "_read_dump_request", spy_read)
    (tmp_path / "dump_request_t").write_text("5")  # stale file from the previous run
    assert recorder.start() is True
    _await_observed(observed, "5", count=3)  # baseline adopted, not consumed

    (tmp_path / "dump_request_t").write_text("not-a-counter")
    _await_observed(observed, "not-a-counter", count=3)
    (tmp_path / "dump_request_t").write_text("3")  # decreasing counter
    _await_observed(observed, "3", count=3)

    assert device_memory.dump_paths == []
    assert recorder.recording
    recorder.stop_recording()
    recorder._poller.join(timeout=5.0)
    assert not recorder._poller.is_alive()


def _await_observed(observed, target, count=1, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if observed.count(target) >= count:
            return
        time.sleep(0.01)
    raise AssertionError(f"poller observed {target!r} only {observed.count(target)}/{count} times: {observed!r}")


def test_from_env_reads_relax_env_vars(monkeypatch, tmp_path):
    monkeypatch.setenv("RELAX_SGLANG_MEMORY_SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setenv("RELAX_SGLANG_MEMORY_SNAPSHOT_TAG", "env-tag")
    device_memory = _FakeDeviceMemory()
    _install_fake_device(monkeypatch, device_memory)
    recorder = memory_snapshot.SGLangMemoryHistory.from_env()
    assert recorder.start() is True
    # The env-configured dir and tag reach the dumped path, not just the fields.
    path = recorder.dump("oom")
    assert path.startswith(str(tmp_path))
    assert "env-tag" in path
    recorder.stop_recording()
    recorder._poller.join(timeout=5.0)
    assert not recorder._poller.is_alive()


@pytest.mark.parametrize(
    ("rank_env", "card_id", "expected"),
    [
        # Unset/empty records every scheduler.
        ("", 0, True),
        ("", 7, True),
        # The card id comes straight from run_scheduler_process's gpu_id
        # parameter (base_gpu_id + pp/tp offsets), so one engine spanning the
        # node and several engines sharing it filter identically.
        ("0", 0, True),
        ("0", 7, False),
        ("0,3", 3, True),
        ("0,3", 1, False),
        ("8", 8, True),
        ("8", 0, False),
        # Malformed or empty rank sets fail open.
        ("not-ranks", 0, True),
        (",", 3, True),
    ],
)
def test_scheduler_card_selected_filters_by_physical_card(monkeypatch, rank_env, card_id, expected):
    monkeypatch.setenv("RELAX_PROFILE_RANKS", rank_env)
    monkeypatch.delenv("RELAX_SGLANG_BASE_GPU_ID", raising=False)
    assert memory_snapshot.scheduler_card_selected(card_id) is expected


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


def _install_fake_auth(monkeypatch, *, decorator=False, registry=False):
    auth = ModuleType("sglang.srt.utils.auth")
    auth.AuthLevel = SimpleNamespace(ADMIN_OPTIONAL="admin_optional")

    def auth_level(level):
        def decorator_(func):
            func._auth_level = level
            return func

        return decorator_

    if decorator:
        auth.auth_level = auth_level
    if registry:
        auth.AUTH_LEVELS = {}
    monkeypatch.setitem(sys.modules, "sglang.srt.utils.auth", auth)
    return auth


def test_route_carries_admin_optional_auth_level(monkeypatch):
    """sglang <=0.5.x reads the auth level off the endpoint: without the
    ADMIN_OPTIONAL marker (the level /start_profile carries), any reachable
    client can trigger large dumps, while --sglang-api-key setups would 401 the
    driver's unauthenticated POST."""
    _app, add_api_route = _install_fake_http_server(monkeypatch)
    auth = _install_fake_auth(monkeypatch, decorator=True)
    assert memory_snapshot.install_dump_memory_snapshot_route() is True
    endpoint = add_api_route.call_args.args[1]
    assert getattr(endpoint, "_auth_level") is auth.AuthLevel.ADMIN_OPTIONAL


def test_route_registers_admin_optional_on_v1_auth_registry(monkeypatch):
    """sglang v1.0.0 resolves auth levels from the static AUTH_LEVELS registry
    instead of endpoint decorators; the route must inject itself there."""
    _app, add_api_route = _install_fake_http_server(monkeypatch)
    auth = _install_fake_auth(monkeypatch, registry=True)
    assert memory_snapshot.install_dump_memory_snapshot_route() is True
    assert auth.AUTH_LEVELS[memory_snapshot._DUMP_ROUTE_PATH] == auth.AuthLevel.ADMIN_OPTIONAL
    endpoint = add_api_route.call_args.args[1]
    assert not hasattr(endpoint, "_auth_level")  # the decorator never wrapped it


def test_await_scheduler_dumps_holds_until_live_schedulers_confirm(monkeypatch, tmp_path):
    """The driver offloads/tears engines down right after the response returns,
    so the route must hold it until *every* still-recording scheduler landed
    its pickle — not just the first half: each scheduler deletes its live
    marker as it stops, right after confirming, so a count-based check returns
    as soon as confirmations catch up with the shrinking live set (TP >= 2)."""
    monkeypatch.setenv("RELAX_SGLANG_MEMORY_SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setenv("RELAX_SGLANG_MEMORY_SNAPSHOT_TAG", "t")
    monkeypatch.setattr(memory_snapshot, "_DUMP_CONFIRM_POLL_S", 0.02)
    # Non-numeric marker ids keep the /proc liveness check out of the way (an
    # unparsable marker is always waited for) and never depend on unrelated
    # pids happening to be alive.
    slow, fast = "slow-scheduler", "fast-scheduler"
    live_slow = tmp_path / f"dump_live_t_{slow}"
    late_done = tmp_path / f"dump_done_t_{slow}_9"
    live_slow.touch()
    # The fast scheduler confirmed and — as a real one does right after —
    # removed its live marker; keeping it would hide the early-return bug.
    (tmp_path / f"dump_done_t_{fast}_9").touch()

    polled = threading.Event()
    original_live_ids = memory_snapshot._live_recording_marker_ids

    def spy_live_ids(dump_dir, tag):
        alive = original_live_ids(dump_dir, tag)
        polled.set()
        return alive

    monkeypatch.setattr(memory_snapshot, "_live_recording_marker_ids", spy_live_ids)

    async def scenario():
        waiter = asyncio.create_task(memory_snapshot._await_scheduler_dumps(9))
        # The waiter polled the live markers while the slow scheduler's
        # confirmation is still missing: it really holds the response.
        await asyncio.to_thread(polled.wait, 5.0)
        assert not late_done.exists()
        assert not waiter.done()
        late_done.touch()
        return await asyncio.wait_for(waiter, timeout=5.0)

    assert asyncio.run(asyncio.wait_for(scenario(), timeout=10.0)) == 0


def test_await_scheduler_dumps_returns_without_live_schedulers(monkeypatch, tmp_path):
    monkeypatch.setenv("RELAX_SGLANG_MEMORY_SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setenv("RELAX_SGLANG_MEMORY_SNAPSHOT_TAG", "t")
    # Nothing records (e.g. every scheduler filtered out by RELAX_PROFILE_RANKS).
    asyncio.run(memory_snapshot._await_scheduler_dumps(9))


def test_await_scheduler_dumps_treats_failed_markers_as_final_answers(monkeypatch, tmp_path):
    """A scheduler that already wrote its dump_failed marker — but whose live
    marker survived (the failed→stop_recording window, or a stop that itself
    failed) — gave its final answer: the wait must release immediately with the
    failure count instead of burning the whole confirm budget on it."""
    monkeypatch.setenv("RELAX_SGLANG_MEMORY_SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setenv("RELAX_SGLANG_MEMORY_SNAPSHOT_TAG", "t")
    stuck, healthy = "stuck-scheduler", "healthy-scheduler"
    (tmp_path / f"dump_live_t_{stuck}").touch()
    (tmp_path / f"dump_failed_t_{stuck}_9").touch()
    (tmp_path / f"dump_done_t_{healthy}_9").touch()

    async def scenario():
        # Without subtracting the failed ids the stuck live marker would hold
        # the response until the 90s budget runs out and this wait_for raises.
        return await asyncio.wait_for(memory_snapshot._await_scheduler_dumps(9), timeout=5.0)

    assert asyncio.run(scenario()) == 1


def test_poller_reports_failed_dump_marker_when_pickle_cannot_land(monkeypatch, tmp_path):
    """A dump that cannot land (disk full, read-only dir) must surface as a
    dump_failed marker — not a done marker the route would answer with a silent
    success."""
    device_memory = _FakeDeviceMemory(fail_dump=True)
    _install_fake_device(monkeypatch, device_memory)
    recorder = memory_snapshot.SGLangMemoryHistory(dump_dir=str(tmp_path), tag="t", poll_interval_s=0.01)
    assert recorder.start() is True

    (tmp_path / "dump_request_t").write_text("5:2")
    failed_marker = tmp_path / f"dump_failed_t_{os.getpid()}_5"
    done_marker = tmp_path / f"dump_done_t_{os.getpid()}_5"
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not failed_marker.exists():
        time.sleep(0.01)
    assert failed_marker.exists()
    assert not done_marker.exists()
    # The failed marker is written *before* the poller calls stop_recording,
    # so the recording flag is only meaningful after the thread is joined —
    # asserting it earlier races the marker→stop window and flakes.
    recorder._poller.join(timeout=5.0)
    assert not recorder._poller.is_alive()
    assert not recorder.recording


def test_route_endpoint_reports_failed_dumps(monkeypatch, tmp_path):
    monkeypatch.setenv("RELAX_SGLANG_MEMORY_SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setenv("RELAX_SGLANG_MEMORY_SNAPSHOT_TAG", "t")
    _app, add_api_route = _install_fake_http_server(monkeypatch)
    assert memory_snapshot.install_dump_memory_snapshot_route() is True
    endpoint = add_api_route.call_args.args[1]

    monkeypatch.setattr(memory_snapshot, "write_dump_request", lambda rollout_id=None: 123)
    (tmp_path / "dump_failed_t_dead-scheduler_123").touch()
    payload = asyncio.run(endpoint(rollout_id=2))
    assert payload == {"success": False, "dump_request": 123, "failed": 1}


def test_crash_dump_patch_dumps_inside_sglangs_own_exception_handler(monkeypatch):
    """sglang's run_scheduler_process wraps Scheduler(...) and run_event_loop()
    in `except Exception` (log + SIGQUIT, no re-raise), so an outer handler
    never sees scheduler crashes.

    The class patch must dump while the exception is still propagating.
    """
    scheduler_module = ModuleType("sglang.srt.managers.scheduler")
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.scheduler", scheduler_module)

    # Construction failure (model load, KV cache allocation): the dump fires
    # on the wrapper and the error still propagates to sglang's own handler.
    class FailingInit:
        def __init__(self):
            raise RuntimeError("model load failed")

    scheduler_module.Scheduler = FailingInit
    recorder = Mock()
    assert memory_snapshot.install_crash_dump_on_scheduler_class(recorder) is True
    with pytest.raises(RuntimeError, match="model load failed"):
        scheduler_module.Scheduler()
    recorder.dump_on_error.assert_called_once_with()

    # Event-loop failure (inference-time OOM, weight sync): same contract.
    class FailingLoop:
        def run_event_loop(self):
            raise RuntimeError("event loop crashed")

    scheduler_module.Scheduler = FailingLoop
    recorder = Mock()
    assert memory_snapshot.install_crash_dump_on_scheduler_class(recorder) is True
    wrapped = scheduler_module.Scheduler()
    with pytest.raises(RuntimeError, match="event loop crashed"):
        wrapped.run_event_loop()
    recorder.dump_on_error.assert_called_once_with()

    # A live scheduler passes through untouched, attribute access included,
    # and — what the replay patches depend on — class-level access and
    # isinstance keep working: RELAX_REPLAY_REFERENCES reads
    # ``Scheduler.<method>`` as class attributes right after this install and
    # would AttributeError on a class-replacing wrapper.
    class Live:
        abort_request = "class-attr"

        def __init__(self):
            self.attribute = "value"

        def run_event_loop(self):
            return "ran"

    scheduler_module.Scheduler = Live
    recorder = Mock()
    assert memory_snapshot.install_crash_dump_on_scheduler_class(recorder) is True
    assert scheduler_module.Scheduler.abort_request == "class-attr"
    wrapped = scheduler_module.Scheduler()
    assert isinstance(wrapped, scheduler_module.Scheduler)
    assert wrapped.attribute == "value"
    assert wrapped.run_event_loop() == "ran"
    recorder.dump_on_error.assert_not_called()
    # Idempotent: a second install never double-wraps the class.
    first = scheduler_module.Scheduler
    assert memory_snapshot.install_crash_dump_on_scheduler_class(recorder) is True
    assert scheduler_module.Scheduler is first


def test_crash_dump_patch_skips_missing_scheduler_class(monkeypatch):
    scheduler_module = ModuleType("sglang.srt.managers.scheduler")
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.scheduler", scheduler_module)
    assert memory_snapshot.install_crash_dump_on_scheduler_class(Mock()) is False
