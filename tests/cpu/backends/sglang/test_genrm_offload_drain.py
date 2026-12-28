# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Regression tests for the GenRM colocate offload drain state machine.

These cover the two failure modes that motivated the drain rewrite:

* Admission race — SGLang's ``release_memory_occupation`` asserts the scheduler
  is idle, so a straggler ``/generate`` admitted between flush and release
  crashes the engine. The drain closes admission via ``/pause_generation``
  (abort mode) before touching the engine, and re-opens it on resume.
* Unbounded hang — every HTTP round-trip and the whole drain must be bounded by
  a wall-clock deadline; a wedged scheduler must surface as ``TimeoutError``
  rather than blocking rank-0 (and every rank at the downstream barrier).

The engine is exercised without a live SGLang server by constructing a bare
instance and faking the module-level ``requests`` / ``time`` so the pure
control flow is observable.
"""

from __future__ import annotations

from unittest.mock import Mock

import pytest


pytest.importorskip("sglang.srt.server_args")

import relax.backends.sglang.sglang_engine as m


class _FakeResp:
    def __init__(self, status_code: int = 200):
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise m.requests.exceptions.HTTPError(f"status {self.status_code}")

    def json(self):
        return {}


class _FakeRequests:
    """Records calls and returns programmable responses per endpoint.

    ``exceptions`` is aliased to the real ``requests.exceptions`` so
    ``raise_for_status`` / ``_make_request`` error handling stays realistic.
    """

    def __init__(self, flush_statuses=None, post_raises=None):
        import requests as _real_requests

        self.exceptions = _real_requests.exceptions
        self.calls: list[str] = []
        self.release_timeouts: list[float | None] = []
        # Queue of status codes to return from successive /flush_cache GETs;
        # the last value is repeated once exhausted.
        self._flush_statuses = list(flush_statuses or [200])
        # Mapping endpoint -> Exception to raise on POST (e.g. flaky abort).
        self._post_raises = dict(post_raises or {})

    @staticmethod
    def _endpoint(url: str) -> str:
        return url.rsplit("/", 1)[-1]

    def get(self, url, timeout=None):
        ep = self._endpoint(url)
        self.calls.append(ep)
        assert timeout is not None, "flush_cache GET must be bounded by a timeout"
        if ep == "flush_cache":
            status = self._flush_statuses[0] if len(self._flush_statuses) == 1 else self._flush_statuses.pop(0)
            return _FakeResp(status)
        return _FakeResp(200)

    def post(self, url, json=None, timeout=None):
        ep = self._endpoint(url)
        self.calls.append(ep)
        if ep == "release_memory_occupation":
            self.release_timeouts.append(timeout)
        if ep in self._post_raises:
            raise self._post_raises[ep]
        return _FakeResp(200)


class _FakeClock:
    """Deterministic monotonic clock; ``sleep`` advances it, no real
    waiting."""

    def __init__(self):
        self.t = 1000.0

    def monotonic(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


def _make_engine():
    engine = m.GenRMEngine.__new__(m.GenRMEngine)
    engine.node_rank = 0
    engine.server_host = "127.0.0.1"
    engine.server_port = 30000
    return engine


@pytest.fixture
def patched(monkeypatch):
    """Install fakes; return a helper that wires a scenario and returns
    state."""

    def _install(flush_statuses=None, post_raises=None, drain_timeout=5.0):
        fake_requests = _FakeRequests(flush_statuses=flush_statuses, post_raises=post_raises)
        fake_clock = _FakeClock()
        monkeypatch.setattr(m, "requests", fake_requests)
        monkeypatch.setattr(m, "time", fake_clock)
        monkeypatch.setattr(m, "_GENRM_OFFLOAD_DRAIN_TIMEOUT_S", drain_timeout)
        return fake_requests, fake_clock

    return _install


def test_genrm_shutdown_requires_session_exit_within_deadline(patched, monkeypatch):
    _, clock = patched()
    engine = _make_engine()
    engine.process = Mock(pid=123, exitcode=None)
    start = clock.monotonic()
    process = Mock()
    process.children.return_value = []
    process.is_running.side_effect = lambda: clock.monotonic() - start < 35
    monkeypatch.setattr("psutil.Process", lambda pid: process)
    confirm = Mock(side_effect=[False, True])
    monkeypatch.setattr("relax.utils.process_utils.server_session_exited", confirm)
    with pytest.raises(TimeoutError):
        engine.shutdown_elastic(timeout=5)
    assert clock.monotonic() - start == pytest.approx(5)
    confirm.assert_not_called()
    with pytest.raises(TimeoutError):
        engine.shutdown_elastic(timeout=60)
    confirm.assert_called_once_with(123, timeout=pytest.approx(30, abs=0.2))
    engine.shutdown_elastic(timeout=5)
    assert engine._elastic_exit_confirmed and process.kill.called


@pytest.mark.parametrize("idle,healthy", [(True, True), (True, False), (False, True)])
def test_recovery_requires_http_drain_and_healthy_generation(patched, idle, healthy):
    requests, _ = patched()
    engine = _make_engine()
    engine.requires_elastic_retirement = Mock(return_value=False)
    engine.elastic_server_alive = Mock(return_value=True)
    engine._make_request = Mock(side_effect=[{"sealed": True}, {"sealed": True, "idle": idle}])
    engine.pause_generation = Mock()
    engine.continue_generation = Mock()
    engine.health_generate = Mock(return_value=healthy)
    assert engine.recover_elastic(["lost"], timeout=10) == (idle and healthy)
    assert engine.pause_generation.called and requests.calls == ["flush_cache"]
    assert engine.continue_generation.called == engine.health_generate.called == idle


def test_elastic_drain_bounds_flush_attempts_by_remaining_time(patched):
    requests, clock = patched(flush_statuses=[400, 400, 400, 400, 200])
    requests.get = Mock(wraps=requests.get)
    engine = _make_engine()
    engine.elastic_server_alive = Mock(return_value=True)
    engine.pause_generation = Mock(side_effect=lambda **_: clock.sleep(0.5))
    start = clock.monotonic()
    with pytest.raises(TimeoutError):
        engine.drain_elastic(fence=True, timeout=3)
    assert [call.kwargs["timeout"] for call in requests.get.call_args_list] == [2.5, 1.5, 0.5]
    assert clock.monotonic() - start == 3
    assert engine.drain_elastic(fence=False, timeout=2)
    requests.get.side_effect = lambda *a, **kw: clock.sleep(kw["timeout"]) or _FakeResp(200)
    with pytest.raises(TimeoutError):
        engine.drain_elastic(fence=True, timeout=3)


def test_retiring_drain_preserves_slow_pause_and_flush_errors_across_polls(patched, monkeypatch):
    from threading import Event

    requests, clock = patched()
    engine = _make_engine()
    engine.elastic_server_alive = lambda: True
    resume = Event()

    def pause(*, timeout):
        assert timeout > 4 and resume.wait(5)
        clock.sleep(4)

    engine.pause_generation = Mock(side_effect=pause)
    # Two failed attempts, a busy response to reset the streak, then three more.
    failure = requests.exceptions.ConnectTimeout()
    requests.get = Mock(side_effect=[failure, failure, _FakeResp(400), failure, failure, failure])
    with monkeypatch.context() as mp:
        mp.setattr(m.concurrent.futures, "wait", lambda *a, **kw: Mock(done=set()))
        try:
            assert not engine.drain_elastic(fence=True, timeout=30, drain_id="in")
            requests.get.assert_not_called()
        finally:
            resume.set()
    with pytest.raises(ConnectionError, match="3 consecutive"):
        engine.drain_elastic(fence=True, timeout=25, drain_id="in")
    engine.pause_generation.assert_called_once()
    assert requests.get.call_count == 6


@pytest.mark.parametrize("owner,fence", [(None, False), ("retry", False), ("retry", True)])
def test_drain_handoff_uses_new_budget_and_fence(patched, monkeypatch, owner, fence):
    patched()
    engine = _make_engine()
    engine.elastic_server_alive = lambda: True
    engine.pause_generation = Mock()
    engine.flush_cache = Mock(side_effect=[None if fence else TimeoutError("old drain"), None])
    with monkeypatch.context() as mp:
        mp.setattr(m.concurrent.futures, "wait", lambda *a, **kw: Mock(done=set()))
        assert not engine.drain_elastic(fence=False, timeout=4, drain_id="old")
    if owner is not None:
        assert not engine.drain_elastic(fence=fence, timeout=60, drain_id=owner)
    assert engine.drain_elastic(fence=fence, timeout=60, drain_id=owner)
    assert engine.pause_generation.call_count == int(fence)
    assert [c.kwargs["timeout_s"] for c in engine.flush_cache.call_args_list] == [4, 60]


def test_graceful_shutdown_can_pause_while_previous_drain_is_busy(monkeypatch):
    from threading import Event

    busy, paused = Event(), Event()
    engine = _make_engine()
    engine.elastic_server_alive = lambda: True
    engine.pause_generation = lambda **kw: paused.set()

    def flush(*args, **kwargs):
        busy.set()
        return _FakeResp(200 if paused.is_set() else 400)

    monkeypatch.setattr(m.requests, "get", flush)
    try:
        assert not engine.drain_elastic(fence=False, timeout=300, drain_id="old")
        assert busy.wait(3) and not paused.is_set()
        assert engine.drain_elastic(fence=True, timeout=5) and paused.is_set()
    finally:
        paused.set()


def test_release_retries_flush_until_ready_then_releases(patched):
    # 400 (pending) twice, then 200 -> drain converges and release runs once.
    fake_requests, _ = patched(flush_statuses=[400, 400, 200])
    _make_engine().release_memory_occupation()

    assert fake_requests.calls.count("flush_cache") == 3
    assert fake_requests.calls.count("release_memory_occupation") == 1


def test_release_reads_timeout_at_request_time(monkeypatch, patched):
    fake_requests, _ = patched()
    engine = _make_engine()
    monkeypatch.delenv("GENRM_OFFLOAD_RELEASE_TIMEOUT_S", raising=False)
    engine.release_memory_occupation()
    monkeypatch.setenv("GENRM_OFFLOAD_RELEASE_TIMEOUT_S", "420")
    engine.release_memory_occupation()

    assert fake_requests.release_timeouts == [120.0, 420.0]


def test_release_closes_admission_before_touching_engine(patched):
    # pause_generation (admission gate) must precede any flush and the release.
    fake_requests, _ = patched(flush_statuses=[200])
    _make_engine().release_memory_occupation()

    assert "pause_generation" in fake_requests.calls
    assert fake_requests.calls.index("pause_generation") < fake_requests.calls.index("flush_cache")
    assert fake_requests.calls.index("pause_generation") < fake_requests.calls.index("release_memory_occupation")


def test_release_raises_timeout_and_skips_release_when_never_idle(patched):
    # flush never returns 200 -> bounded deadline surfaces as TimeoutError and
    # release is NOT attempted (would crash the scheduler assert).
    fake_requests, _ = patched(flush_statuses=[400], drain_timeout=5.0)
    with pytest.raises(TimeoutError):
        _make_engine().release_memory_occupation()

    assert "release_memory_occupation" not in fake_requests.calls


def test_release_tolerates_abort_failure(patched):
    # A flaky /abort_request must not abort the offload; drain still completes.
    import requests as _real_requests

    fake_requests, _ = patched(
        flush_statuses=[200],
        post_raises={"abort_request": _real_requests.exceptions.ConnectionError("boom")},
    )
    _make_engine().release_memory_occupation()

    assert fake_requests.calls.count("release_memory_occupation") == 1


def test_release_tolerates_pause_failure_and_still_drains(patched):
    # If pause does not take, per-retry abort still drains and release proceeds.
    import requests as _real_requests

    fake_requests, _ = patched(
        flush_statuses=[200],
        post_raises={"pause_generation": _real_requests.exceptions.ConnectionError("boom")},
    )
    _make_engine().release_memory_occupation()

    assert "abort_request" in fake_requests.calls
    assert fake_requests.calls.count("release_memory_occupation") == 1


def test_full_resume_reopens_admission(patched):
    fake_requests, _ = patched()
    _make_engine().resume_memory_occupation(tags=None)

    assert "continue_generation" in fake_requests.calls
    assert fake_requests.calls.index("resume_memory_occupation") < fake_requests.calls.index("continue_generation")


def test_partial_resume_does_not_reopen_admission(patched):
    # A weights-only resume must not re-enable generation before KV cache is back.
    fake_requests, _ = patched()
    _make_engine().resume_memory_occupation(tags=["weights"])

    assert "continue_generation" not in fake_requests.calls
