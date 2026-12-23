# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tests for the fsdp_turbo final-evaluation wait loop.

Rank 0 keeps Ray Serve alive until the final eval pass finishes: a transient
``/is_eval_done`` failure must retry inside the wait budget instead of aborting
(Ray tears Serve down once training exits and the final metric dies with it),
and explicit zero wait/poll settings must be honored instead of silently
falling back to the 1800s/10s defaults.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import requests


def _make_actor(timeout: float):
    from relax.backends.fsdp_turbo.actor import FSDPTurboTrainRayActor

    actor = FSDPTurboTrainRayActor.__new__(FSDPTurboTrainRayActor)
    actor.args = SimpleNamespace(final_eval_wait_timeout=timeout, final_eval_poll_interval=0.0)
    return actor


class _Resp:
    def __init__(self, payload=None):
        self._payload = payload or {}

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_final_eval_wait_honors_explicit_zero_timeout(monkeypatch):
    # ``or 1800.0``/``or 10.0`` swallowed explicit zero settings into the
    # default 30-minute wait; with zero the loop must return after one poll
    # without sleeping at all.
    polls = []

    def _get(url, *args, **kwargs):
        del args, kwargs
        polls.append(url)
        return _Resp({"done": False})

    def _no_sleep(_seconds):
        raise AssertionError("explicit zero settings must not fall back to defaults")

    actor = _make_actor(timeout=0.0)
    monkeypatch.setattr(requests, "get", _get)
    monkeypatch.setattr(time, "sleep", _no_sleep)

    actor._wait_for_final_evaluation("http://rollout")
    assert polls == ["http://rollout/is_eval_done"]


def test_final_eval_wait_retries_transient_poll_failures(monkeypatch):
    # A transient /is_eval_done blip (Serve restart, 5xx, read timeout) used
    # to abort the wait while budget remained; the loop must keep polling
    # until the endpoint reports done.
    polls = []

    def _get(url, *args, **kwargs):
        del args, kwargs
        polls.append(url)
        if len(polls) == 1:
            raise requests.ConnectionError("serve restarting")
        return _Resp({"done": True})

    actor = _make_actor(timeout=10.0)
    monkeypatch.setattr(requests, "get", _get)
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)

    actor._wait_for_final_evaluation("http://rollout")
    assert len(polls) == 2


def test_final_eval_wait_gives_up_on_persistent_poll_failures(monkeypatch):
    # When every poll fails the loop must still bound itself by the wait
    # budget instead of spinning forever or aborting on the first error.
    polls = []

    def _get(url, *args, **kwargs):
        del args, kwargs
        polls.append(url)
        raise requests.ConnectionError("serve down")

    actor = _make_actor(timeout=0.2)
    monkeypatch.setattr(requests, "get", _get)
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)

    start = time.monotonic()
    actor._wait_for_final_evaluation("http://rollout")
    assert time.monotonic() - start < 5.0
    assert len(polls) >= 2
