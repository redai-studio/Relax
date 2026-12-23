# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tests for the fsdp_turbo final-evaluation wait loop.

Rank 0 keeps Ray Serve alive until the final eval pass finishes: a transient
``/is_eval_done`` failure must retry inside the wait budget instead of aborting
(Ray tears Serve down once training exits and the final metric dies with it),
and explicit zero wait/poll settings must be honored instead of silently
falling back to the 1800s/10s defaults.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


requests = pytest.importorskip("requests")


class _MockLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return MagicMock(__name__=spec.name, __path__=[])

    def exec_module(self, module):
        pass


class _AutoMock:
    # The actor module pulls Linux/NPU-only imports at load time
    # (transfer_queue, sglang bindings, megatron, fcntl); mock those trees so
    # the wait loop is testable on CPU environments. Only module-level
    # imports are mocked - the loop under test touches none of them.
    PREFIXES = ("transfer_queue", "sglang", "megatron", "fcntl", "resource", "pybase64")

    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in self.PREFIXES:
            return importlib.util.spec_from_loader(name, loader=_MockLoader())
        return None


def _load_actor():
    # Restore the interpreter state afterwards so the mocked bindings never
    # leak into other tests importing the same relax modules for real. Only
    # mock-tainted entries are dropped (the mocked third-party trees and the
    # relax modules that imported them); real third-party modules such as
    # torch must stay in sys.modules - C-extension packages crash when
    # re-imported after their sys.modules entry is dropped.
    saved_mods = dict(sys.modules)
    sys.meta_path.insert(0, _AutoMock())
    try:
        return importlib.import_module("relax.backends.fsdp_turbo.actor")
    finally:
        sys.meta_path.pop(0)
        for name in [name for name in sys.modules if name not in saved_mods]:
            module = sys.modules.get(name)
            if isinstance(module, MagicMock) or name.startswith("relax."):
                del sys.modules[name]
                # "from package import child" can still find the old module on a preloaded package.
                parent_name, _, child = name.rpartition(".")
                parent = saved_mods.get(parent_name)
                if parent is not None and vars(parent).get(child) is module:
                    delattr(parent, child)


actor = _load_actor()


def _shell(**over):
    args = dict(eval_interval=10, num_rollout=100, final_eval_poll_interval=0.0, final_eval_wait_timeout=1.0)
    args.update(over)
    shell = object.__new__(actor.FSDPTurboTrainRayActor)
    shell.args = SimpleNamespace(**args)
    return shell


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

    monkeypatch.setattr(requests, "get", _get)
    monkeypatch.setattr(time, "sleep", _no_sleep)

    actor.FSDPTurboTrainRayActor._wait_for_final_evaluation(
        _shell(final_eval_wait_timeout=0.0, final_eval_poll_interval=0.0), "http://rollout"
    )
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

    monkeypatch.setattr(requests, "get", _get)
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)

    actor.FSDPTurboTrainRayActor._wait_for_final_evaluation(
        _shell(final_eval_wait_timeout=10.0, final_eval_poll_interval=0.0), "http://rollout"
    )
    assert len(polls) == 2


def test_final_eval_wait_gives_up_on_persistent_poll_failures(monkeypatch):
    # When every poll fails the loop must still bound itself by the wait
    # budget instead of spinning forever or aborting on the first error.
    polls = []

    def _get(url, *args, **kwargs):
        del args, kwargs
        polls.append(url)
        raise requests.ConnectionError("serve down")

    monkeypatch.setattr(requests, "get", _get)
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)

    start = time.monotonic()
    actor.FSDPTurboTrainRayActor._wait_for_final_evaluation(
        _shell(final_eval_wait_timeout=0.2, final_eval_poll_interval=0.0), "http://rollout"
    )
    assert time.monotonic() - start < 5.0
    assert len(polls) >= 2
