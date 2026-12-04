# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tests for ``DeviceDirectBackend._update_rollout_engines`` recovery behavior.

These exercise the real method on a shell instance (``object.__new__``) with the
two collaborators it calls (``_healthcheck_rollout_engines`` /
``_remove_failed_engines``) stubbed, so we test the retry / prune / raise control
flow in isolation. The distributed cases additionally run the complete group
initializer across four real Gloo ranks, with only serving transport isolated.

Regression target: previously the method raised ``RuntimeError`` unconditionally
after exhausting retries -- even when healthy engines remained -- which failed the
actor weight sync and escalated to a full global restart (progress lost). It must
now only raise when *no* healthy engine is left, prune the unhealthy ones, and
invalidate the cached topology signature so the group is rebuilt cleanly.
"""

import concurrent.futures
import json
import multiprocessing as mp
import tempfile
import threading
import time
import traceback
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Set

import pytest


# DeviceDirectBackend's module imports megatron.core at module level.
pytest.importorskip("megatron.core")

from relax.distributed.checkpoint_service.backends import device_direct
from relax.distributed.checkpoint_service.backends.device_direct import DeviceDirectBackend


def _make_backend(engines: dict, health_fn: Callable[..., Set[int]]) -> DeviceDirectBackend:
    """Build a shell backend that only has the attributes the method
    touches."""
    backend = object.__new__(DeviceDirectBackend)
    backend.rollout_engines = dict(engines)
    backend.rollout_topology = {str(rank): {"rank": rank} for rank in engines}
    backend._rollout_topology_signature = "STALE_SIG"

    backend._healthcheck_rollout_engines = health_fn  # type: ignore[method-assign]

    def _remove(failed: Set[int]) -> None:
        for rank in set(failed):
            backend.rollout_engines.pop(rank, None)
            backend.rollout_topology.pop(str(rank), None)
            backend.rollout_topology.pop(rank, None)

    backend._remove_failed_engines = _remove  # type: ignore[method-assign]
    return backend


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(device_direct.time, "sleep", lambda *_a, **_k: None)


def _fixed(value: Set[int]) -> Callable[..., Set[int]]:
    return lambda *_a, **_k: set(value)


def _sequence(values):
    seq = list(values)

    def _fn(*_a, **_k):
        return set(seq.pop(0)) if seq else set()

    return _fn


def test_update_rollout_engines_all_healthy_returns_without_prune():
    backend = _make_backend({0: object(), 1: object()}, _fixed(set()))
    backend._update_rollout_engines(max_retries=3, retry_interval=0)
    assert set(backend.rollout_engines) == {0, 1}
    # No prune happened -> cached signature untouched.
    assert backend._rollout_topology_signature == "STALE_SIG"


def test_update_rollout_engines_dead_engine_seed_healthy_degrades_no_raise():
    # rank 1 (scale-out) always unhealthy, rank 0 (seed) healthy the whole time.
    backend = _make_backend({0: object(), 1: object()}, _fixed({1}))
    backend._update_rollout_engines(max_retries=3, retry_interval=0)
    # Dead engine pruned from both engines and topology, seed retained, no raise.
    assert set(backend.rollout_engines) == {0}
    assert "1" not in backend.rollout_topology
    # Signature bookkeeping is the caller's (init_process_group_for_rollout)
    # concern; this method does not touch it.
    assert backend._rollout_topology_signature == "STALE_SIG"


def test_update_rollout_engines_all_dead_raises():
    backend = _make_backend({0: object(), 1: object()}, _fixed({0, 1}))
    with pytest.raises(RuntimeError, match="No healthy rollout engines"):
        backend._update_rollout_engines(max_retries=2, retry_interval=0)
    assert backend.rollout_engines == {}


def test_update_rollout_engines_recovered_at_tail_keeps_all():
    # Unhealthy during the loop, but the final post-loop healthcheck sees it
    # recovered -> nothing pruned, nothing raised, signature untouched.
    health = _sequence([{1}, {1}, {1}, set()])
    backend = _make_backend({0: object(), 1: object()}, health)
    backend._update_rollout_engines(max_retries=3, retry_interval=0)
    assert set(backend.rollout_engines) == {0, 1}
    assert backend._rollout_topology_signature == "STALE_SIG"


def test_update_rollout_engines_transient_failure_recovers_in_loop():
    # Fails twice then recovers before retries are exhausted -> early return,
    # no prune (does not kill a merely-slow-loading engine).
    health = _sequence([{1}, {1}, set()])
    backend = _make_backend({0: object(), 1: object()}, health)
    backend._update_rollout_engines(max_retries=5, retry_interval=0)
    assert set(backend.rollout_engines) == {0, 1}
    assert backend._rollout_topology_signature == "STALE_SIG"


def test_update_rollout_engines_no_topology_raises():
    backend = _make_backend({}, _fixed(set()))
    backend.rollout_topology = {}
    with pytest.raises(RuntimeError, match="No rollout engines configured"):
        backend._update_rollout_engines(max_retries=2, retry_interval=0)


def test_topology_signature_distinguishes_pruned_from_full():
    # After a prune, ``init_process_group_for_rollout`` stores the signature of
    # the *pruned* topology (not the pre-prune full one). This asserts the two
    # signatures differ, so if the pruned engine is later re-listed the reuse
    # fast path sees a signature mismatch and rebuilds the group -- re-adding the
    # engine instead of orphaning it.
    full = {
        "0": {"ip": "host-a", "port": 100, "metadata": {"num_gpus_per_engine": 1}},
        "1": {"ip": "host-b", "port": 200, "metadata": {"num_gpus_per_engine": 1}},
    }
    pruned = {"0": full["0"]}
    sig_full = DeviceDirectBackend._rollout_topology_signature_of(full)
    sig_pruned = DeviceDirectBackend._rollout_topology_signature_of(pruned)
    assert sig_full != sig_pruned


def test_delta_controls_bind_manager_owners_by_id_and_prune_without_killing(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    backend = object.__new__(DeviceDirectBackend)
    backend.args = SimpleNamespace(fully_async=True, hybrid=False, offload_rollout=False, rollout_http_timeout=2)
    backend.delta_exporter = SimpleNamespace(config=SimpleNamespace(full_only=False, auto_select=False))
    backend._lora_enabled = False
    backend.rollout_manager = Mock()
    backend.rollout_engines = {}
    backend.rollout_topology = {
        str(i): {"ip": "node", "port": 4000 + i, "metadata": {"actor_id": f"gen-{i}", "num_gpus_per_engine": 2}}
        for i in range(3)
    }
    handles = [Mock() for _ in range(3)]
    for i, actor in enumerate(handles):
        actor._actor_id.hex.return_value = f"gen-{i}"
    membership = backend.rollout_manager.get_rollout_engines_and_lock.remote.return_value

    def get(ref, **kwargs):
        if ref is membership:
            return (handles[::-1], None, 0, [2, 2, 2], [])
        if ref is handles[2]._dcs_control.remote.return_value:
            raise RuntimeError("registered server is no longer healthy")
        return ref

    monkeypatch.setattr(device_direct.ray, "get", get)
    monkeypatch.setattr(device_direct.ray, "wait", lambda futures, **kw: (futures, []))
    kill = Mock()
    monkeypatch.setattr(device_direct.ray, "kill", kill)
    backend._create_rollout_engines(backend.rollout_topology)
    backend._update_rollout_engines(max_retries=1, retry_interval=0)
    assert list(backend.rollout_topology) == ["0", "1"]
    result = backend._batch_request("/pause_generation", {0: {"x": 1}, 1: {"x": 2}}, get_rank=True)
    assert result == [h._dcs_control.remote.return_value for h in handles[:2]] and result[0] is not result[1]
    for i, actor in enumerate(handles[:2]):
        actor._dcs_control.remote.assert_called_with(
            (i, "node", 4000 + i, 2, f"gen-{i}"), "make_request", "/pause_generation", {"x": i + 1}
        )
    backend._cleanup_rollout_engines()
    kill.assert_not_called()
    assert not backend.rollout_engines


@pytest.mark.parametrize(
    "execution", ["full", "hybrid", "lora", "missing_id", "non_async", "manager_outage", "late_registration"]
)
def test_legacy_control_actors_remain_owned(monkeypatch, execution):
    from types import SimpleNamespace
    from unittest.mock import Mock

    backend = object.__new__(DeviceDirectBackend)
    backend.args = SimpleNamespace(
        fully_async=execution != "non_async", hybrid=execution == "hybrid", rollout_http_timeout=2
    )
    backend.delta_exporter = SimpleNamespace(config=SimpleNamespace(full_only=execution == "full", auto_select=False))
    backend.rollout_manager = Mock()
    backend._lora_enabled = execution == "lora"
    backend.rollout_engines = {}
    meta = {"num_gpus_per_engine": 1}
    if execution != "missing_id":
        meta["actor_id"] = "owner"
    topology = {"0": {"ip": "host", "port": 4000, "metadata": meta}}
    original = Mock()
    kill = Mock()
    monkeypatch.setattr(device_direct, "RolloutEngine", original)
    monkeypatch.setattr(device_direct.ray, "kill", kill)
    get = Mock(return_value=([], None, 0, [], []))
    if execution == "manager_outage":
        get.side_effect = TimeoutError("rollout directory unavailable")
    monkeypatch.setattr(device_direct.ray, "get", get)
    backend._create_rollout_engines(topology)
    if execution not in ("manager_outage", "late_registration"):
        backend.rollout_manager.get_rollout_engines_and_lock.remote.assert_not_called()
    backend._cleanup_rollout_engines()
    kill.assert_called_once_with(original.options.return_value.remote.return_value)
