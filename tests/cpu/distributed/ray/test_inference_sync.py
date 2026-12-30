# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""HTTP contracts at the group coordinator boundary; no training backend
needed."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests

from relax.distributed.ray import inference_sync


class _Resp:
    def __init__(self, payload=False, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"status={self.status_code}")
        return None

    def json(self):
        return self._payload


def _record_get(calls, *, payload=False):
    def _get(url, *args, **kwargs):
        calls.append((url, kwargs))
        return _Resp(payload)

    return _get


def _patch_health_common(monkeypatch, get_fn):
    monkeypatch.setattr(inference_sync, "get_serve_url", lambda *_a, **_k: "http://svc:0")
    monkeypatch.setattr(inference_sync.requests, "get", get_fn)
    monkeypatch.setattr(inference_sync.time, "sleep", lambda *_a, **_k: None)


def test_check_services_health_can_do_and_get_step_carry_timeout(monkeypatch):
    from argparse import Namespace

    calls = []
    # payload truthy -> can_do returns 1 so the while loop proceeds to recover.
    _patch_health_common(monkeypatch, _record_get(calls, payload=True))

    shell = SimpleNamespace()
    shell.args = Namespace(
        true_on_policy_mode=False, hybrid=False, rollout_http_timeout=17.0, use_fault_tolerance=True
    )

    inference_sync.check_services_health(shell.args)

    can_do = [(u, k) for u, k in calls if u.endswith("/can_do_update_weight_for_async")]
    recover = [(u, k) for u, k in calls if u.endswith("/recover_rollout_engines")]
    get_step = [(u, k) for u, k in calls if u.endswith("/get_step")]

    assert can_do and all(k.get("timeout") == shell.args.rollout_http_timeout for _u, k in can_do)
    assert get_step and all(k.get("timeout") == shell.args.rollout_http_timeout for _u, k in get_step)

    # Regression guard: recovery is a long-running rebuild -> NO timeout.
    assert recover
    for _u, k in recover:
        assert "timeout" not in k


@pytest.mark.parametrize("fault_tolerance,component_recovery", [(False, False), (True, False), (True, True)])
def test_health_handshake_only_requests_engine_recovery_when_selected(
    monkeypatch, fault_tolerance, component_recovery
):
    calls = []
    _patch_health_common(monkeypatch, _record_get(calls, payload=True))
    args = SimpleNamespace(
        true_on_policy_mode=False,
        hybrid=False,
        rollout_http_timeout=17.0,
        use_fault_tolerance=fault_tolerance,
        inference_recovery=component_recovery,
    )

    assert inference_sync.check_services_health(args) == (False, False)

    paths = [url.rsplit("/", 1)[-1] for url, _ in calls]
    assert "can_do_update_weight_for_async" in paths
    assert "get_step" in paths
    assert ("recover_rollout_engines" in paths) is (fault_tolerance and not component_recovery)


def test_check_services_health_swallows_timeout(monkeypatch):
    from argparse import Namespace

    def _timeout_get(*_a, **_k):
        raise requests.exceptions.Timeout("boom")

    _patch_health_common(monkeypatch, _timeout_get)

    shell = SimpleNamespace()
    shell.args = Namespace(
        true_on_policy_mode=False,
        hybrid=False,
        rollout_http_timeout=120.0,
        use_fault_tolerance=False,
    )

    # Timeout swallowed by the two ``except Exception`` blocks -> degrades to
    # actor_fwd_only / rollout_only rather than crashing.
    rollout_only, actor_fwd_only = inference_sync.check_services_health(shell.args)
    assert actor_fwd_only is True
    assert rollout_only is True


def test_hybrid_offload_cannot_skip_publication_on_rollout_timeout(monkeypatch, tmp_path):
    args = SimpleNamespace(
        hybrid=True,
        offload_rollout=True,
        train_backend="megatron",
        true_on_policy_mode=False,
        rollout_http_timeout=1,
        _hot_tune=SimpleNamespace(rollout=tmp_path),
    )
    _patch_health_common(monkeypatch, MagicMock(side_effect=requests.exceptions.Timeout("probe timed out")))
    with pytest.raises(requests.exceptions.Timeout, match="probe timed out"):
        inference_sync.check_services_health(args)


@pytest.mark.parametrize("component_recovery", [False, True])
def test_check_services_health_retries_scale_in_fence(monkeypatch, component_recovery):
    from argparse import Namespace

    calls = []
    attempts = iter([_Resp(status_code=503), _Resp(payload=True)])

    def _get(url, *args, **kwargs):
        calls.append(url)
        if url.endswith("/can_do_update_weight_for_async"):
            return next(attempts)
        return _Resp()

    _patch_health_common(monkeypatch, _get)
    shell = SimpleNamespace()
    shell.args = Namespace(
        true_on_policy_mode=True,
        hybrid=False,
        rollout_http_timeout=120.0,
        inference_recovery=component_recovery,
        use_fault_tolerance=False,
    )

    assert inference_sync.check_services_health(shell.args) == (True, False)
    assert sum(url.endswith("/can_do_update_weight_for_async") for url in calls) == 2


def test_check_services_health_resets_fence_deadline_after_non_503(monkeypatch):
    from argparse import Namespace

    calls = []
    attempts = iter(
        [
            _Resp(status_code=503),
            _Resp(payload=False),
            _Resp(payload=False),
            _Resp(payload=True),
        ]
    )

    def _get(url, *args, **kwargs):
        calls.append(url)
        if url.endswith("/can_do_update_weight_for_async"):
            return next(attempts)
        return _Resp()

    _patch_health_common(monkeypatch, _get)
    monkeypatch.setattr(inference_sync.time, "monotonic", MagicMock(side_effect=[0.0, 0.0, 1.0, 3.0]))
    shell = SimpleNamespace()
    shell.args = Namespace(
        true_on_policy_mode=True,
        hybrid=False,
        rollout_http_timeout=2.0,
        use_fault_tolerance=False,
    )

    assert inference_sync.check_services_health(shell.args) == (True, False)
    assert sum(url.endswith("/can_do_update_weight_for_async") for url in calls) == 4


def test_run_step_evaluation_probes_carry_timeout(monkeypatch):
    from argparse import Namespace

    calls = []
    monkeypatch.setattr(inference_sync, "get_serve_url", lambda *_a, **_k: "http://svc:0")
    monkeypatch.setattr(inference_sync.requests, "get", _record_get(calls))

    shell = SimpleNamespace(args=SimpleNamespace(rollout_http_timeout=120.0))
    shell.args = Namespace(rollout_http_timeout=17.0)
    shell.rollout_manager = object()  # non-None -> has_rollout

    inference_sync._evaluate_rollout(
        shell.args, 3, asynchronous=True, managed=getattr(shell, "_managed_lora_publication", False)
    )

    by_url = dict(calls)
    assert any(u.endswith("/evaluate") for u in by_url)
    assert any(u.endswith("/end_update_weight") for u in by_url)
    for url, kwargs in calls:
        if url.endswith("/evaluate"):
            assert "timeout" not in kwargs, url
        else:
            assert kwargs.get("timeout") == shell.args.rollout_http_timeout, url


@pytest.mark.parametrize("managed", [False, True])
def test_run_step_evaluation_ends_update_weight_even_if_evaluate_fails(monkeypatch, managed):
    # Regression: /evaluate failing must NOT skip the /end_update_weight cleanup,
    # otherwise rollout + health monitoring stay paused forever.

    calls = []

    def _get(url, *args, **kwargs):
        calls.append(url)
        if url.endswith("/evaluate"):
            raise requests.exceptions.HTTPError("eval boom")
        return _Resp()

    monkeypatch.setattr(inference_sync, "get_serve_url", lambda *_a, **_k: "http://svc:0")
    monkeypatch.setattr(inference_sync.requests, "get", _get)

    args = SimpleNamespace(rollout_http_timeout=120.0, true_on_policy_mode=False)
    inference_sync._evaluate_rollout(args, 3, asynchronous=True, managed=managed)

    assert any(u.endswith("/evaluate") for u in calls)
    assert any(u.endswith("/end_update_weight") for u in calls) is (not managed)


def test_evaluation_propagates_discovery_failure_and_ends_update(monkeypatch):
    resolve = MagicMock(side_effect=[OSError("no rollout address"), "http://rollout"])
    request = MagicMock(return_value=_Resp())
    monkeypatch.setattr(inference_sync, "get_serve_url", resolve)
    monkeypatch.setattr(inference_sync.requests, "get", request)

    with pytest.raises(OSError, match="no rollout address"):
        inference_sync._evaluate_rollout(SimpleNamespace(rollout_http_timeout=17), 3, asynchronous=True, managed=False)

    request.assert_called_once_with("http://rollout/end_update_weight", timeout=17)


def test_run_step_evaluation_swallows_timeout(monkeypatch):

    def _timeout_get(*_a, **_k):
        raise requests.exceptions.Timeout("boom")

    monkeypatch.setattr(inference_sync, "get_serve_url", lambda *_a, **_k: "http://svc:0")
    monkeypatch.setattr(inference_sync.requests, "get", _timeout_get)

    shell = SimpleNamespace(args=SimpleNamespace(rollout_http_timeout=120.0))
    shell.rollout_manager = object()

    # Timeout must be swallowed (existing ``except Exception``) -> no raise.
    inference_sync._evaluate_rollout(
        shell.args, 3, asynchronous=True, managed=getattr(shell, "_managed_lora_publication", False)
    )


@pytest.mark.parametrize("actor_fwd_absent", [False, True])
def test_managed_health_check_never_enters_legacy_rollout_pause(monkeypatch, actor_fwd_absent):
    args = SimpleNamespace(true_on_policy_mode=actor_fwd_absent, hybrid=False, rollout_http_timeout=10)
    get_url = MagicMock(return_value="http://actor-fwd")
    request = MagicMock(return_value=_Resp())
    monkeypatch.setattr(inference_sync, "get_serve_url", get_url)
    monkeypatch.setattr(inference_sync.requests, "get", request)
    assert inference_sync.check_services_health(args, managed=True) == (actor_fwd_absent, False)
    if actor_fwd_absent:
        get_url.assert_not_called()
        request.assert_not_called()
    else:
        get_url.assert_called_once_with("actor_fwd")
        request.assert_called_once_with("http://actor-fwd/get_step", timeout=10)


@pytest.mark.parametrize("mode", ["sft", "dpo", "rm", "debug", "unbound"])
def test_offline_and_no_peer_training_never_enter_rl_sync(monkeypatch, mode):
    args = SimpleNamespace(
        loss_type=mode,
        qwen38_sft_mok_packing=False,
        sft_async_prepack=False,
        train_backend="megatron",
        debug_train_only=mode == "debug",
        debug_rollout_only=False,
        true_on_policy_mode=False,
    )
    methods = []
    group = SimpleNamespace(async_inference_call=lambda method, step: methods.append((method, step)) or [])
    request = MagicMock(side_effect=AssertionError("unexpected RL peer request"))
    monkeypatch.setattr(inference_sync.requests, "get", request)
    inference_sync.complete_inference_step(args, group, 3, has_rollout=mode != "unbound", managed=False)
    assert methods == [("finish_training_metrics", 3)] + (
        [("evaluate_after_training", 3)] if mode in {"sft", "dpo", "rm"} else []
    )
    request.assert_not_called()


@pytest.mark.parametrize(("hybrid", "agentic"), [(True, True), (False, True), (True, False), (False, False)])
def test_overlap_waits_for_eval_past_legacy_deadline_before_publication(monkeypatch, hybrid, agentic):
    events = []
    ticks = iter((0, 1900, 2000, 2100, 2200))
    statuses = iter((False, True))

    def get(url, **kwargs):
        if url.endswith("/is_eval_done"):
            assert 0 < kwargs["params"]["wait_seconds"] < kwargs["timeout"]
            done = next(statuses)
            events.append(("eval", done))
            return _Resp({"done": done})
        return _Resp()

    monkeypatch.setattr(inference_sync, "get_serve_url", lambda _: "http://rollout")
    monkeypatch.setattr(inference_sync.requests, "get", get)
    monkeypatch.setattr(inference_sync, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(inference_sync, "check_services_health", lambda *a, **kw: (True, False))
    args = SimpleNamespace(
        use_agentic_rollout=agentic,
        eval_rollout_start_ratio=None if agentic else 0.5,
        hybrid=hybrid,
        colocate=not hybrid,
        offload_rollout=False,
        fully_async=hybrid,
        eval_interval=6,
        num_rollout=20,
        debug_train_only=False,
        debug_rollout_only=False,
        rollout_http_timeout=10,
    )
    group = MagicMock()
    group.async_update_weights.side_effect = lambda: events.append(("publish", True))
    inference_sync.complete_inference_step(args, group, 6, has_rollout=True, managed=False, settle=lambda _: None)
    assert events == [("eval", False), ("eval", True), ("publish", True)]


@pytest.mark.parametrize("response", [_Resp({}, 500), _Resp({}), _Resp({"done": "false"})])
@pytest.mark.parametrize("hybrid", [True, False])
def test_agentic_invalid_eval_status_blocks_publication(monkeypatch, response, hybrid):
    _patch_health_common(monkeypatch, lambda *a, **kw: response)
    args = SimpleNamespace(
        use_agentic_rollout=True,
        hybrid=hybrid,
        colocate=not hybrid,
        offload_rollout=False,
        fully_async=hybrid,
        eval_interval=6,
        num_rollout=20,
        debug_train_only=False,
        debug_rollout_only=False,
    )
    group = MagicMock()
    with pytest.raises((requests.HTTPError, ValueError)):
        inference_sync.complete_inference_step(args, group, 6, has_rollout=True, managed=False, settle=lambda _: None)
    group.async_update_weights.assert_not_called()


@pytest.mark.parametrize("hybrid", [False, True])
def test_agentic_final_eval_drains_even_without_another_rollout(monkeypatch, hybrid):
    events = []
    statuses = iter(([True] if hybrid else []) + [False, True])

    def get(url, **kwargs):
        if url.endswith("/is_eval_done"):
            done = next(statuses)
            events.append(done)
            return _Resp({"done": done})
        events.append(url.rsplit("/", 1)[-1])
        return _Resp()

    _patch_health_common(monkeypatch, get)
    monkeypatch.setattr(inference_sync, "check_services_health", lambda *a, **kw: (True, False))
    args = SimpleNamespace(
        use_agentic_rollout=True,
        hybrid=hybrid,
        colocate=not hybrid,
        fully_async=hybrid,
        offload_rollout=not hybrid,
        eval_interval=2,
        num_rollout=2,
        debug_train_only=False,
        debug_rollout_only=False,
        rollout_http_timeout=10,
    )
    inference_sync.complete_inference_step(
        args, MagicMock(), 1, has_rollout=True, managed=False, settle=lambda _: None
    )
    expected = [True, "evaluate", "end_update_weight"] if hybrid else ["evaluate"]
    assert events == [*expected, False, True]
