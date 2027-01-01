# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Unit tests for AutoscalerService."""

import asyncio
import json
import time
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from relax.utils.autoscaler.autoscaler_service import AutoscalerService, AutoscalerState
from relax.utils.autoscaler.config import AutoscalerConfig
from relax.utils.autoscaler.metrics_collector import AggregatedMetrics, MetricsCollector
from relax.utils.autoscaler.scaling_decision import ScalingAction, ScalingDecision, ScalingDecisionEngine


# Underlying class behind the @serve.deployment decorator.
_ServiceCls = getattr(AutoscalerService, "func_or_class", AutoscalerService)


class _FakeResp:
    def __init__(self, status, payload):
        self.status = status
        self._payload = payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def json(self):
        return self._payload

    async def text(self):
        return json.dumps(self._payload)


class _FakeSession:
    """Minimal aiohttp-like session: GET returns a preconfigured response."""

    def __init__(self, get_payload=None, get_status=200):
        self._get_payload = get_payload
        self._get_status = get_status
        self.get_urls = []

    def get(self, url):
        self.get_urls.append(url)
        return _FakeResp(self._get_status, self._get_payload)


def _service(session=None) -> "_ServiceCls":
    svc = object.__new__(_ServiceCls)
    svc.config = AutoscalerConfig(rollout_service_url="http://rollout")
    svc._http_session = session
    svc._state = AutoscalerState()
    svc.metrics_collector = MetricsCollector(svc.config)
    return svc


def _engines_payload(engines):
    return {
        "models": {"default": {"engine_groups": [{"engines": engines}]}},
        "observation": {"complete": True, "issues": []},
    }


@pytest.mark.parametrize("action", [ScalingAction.SCALE_OUT, ScalingAction.SCALE_IN])
def test_evaluate_incomplete_discovery_pauses_new_scaling(action):
    # Six visible, busy engines must not disguise two missing instances as 6/6 coverage.
    payload = _engines_payload(
        [{"rank": i, "url": f"http://e{i}", "status": "active"} for i in range(6)]
        + [{"rank": i, "status": "active"} for i in range(6, 8)]
    )
    payload["observation"] = {
        "complete": False,
        "issues": [{"scope": "default/0/6", "reason": "init_pending"}],
    }
    svc = _service(_FakeSession(get_payload=payload))
    svc._state.pending_requests = [{"request_id": "old", "action": "scale_out", "status": "ACTIVE"}]
    svc.metrics_collector = Mock()
    svc.metrics_collector.collect_all = AsyncMock(return_value={})
    svc.metrics_collector.get_aggregated_metrics.return_value = AggregatedMetrics(
        num_engines=6, avg_token_usage=0.9, coverage=1.0, is_empty=False
    )
    svc.decision_engine = Mock()
    svc.decision_engine.evaluate.return_value = ScalingDecision(action=action, delta=1)
    svc._execute_scale_out = AsyncMock()
    svc._execute_scale_in = AsyncMock()

    asyncio.run(svc._evaluate_and_scale())

    assert not svc._state.pending_requests  # Reconciliation still runs before discovery.
    assert svc._state.total_scale_operations == 1
    svc.metrics_collector.collect_all.assert_not_awaited()
    svc.metrics_collector.add_snapshot.assert_not_called()
    svc.decision_engine.evaluate.assert_not_called()
    svc.decision_engine.reset_condition_trackers.assert_called_once()
    svc._execute_scale_out.assert_not_awaited()
    svc._execute_scale_in.assert_not_awaited()
    assert svc._state.last_decision.action == ScalingAction.NONE
    assert svc._state.last_decision.confidence == 0
    assert "init_pending" in svc._state.last_decision.reason


@pytest.mark.parametrize("history", [[], [{"coverage": 1.0}]])
def test_status_incomplete_discovery_hides_stale_metrics(history):
    payload = _engines_payload([{"rank": 0, "url": "http://e0", "status": "active"}])
    payload["observation"] = {
        "complete": False,
        "issues": [{"scope": "default/0/1", "reason": "actor_dead_unreconciled"}],
    }
    svc = _service(_FakeSession(get_payload=payload))
    svc.metrics_collector = Mock()
    svc.metrics_collector.get_history.return_value = history
    svc.metrics_collector.collect_all = AsyncMock(return_value={})
    svc.metrics_collector.get_aggregated_metrics.return_value = AggregatedMetrics(coverage=1.0)

    status = asyncio.run(svc.get_autoscaler_status())

    assert status.current_engines == 1  # Visible count, explicitly marked incomplete.
    assert status.engine_observation == payload["observation"]
    assert status.recent_metrics is None
    svc.metrics_collector.collect_all.assert_not_awaited()
    svc.metrics_collector.add_snapshot.assert_not_called()


@pytest.mark.parametrize(
    "observation",
    [
        None,
        {},
        {"complete": "false", "issues": []},
        {"complete": 1, "issues": []},
        {"complete": True, "issues": {}},
        {"complete": True, "issues": [{"scope": "x", "reason": "init_pending"}]},
        {"complete": False, "issues": []},
        {"complete": False, "issues": [{"scope": "x"}]},
        {"complete": False, "issues": [{"scope": 1, "reason": "bad"}]},
        {"complete": False, "issues": [{"scope": "x", "reason": "bad", "extra": "x"}]},
    ],
)
def test_fetch_engines_rejects_invalid_observation(observation):
    payload = _engines_payload([{"rank": 0, "url": "http://e0", "status": "active"}])
    payload["observation"] = observation
    svc = _service(_FakeSession(get_payload=payload))

    _, observed = asyncio.run(svc._fetch_engines())

    assert observed == {
        "complete": False,
        "issues": [{"scope": "response", "reason": "observation_protocol_invalid"}],
    }


@pytest.mark.parametrize(
    "body",
    [
        None,
        [],
        {},
        {"models": []},
        {"models": {"default": None}},
        {"models": {"default": {}}},
        {"models": {"default": {"engine_groups": {}}}},
        {"models": {"default": {"engine_groups": [None]}}},
        {"models": {"default": {"engine_groups": [{}]}}},
        {"models": {"default": {"engine_groups": [{"engines": {}}]}}},
        {"models": {"default": {"engine_groups": [{"engines": [None]}]}}},
    ],
)
def test_fetch_engines_rejects_invalid_containers(body):
    if isinstance(body, dict):
        body["observation"] = {"complete": True, "issues": []}
    svc = _service(_FakeSession(get_payload=body))

    _, observed = asyncio.run(svc._fetch_engines())

    assert observed["complete"] is False
    assert observed["issues"][0]["reason"] == "observation_protocol_invalid"


def test_fetch_engines_old_producer_pauses_until_upgraded():
    payload = _engines_payload([{"rank": 0, "url": "http://e0", "status": "active"}])
    payload.pop("observation", None)
    svc = _service(_FakeSession(get_payload=payload))

    engines, observed = asyncio.run(svc._fetch_engines())

    assert len(engines) == 1
    assert observed == {
        "complete": False,
        "issues": [{"scope": "response", "reason": "observation_protocol_missing"}],
    }


@pytest.mark.parametrize("session", [None, _FakeSession(get_status=503)])
def test_fetch_engines_transport_error_is_incomplete(session):
    engines, observed = asyncio.run(_service(session)._fetch_engines())

    assert engines == []
    assert observed == {
        "complete": False,
        "issues": [{"scope": "response", "reason": "discovery_error"}],
    }


@pytest.mark.parametrize("error", [TimeoutError("request timed out"), ValueError("invalid JSON")])
def test_fetch_engines_exception_is_incomplete(error):
    session = Mock()
    response = _FakeResp(200, {})
    response.json = AsyncMock(side_effect=error)
    session.get.return_value = response

    engines, observed = asyncio.run(_service(session)._fetch_engines())

    assert engines == []
    assert observed["complete"] is False
    assert observed["issues"][0]["reason"] == "discovery_error"


def test_evaluate_dead_slot_pauses_and_recovery_restarts_debounce():
    # Initial + [DEAD, A, B, C]: visible=4 but backend counts 5 non-None handles.
    rows = [{"rank": i, "url": f"http://e{i}", "status": "active"} for i in (0, 2, 3, 4)]
    dead = {"rank": 1, "status": "dead", "actor_state": "ABSENT"}
    payload = _engines_payload([*rows, dead])
    payload["observation"] = {"complete": True, "issues": []}
    session = _FakeSession(get_payload=payload)
    svc = _service(session)
    svc.config.min_engines = 1
    svc.config.scale_in_policy.condition_duration_secs = 10
    now = [0.0]
    svc.decision_engine = ScalingDecisionEngine(svc.config, clock=lambda: now[0])
    svc.metrics_collector = Mock()
    svc.metrics_collector.collect_all = AsyncMock(return_value={})
    svc.metrics_collector.get_aggregated_metrics.return_value = AggregatedMetrics(
        num_engines=4, avg_token_usage=0.0, coverage=1.0, is_empty=False
    )
    svc._execute_scale_out = AsyncMock()
    svc._execute_scale_in = AsyncMock()

    # Seed an earlier valid streak; an incomplete cycle must break it.
    asyncio.run(svc._evaluate_and_scale())
    dead.update(status="active", actor_state="DEAD")
    payload["observation"] = {
        "complete": False,
        "issues": [{"scope": "default/0/1", "reason": "actor_dead_unreconciled"}],
    }
    now[0] = 10.0
    asyncio.run(svc._evaluate_and_scale())
    svc._execute_scale_in.assert_not_awaited()
    svc._execute_scale_out.assert_not_awaited()
    assert "actor_dead_unreconciled" in svc._state.last_decision.reason

    # Original cleanup has now made D -> None; counts agree, but debounce starts anew.
    dead.update(status="dead", actor_state="ABSENT")
    payload["observation"] = {"complete": True, "issues": []}
    now[0] = 11.0
    asyncio.run(svc._evaluate_and_scale())
    svc._execute_scale_in.assert_not_awaited()
    now[0] = 21.0
    asyncio.run(svc._evaluate_and_scale())
    svc._execute_scale_in.assert_awaited_once()
    assert svc._execute_scale_in.call_args.args[1] == 4


@pytest.mark.parametrize("evaluation_complete", [True, False])
def test_evaluate_status_interleaving_keeps_per_call_observation(evaluation_complete):
    async def run():
        first = _engines_payload([{"rank": 0, "url": "http://e0", "status": "active"}])
        first["observation"] = {
            "complete": evaluation_complete,
            "issues": [] if evaluation_complete else [{"scope": "default/0/1", "reason": "init_pending"}],
        }
        second = _engines_payload([{"rank": 0, "url": "http://e0", "status": "active"}])
        second["observation"] = {
            "complete": not evaluation_complete,
            "issues": [{"scope": "default/0/1", "reason": "init_pending"}] if evaluation_complete else [],
        }
        session = _FakeSession(get_payload=first)
        svc = _service(session)
        svc.metrics_collector = Mock()
        svc.metrics_collector.get_history.return_value = [{"coverage": 1.0}]
        svc.metrics_collector.collect_all = AsyncMock(return_value={})
        svc.metrics_collector.get_aggregated_metrics.return_value = AggregatedMetrics(coverage=1.0)
        svc.decision_engine = Mock()
        svc.decision_engine.evaluate.return_value = ScalingDecision(action=ScalingAction.NONE)
        fetched, resume = asyncio.Event(), asyncio.Event()
        original_fetch = svc._fetch_engines
        calls = 0

        async def interleaved_fetch():
            nonlocal calls
            calls += 1
            result = await original_fetch()
            if calls == 1:
                fetched.set()
                await resume.wait()
            return result

        svc._fetch_engines = interleaved_fetch
        evaluation = asyncio.create_task(svc._evaluate_and_scale())
        await asyncio.wait_for(fetched.wait(), timeout=2)
        session._get_payload = second
        status = await svc.get_autoscaler_status()
        resume.set()
        await asyncio.wait_for(evaluation, timeout=2)

        assert status.engine_observation["complete"] is not evaluation_complete
        assert svc.decision_engine.evaluate.call_count == int(evaluation_complete)
        assert svc.decision_engine.reset_condition_trackers.call_count == int(not evaluation_complete)

    asyncio.run(run())


def test_fetch_engines_filters_dead_slots():
    payload = _engines_payload(
        [
            {"rank": 0, "url": "http://e0", "status": "active"},
            {"rank": 1, "url": None, "status": "dead"},
            {"rank": 2, "url": "http://e2", "status": "active"},
        ]
    )
    svc = _service(_FakeSession(get_payload=payload))
    engines, observation = asyncio.run(svc._fetch_engines())
    assert observation == {"complete": True, "issues": []}
    ids = {e["id"] for e in engines}
    assert ids == {"engine_0", "engine_2"}
    assert all(e["status"] == "active" for e in engines)


def test_fetch_engines_all_dead_returns_empty():
    payload = _engines_payload(
        [
            {"rank": 0, "url": None, "status": "dead"},
            {"rank": 1, "url": None, "status": "dead"},
        ]
    )
    svc = _service(_FakeSession(get_payload=payload))
    engines, observation = asyncio.run(svc._fetch_engines())
    assert observation == {"complete": True, "issues": []}
    assert engines == []


def test_fetch_engines_skips_active_without_url():
    """An 'active' slot without a URL cannot be scraped -> excluded."""
    payload = _engines_payload(
        [
            {"rank": 0, "url": "", "status": "active"},
            {"rank": 1, "url": "http://e1", "status": "active"},
        ]
    )
    svc = _service(_FakeSession(get_payload=payload))
    engines, observation = asyncio.run(svc._fetch_engines())
    assert observation == {"complete": True, "issues": []}
    assert [e["id"] for e in engines] == ["engine_1"]


def test_fetch_engines_multinode_counts_logical_engines_only():
    """Count logical engines rather than physical node actors."""
    # 2 logical engines x 2 nodes each = 4 physical node-actor rows.
    # node-0 rows (rank 0, 2) carry a url; worker rows (rank 1, 3) do not.
    payload = _engines_payload(
        [
            {"rank": 0, "url": "http://e0", "status": "active"},  # engine A node-0
            {"rank": 1, "url": None, "status": "active"},  # engine A worker (no url)
            {"rank": 2, "url": "http://e2", "status": "active"},  # engine B node-0
            {"rank": 3, "url": None, "status": "active"},  # engine B worker (no url)
        ]
    )
    svc = _service(_FakeSession(get_payload=payload))
    engines, observation = asyncio.run(svc._fetch_engines())
    assert observation == {"complete": True, "issues": []}
    assert [e["id"] for e in engines] == ["engine_0", "engine_2"]
    assert len(engines) == 2  # logical engines, NOT 4 physical node actors


def test_evaluate_reconciles_pending_when_no_engines():
    svc = _service()
    called = {"pending": False}

    async def _no_engines():
        return [], {"complete": True, "issues": []}

    async def _spy_pending():
        called["pending"] = True

    class _Dec:
        def reset_condition_trackers(self):
            pass

    svc._fetch_engines = _no_engines
    svc._update_pending_requests = _spy_pending
    svc.decision_engine = _Dec()

    asyncio.run(svc._evaluate_and_scale())
    assert called["pending"] is True


def test_evaluate_resets_debounce_when_no_engines():
    """when engine discovery yields nothing (empty pool or transient.

    /engines failure), the debounce trackers must be reset before returning, so
    an accumulated scale-in streak does not fire immediately on recovery.
    """
    svc = _service()
    called = {"reset": False}

    async def _no_engines():
        return [], {"complete": True, "issues": []}

    async def _noop_pending():
        return None

    class _Dec:
        def reset_condition_trackers(self):
            called["reset"] = True

    svc._fetch_engines = _no_engines
    svc._update_pending_requests = _noop_pending
    svc.decision_engine = _Dec()

    asyncio.run(svc._evaluate_and_scale())
    assert called["reset"] is True


def test_update_pending_requests_treats_partial_as_terminal():
    svc = _service(session=_FakeSession())  # terminal-at-entry: GET is never issued
    svc._state.pending_requests = [{"request_id": "r1", "action": "scale_out", "status": "PARTIAL", "delta": 2}]
    asyncio.run(svc._update_pending_requests())
    assert svc._state.pending_requests == []
    assert len(svc._state.scale_history) == 1
    assert svc._state.scale_history[0]["request_id"] == "r1"
    assert svc._state.total_scale_operations == 1


def test_update_pending_requests_keeps_non_terminal():
    """A non-terminal scale-out (CREATING) is not moved when the server still
    reports it as non-terminal."""
    session = _FakeSession(get_payload={"status": "CREATING"}, get_status=200)
    svc = _service(session=session)
    svc._state.pending_requests = [{"request_id": "r1", "action": "scale_out", "status": "CREATING", "delta": 2}]
    asyncio.run(svc._update_pending_requests())
    assert len(svc._state.pending_requests) == 1
    assert svc._state.pending_requests[0]["status"] == "CREATING"
    assert len(svc._state.scale_history) == 0


def test_update_pending_requests_scale_in_completed_terminal():
    """scale_in terminal state is COMPLETED (not ACTIVE) -> moved to
    history."""
    svc = _service(session=_FakeSession())  # terminal-at-entry: GET is never issued
    svc._state.pending_requests = [{"request_id": "s1", "action": "scale_in", "status": "COMPLETED", "delta": 1}]
    asyncio.run(svc._update_pending_requests())
    assert svc._state.pending_requests == []
    assert len(svc._state.scale_history) == 1


def test_update_pending_requests_propagates_failure_categories():
    """A failed scale-out's source-classified failure_categories must be copied
    from the rollout status back into the tracked request and survive
    serialization to /scale_history (ScaleHistoryItem), so the monitor can
    bucket it without re-parsing error_message."""
    from relax.utils.autoscaler.autoscaler_service import ScaleHistoryItem

    session = _FakeSession(
        get_payload={
            "status": "FAILED",
            "error_message": "scale-out failed: NCCL transport mismatch: wrong_type",
            "failure_categories": ["NCCL_PRECHECK_TRANSPORT_MISMATCH"],
        },
        get_status=200,
    )
    svc = _service(session=session)
    svc._state.pending_requests = [
        {"request_id": "r1", "action": "scale_out", "status": "CREATING", "delta": 2, "triggered_at": 1.0}
    ]
    asyncio.run(svc._update_pending_requests())

    assert len(svc._state.scale_history) == 1
    record = svc._state.scale_history[0]
    assert record["failure_categories"] == ["NCCL_PRECHECK_TRANSPORT_MISMATCH"]
    # The /scale_history pydantic model must keep the field (not drop it).
    assert ScaleHistoryItem(**record).failure_categories == ["NCCL_PRECHECK_TRANSPORT_MISMATCH"]


class _FakePostSession:
    """aiohttp-like session that records POSTs and returns a preconfigured
    body.

    ``post_status``/``post_payload`` control the response; ``post_calls``
    captures ``(url, json_payload)`` tuples for assertions. A GET response can
    also be configured for orphan-404 checks.
    """

    def __init__(self, post_status=200, post_payload=None, get_status=200, get_payload=None):
        self._post_status = post_status
        self._post_payload = post_payload or {}
        self._get_status = get_status
        self._get_payload = get_payload or {}
        self.post_calls = []
        self.get_urls = []

    def post(self, url, json=None):
        self.post_calls.append((url, json))
        return _FakeResp(self._post_status, self._post_payload)

    def get(self, url):
        self.get_urls.append(url)
        return _FakeResp(self._get_status, self._get_payload)


def _decision(action, delta=1):
    return ScalingDecision(
        action=action,
        delta=delta,
        reason="test",
        triggered_conditions=["cond"],
        metrics_snapshot={"m": 1},
    )


@pytest.mark.parametrize("action", [ScalingAction.SCALE_OUT, ScalingAction.SCALE_IN])
def test_autoscaler_targets_the_only_named_rollout_model(action):
    payload = _engines_payload([{"rank": i, "url": f"http://e{i}", "status": "active"} for i in range(2)])
    payload["models"]["actor"] = payload["models"].pop("default")
    session = _FakePostSession(get_payload=payload, post_payload={"request_id": "r1"})
    svc = _service(session)
    svc.metrics_collector = Mock(collect_all=AsyncMock(return_value={}))
    svc.metrics_collector.get_aggregated_metrics.return_value = AggregatedMetrics(num_engines=2)
    svc.decision_engine = Mock()
    svc.decision_engine.evaluate.return_value = _decision(action)

    asyncio.run(svc._evaluate_and_scale())

    assert session.post_calls[0][1]["model_name"] == "actor"


def test_scale_out_noop_not_pending_records_history():
    session = _FakePostSession(post_status=200, post_payload={"request_id": "noop-xyz", "status": "NOOP"})
    svc = _service(session=session)
    asyncio.run(svc._execute_scale_out(_decision(ScalingAction.SCALE_OUT, delta=2), current_engines=3))

    assert svc._state.pending_requests == []
    assert len(svc._state.scale_history) == 1
    assert svc._state.scale_history[0]["status"] == "NOOP"
    assert svc._state.scale_history[0]["action"] == "scale_out"
    assert svc._state.total_scale_operations == 1
    # NOOP scaled nothing -> cooldown clock untouched.
    assert svc._state.last_scale_time is None


def test_scale_in_noop_not_pending_records_history():
    session = _FakePostSession(post_status=200, post_payload={"request_id": "noop-abc", "status": "NOOP"})
    svc = _service(session=session)
    asyncio.run(svc._execute_scale_in(_decision(ScalingAction.SCALE_IN, delta=1), current_engines=3))

    assert svc._state.pending_requests == []
    assert len(svc._state.scale_history) == 1
    assert svc._state.scale_history[0]["status"] == "NOOP"
    assert svc._state.scale_history[0]["action"] == "scale_in"
    assert svc._state.last_scale_time is None


def test_scale_out_pending_status_enters_pending():
    """A genuinely non-terminal status (PENDING) is tracked as pending."""
    session = _FakePostSession(post_status=200, post_payload={"request_id": "r1", "status": "PENDING"})
    svc = _service(session=session)
    asyncio.run(svc._execute_scale_out(_decision(ScalingAction.SCALE_OUT, delta=2), current_engines=3))

    assert len(svc._state.pending_requests) == 1
    assert svc._state.pending_requests[0]["request_id"] == "r1"
    assert svc._state.pending_requests[0]["status"] == "PENDING"
    assert svc._state.pending_requests[0]["delta"] == 2
    assert svc._state.last_scale_action == ScalingAction.SCALE_OUT
    assert svc._state.last_scale_time is not None


def test_scale_out_conflict_body_not_pending():
    """CONFLICT reported with a 2xx body must not enter pending."""
    session = _FakePostSession(post_status=200, post_payload={"request_id": "c1", "status": "CONFLICT"})
    svc = _service(session=session)
    asyncio.run(svc._execute_scale_out(_decision(ScalingAction.SCALE_OUT, delta=1), current_engines=2))

    assert svc._state.pending_requests == []
    assert len(svc._state.scale_history) == 0


def test_scale_out_conflict_409_not_pending():
    """CONFLICT surfaced as HTTP 409 (non-2xx) must not enter pending."""
    session = _FakePostSession(post_status=409, post_payload={"status": "CONFLICT", "detail": "scale in progress"})
    svc = _service(session=session)
    asyncio.run(svc._execute_scale_out(_decision(ScalingAction.SCALE_OUT, delta=1), current_engines=2))

    assert svc._state.pending_requests == []


def test_noop_does_not_block_next_cycle():
    session = _FakePostSession(post_status=200, post_payload={"request_id": "noop-1", "status": "NOOP"})
    svc = _service(session=session)
    asyncio.run(svc._execute_scale_out(_decision(ScalingAction.SCALE_OUT, delta=1), current_engines=2))
    assert svc._state.pending_requests == []

    # Next cycle: nothing pending -> _update_pending_requests issues no GET and
    # the active_pending gate would be open.
    asyncio.run(svc._update_pending_requests())
    assert svc._state.pending_requests == []
    assert session.get_urls == []


def test_scale_out_payload_omits_timeout_by_default():
    """default: config leaves scale_out_request_timeout_secs=None, so the
    payload must NOT carry timeout_secs (server inherits its 300s default)."""
    session = _FakePostSession(post_status=200, post_payload={"request_id": "r1", "status": "PENDING"})
    svc = _service(session=session)
    assert svc.config.scale_out_request_timeout_secs is None
    asyncio.run(svc._execute_scale_out(_decision(ScalingAction.SCALE_OUT, delta=1), current_engines=2))

    _, payload = session.post_calls[0]
    assert "timeout_secs" not in payload


def test_scale_out_payload_includes_configured_timeout():
    """when ops sets a short timeout, it is forwarded as timeout_secs."""
    session = _FakePostSession(post_status=200, post_payload={"request_id": "r1", "status": "PENDING"})
    svc = _service(session=session)
    svc.config.scale_out_request_timeout_secs = 120.0
    asyncio.run(svc._execute_scale_out(_decision(ScalingAction.SCALE_OUT, delta=1), current_engines=2))

    _, payload = session.post_calls[0]
    assert payload["timeout_secs"] == 120.0


def test_config_scale_out_timeout_defaults_none():
    cfg = AutoscalerConfig()
    assert cfg.scale_out_request_timeout_secs is None
    assert cfg.to_dict()["scale_out_request_timeout_secs"] is None


def test_config_scale_out_timeout_roundtrip(tmp_path):
    import yaml

    path = tmp_path / "autoscaler.yaml"
    path.write_text(yaml.safe_dump({"scale_out_request_timeout_secs": 90.0}))
    cfg = AutoscalerConfig.from_yaml(str(path))
    assert cfg.scale_out_request_timeout_secs == 90.0
    assert cfg.to_dict()["scale_out_request_timeout_secs"] == 90.0


def test_config_scale_out_timeout_rejects_non_positive():
    import pytest

    with pytest.raises(ValueError):
        AutoscalerConfig(scale_out_request_timeout_secs=0)


class _RecordingCollector:
    """Fake MetricsCollector that records the ``num_candidates`` passed to
    ``add_snapshot`` so tests can assert the coverage denominator is bound to
    the cycle's own engine count (not shared ``_last_num_candidates`` state
    that an interleaving /status collection could overwrite)."""

    def __init__(self):
        self.add_snapshot_num_candidates = []

    async def collect_all(self, engines):
        return {}

    def add_snapshot(self, snapshot, num_candidates=None):
        self.add_snapshot_num_candidates.append(num_candidates)

    def get_aggregated_metrics(self):
        # is_empty freezes the decision engine -> no scale execution needed.
        return AggregatedMetrics(is_empty=True, coverage=0.0)

    def get_history(self):
        return []


class _FreezeDecisionEngine:
    def evaluate(self, **kwargs):
        return ScalingDecision(
            action=ScalingAction.NONE,
            delta=0,
            reason="frozen",
            triggered_conditions=[],
            metrics_snapshot={},
        )


def test_evaluate_binds_coverage_denominator_to_current_engines():
    """``_evaluate_and_scale`` must pass an explicit ``num_candidates`` equal
    to this cycle's engine count.

    Relying on the collector's shared ``_last_num_candidates`` lets a
    concurrent /status collection overwrite the denominator, turning partial
    coverage into a false 1.0.
    """
    svc = _service()
    engines = [
        {"id": "engine_0", "url": "http://e0"},
        {"id": "engine_1", "url": "http://e1"},
    ]
    collector = _RecordingCollector()

    async def _engines():
        return engines, {"complete": True, "issues": []}

    async def _noop_pending():
        return None

    svc._fetch_engines = _engines
    svc._update_pending_requests = _noop_pending
    svc.metrics_collector = collector
    svc.decision_engine = _FreezeDecisionEngine()

    asyncio.run(svc._evaluate_and_scale())

    assert collector.add_snapshot_num_candidates == [len(engines)]


def test_status_binds_coverage_denominator_to_current_engines():
    """the /status real-time collection path must likewise bind the denominator
    to its own engine count."""
    svc = _service()
    engines = [
        {"id": "engine_0", "url": "http://e0"},
        {"id": "engine_1", "url": "http://e1"},
        {"id": "engine_2", "url": "http://e2"},
    ]
    collector = _RecordingCollector()

    async def _engines():
        return engines, {"complete": True, "issues": []}

    svc._fetch_engines = _engines
    svc.metrics_collector = collector

    asyncio.run(svc.get_autoscaler_status())

    assert collector.add_snapshot_num_candidates == [len(engines)]


def test_update_config_patches_coverage_and_timeout_fields():
    """PATCH must actually apply the three fields that already round-trip
    through YAML/to_dict (min_coverage_scale_out/in,
    scale_out_request_timeout_secs).

    Previously these were silently ignored because ConfigUpdateRequest lacked
    them.
    """
    from relax.utils.autoscaler.autoscaler_service import ConfigUpdateRequest

    svc = _service()
    req = ConfigUpdateRequest(
        min_coverage_scale_out=0.25,
        min_coverage_scale_in=0.75,
        scale_out_request_timeout_secs=45.0,
    )
    resp = asyncio.run(svc.update_config(req))

    assert svc.config.min_coverage_scale_out == 0.25
    assert svc.config.min_coverage_scale_in == 0.75
    assert svc.config.scale_out_request_timeout_secs == 45.0
    cfg = resp.config
    assert cfg["min_coverage_scale_out"] == 0.25
    assert cfg["min_coverage_scale_in"] == 0.75
    assert cfg["scale_out_request_timeout_secs"] == 45.0


def test_update_config_rejects_out_of_range_coverage():
    """coverage fields must be constrained to [0, 1]."""
    import pytest
    from pydantic import ValidationError

    from relax.utils.autoscaler.autoscaler_service import ConfigUpdateRequest

    with pytest.raises(ValidationError):
        ConfigUpdateRequest(min_coverage_scale_out=1.5)
    with pytest.raises(ValidationError):
        ConfigUpdateRequest(min_coverage_scale_in=-0.1)


def test_update_config_rejects_non_positive_timeout():
    """scale_out_request_timeout_secs must be > 0 when provided."""
    import pytest
    from pydantic import ValidationError

    from relax.utils.autoscaler.autoscaler_service import ConfigUpdateRequest

    with pytest.raises(ValidationError):
        ConfigUpdateRequest(scale_out_request_timeout_secs=0)


def test_config_request_rejects_zero_coverage():
    import pytest
    from pydantic import ValidationError

    from relax.utils.autoscaler.autoscaler_service import ConfigUpdateRequest

    with pytest.raises(ValidationError):
        ConfigUpdateRequest(min_coverage_scale_out=0)
    with pytest.raises(ValidationError):
        ConfigUpdateRequest(min_coverage_scale_in=0)


def test_update_config_coverage_takes_effect_in_decision_engine():
    """a legal coverage PATCH must update ``svc.config`` AND be visible on the
    freshly-rebuilt ``decision_engine.config`` -- proving the update actually
    takes effect on the object the decision loop reads (not just the request
    model)."""
    from relax.utils.autoscaler.autoscaler_service import ConfigUpdateRequest

    svc = _service()
    req = ConfigUpdateRequest(min_coverage_scale_out=0.7, min_coverage_scale_in=0.7)
    asyncio.run(svc.update_config(req))

    assert svc.config.min_coverage_scale_out == 0.7
    assert svc.config.min_coverage_scale_in == 0.7
    # The rebuilt decision engine must read the new values (it holds a reference
    # to the same config instance).
    assert svc.decision_engine.config.min_coverage_scale_out == 0.7
    assert svc.decision_engine.config.min_coverage_scale_in == 0.7


def test_update_config_validate_backstop_rejects_invariant_violation():
    """defense-in-depth: a PATCH can pass every per-field pydantic bound
    yet still violate a cross-field dataclass invariant.

    ``metrics_interval_secs`` (gt=0) alone is a valid field, but pushing it
    above the current ``evaluation_interval_secs`` (default 30) breaks
    ``evaluation_interval_secs >= metrics_interval_secs``. The end-of-update
    ``self.config.validate()`` must catch it and raise, instead of committing a
    self-inconsistent config and rebuilding the decision engine around it.
    """
    import pytest

    from relax.utils.autoscaler.autoscaler_service import ConfigUpdateRequest

    svc = _service()
    assert svc.config.evaluation_interval_secs == 30.0
    req = ConfigUpdateRequest(metrics_interval_secs=100.0)  # > evaluation_interval_secs
    with pytest.raises(ValueError):
        asyncio.run(svc.update_config(req))


def test_update_config_failed_validation_preserves_live_config_and_subsequent_patches():
    """A rejected PATCH must be atomic: live config, decision_engine, and
    metrics_collector stay unchanged and later valid PATCHes still succeed."""
    from relax.utils.autoscaler.autoscaler_service import ConfigUpdateRequest, ScaleOutPolicyUpdate

    svc = _service()
    svc.decision_engine = ScalingDecisionEngine(svc.config)
    before = svc.config.to_dict()

    bad_req = ConfigUpdateRequest(
        scale_out_cooldown_secs=12.0,
        metrics_interval_secs=100.0,
        scale_out_policy=ScaleOutPolicyUpdate(token_usage_threshold=0.25),
    )
    with pytest.raises(ValueError, match="evaluation_interval_secs"):
        asyncio.run(svc.update_config(bad_req))

    assert svc.config.to_dict() == before
    assert svc.decision_engine.config.to_dict() == before
    assert svc.metrics_collector.config.to_dict() == before

    good_req = ConfigUpdateRequest(scale_out_cooldown_secs=30.0)
    resp = asyncio.run(svc.update_config(good_req))
    assert resp.status == "ok"
    assert svc.config.scale_out_cooldown_secs == 30.0
    assert svc.decision_engine.config.scale_out_cooldown_secs == 30.0
    assert svc.metrics_collector.config.scale_out_cooldown_secs == 30.0


def test_update_config_updates_min_and_max_engines_simultaneously():
    """Raising or lowering both bounds together in one PATCH must validate
    against the incoming pair, not the stale current max_engines."""
    from relax.utils.autoscaler.autoscaler_service import ConfigUpdateRequest

    svc = _service()
    svc.config.min_engines = 1
    svc.config.max_engines = 4

    resp = asyncio.run(svc.update_config(ConfigUpdateRequest(min_engines=8, max_engines=16)))
    assert resp.status == "ok"
    assert (svc.config.min_engines, svc.config.max_engines) == (8, 16)

    resp = asyncio.run(svc.update_config(ConfigUpdateRequest(min_engines=2, max_engines=4)))
    assert resp.status == "ok"
    assert (svc.config.min_engines, svc.config.max_engines) == (2, 4)

    with pytest.raises(ValueError, match="min_engines"):
        asyncio.run(svc.update_config(ConfigUpdateRequest(min_engines=10, max_engines=5)))
    assert (svc.config.min_engines, svc.config.max_engines) == (2, 4)


def test_update_config_simultaneous_threshold_lowering_has_no_spurious_warning():
    """Lowering both scale_out and scale_in token_usage_threshold together must
    compare against the updated candidate, not the stale scale_in threshold."""
    from relax.utils.autoscaler.autoscaler_service import (
        ConfigUpdateRequest,
        ScaleInPolicyUpdate,
        ScaleOutPolicyUpdate,
    )

    svc = _service()
    req = ConfigUpdateRequest(
        scale_out_policy=ScaleOutPolicyUpdate(token_usage_threshold=0.25),
        scale_in_policy=ScaleInPolicyUpdate(token_usage_threshold=0.10),
    )
    resp = asyncio.run(svc.update_config(req))

    assert resp.status == "ok"
    assert resp.warnings == []
    assert svc.config.scale_out_policy.token_usage_threshold == 0.25
    assert svc.config.scale_in_policy.token_usage_threshold == 0.10
    assert svc.decision_engine.config.scale_out_policy.token_usage_threshold == 0.25
    assert svc.decision_engine.config.scale_in_policy.token_usage_threshold == 0.10


def _genrm_service(replicas, *, offloaded=0, minimum=1):
    engines = [{"rank": i, "url": f"http://{i}", "status": "active"} for i in range(replicas - offloaded)]
    payload = _engines_payload(engines)
    capacity = payload["models"].pop("default")
    capacity.update(min_replicas=2, current_replicas=replicas, draining_replicas=0, offloaded_replicas=offloaded)
    payload.update(role="genrm", models={"judge": capacity})
    svc = _service(_FakePostSession(get_payload=payload, post_payload={"request_id": "scale", "status": "PENDING"}))
    svc.config = AutoscalerConfig(genrm_model="judge", min_engines=minimum, max_engines=3)
    return svc


@pytest.mark.parametrize("status", ["ACTIVE", "PARTIAL", "UNKNOWN"])
def test_genrm_completion_restarts_cooldown_only_after_confirmation(status, monkeypatch):
    http = _FakeSession(get_payload={"status": status, "engine_ids": ["engine_2"]})
    svc = _service(http)
    svc.config.genrm_model = "judge"
    svc.decision_engine = ScalingDecisionEngine(svc.config)
    svc._state.last_scale_time = 1
    svc._state.last_scale_action = ScalingAction.SCALE_OUT
    svc._state.pending_requests = [{"request_id": "op", "action": "scale_out", "status": "PENDING"}]
    monkeypatch.setattr("relax.utils.autoscaler.autoscaler_service.time.time", lambda: 1234.0)
    if status == "UNKNOWN":
        http._get_status = 404
        for detail in ["Not Found"] * 3 + ["Unknown GenRM operation op"] * 2:
            http._get_payload = {"detail": detail}
            asyncio.run(svc._update_pending_requests())
            assert svc._state.pending_requests
    asyncio.run(svc._update_pending_requests())
    assert not svc._state.pending_requests
    assert svc._state.scale_history[0]["status"] == status
    assert svc._state.last_scale_time == svc._state.scale_history[0]["completed_at"] == 1234.0


def test_genrm_idle_window_starts_after_placement_and_backlog_can_reverse_scale_in():
    cfg = AutoscalerConfig(genrm_model="judge", max_engines=4)
    cfg.scale_in_policy.condition_duration_secs = 120
    cfg.scale_out_policy.condition_duration_secs = 30
    clock = Mock()
    engine = ScalingDecisionEngine(cfg, clock=clock)
    idle = AggregatedMetrics(num_engines=3)
    pending = [{"action": "scale_out", "status": "PENDING"}]
    for t in range(0, 270, 30):
        clock.return_value = t
        assert engine.evaluate(idle, 3, None, None, pending if t < 150 else []).action == ScalingAction.NONE
    clock.return_value = 270
    assert engine.evaluate(idle, 3, None, None, []).action == ScalingAction.SCALE_IN

    busy = AggregatedMetrics(num_engines=2, total_queue_reqs=200)
    now = time.time()
    assert engine.evaluate(busy, 2, now, ScalingAction.SCALE_IN, []).action == ScalingAction.NONE
    clock.return_value += 30
    assert engine.evaluate(busy, 2, now, ScalingAction.SCALE_OUT, []).action == ScalingAction.NONE
    assert engine.evaluate(busy, 2, now, ScalingAction.SCALE_IN, pending).action == ScalingAction.NONE
    assert engine.evaluate(busy, 2, now, ScalingAction.SCALE_IN, []).action == ScalingAction.SCALE_OUT


@pytest.mark.parametrize("usage", [[0.15], [0.15] * 8, [0.15, 0.9]])
def test_kv_pressure_tracks_busiest_rank_and_queues_add_up(usage):
    from relax.utils.autoscaler.metrics_collector import parse_prometheus_metrics

    data = parse_prometheus_metrics(
        "\n".join(
            f'sglang:token_usage{{rank="{i}"}} {ratio}\nsglang:num_queue_reqs{{rank="{i}"}} 2\n'
            f'sglang:num_running_reqs{{priority="",rank="{i}"}} 3\n'
            f'sglang:num_running_reqs{{priority="1",rank="{i}"}} 3\n'
            f'sglang:num_queue_reqs{{rank="{i}",priority="2"}} 2'
            for i, ratio in enumerate(usage)
        )
    )
    assert data["sglang:token_usage"] == max(usage)
    assert data["sglang:num_queue_reqs"] == 2 * len(usage)
    assert data["sglang:num_running_reqs"] == 3 * len(usage)


def test_genrm_latency_only_counts_new_observations_from_the_same_engine():
    svc = _genrm_service(2, offloaded=1)
    row = svc._http_session._get_payload["models"]["judge"]["engine_groups"][0]["engines"][0]
    c = MetricsCollector(AutoscalerConfig(genrm_model="judge"))
    c._session = MagicMock()
    resp = c._session.get.return_value.__aenter__.return_value
    resp.status = 200

    def sample(n, slow, url="http://first", instance="a"):
        key = "sglang:time_to_first_token_seconds"
        resp.text = AsyncMock(
            return_value=f'{key}_bucket{{le="1"}} {n - slow}\n{key}_bucket{{le="+Inf"}} {n}\n{key}_count {n}\n'
        )
        row.update(url=url, instance_id=instance)
        engines, _ = asyncio.run(svc._fetch_engines())
        c.add_snapshot(asyncio.run(c.collect_all(engines)))
        return c.get_aggregated_metrics()

    assert sample(100, 100).max_ttft_p95 == 0
    assert sample(100, 100).max_ttft_p95 == 0
    assert sample(102, 101).max_ttft_p95_overflow
    assert not sample(103, 101).max_ttft_p95_overflow
    assert sample(2, 2).max_ttft_p95 == 0
    assert sample(4, 4, "http://replacement").max_ttft_p95 == 0
    assert not sample(5, 5, "http://replacement", "b").max_ttft_p95_overflow
    assert sample(6, 6, "http://replacement", "b").max_ttft_p95_overflow


@pytest.mark.asyncio
@pytest.mark.parametrize("n,queue,minimum,target", [(2, 100, 1, 3), (2, 0, 1, None), (3, 0, 1, 2), (3, 0, 3, None)])
async def test_genrm_floor_and_scale_targets(n, queue, minimum, target):
    svc = _genrm_service(n, minimum=minimum)
    if n == 2:
        # A partially rebuilt baseline must still produce a complete observation and scale back to three.
        from relax.distributed.ray.genrm_elastic import GenRMElasticPool

        pool = GenRMElasticPool(3, {i: ("host", i + 1) for i in range(3)})
        pool.publish_baseline({0: ("host", 1), 2: ("host", 3)})
        capacity = pool.describe()
        capacity["engine_groups"] = [{"engines": capacity.pop("engines")}]
        svc._http_session._get_payload["models"]["judge"] = capacity
    svc.config.scale_in_policy.condition_duration_secs = svc.config.scale_out_policy.condition_duration_secs = 0
    svc.decision_engine = ScalingDecisionEngine(svc.config)
    svc.metrics_collector = Mock(collect_all=AsyncMock(return_value={}))
    svc.metrics_collector.get_aggregated_metrics.return_value = AggregatedMetrics(
        num_engines=n, total_queue_reqs=queue
    )
    await svc._evaluate_and_scale()
    assert (await svc.get_autoscaler_status()).min_engines == max(2, minimum)
    if target is None:
        assert not svc._http_session.post_calls
    else:
        ((url, body),) = svc._http_session.post_calls
        action = "scale_out" if queue else "scale_in"
        assert url == f"http://localhost:8000/genrm/{action}"
        assert body["num_replicas"] == target


def test_genrm_offloaded_capacity_must_account_for_missing_engines():
    svc = _genrm_service(3, offloaded=1)
    engines, obs = asyncio.run(svc._fetch_engines())
    assert obs["complete"] and len(engines) == 2 and obs["allocated_replicas"] == 3
    svc._http_session._get_payload["models"]["judge"]["offloaded_replicas"] = 0
    assert not asyncio.run(svc._fetch_engines())[1]["complete"]
