# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import ray

from relax.utils.autoscaler.config import AutoscalerConfig
from relax.utils.autoscaler.scale_out_arbitration import Demand, choose
from relax.utils.autoscaler.scaling_decision import ScalingAction, ScalingDecision
from relax.utils.autoscaler.shared_scale_out import SharedScaleOut, start_shared_scale_out


def test_shared_scale_out_rejects_different_replica_sizes(tmp_path):
    path = tmp_path / "autoscaler.yaml"
    path.write_text("shared_scale_out: {genrm_policy: reward}\ngenrm_autoscalers: {reward: {genrm_model: judge}}\n")
    policies = AutoscalerConfig.deployments_from_yaml(path)
    args = SimpleNamespace(
        colocate=True,
        rollout_external=False,
        rollout_elastic_config={"num_gpus_per_engine": 4},
        rollout_num_gpus_per_engine=8,
        num_gpus_per_node=8,
        _genrm_instances_resolved={"judge": {"elastic_config": {"num_gpus_per_engine": 2}}},
    )
    with pytest.raises(ValueError, match="identical"):
        start_shared_scale_out(args, policies)


def _bid(pressure):
    return Demand(1, pressure, 5, ScalingDecision(ScalingAction.SCALE_OUT, delta=1))


def test_shared_scale_out_uses_step_tail_only_for_comparable_queues_and_stable_capacity():
    metrics = {
        "perf/rollout_generated_samples": 64,
        "perf/genrm_completed_samples": 64,
        "perf/rollout_finish_time": 80,
        "perf/genrm_finish_time": 100,
        "perf/genrm_tail_time": 20,
    }
    for role in ("rollout", "genrm"):
        metrics.update(
            {
                f"perf/{role}_replicas/min": 1,
                f"perf/{role}_replicas/max": 1,
                f"perf/{role}_queue_time/coverage": 1,
                f"perf/{role}_queue_time/p95": 7,
            }
        )
    bids = {"rollout": _bid(3), "genrm": _bid(2.8)}
    bids["rollout"].since, bids["genrm"].since = 1, 2
    steps = [(8, metrics), (9, metrics.copy())]
    assert choose(bids, None, steps)[0] == "genrm"
    bids["rollout"].pressure = 6
    assert choose(bids, None, steps)[0] == "rollout"
    bids["rollout"].pressure = 3
    steps[1][1]["perf/genrm_replicas/max"] = 2
    assert choose(bids, None, steps)[0] == "rollout"


@pytest.mark.asyncio
async def test_shared_scale_out_late_applicant_gets_same_pg_after_pressure_reversal(monkeypatch):
    pool = SharedScaleOut("autoscaler-genrm-reward", "judge", [{"GPU": 1}] * 4, 30, 1)
    ready = asyncio.get_running_loop().create_future()
    pg = Mock()
    pg.ready.return_value = ready
    create, remove = Mock(return_value=pg), Mock()
    monkeypatch.setattr("ray.util.placement_group", create)
    monkeypatch.setattr("ray.util.remove_placement_group", remove)
    apps = {name: Mock() for name in ("rollout", "genrm", *pool.apps.values())}
    monkeypatch.setattr("ray.serve.get_app_handle", apps.__getitem__)
    rollout, judge = Mock(), Mock()
    apps["rollout"].get_rollout_manager.remote = AsyncMock(return_value=rollout)
    apps["genrm"].get_genrm_manager.remote = AsyncMock(return_value=judge)
    rollout.get_recent_rollout_metrics.remote = AsyncMock(return_value=[])
    winner = apps[pool.apps["genrm"]]
    fresh = _bid(4)
    fresh.timeout = 45
    winner.refresh_scale_out.remote = AsyncMock(return_value=fresh)
    apps["autoscaler"].refresh_scale_out.remote = AsyncMock(return_value=_bid(1.2))
    winner.record_shared_scale_out.remote = AsyncMock(return_value=10.0)
    receipt = {"request_id": pg.id.hex(), "status": "PENDING"}
    # Lose the reply and make the manager's first lookup race registration.
    judge.request_scale.remote = AsyncMock(side_effect=ray.exceptions.RayError())
    judge.get_scale_status.remote = AsyncMock(side_effect=[None, receipt])
    await pool.update("rollout", _bid(6))
    await asyncio.sleep(0)
    await pool.update("genrm", _bid(2))
    delayed = _bid(2)
    delayed.since = 9.0
    await pool.update("genrm", delayed)
    assert not judge.request_scale.remote.called
    ready.set_result(pg)
    await asyncio.wait_for(pool.task, timeout=3)
    # A pre-acceptance evaluation can arrive after the manager and policy have acknowledged the PG.
    await pool.update("rollout", None)
    await pool.update("genrm", delayed)
    await asyncio.wait_for(pool.task, timeout=3)
    create.assert_called_once()
    rollout.get_recent_rollout_metrics.remote.assert_not_called()
    judge.request_scale.remote.assert_awaited_once_with("out", 2, 45, preallocated_pg=pg)
    assert winner.record_shared_scale_out.remote.await_args.args[1] == receipt
    rollout.create_scale_out_request.remote.assert_not_called()
    remove.assert_not_called()


@pytest.mark.asyncio
async def test_shared_scale_out_withdrawal_releases_unassigned_pg(monkeypatch):
    pool = SharedScaleOut("autoscaler-genrm-reward", "judge", [{"GPU": 1}] * 4, 30, 1)
    pg = Mock()
    pg.ready.return_value = asyncio.get_running_loop().create_future()
    remove = Mock()
    monkeypatch.setattr("ray.util.placement_group", Mock(return_value=pg))
    monkeypatch.setattr("ray.util.remove_placement_group", remove)
    await pool.update("rollout", _bid(2))
    await asyncio.sleep(0)
    await pool.update("rollout", None)
    await pool.stop()
    remove.assert_called_once_with(pg)
