# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Prefilter metrics must not change supported Group reward contracts."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from relax.agentic.pipeline import GroupExport, SampleExport, SessionExport
from relax.agentic.pipeline.reward import RewardDomain
from relax.agentic.rollout import _run_group
from relax.utils.types import Sample
from tests.cpu.test_agentic_rollout import _runtime_args


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,value,reward_key,expected",
    [
        ("eval", {"eval_score": 3.0}, "train_score", None),
        ("train", [1.0, 0.0], None, None),
        ("train", {"train_score": 2.0}, "train_score", 2.0),
    ],
)
async def test_prefilter_metrics_preserve_eval_and_dense_rewards(mode, value, reward_key, expected):
    args = _runtime_args(n_samples_per_prompt=1, reward_key=reward_key, eval_reward_key="eval_score")
    sample = Sample(index=0, session_id="s", reward=value)
    session = SessionExport((SampleExport("answer", sample),))
    completion = asyncio.get_running_loop().create_future()
    completion.set_result(session)
    stream = SimpleNamespace(
        group_id="g",
        session_results=(SimpleNamespace(session_id="s", completion=completion),),
    )
    group = GroupExport("g", (session,))
    runtime = SimpleNamespace(collect_group=AsyncMock(return_value=group), drop_group=AsyncMock())
    group_filter = Mock(return_value=True)
    reward = RewardDomain(args, mode, group_filter=group_filter)

    assert await _run_group(runtime, reward, stream, None) is group
    assert sample.reward is value
    if mode == "train":
        group_filter.assert_called_once_with([sample])
    else:
        group_filter.assert_not_called()
    metrics = reward.collect_metrics()
    if expected is None:
        assert "rollout/pre_filter/raw_reward" not in metrics
    else:
        assert metrics["rollout/pre_filter/raw_reward"] == expected
