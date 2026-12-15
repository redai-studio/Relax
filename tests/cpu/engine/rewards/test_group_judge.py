# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest

from relax.engine import rewards
from relax.engine.judges import BridgeRuntime, GroupOutcome, GroupRequest, JudgeOutcome, JudgeRequest, canonical_json
from relax.utils.types import Sample


@pytest.fixture
def group_reward(monkeypatch):
    async def evaluate(request, context):
        score = request.payload["score"]
        return JudgeOutcome(request.fingerprint, "completed", canonical_json({"reward": score, "rating": score}))

    async def aggregate(group, outcomes, context):
        if any(outcome.report["reward"] < 0 for outcome in outcomes):
            return GroupOutcome("rejected", reason="invalid candidate")
        # A policy may aggregate in a different order than the input samples.
        results = tuple(
            {"candidate_id": request.candidate_id, "payload": outcome.report}
            for request, outcome in reversed(list(zip(group.requests, outcomes, strict=True)))
        )
        return GroupOutcome("accepted", results)

    async def score(args, samples):
        group = GroupRequest(
            "run",
            "group",
            tuple(
                JudgeRequest(
                    "run",
                    "group",
                    str(sample.index),
                    "pointwise",
                    "test",
                    canonical_json(
                        {
                            "score": float(sample.response),
                        }
                    ),
                )
                for sample in samples
            ),
            len(samples),
        )
        runtime = BridgeRuntime({"test": SimpleNamespace(evaluate=evaluate)}, SimpleNamespace(aggregate=aggregate), 2)
        try:
            return await runtime.evaluate(group)
        finally:
            await runtime.close()

    # Only the application reward module is replaced. The training entry
    # point, executor, runtime and reward projection are the real code.
    monkeypatch.setattr(rewards, "load_function", lambda path: score)
    monkeypatch.setattr(rewards.RewardExecutor, "_instance", None)
    return SimpleNamespace(
        custom_rm_path="plugin.score",
        group_rm=True,
        reward_key=None,
        reward_max_concurrency=2,
        reward_num_workers=1,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("reward_key", [None, "rating"])
async def test_judge_rewards_follow_candidate_order(group_reward, reward_key):
    group_reward.reward_key = reward_key
    samples = [Sample(index=3, response="0.25"), Sample(index=8, response="0.75")]

    result = await rewards.batched_async_rm(group_reward, samples)

    if reward_key is None:
        assert result == [0.25, 0.75]
    else:
        assert result == [{"reward": 0.25, "rating": 0.25}, {"reward": 0.75, "rating": 0.75}]


@pytest.mark.asyncio
async def test_judge_rejection_cannot_silently_produce_training_scores(group_reward):
    samples = [Sample(index=3, response="0.25"), Sample(index=8, response="-1")]

    with pytest.raises(rewards.RewardExecutionError, match="Judge rejected group: invalid candidate"):
        await rewards.batched_async_rm(group_reward, samples)
