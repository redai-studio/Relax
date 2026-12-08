# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
from types import SimpleNamespace

import pytest

from relax.engine.rewards.async_eval import defer_eval_reward
from relax.engine.rollout import workload as module
from relax.engine.rollout.base_types import RolloutFnEvalOutput
from relax.utils.types import Sample


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True])
async def test_managed_workload_drains_background_scores_before_reporting(monkeypatch, failed):
    sample = Sample(index=0)
    result = RolloutFnEvalOutput({"test": {"samples": [sample]}}, {})
    scored = asyncio.get_running_loop().create_future()
    judge = SimpleNamespace(score=SimpleNamespace(remote=lambda *args: scored))
    args = SimpleNamespace(
        rollout_function_path="rollout",
        eval_function_path="relax.engine.rollout.sglang_rollout.generate_rollout",
        custom_reward_post_process_path=None,
        custom_convert_samples_to_train_data_path=None,
    )

    def evaluate(*args, evaluation):
        assert defer_eval_reward(sample, {"evaluation": evaluation})
        return result

    monkeypatch.setattr(module, "load_function", lambda path: evaluate)
    workload = module.RolloutWorkload(args, None, None)
    workload._eval_judge = judge
    reported = []
    monkeypatch.setattr(workload, "_record_eval_result", lambda step, result: reported.append((step, result)))
    await workload.eval(7)
    assert reported == []
    draining = asyncio.create_task(workload.drain_eval_judges())
    await asyncio.sleep(0)
    assert not draining.done()
    if failed:
        scored.set_exception(RuntimeError("judge failed"))
        with pytest.raises(RuntimeError, match="judge failed"):
            await asyncio.wait_for(draining, 2)
        assert reported == []
    else:
        sample.reward = 0.5
        scored.set_result(result)
        await asyncio.wait_for(draining, 2)
        assert reported == [(7, result)]
        assert reported[0][1].data["test"]["samples"][0].reward == 0.5


def test_sft_eval_reports_completed_train_step_and_uses_eval_reward_key(monkeypatch):
    from relax.distributed.ray import rollout

    published = []
    monkeypatch.setattr(rollout.tracking_utils, "log", lambda args, data, **kwargs: published.append(data))
    monkeypatch.setattr(rollout.tracking_utils, "flush_metrics", lambda *args: None)
    workload = object.__new__(module.RolloutWorkload)
    workload.args = SimpleNamespace(
        loss_type="sft",
        reward_key="train_score",
        eval_reward_key="eval_score",
        wandb_always_use_train_step=True,
        n_samples_per_prompt=2,
        rollout_batch_size=4,
        global_batch_size=2,
        log_reward_category=None,
        advantage_estimator="grpo",
        custom_eval_rollout_log_function_path=None,
        log_passrate=False,
        rollout_result_dir=None,
        sglang_speculative_algorithm=None,
        opd_teacher_key=None,
    )
    sample = Sample(response="ready", reward={"eval_score": 1.0})
    data = {"sft_predict": {"rewards": [1.0], "samples": [sample]}}
    workload._record_eval_result(7, RolloutFnEvalOutput(data, {}))
    assert published[0]["eval/step"] == 7
    assert published[0]["eval/sft_predict/zero_std/count_1.0"] == 1
    assert workload.args.reward_key == "train_score"
