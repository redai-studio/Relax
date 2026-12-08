# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from relax.engine.rollout.deferred_inference import DeferredInferenceSession
from relax.utils.types import Sample


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_genrm_session_scores_before_publish_and_reuses_processed_reward(monkeypatch, fail):
    from relax.utils import misc
    from relax.utils.utils import post_process_rewards

    args = SimpleNamespace(
        _genrm_instances_resolved={"judge": {}},
        defer_reward_to_post_process=True,
        _genrm_colocate_with_rollout=True,
        custom_reward_post_process_path="test.hook",
        reward_key=None,
    )
    events = []

    args._inference_phase_coordinator = SimpleNamespace(
        switch=SimpleNamespace(remote=AsyncMock(side_effect=events.append))
    )

    def hook(scoring_args, samples):
        assert scoring_args._managed_genrm_scoring_phase
        events.append("score")
        if fail and samples[0].index == 2:
            raise ConnectionError("judge unavailable")
        for sample in samples:
            sample.reward = 0.75
        return [0.25] * len(samples)

    async def publish(args, payload, count, rollout_id, client, *, is_last, operation_id):
        events.append("publish")
        assert post_process_rewards(args, payload[0]) == [0.25]
        assert is_last == (count == 1)
        return operation_id

    monkeypatch.setattr(misc, "load_function", lambda path: hook)
    session = DeferredInferenceSession.maybe_create(args, 0, None, None, publish=publish)
    assert session is not None
    await session.transfer(args, [[Sample(index=1, response_length=1)]], 0, 0, None)
    await session.transfer(args, [[Sample(index=2, response_length=1)]], 1, 0, None)
    await session.transfer(args, [], 2, 0, None, is_last=True)
    assert not events
    if fail:
        with pytest.raises(RuntimeError, match="did not publish"):
            await session.flush()
        assert events == ["genrm", "score", "score", "inference"]
    else:
        await session.flush()
        assert events == ["genrm", "score", "score", "inference", "publish", "publish"]


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_sync_scoring_keeps_phase_until_callback_finishes(fail):
    from relax.engine.inference.phases import PhaseCoordinator
    from relax.engine.rollout.inference_phase import async_inference_phase
    from relax.utils.async_utils import run_sync_to_completion

    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    events = []

    async def call(owner, method):
        events.append((owner, method))

    coordinator = PhaseCoordinator.__ray_metadata__.modified_class(
        {"inference": ("student",), "genrm": ("judge",)}, "inference", call
    )
    args = SimpleNamespace(
        _genrm_instances_resolved={"judge": {}},
        _genrm_colocate_with_rollout=True,
        _inference_phase_coordinator=SimpleNamespace(switch=SimpleNamespace(remote=coordinator.switch)),
    )

    def hook():
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        events.append("scored")
        if fail:
            raise ConnectionError("judge unavailable")

    async def score():
        async with async_inference_phase(args, "genrm"):
            await run_sync_to_completion(hook)

    task = asyncio.create_task(score())
    try:
        await asyncio.wait_for(entered.wait(), 2)
        for _ in range(2):
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            assert events == [("student", "offload"), ("judge", "onload")]
    finally:
        release.set()
    error = ConnectionError if fail else asyncio.CancelledError
    with pytest.raises(error):
        await asyncio.wait_for(task, 2)
    assert events[-3:] == ["scored", ("judge", "offload"), ("student", "onload")]


@pytest.mark.asyncio
async def test_teacher_failure_with_valid_stale_target_prevents_publication(monkeypatch):
    from relax.engine.rollout import deferred_inference

    monkeypatch.setattr(deferred_inference, "deferred_opd_active", lambda args: True)
    switch = AsyncMock()
    args = SimpleNamespace(
        _inference_phase_coordinator=SimpleNamespace(switch=SimpleNamespace(remote=switch)),
        use_opd=True,
        opd_type="sglang",
        teacher_hf_checkpoint="teacher",
        colocate=True,
        hybrid=False,
        resource={"actor": [1, 1], "rollout": [1, 1], "teacher": [1, 1]},
    )
    manager = SimpleNamespace(
        schema_opd_transfer_data=lambda: ["teacher_log_probs"],
        prepare_teacher_inputs=AsyncMock(),
        score_teacher=AsyncMock(side_effect=[[True], [False]]),
        needs_student_prefill=True,
        score_student_at_teacher=AsyncMock(),
    )
    sample = Sample(index=1, tokens=[1, 2], response_length=1, teacher_log_probs=[-0.1])
    publish = AsyncMock()
    session = DeferredInferenceSession.maybe_create(args, 0, None, manager, publish=publish)
    first = Sample(index=0, tokens=[1, 2], response_length=1, teacher_log_probs=[-0.2])
    await session.transfer(args, [[first]], 0, 0, None)
    await session.transfer(args, [[sample]], 1, 0, None, is_last=True)
    with pytest.raises(RuntimeError, match=r"1 sample\(s\) were not scored"):
        await session.flush()
    assert [call.args for call in manager.score_teacher.await_args_list] == [([first],), ([sample],)]
    manager.score_student_at_teacher.assert_not_awaited()
    publish.assert_not_awaited()
    assert [call.args for call in switch.await_args_list] == [("teacher",), ("inference",)]
