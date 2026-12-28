# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException

from relax.components.rollout import Rollout
from relax.distributed.ray.rollout import RolloutManager
from relax.engine.rewards.async_eval import EvalJudgeError


def _manager():
    manager = object.__new__(RolloutManager.__ray_metadata__.modified_class)
    manager.args = SimpleNamespace(inference_recovery=True)
    manager._eval_judge_tasks, manager._eval_judge_errors = set(), []
    manager._eval_judge_init_lock = asyncio.Lock()
    return manager


def _component(eval_rpc, drain_rpc):
    def submit(rollout_id):
        return asyncio.create_task(eval_rpc(rollout_id))

    def drain(refs, **kwargs):
        # Each actor gets its own cancelable waiter for the same Ray ObjectRef.
        return drain_rpc([asyncio.shield(ref) for ref in refs], **kwargs)

    rollout = object.__new__(Rollout.func_or_class.__mro__[1])
    rollout._logger_instance = logging.getLogger(__name__)
    rollout.config = SimpleNamespace(eval_interval=1, eval_prompt_data=["eval"])
    rollout.num_rollout_per_epoch = None
    rollout._eval_draining = False
    rollout._eval_handlers = {}
    rollout._eval_error = None
    rollout.rollout_manager = SimpleNamespace(
        eval=SimpleNamespace(remote=submit), drain_eval_judges=SimpleNamespace(remote=drain)
    )
    return rollout


@pytest.mark.asyncio
async def test_eval_long_poll_preserves_generation_on_timeout_and_disconnect():
    release = asyncio.Event()

    async def score(rollout_id):
        await release.wait()

    rollout = _component(score, Mock())
    evaluation = await rollout._start_eval(0)
    try:
        async with asyncio.timeout(2):
            assert not (await rollout.is_eval_done())["done"]
            assert not (await rollout.is_eval_done(wait_seconds=0.01))["done"]
            disconnected = asyncio.create_task(rollout.is_eval_done(wait_seconds=5))
            await asyncio.sleep(0)
            disconnected.cancel()
            with pytest.raises(asyncio.CancelledError):
                await disconnected
            assert not evaluation.done()

            waiting = asyncio.create_task(rollout.is_eval_done(wait_seconds=5))
            await asyncio.sleep(0)
            assert not waiting.done()
            release.set()
            assert (await waiting)["done"]
    finally:
        release.set()
        await asyncio.gather(evaluation, return_exceptions=True)


@pytest.mark.asyncio
async def test_agentic_eval_long_poll_reports_failure_while_another_eval_is_pending():
    release = asyncio.Event()
    fail = asyncio.Event()

    async def score(rollout_id):
        if rollout_id == 0:
            await release.wait()
        else:
            await fail.wait()
            raise EvalJudgeError("score failed")

    rollout = _component(score, Mock())
    rollout.config = SimpleNamespace(use_agentic_rollout=True, hybrid=True, eval_interval=1, num_rollout=2)
    tasks = [await rollout._start_eval(i) for i in range(2)]
    try:
        async with asyncio.timeout(2):
            waiting = asyncio.create_task(rollout.is_eval_done(wait_seconds=5))
            await asyncio.sleep(0)
            fail.set()
            with pytest.raises(HTTPException) as error:
                await waiting
            assert error.value.status_code == 500
            assert not tasks[0].done()
    finally:
        fail.set()
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_recovery_closes_admission_and_waits_for_earlier_evaluation():
    first_started = asyncio.Event()
    submit_first = asyncio.Event()
    last_submitted = asyncio.Event()
    submitted = []
    drained = []

    async def evaluate(rollout_id):
        if rollout_id == 0:
            first_started.set()
            await submit_first.wait()
        submitted.append(rollout_id)
        if rollout_id == 1:
            last_submitted.set()

    manager = _manager()

    async def drain(refs, **kwargs):
        await manager.drain_eval_judges(refs, **kwargs)
        drained.append(tuple(submitted))

    rollout = _component(evaluate, drain)
    await rollout.evaluate(0)
    await first_started.wait()
    await rollout.evaluate(1)
    await last_submitted.wait()
    draining = asyncio.create_task(rollout.drain_eval_judges(recovering=True))
    try:
        await asyncio.sleep(0)
        assert not (await rollout.is_eval_done())["done"]
        with pytest.raises(HTTPException) as rejected:
            await rollout.evaluate(2)
        assert rejected.value.status_code == 503
        assert not drained
    finally:
        submit_first.set()
        await asyncio.wait_for(draining, timeout=2)
    assert drained == [(1, 0)]


@pytest.mark.asyncio
async def test_recovery_preserves_completed_inline_reporting_failure(monkeypatch):
    from relax.distributed.ray import rollout as rollout_module

    manager = _manager()
    manager.eval_generate_rollout = manager.data_source = manager.data_system_client = None
    manager._begin_generation = AsyncMock()
    manager.health_monitoring_resume = Mock()
    manager._record_eval_result = Mock(side_effect=ValueError("metric write failed"))
    monkeypatch.setattr(rollout_module, "call_eval_with_deferred_rewards", lambda *args: (object(), []))
    last_submitted = asyncio.Event()
    release = asyncio.Event()

    async def evaluate(rollout_id):
        if rollout_id == 0:
            await manager.eval(rollout_id)
        else:
            last_submitted.set()
            await release.wait()

    rollout = _component(evaluate, manager.drain_eval_judges)
    await rollout.evaluate(0)
    # Complete the failing request and overwrite the latest handler before recovery starts.
    async with asyncio.timeout(2):
        while not (await rollout.is_eval_done())["done"]:
            await asyncio.sleep(0)
    await rollout.evaluate(1)
    await last_submitted.wait()
    try:
        with pytest.raises(EvalJudgeError, match="metric write failed"):
            await asyncio.wait_for(rollout.drain_eval_judges(recovering=True), timeout=2)
    finally:
        release.set()
        await asyncio.gather(*rollout._eval_handlers)


@pytest.mark.asyncio
@pytest.mark.parametrize("batched", [False, True])
async def test_inline_reward_failure_is_terminal_only_for_recovery_evaluation(monkeypatch, batched):
    from relax.engine import rewards

    async def fail(*_args, **_kwargs):
        raise ValueError("reward failed")

    monkeypatch.setattr(rewards, "_get_reward_executor", lambda _: SimpleNamespace(execute=fail, execute_batch=fail))
    score = rewards.batched_async_rm if batched else rewards.async_rm
    args = SimpleNamespace(inference_recovery=True, disable_eval_async_judge=True)
    samples = [object()] if batched else object()
    with pytest.raises(EvalJudgeError, match="reward failed"):
        await score(args, samples, evaluation=True)
    with pytest.raises(ValueError, match="reward failed"):
        await score(args, samples, evaluation=False)


@pytest.mark.asyncio
async def test_initial_scoring_failure_does_not_request_rollout_recovery():
    async def score(rollout_id):
        raise EvalJudgeError("initial score failed")

    rollout = _component(score, Mock())
    rollout.config.inference_recovery = True
    rollout.config.skip_eval_before_train = False
    rollout.step = 0
    rollout._recovery_gate = Mock()
    rollout.healthy = Mock()
    with pytest.raises(EvalJudgeError, match="initial score failed"):
        await rollout._async_run()
    rollout._recovery_gate.fail.assert_not_called()
    rollout.healthy.report_error.remote.assert_not_called()


@pytest.mark.asyncio
async def test_pending_judge_does_not_hide_failed_judge_during_drain():
    manager = _manager()
    slow, failed = [asyncio.get_running_loop().create_future() for _ in range(2)]
    manager._eval_judge = SimpleNamespace(score=SimpleNamespace(remote=Mock(side_effect=[slow, failed])))
    for rollout_id in (0, 1):
        await manager.submit_eval_result(rollout_id, object(), [object()])
    drain = asyncio.create_task(manager.drain_eval_judges())
    await asyncio.sleep(0)
    failed.set_exception(ValueError("judge failed"))
    try:
        with pytest.raises(EvalJudgeError, match="rollout 1: judge failed"):
            await asyncio.wait_for(drain, timeout=2)
    finally:
        slow.cancel()
        await asyncio.gather(*manager._eval_judge_tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_normal_drain_propagates_generation_error_but_recovery_discards_it():
    async def fail(rollout_id):
        raise ConnectionError("generation unavailable")

    rollout = _component(fail, _manager().drain_eval_judges)
    await rollout.evaluate(0)
    await rollout.drain_eval_judges(recovering=True)
    with pytest.raises(ConnectionError, match="generation unavailable"):
        await rollout.drain_eval_judges()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("generation_finished", "judge_failed"),
    [(True, True), (True, False), (False, False)],
    ids=["both-failed", "cached-generation", "in-flight-generation"],
)
async def test_final_drain_prefers_known_score_errors_and_leaves_pending_judges_running(
    generation_finished, judge_failed
):
    manager = _manager()
    score = asyncio.get_running_loop().create_future()
    manager._eval_judge = SimpleNamespace(score=SimpleNamespace(remote=Mock(return_value=score)))
    await manager.submit_eval_result(1, object(), [object()])

    async def evaluate(rollout_id):
        raise ConnectionError("generation unavailable")

    rollout = _component(evaluate, manager.drain_eval_judges)
    await rollout.evaluate(0)
    if generation_finished:
        await asyncio.gather(*rollout._eval_handlers, return_exceptions=True)
    try:
        if judge_failed:
            score.set_exception(ValueError("score failed"))
            await asyncio.gather(*manager._eval_judge_tasks)
            with pytest.raises(EvalJudgeError, match="rollout 1: score failed"):
                await rollout.drain_eval_judges()
        else:
            with pytest.raises(ConnectionError, match="generation unavailable"):
                await asyncio.wait_for(rollout.drain_eval_judges(), timeout=1)
            assert not score.done()
            recovery = asyncio.create_task(rollout.drain_eval_judges(recovering=True))
            await asyncio.sleep(0)
            score.set_exception(ValueError("score failed during recovery"))
            with pytest.raises(EvalJudgeError, match="score failed during recovery"):
                await asyncio.wait_for(recovery, timeout=2)
    finally:
        score.cancel()
        await asyncio.gather(*manager._eval_judge_tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_final_drain_sees_inline_report_error_before_submission_ref_arrives(monkeypatch):
    from relax.distributed.ray import rollout as rollout_module

    manager = _manager()
    manager.eval_generate_rollout = manager.data_source = manager.data_system_client = None
    manager._begin_generation = AsyncMock()
    manager.health_monitoring_resume = Mock()
    manager._record_eval_result = Mock(side_effect=ValueError("metric write failed"))
    monkeypatch.setattr(rollout_module, "call_eval_with_deferred_rewards", lambda *args: (object(), []))
    reported, deliver = asyncio.Event(), asyncio.Event()

    async def evaluate(rollout_id):
        if rollout_id == 0:
            raise ConnectionError("generation unavailable")
        try:
            await manager.eval(rollout_id)
        finally:
            reported.set()
            await deliver.wait()

    rollout = _component(evaluate, manager.drain_eval_judges)
    await rollout.evaluate(0)
    await rollout.evaluate(1)
    try:
        await asyncio.wait_for(reported.wait(), timeout=2)
        with pytest.raises(EvalJudgeError, match="metric write failed"):
            await asyncio.wait_for(rollout.drain_eval_judges(), timeout=2)
    finally:
        deliver.set()
        await asyncio.gather(*rollout._eval_handlers, return_exceptions=True)


@pytest.mark.asyncio
async def test_final_drain_checks_all_ready_submissions_for_scoring_failure():
    manager = _manager()
    generation, scoring = [asyncio.get_running_loop().create_future() for _ in range(2)]
    generation.set_exception(ConnectionError("generation unavailable"))
    scoring.set_exception(EvalJudgeError("score failed"))
    with pytest.raises(EvalJudgeError, match="score failed"):
        await manager.drain_eval_judges([generation, scoring])


@pytest.mark.asyncio
async def test_new_judge_failure_reaches_drain_while_another_generation_is_pending():
    manager = _manager()
    score = asyncio.get_running_loop().create_future()
    manager._eval_judge = SimpleNamespace(score=SimpleNamespace(remote=Mock(return_value=score)))
    release = asyncio.Event()
    submit = asyncio.Event()
    queued = asyncio.Event()

    async def evaluate(rollout_id):
        if rollout_id == 0:
            await release.wait()
        else:
            await submit.wait()
            await manager.submit_eval_result(rollout_id, object(), [object()])
            queued.set()

    rollout = _component(evaluate, manager.drain_eval_judges)
    await rollout.evaluate(0)
    await rollout.evaluate(1)
    drain = asyncio.create_task(rollout.drain_eval_judges(recovering=True))
    try:
        await asyncio.sleep(0)
        submit.set()
        await asyncio.wait_for(queued.wait(), timeout=2)
        score.set_exception(ValueError("late judge failed"))
        with pytest.raises(EvalJudgeError, match="rollout 1: late judge failed"):
            await asyncio.wait_for(drain, timeout=2)
        assert not (await rollout.is_eval_done())["done"]
    finally:
        release.set()
        await asyncio.gather(*rollout._eval_handlers)


@pytest.mark.parametrize(
    ("mode", "ratio", "steps"),
    [({"fully_async": True}, 1.0, 2), ({"colocate": True, "train_backend": "fsdp"}, 0.5, None)],
)
def test_eval_ratio_rejects_unsupported_mode_before_step_resolution(mode, ratio, steps):
    from relax.engine.rollout.eval_overlap import eval_rollout_start_ratio, requires_eval_barrier

    args = SimpleNamespace(**mode, eval_interval=1, num_rollout=steps, eval_rollout_start_ratio=ratio)
    with pytest.raises(ValueError, match="--eval-rollout-start-ratio"):
        eval_rollout_start_ratio(args)
    args.eval_rollout_start_ratio = None
    assert not requires_eval_barrier(args)


@pytest.mark.asyncio
async def test_hybrid_eval_uses_interval_when_dataset_is_smaller_than_batch():
    from relax.engine.rollout.eval_overlap import wait_for_scheduled_eval

    score = AsyncMock()
    rollout = _component(score, Mock())
    rollout.num_rollout_per_epoch = 0
    rollout.config = SimpleNamespace(
        hybrid=True,
        eval_interval=2,
        eval_prompt_data=["eval"],
        num_rollout=3,
        num_rollout_per_epoch=0,
        eval_rollout_start_ratio=1.0,
    )
    rollout._scheduled_eval = asyncio.Event()
    for step in (0, 1):
        assert wait_for_scheduled_eval(rollout.config, step) == (step == 1)
        await rollout.evaluate(step)
        await rollout._wait_for_evaluations()
    score.assert_awaited_once_with(1)


@pytest.mark.asyncio
async def test_hybrid_maintenance_drains_while_waiting_for_publication(tmp_path, monkeypatch):
    from relax.components import recovery
    from relax.hot_tune.rollout.session import RolloutUpdateSession

    state = recovery.InferenceRecoveryState.__ray_metadata__.modified_class(False)
    state.enable_maintenance(["rollout"])
    state.rollout_ready(9)
    manager = _manager()
    rollout = _component(Mock(), Mock())
    rollout.config = manager.args = SimpleNamespace(
        hybrid=True,
        fully_async=True,
        train_backend="megatron",
        offload_rollout=False,
        eval_interval=None,
        num_rollout=10,
        max_staleness=2,
        over_sampling_batch_size=4,
        save=None,
        _hot_tune=SimpleNamespace(rollout=tmp_path, maintenance_id="job", operator_roles=()),
    )
    session = manager.rollout_updates = RolloutUpdateSession(tmp_path, SimpleNamespace(manager=manager))
    session.sync_interval = 2
    session.report_weight_sync(4)
    rollout.step, rollout.status = 7, "running"
    rollout._stop_event = asyncio.Event()
    rollout._peer_barrier = None
    rollout.healthy = Mock()
    rollout.data_system_client = SimpleNamespace(async_get_partition_list=AsyncMock(return_value=["train_6"]))
    rollout._recovery_gate = recovery.RecoveryGate(rollout.config, "rollout")
    rollout._recovery_gate.state = SimpleNamespace(
        snapshot=SimpleNamespace(remote=AsyncMock(side_effect=state.snapshot)),
        enter=SimpleNamespace(remote=state.enter),
        leave=SimpleNamespace(remote=state.leave),
    )
    monkeypatch.setattr(recovery.ray, "get", lambda ref: asyncio.run(ref) if asyncio.iscoroutine(ref) else ref)

    async def generate(rollout_id, **kwargs):
        await session.before_generation(rollout_id)
        return True

    async def ready(step):
        assert step == 8 and not manager.rollout_generation_ready(step)
        state.control("rollout", "stop")
        assert not state.begin_sync()
        return False

    rollout.rollout_manager.generate = SimpleNamespace(remote=generate)
    rollout.rollout_manager.rollout_generation_ready = SimpleNamespace(remote=ready)
    assert await asyncio.wait_for(rollout._async_run(), timeout=3) == recovery.ROLE_DRAINED
    assert not state.snapshot()["active"]
    state.mark_stopped("rollout")


@pytest.mark.asyncio
@pytest.mark.parametrize("maintenance", [None, "before_eval", "after_eval"])
async def test_hybrid_serial_rollout_waits_for_actor_to_schedule_and_finish_eval(maintenance):
    from relax.components.recovery import ROLE_DRAINED

    first_batch = asyncio.Event()
    eval_started = asyncio.Event()
    eval_release = asyncio.Event()
    calls = []

    async def evaluate(rollout_id):
        eval_started.set()
        await eval_release.wait()
        calls.append(("eval", rollout_id))

    async def generate(rollout_id, *, trace_headers):
        calls.append(("train", rollout_id))
        first_batch.set()
        return True

    rollout = _component(evaluate, Mock())
    rollout.config = SimpleNamespace(
        use_agentic_rollout=True,
        hybrid=True,
        fully_async=True,
        offload_rollout=False,
        eval_interval=1,
        eval_prompt_data=["eval"],
        eval_rollout_start_ratio=1.0,
        skip_eval_before_train=True,
        num_rollout=2,
        max_staleness=2,
        save=None,
    )
    rollout.step = 0
    rollout.status = "running"
    rollout._stop_event = asyncio.Event()
    rollout._peer_barrier = None
    rollout._recovery_gate = Mock(state=None, admit=lambda step: step)
    rollout.healthy = Mock()
    rollout.data_system_client = SimpleNamespace(async_get_partition_list=AsyncMock(return_value=[]))
    rollout.rollout_manager.generate = SimpleNamespace(remote=generate)
    if maintenance:
        draining = False

        async def partitions():
            nonlocal draining
            draining = True
            return []

        async def snapshot():
            if draining and maintenance == "after_eval":
                eval_release.set()
                await rollout.evaluate(0)
                await rollout._wait_for_evaluations()
            return {"paused": draining, "generation": 0}

        rollout._recovery_gate = Mock(
            state=SimpleNamespace(snapshot=SimpleNamespace(remote=snapshot)),
            generation=0,
            admit=lambda step: None if draining else step,
        )
        rollout.data_system_client.async_get_partition_list = partitions
    task = asyncio.create_task(rollout._async_run())
    try:
        async with asyncio.timeout(5):
            await first_batch.wait()
            if maintenance:
                assert await task == ROLE_DRAINED
                assert calls == ([("train", 0), ("eval", 0)] if maintenance == "after_eval" else [("train", 0)])
                assert not rollout._scheduled_eval.is_set()
                return
            await rollout.evaluate(0)
            await eval_started.wait()
            done, _ = await asyncio.wait([task], timeout=0.1)
            assert not done and calls == [("train", 0)]
            eval_release.set()
            await task
        assert calls == [("train", 0), ("eval", 0), ("train", 1)]
    finally:
        eval_release.set()
        task.cancel()
        await asyncio.gather(task, *rollout._eval_handlers, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_rollout_fractional_admission_counts_all_datasets_and_propagates_errors(fail):
    import threading

    from relax.engine.rollout.eval_overlap import eval_progress

    manager = _manager()
    manager.args = SimpleNamespace(
        eval_rollout_start_ratio=0.5,
        eval_datasets=["small", "large"],
        eval_function_path="relax.engine.rollout.sglang_rollout.generate_rollout",
        disable_eval_async_judge=True,
        ci_test=False,
        partial_rollout=False,
    )
    manager.data_source = manager.data_system_client = None
    manager._begin_generation = AsyncMock()
    manager.health_monitoring_resume = Mock()
    manager.submit_eval_result = AsyncMock()
    manager._generate_batch = Mock(return_value=SimpleNamespace(partition_complete=True))
    loop = asyncio.get_running_loop()
    first_done = asyncio.Event()
    continue_eval, finish = threading.Event(), threading.Event()

    def evaluate(*args, **kwargs):
        progress = eval_progress.get()
        progress.register(2)
        progress.register(5)
        progress.advance(2)
        progress.advance()
        loop.call_soon_threadsafe(first_done.set)
        assert continue_eval.wait(5)
        if fail:
            raise ValueError("eval failed before admission")
        progress.advance()
        assert finish.wait(5)
        return {}

    manager.eval_generate_rollout = evaluate
    await manager.prepare_eval_progress()
    # Ray can enter generate before the evaluation thread has started.
    train = asyncio.create_task(manager.generate(0))
    evaluation = asyncio.create_task(manager.eval(0))
    try:
        async with asyncio.timeout(5):
            await first_done.wait()
            assert not train.done()
            manager._generate_batch.assert_not_called()
            continue_eval.set()
            if fail:
                for task in (evaluation, train):
                    with pytest.raises(ValueError, match="eval failed before admission"):
                        await task
                manager._generate_batch.assert_not_called()
            else:
                assert await train
                assert not evaluation.done()
                finish.set()
                await evaluation
    finally:
        continue_eval.set()
        finish.set()
        await asyncio.gather(train, evaluation, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hybrid", "offload_enabled", "agentic"),
    [(False, True, True), (False, False, True), (True, False, True), (False, True, False), (True, False, False)],
)
async def test_initial_and_periodic_eval_share_generation_but_not_offload(hybrid, offload_enabled, agentic):
    from unittest.mock import AsyncMock

    started = [asyncio.Event(), asyncio.Event()]
    release = [asyncio.Event(), asyncio.Event()]
    generated = [asyncio.Event(), asyncio.Event()]
    events = []

    async def score(rollout_id):
        started[rollout_id].set()
        await release[rollout_id].wait()
        events.append(("eval", rollout_id))

    rollout = _component(score, Mock())
    rollout.config = SimpleNamespace(
        use_agentic_rollout=agentic,
        eval_rollout_start_ratio=None if agentic else 0.0,
        colocate=not hybrid,
        hybrid=hybrid,
        fully_async=hybrid,
        offload_rollout=offload_enabled,
        eval_interval=2,
        eval_prompt_data=["eval"],
        skip_eval_before_train=False,
        num_rollout=3,
        max_staleness=0,
    )
    rollout._last_published_step = 0
    rollout.step = 0
    rollout.status = "running"
    rollout._stop_event = asyncio.Event()
    rollout._peer_barrier = None
    rollout._recovery_gate = Mock(state=None, admit=lambda step: step)
    rollout.healthy = Mock()
    rollout.data_system_client = SimpleNamespace(async_get_partition_list=AsyncMock(return_value=[]))

    async def published(step):
        if not hybrid and step in (0, 2):
            assert ("eval", step // 2) in events
        # Simulate Actor publication after a finished partition, before the next one opens.
        if step < 2:
            await rollout.evaluate(step)

    async def generate(rollout_id, *, trace_headers):
        if rollout_id in (0, 2):
            index = rollout_id // 2
            await started[index].wait()
            generated[index].set()
        events.append(("train", rollout_id))
        return True

    async def offload(*, trace_headers):
        events.append(("offload", rollout.step))

    rollout._maybe_save_data = published
    rollout.rollout_manager.generate = SimpleNamespace(remote=generate)
    rollout.rollout_manager.offload = SimpleNamespace(remote=offload)
    task = asyncio.create_task(rollout._async_run())
    try:
        async with asyncio.timeout(5):
            for i in range(2):
                await generated[i].wait()
                assert ("eval", i) not in events
                assert ("offload", 2 * i) not in events
                release[i].set()
            await task
            await asyncio.gather(*rollout._eval_handlers)
        assert [i for kind, i in events if kind == "train"] == [0, 1, 2]
        if not offload_enabled:
            assert not any(kind == "offload" for kind, _ in events)
        else:
            for i in range(2):
                assert events.index(("eval", i)) < events.index(("offload", 2 * i))
    finally:
        for event in release:
            event.set()
        task.cancel()
        await asyncio.gather(task, *rollout._eval_handlers, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(("hybrid", "ratio"), [(True, None), (False, None), (True, 1.0)])
async def test_agentic_eval_shares_training_reward_permits_and_preserves_deferred_judges(monkeypatch, hybrid, ratio):
    import threading

    from relax.agentic import rollout as agentic
    from relax.distributed.ray.colocate_scale_out import ColocateScaleOut
    from relax.engine import rewards
    from relax.engine.rewards.async_eval import call_eval_with_deferred_rewards, defer_eval_reward
    from relax.utils.types import Sample

    training = threading.Event()
    release = threading.Event()
    loops = []
    sample = Sample(index=0)

    async def reward(args, item):
        loops.append(asyncio.get_running_loop())
        if item is sample:
            # The second training call queues on the single permit before
            # evaluation is admitted, binding the semaphore to this loop.
            asyncio.get_running_loop().call_soon(training.set)
            assert await asyncio.to_thread(release.wait, 10)
        return [2] if isinstance(item, list) else 1

    async def train(step):
        return await asyncio.gather(rewards.async_rm(args, sample), rewards.async_rm(args, Sample(index=1)))

    async def score(args, step):
        # Release only after this task has tried to acquire the same permit.
        asyncio.get_running_loop().call_soon(release.set)
        assert await rewards.batched_async_rm(args, [sample], evaluation=True) == [2]
        assert defer_eval_reward(sample, {})
        return {"dataset": {"samples": [sample]}}

    args = SimpleNamespace(
        use_agentic_rollout=True,
        eval_interval=1,
        eval_rollout_start_ratio=ratio,
        hybrid=hybrid,
        colocate=not hybrid,
        fully_async=hybrid,
        num_rollout=1,
        custom_rm_path="test.reward",
        reward_max_concurrency=1,
        reward_num_workers=1,
        eval_function_path="relax.agentic.rollout.generate_rollout",
        disable_eval_async_judge=False,
    )
    pipeline = SimpleNamespace(run_step=train, transfer_domain=SimpleNamespace(total_debt=0), shutdown=AsyncMock())
    monkeypatch.setattr(agentic, "_RESIDENT_PIPELINE", pipeline)
    monkeypatch.setattr(agentic, "eval_rollout", score)
    monkeypatch.setattr(rewards.RewardExecutor, "_instance", None)
    monkeypatch.setattr(rewards, "load_function", lambda path: reward)
    task = asyncio.create_task(asyncio.to_thread(agentic.generate_rollout, args, 0, None))
    try:
        async with asyncio.timeout(15):
            assert await asyncio.to_thread(training.wait, 5)
            if ratio == 1:
                release.set()
                await task
            _, pending = await asyncio.to_thread(
                call_eval_with_deferred_rewards, agentic.generate_rollout, args, 0, None
            )
            assert await task == [1, 1]
            assert [call.samples for call in pending] == [sample]
            pipeline.shutdown.assert_awaited_once()
            # A periodic evaluation can arrive after the last training step.
            await asyncio.to_thread(call_eval_with_deferred_rewards, agentic.generate_rollout, args, 0, None)
            assert len(loops) == 4 and all(loop is loops[0] for loop in loops)
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        manager = _manager()
        manager.args = args
        manager._stop_eviction_monitor = Mock()
        manager._health_monitors = []
        manager._eval_judge = None
        manager.servers = {}
        manager._colocate = ColocateScaleOut(args, threading.RLock(), lambda: False, manager.set_weight_updating)
        manager._shutdown_all_engines = Mock(return_value=set())
        monkeypatch.setattr("relax.distributed.ray.rollout.stop_launched_routers", Mock())
        await asyncio.to_thread(manager.dispose)
    assert loops[0].is_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("offload", [True, False])
async def test_agentic_eval_failure_blocks_offload_and_publication(offload):
    from unittest.mock import AsyncMock

    async def score(rollout_id):
        raise EvalJudgeError("score failed")

    rollout = _component(score, Mock())
    rollout.config = SimpleNamespace(
        use_agentic_rollout=True,
        colocate=True,
        offload_rollout=offload,
        eval_interval=2,
        skip_eval_before_train=False,
        num_rollout=1,
        inference_recovery=True,
    )
    rollout.step = 0
    rollout.status = "running"
    rollout._stop_event = asyncio.Event()
    rollout._recovery_gate = Mock(state=None, admit=lambda step: step)
    rollout.healthy = Mock()
    rollout.rollout_manager.generate = SimpleNamespace(remote=AsyncMock(return_value=True))
    rollout.rollout_manager.offload = SimpleNamespace(remote=AsyncMock())
    with pytest.raises(EvalJudgeError, match="score failed"):
        await rollout._async_run()
    rollout.rollout_manager.offload.remote.assert_not_awaited()
    rollout._recovery_gate.fail.assert_not_called()
    with pytest.raises(HTTPException) as error:
        await rollout.is_eval_done()
    assert error.value.status_code == 500


@pytest.mark.asyncio
async def test_fsdp_turbo_waits_for_initial_eval_before_generation_without_offload():
    async def score(rollout_id):
        raise EvalJudgeError("initial eval failed")

    rollout = _component(score, Mock())
    rollout.config = SimpleNamespace(
        use_agentic_rollout=True,
        train_backend="fsdp_turbo",
        colocate=True,
        fully_async=False,
        hybrid=False,
        offload_rollout=False,
        eval_interval=1,
        skip_eval_before_train=False,
        num_rollout=1,
    )
    rollout.step = 0
    rollout.status = "running"
    rollout._stop_event = asyncio.Event()
    rollout._recovery_gate = Mock(state=None, admit=lambda step: step)
    rollout.healthy = Mock()
    rollout.rollout_manager.generate = SimpleNamespace(remote=AsyncMock(return_value=True))
    with pytest.raises(EvalJudgeError, match="initial eval failed"):
        await rollout._async_run()
    rollout.rollout_manager.generate.remote.assert_not_awaited()
