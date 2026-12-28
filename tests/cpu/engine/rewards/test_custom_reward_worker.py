# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import asyncio
import os
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, TypeVar
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator


try:
    import ray

    from relax.engine import rewards as rewards_module
    from relax.engine.rewards import RewardExecutionError, RewardExecutor, async_rm, batched_async_rm
    from relax.utils.reload_utils import ReloadableMixin
    from relax.utils.types import Sample
    from tests.engine.rewards.custom_reward_fixtures import RewardGate
except ModuleNotFoundError as exc:
    if exc.name != "ray":
        raise
    pytest.skip("Ray is not installed", allow_module_level=True)


CUSTOM_REWARD_MODULE = "tests.engine.rewards.custom_reward_fixtures"
SYNC_PID_REWARD = f"{CUSTOM_REWARD_MODULE}.sync_pid_reward"
ASYNC_PID_REWARD = f"{CUSTOM_REWARD_MODULE}.async_pid_reward"
ASYNC_BATCH_PID_REWARD = f"{CUSTOM_REWARD_MODULE}.async_batch_pid_reward"
ASYNC_CALLABLE_PID_REWARD = f"{CUSTOM_REWARD_MODULE}.async_callable_pid_reward"
WRAPPED_ASYNC_PID_REWARD = f"{CUSTOM_REWARD_MODULE}.wrapped_async_pid_reward"
SYNC_CONDITIONAL_REWARD = f"{CUSTOM_REWARD_MODULE}.sync_conditional_reward"
SYNC_CONCURRENCY_REWARD = f"{CUSTOM_REWARD_MODULE}.sync_concurrency_reward"
SYNC_BATCH_CONDITIONAL_REWARD = f"{CUSTOM_REWARD_MODULE}.sync_batch_conditional_reward"
SYNC_BATCH_CONCURRENCY_REWARD = f"{CUSTOM_REWARD_MODULE}.sync_batch_concurrency_reward"
SYNC_LOAD_COUNT_REWARD = f"{CUSTOM_REWARD_MODULE}.sync_load_count_reward"
SYNC_RELOAD_COUNT_REWARD = f"{CUSTOM_REWARD_MODULE}.sync_reload_count_reward"
ASYNC_RELOAD_COUNT_REWARD = f"{CUSTOM_REWARD_MODULE}.async_reload_count_reward"
RAY_TEST_TIMEOUT = 10
RAY_WORKER_STARTUP_TIMEOUT = 60


T = TypeVar("T")


def _make_args(**overrides: Any) -> SimpleNamespace:
    defaults = {
        "rm_type": "openr1mm",
        "custom_rm_path": None,
        "group_rm": False,
        "reward_max_concurrency": 64,
        "reward_num_workers": 4,
        "rm_url": None,
        "reward_key": None,
        "rm_type_infer": False,
        "rm_type_fallback": None,
        "disable_eval_async_judge": False,
        "defer_reward_to_post_process": False,
        "autoscaler_config": None,
        "enable_affinity": True,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_sample(
    index: int,
    response: str = "response",
    label: str = "label",
    metadata: dict[str, Any] | None = None,
    *,
    group_index: int | None = None,
    session_id: str | None = None,
) -> Sample:
    return Sample(
        response=response,
        label=label,
        metadata=metadata or {},
        index=index,
        group_index=group_index,
        session_id=session_id,
    )


def _kill_workers(executor: RewardExecutor | None) -> None:
    if executor is None:
        return
    for worker in executor._workers:
        try:
            ray.kill(worker)
        except Exception:
            # A worker may already be dead after an expected failure. Teardown
            # must still clear the remaining actor handles.
            pass
    executor._workers.clear()


async def _wait(awaitable: Awaitable[T], timeout: float = RAY_TEST_TIMEOUT) -> T:
    return await asyncio.wait_for(awaitable, timeout=timeout)


async def _ready_workers(args: SimpleNamespace) -> None:
    """Keep worker startup outside the reward execution deadline."""

    async def start() -> None:
        executor = rewards_module._get_reward_executor(args)
        await executor._ensure_workers(args)
        await asyncio.gather(*(worker.__ray_ready__.remote() for worker in executor._workers))

    try:
        await _wait(start(), timeout=RAY_WORKER_STARTUP_TIMEOUT)
    except TimeoutError:
        pytest.fail(f"Reward worker startup did not complete within {RAY_WORKER_STARTUP_TIMEOUT}s.")


@asynccontextmanager
async def _blocked_rewards(
    args: SimpleNamespace,
    expected_peak: int,
    call: Callable[..., Coroutine[Any, Any, T]],
    payloads: list[Any],
) -> AsyncIterator[list[asyncio.Task[T]]]:
    gate = RewardGate.remote(expected_peak, RAY_TEST_TIMEOUT)
    args.reward_gate = gate
    args.judge_timeout = RAY_TEST_TIMEOUT
    try:
        await _ready_workers(args)
        await _wait(gate.__ray_ready__.remote(), RAY_WORKER_STARTUP_TIMEOUT)
        ready = asyncio.create_task(_wait(gate.wait_ready.remote()))
        tasks = [asyncio.create_task(call(args, payload)) for payload in payloads]
        pending = [ready, *tasks]
        try:
            done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            # Surface scorer failures before a missing arrival turns into a gate timeout.
            for task in done - {ready}:
                task.result()
            assert done == {ready}, "A reward call completed before the gate was released."
            await ready
            yield tasks
        finally:
            for task in pending:
                task.cancel()
            await _wait(asyncio.gather(gate.release.remote(), *pending, return_exceptions=True))
    finally:
        ray.kill(gate)


async def _check_concurrency(
    args: SimpleNamespace, expected_peak: int, call: Callable[..., Coroutine[Any, Any, T]], payloads: list[Any]
) -> list[T]:
    executor = rewards_module._get_reward_executor(args)
    with patch.object(executor, "_submit_worker_call", wraps=executor._submit_worker_call) as submit:
        async with _blocked_rewards(args, expected_peak, call, payloads) as tasks:
            # An extra submission may still be waiting for Ray to schedule its worker.
            assert submit.await_count <= args.reward_max_concurrency
            await _wait(args.reward_gate.release.remote())
            results = await _wait(asyncio.gather(*tasks))
            assert await _wait(args.reward_gate.counts.remote()) == (0, expected_peak, len(payloads))
            # A second worker might only start scoring after the gate has opened.
            assert await _wait(args.reward_gate.worker_count.remote()) == args.reward_num_workers
            return results


@pytest.fixture(autouse=True)
def _reset_executor(reward_ray_cluster: None) -> Iterator[None]:
    _kill_workers(RewardExecutor._instance)
    RewardExecutor._instance = None
    yield
    _kill_workers(RewardExecutor._instance)
    RewardExecutor._instance = None


@pytest.fixture
def loaded_reward_paths(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    original_load_function = rewards_module.load_function
    loaded_paths = []

    def track_load(path: str):
        loaded_paths.append(path)
        return original_load_function(path)

    monkeypatch.setattr(rewards_module, "load_function", track_load)
    return loaded_paths


class TestCustomRewardDispatch:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("batched", [False, True])
    async def test_inline_custom_keeps_nested_rewards_inline(self, monkeypatch, batched):
        from relax.engine.rewards.async_eval import collect_eval_rewards, eval_reward_deferral_enabled

        async def nested_reward(args, sample_or_group, **kwargs):
            if isinstance(sample_or_group, list):
                scores = await batched_async_rm(args, sample_or_group, ignore_custom=True, **kwargs)
                return [{"score": score["score"] - 0.25} for score in scores]
            score = await async_rm(args, sample_or_group, ignore_custom=True, **kwargs)
            return {"score": score["score"] - 0.25}

        monkeypatch.setattr(rewards_module, "_test_nested_reward", nested_reward, raising=False)
        response = MagicMock()
        response.json = AsyncMock(return_value={"score": 1.0})
        session = MagicMock()
        session.post.return_value.__aenter__.return_value = response
        monkeypatch.setattr(rewards_module, "_get_shared_session", lambda: session)
        args = _make_args(custom_rm_path="relax.engine.rewards._test_nested_reward", rm_type="remote_rm")
        samples = [_make_sample(index=index) for index in range(2)]
        payload = samples if batched else samples[0]
        call = batched_async_rm if batched else async_rm

        with collect_eval_rewards(args) as pending:
            result = await _wait(call(args, payload, evaluation=True))
            assert result == ([{"score": 0.75}] * 2 if batched else {"score": 0.75})
            assert session.post.call_count == (2 if batched else 1)
            assert pending.calls == []

            # Restore the surrounding collector for other eligible calls.
            assert await async_rm(args, samples[0], ignore_custom=True, evaluation=True) is None
            assert len(pending.calls) == 1
            nested_reward.supports_async_eval = True
            assert await call(args, payload, evaluation=True) == ([None] * 2 if batched else None)
            assert len(pending.calls) == 2
            assert session.post.call_count == (2 if batched else 1)

        assert not eval_reward_deferral_enabled()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reward_kind", ["sync", "async"])
    async def test_custom_reward_receives_evaluation_when_supported(self, reward_kind: str):
        args = _make_args(
            custom_rm_path=f"{CUSTOM_REWARD_MODULE}.{reward_kind}_evaluation_reward", reward_num_workers=1
        )
        samples = [_make_sample(index=index) for index in range(3)]
        if reward_kind == "sync":
            await _ready_workers(args)

        for reward_suffix, supports_evaluation in (
            ("evaluation_reward", True),
            ("evaluation_kwargs_reward", True),
            ("legacy_reward", False),
        ):
            reward_name = f"{reward_kind}_{reward_suffix}"
            args.custom_rm_path = f"{CUSTOM_REWARD_MODULE}.{reward_name}"
            for batched in (False, True):
                for evaluation in (False, True):
                    if batched:
                        results = await _wait(batched_async_rm(args, samples, evaluation=evaluation))
                        expected_samples = samples
                    else:
                        results = [await _wait(async_rm(args, samples[0], evaluation=evaluation))]
                        expected_samples = samples[:1]
                    assert results == [
                        {"index": sample.index, "evaluation": evaluation if supports_evaluation else None}
                        for sample in expected_samples
                    ], (reward_name, batched, evaluation)

    @pytest.mark.asyncio
    async def test_sync_reward_runs_in_worker_without_blocking_event_loop(self, monkeypatch):
        event_loop_thread = threading.get_ident()
        submission_threads = []
        original_to_thread = asyncio.to_thread

        async def tracked_to_thread(function, /, *args, **kwargs):
            def run():
                submission_threads.append(threading.get_ident())
                return function(*args, **kwargs)

            return await original_to_thread(run)

        monkeypatch.setattr(asyncio, "to_thread", tracked_to_thread)
        args = _make_args(custom_rm_path=SYNC_PID_REWARD, reward_num_workers=1)

        await _ready_workers(args)

        result = await _wait(async_rm(args, _make_sample(index=3)))

        assert len(submission_threads) >= 2
        assert all(thread_id != event_loop_thread for thread_id in submission_threads)
        assert result["index"] == 3
        assert result["pid"] != os.getpid()

    @pytest.mark.asyncio
    async def test_batched_sync_custom_reward_keeps_payload_contract(self):
        args = _make_args(custom_rm_path=SYNC_BATCH_CONDITIONAL_REWARD, group_rm=False, fail_reward=False)
        samples = [_make_sample(index=index) for index in range(3)]

        await _ready_workers(args)

        rewards = await _wait(batched_async_rm(args, samples))

        assert [reward["index"] for reward in rewards] == [0, 1, 2]
        assert all(reward["batch_size"] == 3 for reward in rewards)
        assert len({reward["pid"] for reward in rewards}) == 1
        assert rewards[0]["pid"] != os.getpid()

    @pytest.mark.asyncio
    async def test_batched_async_custom_reward_keeps_payload_contract_without_workers(self):
        args = _make_args(custom_rm_path=ASYNC_BATCH_PID_REWARD, group_rm=True)
        samples = [_make_sample(index=index) for index in range(3)]

        rewards = await _wait(batched_async_rm(args, samples))

        assert [reward["index"] for reward in rewards] == [0, 1, 2]
        assert all(reward["batch_size"] == 3 for reward in rewards)
        assert {reward["pid"] for reward in rewards} == {os.getpid()}
        assert RewardExecutor._instance._workers == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "custom_rm_path",
        [ASYNC_PID_REWARD, ASYNC_CALLABLE_PID_REWARD, WRAPPED_ASYNC_PID_REWARD],
        ids=["function", "callable", "wrapped"],
    )
    async def test_async_custom_reward_is_awaited_without_workers(self, custom_rm_path):
        args = _make_args(custom_rm_path=custom_rm_path, reward_num_workers=2)

        result = await _wait(async_rm(args, _make_sample(index=4)))

        assert result == {"pid": os.getpid(), "index": 4}
        assert RewardExecutor._instance._workers == []


class TestRewardExecutorConfiguration:
    @pytest.mark.asyncio
    async def test_none_reward_max_concurrency_uses_executor_default(self):
        args = _make_args(
            custom_rm_path=ASYNC_PID_REWARD,
            reward_max_concurrency=None,
        )

        result = await _wait(async_rm(args, _make_sample(index=4)))

        assert result == {"pid": os.getpid(), "index": 4}
        assert RewardExecutor._instance._max_concurrency == 64

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("num_workers", "expected_peak"), [(4, 2), (1, 1)])
    async def test_reward_max_concurrency_controls_sync_custom_reward(self, num_workers, expected_peak):
        args = _make_args(
            custom_rm_path=SYNC_CONCURRENCY_REWARD,
            reward_max_concurrency=2,
            reward_num_workers=num_workers,
        )
        samples = [_make_sample(index=index) for index in range(8)]

        assert await _check_concurrency(args, expected_peak, async_rm, samples) == [1.0] * len(samples)

    @pytest.mark.asyncio
    async def test_threaded_sync_reward_overlaps_calls_and_preserves_builtin_symbolic_scoring(self):
        args = _make_args(
            custom_rm_path=f"{CUSTOM_REWARD_MODULE}.sync_paired_reward",
            reward_num_workers=1,
            reward_worker_max_concurrency=2,
            judge_timeout=RAY_TEST_TIMEOUT,
        )
        samples = [_make_sample(index=7), _make_sample(index=14)]
        results = await _wait(
            asyncio.gather(*(async_rm(args, sample) for sample in samples)),
            timeout=RAY_WORKER_STARTUP_TIMEOUT,
        )

        assert [result["score"] for result in results] == [7, 14]
        assert results[0]["pid"] == results[1]["pid"] != os.getpid()

        # The built-in symbolic scorer installs a signal handler and needs the main thread.
        # The distinct answer strings ensure its exact-match fallback cannot pass.
        fraction = _make_sample(index=2, response=r"\frac{1}{2}", label="0.5")
        assert await _wait(async_rm(args, fraction, ignore_custom=True), timeout=RAY_WORKER_STARTUP_TIMEOUT) == 1.0

    @pytest.mark.asyncio
    async def test_reward_max_concurrency_counts_complete_batch_as_one_invocation(self):
        args = _make_args(
            custom_rm_path=SYNC_BATCH_CONCURRENCY_REWARD,
            reward_max_concurrency=2,
            reward_num_workers=4,
        )
        batches = [[_make_sample(index=batch_index * 3 + offset) for offset in range(3)] for batch_index in range(6)]

        rewards = await _check_concurrency(args, 2, batched_async_rm, batches)
        assert all(reward == [1.0, 1.0, 1.0] for reward in rewards)


class TestCustomRewardLoading:
    @pytest.mark.asyncio
    async def test_independent_executor_keeps_batch_refresh_and_cleanup_local(self, monkeypatch):
        from tests.engine.rewards import custom_reward_fixtures

        args = _make_args(custom_rm_path=ASYNC_BATCH_PID_REWARD)
        samples = [_make_sample(index=index) for index in range(2)]
        default = RewardExecutor.get_or_create()
        independent = RewardExecutor(worker_name_prefix="independent_test")
        original = await batched_async_rm(args, samples, evaluation=True)
        assert await independent.execute_batch(args, samples, evaluation=True) == original
        assert all(reward["batch_size"] == 2 for reward in original)

        monkeypatch.setattr(
            custom_reward_fixtures, "async_batch_pid_reward", custom_reward_fixtures.async_evaluation_kwargs_reward
        )
        independent.refresh_custom_reward(ASYNC_BATCH_PID_REWARD)
        refreshed = [{"index": index, "evaluation": True} for index in range(2)]
        assert await independent.execute_batch(args, samples, evaluation=True) == refreshed
        assert await batched_async_rm(args, samples, evaluation=True) == original
        RewardExecutor.reload_custom_reward(ASYNC_BATCH_PID_REWARD)
        assert await batched_async_rm(args, samples, evaluation=True) == refreshed

        default_worker, independent_worker = MagicMock(), MagicMock()
        default._workers, independent._workers = [default_worker], [independent_worker]
        kill_worker = MagicMock()
        session = MagicMock()
        monkeypatch.setattr(ray, "kill", kill_worker)
        monkeypatch.setattr(rewards_module, "_shared_session", session)
        independent.close_workers()
        independent.close_workers()
        kill_worker.assert_called_once_with(independent_worker)
        assert default._workers == [default_worker]
        session.close.assert_not_called()
        default.close_workers()

    @pytest.mark.asyncio
    async def test_explicit_reload_refreshes_background_eval_executor_and_workers(self):
        from relax.distributed.ray.rollout import RolloutManager
        from relax.engine.rewards.async_eval import DeferredReward, EvalJudgeWorker

        # A one-worker eval pool must keep scoring in the same PID across reloads,
        # even when the training pool is larger.
        args = _make_args(reward_num_workers=2, async_eval_reward_num_workers=1, eval_reward_key=None)
        judge = EvalJudgeWorker.remote(args)
        owner = object.__new__(RolloutManager.__ray_metadata__.modified_class)
        owner.args, owner._eval_judge = args, judge

        async def evaluate():
            sample = _make_sample(index=0)
            result = SimpleNamespace(data={"eval": {"samples": [sample]}})
            result = await _wait(
                judge.score.remote(args, (result, [DeferredReward(sample, {"evaluation": True})])),
                timeout=RAY_WORKER_STARTUP_TIMEOUT,
            )
            return result.data["eval"]["samples"][0].reward

        try:
            await _wait(judge.__ray_ready__.remote(), timeout=RAY_WORKER_STARTUP_TIMEOUT)
            # Reuse one owner and one eval worker across both signatures;
            # the existing reload tests already cover the ordinary pool.
            for path in (SYNC_RELOAD_COUNT_REWARD, ASYNC_RELOAD_COUNT_REWARD):
                args.custom_rm_path = path
                before_eval = await evaluate()
                reloaded = await _wait(asyncio.to_thread(owner.reload_module, "custom_rm"))
                after_eval = await evaluate()

                assert reloaded["success"] is True
                assert before_eval["pid"] != os.getpid()
                assert after_eval["pid"] == before_eval["pid"]
                assert after_eval["reload_count"] == before_eval["reload_count"] + 1, path

            failed_judge = MagicMock()
            failed_judge.reload_custom_reward.remote.side_effect = RuntimeError("background reload failed")
            owner._eval_judge = failed_judge
            reloaded = await _wait(asyncio.to_thread(owner.reload_module, "custom_rm"))
            assert reloaded["success"] is False
            assert "background reload failed" in reloaded["error"]
        finally:
            try:
                await _wait(judge.close.remote())
            finally:
                ray.kill(judge)

    @pytest.mark.asyncio
    async def test_sync_custom_reward_is_loaded_once_per_process(self, loaded_reward_paths):
        args = _make_args(
            custom_rm_path=SYNC_LOAD_COUNT_REWARD,
            reward_delay=0.05,
            reward_num_workers=3,
        )
        samples = [_make_sample(index=index) for index in range(12)]

        await _ready_workers(args)

        results = await _wait(asyncio.gather(*(async_rm(args, sample) for sample in samples)))

        assert loaded_reward_paths == [SYNC_LOAD_COUNT_REWARD]
        assert len(RewardExecutor._instance._workers) == 3
        assert len({result["pid"] for result in results}) == 3
        assert {result["load_count"] for result in results} == {1}

    @pytest.mark.asyncio
    async def test_explicit_reload_refreshes_custom_reward_in_all_worker_processes(self):
        args = _make_args(custom_rm_path=SYNC_RELOAD_COUNT_REWARD, reward_num_workers=3)
        samples = [_make_sample(index=index) for index in range(3)]

        await _ready_workers(args)

        before_reload = await _wait(asyncio.gather(*(async_rm(args, sample) for sample in samples)))
        reload_owner = ReloadableMixin()
        reload_owner.args = args
        reload_result = reload_owner.reload_function_by_name("custom_rm")
        after_reload = await _wait(asyncio.gather(*(async_rm(args, sample) for sample in samples)))

        assert reload_result["success"] is True
        before_reload_counts = {result["pid"]: result["reload_count"] for result in before_reload}
        after_reload_counts = {result["pid"]: result["reload_count"] for result in after_reload}
        assert len(before_reload_counts) == 3
        assert after_reload_counts == {pid: reload_count + 1 for pid, reload_count in before_reload_counts.items()}

    @pytest.mark.asyncio
    async def test_explicit_reload_refreshes_cached_async_custom_reward(self):
        args = _make_args(custom_rm_path=ASYNC_RELOAD_COUNT_REWARD)
        sample = _make_sample(index=0)

        before_reload = await _wait(async_rm(args, sample))
        reload_owner = ReloadableMixin()
        reload_owner.args = args
        reload_result = reload_owner.reload_function_by_name("custom_rm")
        after_reload = await _wait(async_rm(args, sample))

        assert reload_result["success"] is True
        assert before_reload["pid"] == os.getpid()
        assert after_reload["pid"] == os.getpid()
        assert after_reload["reload_count"] == before_reload["reload_count"] + 1
        assert RewardExecutor._instance._workers == []


class TestCustomRewardErrors:
    @pytest.mark.asyncio
    async def test_cancel_during_submission_cancels_eventual_ray_task(self, monkeypatch):
        args = _make_args(
            custom_rm_path=SYNC_PID_REWARD,
            reward_delay=0,
            reward_max_concurrency=1,
            reward_num_workers=1,
        )
        await _ready_workers(args)

        await _wait(async_rm(args, _make_sample(index=-1)))

        submission_started = threading.Event()
        allow_submission = threading.Event()
        original_to_thread = asyncio.to_thread
        original_cancel = ray.cancel
        cancelled_refs = []

        async def delayed_to_thread(function, /, *args, **kwargs):
            def run():
                submission_started.set()
                assert allow_submission.wait(timeout=RAY_TEST_TIMEOUT)
                return function(*args, **kwargs)

            return await original_to_thread(run)

        def tracked_cancel(ref, *, force):
            cancelled_refs.append(ref)
            return original_cancel(ref, force=force)

        monkeypatch.setattr(asyncio, "to_thread", delayed_to_thread)
        monkeypatch.setattr(ray, "cancel", tracked_cancel)

        cancelled_call = asyncio.create_task(async_rm(args, _make_sample(index=0)))
        for _ in range(RAY_TEST_TIMEOUT * 50):
            if submission_started.is_set():
                break
            await asyncio.sleep(0.02)
        else:
            pytest.fail("Ray task submission did not start.")

        cancelled_call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(cancelled_call, timeout=1)

        assert cancelled_refs == []
        allow_submission.set()
        for _ in range(RAY_TEST_TIMEOUT * 50):
            if cancelled_refs:
                break
            await asyncio.sleep(0.02)
        else:
            pytest.fail("Submitted Ray task was not cancelled.")
        assert len(cancelled_refs) == 1
        args.reward_delay = 0
        assert (await _wait(async_rm(args, _make_sample(index=1))))["index"] == 1

    @pytest.mark.asyncio
    async def test_cancelled_sync_reward_allows_next_call_to_complete(self):
        args = _make_args(
            custom_rm_path=SYNC_CONCURRENCY_REWARD,
            reward_max_concurrency=1,
            reward_num_workers=1,
        )

        async with _blocked_rewards(args, 1, async_rm, [_make_sample(index=0)]) as tasks:
            (cancelled_call,) = tasks
            assert cancelled_call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await _wait(cancelled_call)

            await _wait(args.reward_gate.release.remote())
            assert await _wait(async_rm(args, _make_sample(index=1))) == 1.0
            assert await _wait(args.reward_gate.counts.remote()) == (0, 1, 2)

    @pytest.mark.asyncio
    async def test_custom_reward_error_identifies_sample_and_next_call_completes(self):
        args = _make_args(custom_rm_path=SYNC_CONDITIONAL_REWARD, fail_reward=True)
        sample = _make_sample(index=17, group_index=2, session_id="session-17")

        await _ready_workers(args)

        with pytest.raises(RewardExecutionError, match="index=17") as error_info:
            await _wait(async_rm(args, sample))

        error_message = str(error_info.value)
        assert "session_id='session-17'" in error_message
        assert "group_index=2" in error_message
        assert error_info.value.__cause__ is error_info.value.cause

        args.fail_reward = False
        assert await _wait(async_rm(args, sample)) == 17

    @pytest.mark.asyncio
    async def test_group_error_is_bounded_and_releases_concurrency_slot(self):
        args = _make_args(
            custom_rm_path=SYNC_BATCH_CONDITIONAL_REWARD,
            group_rm=True,
            fail_reward=True,
            reward_max_concurrency=1,
            reward_num_workers=3,
        )
        long_id = "context-value-" * 100
        samples = [
            _make_sample(
                index=index,
                group_index=7,
                session_id=f"session-{index}-{long_id}",
                metadata={"request_id": f"request-{index}-{long_id}"},
            )
            for index in range(20)
        ]

        await _ready_workers(args)

        with pytest.raises(RewardExecutionError) as error_info:
            await _wait(batched_async_rm(args, samples))

        sample_context = error_info.value.sample_context
        assert len(sample_context) <= 2048
        assert "batch_size=20" in sample_context
        assert "sample[0]" in sample_context
        assert "sample[3]" in sample_context
        assert "sample[4]" not in sample_context
        assert "omitted_samples=16" in sample_context
        assert long_id not in sample_context

        args.fail_reward = False
        rewards = await _wait(batched_async_rm(args, samples))
        assert [reward["index"] for reward in rewards] == list(range(20))
        assert all(reward["batch_size"] == 20 for reward in rewards)
        assert len({reward["pid"] for reward in rewards}) == 1
        assert rewards[0]["pid"] != os.getpid()


class TestCustomRewardAndRouterCoexistence:
    """Joint regressions against the Task 18 format-aware registry."""

    @pytest.mark.asyncio
    async def test_custom_rm_bypasses_router_with_unknown_metadata_rm_type(self):
        from relax.engine.rewards import registry as reward_registry

        reward_registry.reset_router_state()
        args = _make_args(rm_type="math", custom_rm_path=SYNC_PID_REWARD, reward_num_workers=1)
        sample = _make_sample(
            index=9,
            response="ignored",
            label="ignored",
            metadata={"rm_type": "totally_unknown_type"},
        )

        await _ready_workers(args)

        result = await _wait(async_rm(args, sample))

        assert result == {"pid": result["pid"], "index": 9}
        assert result["pid"] != os.getpid()
        assert reward_registry.get_router_stats() == {}

    @pytest.mark.asyncio
    async def test_batched_custom_rm_bypasses_router_with_unknown_metadata_rm_type(self):
        from relax.engine.rewards import registry as reward_registry

        reward_registry.reset_router_state()
        args = _make_args(
            custom_rm_path=SYNC_BATCH_CONDITIONAL_REWARD,
            group_rm=True,
            fail_reward=False,
            reward_num_workers=1,
        )
        samples = [
            _make_sample(index=0, metadata={"rm_type": "totally_unknown_type"}),
            _make_sample(index=1, metadata={"rm_type": "another_unknown_type"}),
        ]

        await _ready_workers(args)

        rewards = await _wait(batched_async_rm(args, samples))

        assert [reward["index"] for reward in rewards] == [0, 1]
        assert all(reward["batch_size"] == 2 for reward in rewards)
        assert rewards[0]["pid"] != os.getpid()
        assert reward_registry.get_router_stats() == {}
