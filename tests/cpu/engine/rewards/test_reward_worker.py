#!/usr/bin/env python3

# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tests for the reward pipeline through RewardExecutor and RewardWorker.

Tests exercise the complete reward pipeline:
  RewardExecutor -> RewardWorker.compute() -> get_openr1mm_rule_based_reward()

High-concurrency tests validate correctness and stability under parallel load.
"""

import asyncio
from collections import Counter
from types import SimpleNamespace

import pytest


try:
    import ray

    from relax.engine.rewards import (
        RewardExecutor,
        RewardWorker,
        async_rm,
        batched_async_rm,
    )
    from relax.utils.types import Sample
except ModuleNotFoundError as exc:
    if exc.name != "ray":
        raise
    pytest.skip("Ray is not installed", allow_module_level=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_args(**overrides) -> SimpleNamespace:
    """Create a mock args namespace that mimics the training args structure."""
    defaults = {
        "rm_type": "openr1mm",
        "custom_rm_path": None,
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


def _make_sample(response: str, label: str, metadata: dict | None = None) -> "Sample":
    """Create a Sample for testing."""
    return Sample(response=response, label=label, metadata=metadata or {})


# ===========================================================================
# Full-pipeline tests (relax/engine/rewards/__init__.py: RewardWorker / RewardExecutor)
# ===========================================================================


@pytest.mark.usefixtures("reward_ray_cluster")
class TestRewardWorkerDirect:
    """Test RewardWorker.compute() dispatched via Ray actor."""

    @pytest.fixture(autouse=True)
    def _worker(self):
        self.worker = RewardWorker.remote()
        yield
        ray.kill(self.worker)

    def test_openr1mm_fraction(self):
        result = ray.get(self.worker.compute.remote("openr1mm", "\\frac{1}{2}", "0.5"))
        assert result == 1.0

    @pytest.mark.parametrize(
        ("response", "expected"),
        [
            ("<answer>7</answer><|im_end|>", 1.0),
            ("<answer>8</answer><|im_end|>", 0.0),
        ],
    )
    def test_openr1mm_scores_answers_with_chat_end_token(self, response: str, expected: float) -> None:
        result = ray.get(self.worker.compute.remote("openr1mm", response, "7"), timeout=60)
        assert result == expected

    def test_unknown_rm_type_raises(self):
        with pytest.raises(ray.exceptions.RayTaskError):
            ray.get(self.worker.compute.remote("nonexistent_type", "foo", "bar"))


def _kill_executor_workers():
    """Kill named Ray actors held by the current RewardExecutor singleton.

    Without this, dropping ``RewardExecutor._instance`` only releases the
    Python actor handles; on Python 3.10 the next test can reach
    ``options(get_if_exists=True)`` before Ray finishes evicting the named
    actors, get a handle to a dying actor, and hit ActorDiedError.
    """
    inst = RewardExecutor._instance
    if inst is None:
        return
    for w in inst._workers:
        try:
            ray.kill(w)
        except Exception:
            pass
    inst._workers = []


@pytest.mark.usefixtures("reward_ray_cluster")
class TestRewardExecutorSingleSample:
    """Test RewardExecutor.execute() with single samples (the async_rm
    path)."""

    @pytest.fixture(autouse=True)
    def _reset_executor(self):
        """Reset the singleton so each test gets a clean executor."""
        _kill_executor_workers()
        RewardExecutor._instance = None
        yield
        _kill_executor_workers()
        RewardExecutor._instance = None

    @pytest.mark.asyncio
    async def test_execute_correct_answer(self):
        args = _make_args()
        sample = _make_sample(response="\\boxed{42}", label="42")
        result = await async_rm(args, sample)
        assert result == 1.0

    @pytest.mark.asyncio
    async def test_execute_wrong_answer(self):
        args = _make_args()
        sample = _make_sample(response="\\boxed{99}", label="42")
        result = await async_rm(args, sample)
        assert result == 0.0

    @pytest.mark.asyncio
    async def test_execute_string_match(self):
        args = _make_args()
        sample = _make_sample(response="<answer>hello</answer>", label="hello")
        result = await async_rm(args, sample)
        assert result == 1.0

    @pytest.mark.asyncio
    async def test_execute_metadata_rm_type_override(self):
        """rm_type from sample metadata should override args.rm_type."""
        args = _make_args(rm_type="deepscaler")
        sample = _make_sample(
            response="\\boxed{7}",
            label="7",
            metadata={"rm_type": "openr1mm"},
        )
        result = await async_rm(args, sample)
        assert result == 1.0


@pytest.mark.usefixtures("reward_ray_cluster")
class TestBatchedAsyncRM:
    """Test batched_async_rm() — the main batched entry point."""

    @pytest.fixture(autouse=True)
    def _reset_executor(self):
        _kill_executor_workers()
        RewardExecutor._instance = None
        yield
        _kill_executor_workers()
        RewardExecutor._instance = None

    @pytest.mark.asyncio
    async def test_batch_all_correct(self):
        args = _make_args()
        samples = [_make_sample(response=f"\\boxed{{{i}}}", label=str(i)) for i in range(10)]
        rewards = await batched_async_rm(args, samples)
        assert rewards == [1.0] * 10

    @pytest.mark.asyncio
    async def test_batch_mixed_results(self):
        args = _make_args()
        samples = [
            _make_sample(response="\\boxed{1}", label="1"),  # correct
            _make_sample(response="\\boxed{2}", label="99"),  # wrong
            _make_sample(response="<answer>hello</answer>", label="hello"),  # correct
            _make_sample(response="wrong", label="right"),  # wrong
        ]
        rewards = await batched_async_rm(args, samples)
        assert rewards == [1.0, 0.0, 1.0, 0.0]

    @pytest.mark.asyncio
    async def test_batch_empty(self):
        args = _make_args()
        rewards = await batched_async_rm(args, [])
        assert rewards == []


# ===========================================================================
# High-concurrency correctness and stability tests
# ===========================================================================


@pytest.mark.usefixtures("reward_ray_cluster")
class TestHighConcurrency:
    """Validate reward computation correctness and stability under high
    concurrency.

    These tests stress-test the RewardExecutor + RewardWorker pipeline with
    many concurrent requests to verify:
      1. Result correctness: each sample gets the right reward regardless of
         scheduling order or worker assignment.
      2. No deadlocks / hangs: all requests complete within a reasonable timeout.
      3. No data races: worker round-robin and semaphore are safe under load.
    """

    @pytest.fixture(autouse=True)
    def _reset_executor(self):
        _kill_executor_workers()
        RewardExecutor._instance = None
        yield
        _kill_executor_workers()
        RewardExecutor._instance = None

    @pytest.mark.asyncio
    async def test_concurrent_correctness_large_batch(self):
        """200 concurrent requests — verify every result is correct."""
        args = _make_args(reward_max_concurrency=64, reward_num_workers=4)
        n = 200
        samples = []
        expected = []
        for i in range(n):
            if i % 3 == 0:
                # correct numeric
                samples.append(_make_sample(response=f"\\boxed{{{i}}}", label=str(i)))
                expected.append(1.0)
            elif i % 3 == 1:
                # wrong numeric
                samples.append(_make_sample(response=f"\\boxed{{{i}}}", label=str(i + 1)))
                expected.append(0.0)
            else:
                # string match
                samples.append(_make_sample(response=f"<answer>ans_{i}</answer>", label=f"ans_{i}"))
                expected.append(1.0)

        rewards = await asyncio.wait_for(
            batched_async_rm(args, samples),
            timeout=120,
        )

        assert len(rewards) == n
        for idx, (got, want) in enumerate(zip(rewards, expected)):
            assert got == want, (
                f"Sample {idx}: response={samples[idx].response!r}, "
                f"label={samples[idx].label!r}, got={got}, want={want}"
            )

    @pytest.mark.asyncio
    async def test_concurrent_no_deadlock(self):
        """Saturate concurrency limit and verify no hang occurs.

        Uses max_concurrency=8 with 100 tasks to force semaphore contention.
        """
        args = _make_args(reward_max_concurrency=8, reward_num_workers=2)
        n = 100
        samples = [_make_sample(response=f"\\boxed{{{i}}}", label=str(i)) for i in range(n)]
        rewards = await asyncio.wait_for(
            batched_async_rm(args, samples),
            timeout=120,
        )
        assert len(rewards) == n
        assert all(r == 1.0 for r in rewards)

    @pytest.mark.asyncio
    async def test_concurrent_mixed_rm_types_via_metadata(self):
        """Different rm_types in the same batch should all route correctly."""
        args = _make_args(rm_type="openr1mm")
        samples = [
            _make_sample(response="\\boxed{42}", label="42", metadata={"rm_type": "openr1mm"}),
            _make_sample(response="\\boxed{42}", label="42", metadata={"rm_type": "openr1mm"}),
            _make_sample(response="\\boxed{42}", label="42", metadata={"rm_type": "openr1mm"}),
            _make_sample(response="\\boxed{42}", label="42", metadata={"rm_type": "openr1mm"}),
            _make_sample(response="\\boxed{42}", label="42", metadata={"rm_type": "openr1mm"}),
            _make_sample(response="\\boxed{42}", label="42", metadata={"rm_type": "openr1mm"}),
            _make_sample(response="<answer>A</answer>", label="A", metadata={"rm_type": "multiple_choice"}),
        ]
        rewards = await asyncio.wait_for(
            batched_async_rm(args, samples),
            timeout=60,
        )
        rewards = list(rewards)
        assert len(rewards) == len(samples)
        # All three should be correct (1.0)
        assert all(r == 1.0 for r in rewards), f"Got {rewards}"

    @pytest.mark.asyncio
    async def test_concurrent_repeated_identical_requests(self):
        """Same input repeated many times — deterministic results expected."""
        args = _make_args()
        n = 50
        samples = [_make_sample(response="\\boxed{7}", label="7")] * n
        rewards = await asyncio.wait_for(
            batched_async_rm(args, samples),
            timeout=60,
        )
        assert rewards == [1.0] * n

    @pytest.mark.asyncio
    async def test_concurrent_interleaved_correct_incorrect(self):
        """Interleave correct and incorrect answers to detect ordering bugs."""
        args = _make_args(reward_max_concurrency=32, reward_num_workers=4)
        n = 100
        samples = []
        expected = []
        for i in range(n):
            if i % 2 == 0:
                samples.append(_make_sample(response=f"\\boxed{{{i}}}", label=str(i)))
                expected.append(1.0)
            else:
                samples.append(_make_sample(response=f"\\boxed{{{i}}}", label=str(i + 1000)))
                expected.append(0.0)

        rewards = await asyncio.wait_for(
            batched_async_rm(args, samples),
            timeout=120,
        )
        assert rewards == expected

    @pytest.mark.asyncio
    async def test_executor_singleton_under_concurrent_access(self):
        """Multiple concurrent get_or_create calls should return the same
        instance."""
        RewardExecutor._instance = None

        async def get_executor():
            return RewardExecutor.get_or_create(max_concurrency=64, num_workers=4)

        executors = await asyncio.gather(*[get_executor() for _ in range(50)])
        # All should be the exact same object
        assert all(e is executors[0] for e in executors)

    @pytest.mark.asyncio
    async def test_worker_round_robin_distribution(self):
        """Verify requests are distributed across workers (round-robin)."""
        args = _make_args(
            custom_rm_path="tests.engine.rewards.custom_reward_fixtures.sync_pid_reward",
            reward_num_workers=4,
        )
        samples = [Sample(index=i) for i in range(20)]
        rewards = await asyncio.wait_for(
            asyncio.gather(*(async_rm(args, sample) for sample in samples)),
            timeout=60,
        )
        assert [reward["index"] for reward in rewards] == list(range(20))
        calls_by_pid = Counter(reward["pid"] for reward in rewards)
        assert sorted(calls_by_pid.values()) == [5, 5, 5, 5]

    @pytest.mark.asyncio
    async def test_worker_pool_requests_control_plane_affinity(self, monkeypatch):
        options_seen = []

        class FakeBoundWorker:
            @staticmethod
            def remote():
                return object()

        class FakeRewardWorker:
            @classmethod
            def options(cls, **options):
                options_seen.append(options)
                return FakeBoundWorker()

        monkeypatch.setattr("relax.engine.rewards.RewardWorker", FakeRewardWorker)
        args = _make_args(reward_worker_startup_concurrency=0)
        args.enable_affinity = True
        args._relax_control_plane_node_group = "stable"
        # With the startup cap disabled, even a pool larger than the default
        # batch must submit every actor without waiting for readiness.
        executor = RewardExecutor(max_concurrency=2, num_workers=17)

        await executor._ensure_workers(args)

        assert options_seen == [
            {
                "name": f"reward_worker_{i}",
                "get_if_exists": True,
                "scheduling_strategy": "SPREAD",
                "resources": {"stable_cpu": 1},
            }
            for i in range(17)
        ]

    @pytest.mark.asyncio
    async def test_reward_worker_failed_startup_wave_stops_submissions_and_allows_retry(self, monkeypatch):
        args = _make_args(rm_type="multiple_choice", reward_worker_startup_concurrency=2)
        executor = RewardExecutor(max_concurrency=2, num_workers=3, worker_name_prefix="startup_test")
        submitted = []

        def bind(**options):
            def submit():
                worker = RewardWorker.options(**options).remote()
                submitted.append(options["name"])
                if len(submitted) == 2:
                    ray.kill(worker)
                return worker

            return SimpleNamespace(remote=submit)

        monkeypatch.setattr("relax.engine.rewards.RewardWorker", SimpleNamespace(options=bind))
        try:
            with pytest.raises(ray.exceptions.ActorDiedError):
                await asyncio.wait_for(executor._ensure_workers(args), timeout=60)
            assert submitted == ["startup_test_0", "startup_test_1"]

            samples = [
                _make_sample(response="<answer>A</answer>", label=f"<answer>{label}</answer>")
                for label in ("A", "B", "A")
            ]
            rewards = await asyncio.wait_for(executor.execute_batch(args, samples), timeout=60)
            assert rewards == [1.0, 0.0, 1.0]
            assert submitted == ["startup_test_0", "startup_test_1", "startup_test_1", "startup_test_2"]
        finally:
            executor.close_workers()
