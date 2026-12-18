# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from relax.agentic.session.task_budget import TaskCpuBudget


def test_disabled_and_validation():
    assert TaskCpuBudget().reserve("train", {"one": 100})["granted"]
    with pytest.raises(ValueError):
        TaskCpuBudget(-1)
    budget = TaskCpuBudget(8)
    for costs in ({"one": 0}, {"one": 9}, {"one": 1.5}):
        with pytest.raises(ValueError):
            budget.reserve("train", costs)


def test_groups_are_atomic_train_eval_share_capacity_and_release_is_idempotent():
    budget = TaskCpuBudget(10)
    assert budget.reserve("train", {"t1": 4, "t2": 4})["granted"]
    assert budget.reserve("train", {"t1": 4, "t2": 4})["reserved_cpus"] == 8
    assert not budget.reserve("eval", {"e1": 4})["granted"]
    assert budget.reserved == {"t1": 4, "t2": 4}
    budget.release("t1")
    budget.release("t1")
    assert budget.reserve("eval", {"e1": 4})["granted"]
    assert budget.snapshot()["reserved_cpus"] == 8
    assert budget.snapshot()["peak_cpus"] <= 10


def test_cancel_queued_group_does_not_block_others_or_allow_late_acquire():
    budget = TaskCpuBudget(4)
    budget.reserve("running", {"r": 4})
    assert not budget.reserve("cancelled", {"c1": 1, "c2": 1})["granted"]
    assert not budget.reserve("next", {"n": 2})["granted"]
    budget.release("c1")
    budget.release("r")
    assert budget.reserve("next", {"n": 2})["granted"]
    assert budget.reserve("cancelled", {"c1": 1, "c2": 1})["cancelled"]
    assert budget.used == 2


@pytest.mark.asyncio
async def test_parallel_groups_never_exceed_shared_budget():
    budget = TaskCpuBudget(32)

    async def trial(group_id):
        costs = {f"{group_id}-{i}": 1 for i in range(16)}
        while not budget.reserve(group_id, costs)["granted"]:
            await asyncio.sleep(0)
        assert budget.used <= 32
        for sid in costs:
            await asyncio.sleep(0)
            budget.release(sid)

    await asyncio.wait_for(asyncio.gather(*(trial(str(i)) for i in range(32))), 5)
    assert budget.used == 0 and budget.peak == 32 and not budget.waiting


@pytest.mark.asyncio
async def test_coordinator_wakes_waiting_group_when_capacity_is_released():
    from relax.agentic.session.admission_coordinator import AdmissionCoordinator

    coordinator = object.__new__(AdmissionCoordinator.__ray_metadata__.modified_class)
    coordinator._task_cpu_budget = TaskCpuBudget(4)
    coordinator._task_cpu_changed = asyncio.Event()
    assert await coordinator.acquire_task_cpus("train", {"t": 4}) == "default"
    waiting = asyncio.create_task(coordinator.acquire_task_cpus("eval", {"e1": 2, "e2": 2}))
    await asyncio.sleep(0)
    assert not waiting.done() and coordinator._task_cpu_budget.used == 4
    await coordinator.release_task_cpus(("t",))
    assert await asyncio.wait_for(waiting, 1) == "default"
    assert coordinator._task_cpu_budget.reserved == {"e1": 2, "e2": 2}


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_runtime_acquires_once_before_starting_group(cancel):
    from argparse import Namespace
    from unittest.mock import Mock

    from relax.agentic.pipeline import GroupInput
    from relax.agentic.pipeline.runtime import RuntimeDomain, _SessionShardBinding
    from relax.utils.types import Sample

    requested = asyncio.Event()
    allow_grant = asyncio.Event()

    async def acquire(group_id, costs):
        requested.set()
        await allow_grant.wait()
        return "secondary"

    async def start(mode, group_id, specs, *, startup_metrics_scope):
        assert all(spec.task_cpu_pool == "secondary" and spec.require_resource_release for spec in specs)
        binding.group_streams[group_id].first_request_barrier.set_result(True)

    acquire_group = AsyncMock(side_effect=acquire)
    release = AsyncMock()
    launch = AsyncMock(side_effect=start)
    coordinator = SimpleNamespace(
        acquire_task_cpus=SimpleNamespace(remote=acquire_group), release_task_cpus=SimpleNamespace(remote=release)
    )
    binding = _SessionShardBinding("shard", SimpleNamespace(start_group=SimpleNamespace(remote=launch)))
    runtime = RuntimeDomain(
        Namespace(rollout_global_dataset=True, agentic_task_cpu_budget=80, agent_env=[], use_opd=False),
        "train",
        [binding],
        concurrency=1,
        admission_coordinator=coordinator,
    )
    runtime._start_shard_observers = Mock()
    group = GroupInput("train:one", [Sample(prompt="example", metadata={"task_cpus": 2}) for _ in range(16)])
    task = asyncio.create_task(runtime.prepare_group(group))
    await asyncio.wait_for(requested.wait(), 1)
    acquire_group.assert_awaited_once()
    group_id, costs = acquire_group.await_args.args
    assert group_id == "train:one" and len(costs) == 16 and sum(costs.values()) == 32
    launch.assert_not_called()
    if cancel:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.assert_awaited_once_with(tuple(costs), cancelled=True)
        assert not binding.group_streams
        launch.assert_not_called()
    else:
        allow_grant.set()
        stream = await asyncio.wait_for(task, 1)
        launch.assert_awaited_once()
        release.assert_not_called()
        first, *remaining = costs
        await runtime._release_task_cpus(stream, (first,))
        release.assert_awaited_once_with((first,))
        binding.handle.release_group = SimpleNamespace(remote=AsyncMock(return_value=tuple(costs)))
        binding.handle.forget_resource_receipt = SimpleNamespace(remote=AsyncMock())
        await runtime._release_shard_group(stream)
        await runtime._cleanup_group_rpc(stream, drop=False)
        assert release.await_count == 2
        release.assert_awaited_with(tuple(remaining))


def test_pools_enforce_each_quota_and_route_whole_group():
    budget = TaskCpuBudget(12, {"a": 4, "b": 8})
    for capacity, pools in [(12, {"a": 4}), (12, {"a": -1, "b": 13})]:
        with pytest.raises(ValueError):
            TaskCpuBudget(capacity, pools)
    with pytest.raises(ValueError):
        budget.reserve("oversized", {"large": 9})
    assert budget.reserve("train", {"t1": 4, "t2": 4})["pool"] == "b"
    assert budget.reserve("eval", {"e1": 4})["pool"] == "a"
    assert budget.reserve("train", {"t1": 4, "t2": 4})["pool"] == "b"
    assert not budget.reserve("waiting", {"w1": 3, "w2": 3})["granted"]
    budget.release("t1")
    budget.release("e1")
    # Eight free CPUs cannot admit a six-CPU group: neither pool has six free.
    assert not budget.reserve("waiting", {"w1": 3, "w2": 3})["granted"]
    budget.release("t2")
    assert budget.reserve("waiting", {"w1": 3, "w2": 3})["pool"] == "b"
    budget.release("w1")
    budget.release("w1")
    budget.release("w2")
    assert budget.used == 0 and budget.pool_used == {"a": 0, "b": 0}
