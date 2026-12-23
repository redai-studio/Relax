# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
from contextlib import AsyncExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from relax.agentic.session.task_budget import TaskCpuBudget


def _runtime_args(budget: int, **kwargs) -> SimpleNamespace:
    return SimpleNamespace(agentic={"task_cpu_budget": budget}, agent_env=[], use_opd=False, **kwargs)


def test_disabled_and_validation():
    assert TaskCpuBudget().reserve("train", {"one": 100})["granted"]
    for capacity in (-1, True, 1.5):
        with pytest.raises(ValueError):
            TaskCpuBudget(capacity)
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

    args = SimpleNamespace(
        agentic={"task_cpu_budget": 4, "task_cpu_pools": {"shared": 4}},
        agentic_program_admission=False,
        sglang_router_ip=None,
        sglang_router_port=None,
        agentic_admission_max_wait_s=5,
        agentic_admission_headroom=0.75,
        agentic_admission_pressure_threshold=0.95,
        sglang_server_concurrency=2,
        rollout_num_gpus=1,
        rollout_num_gpus_per_engine=1,
    )
    coordinator = AdmissionCoordinator.__ray_metadata__.modified_class(args)
    try:
        assert await coordinator.acquire_task_cpus("train", {"t": 4}) == "shared"
        waiting = asyncio.create_task(coordinator.acquire_task_cpus("eval", {"e1": 2, "e2": 2}))
        await asyncio.sleep(0)
        assert not waiting.done() and coordinator._task_cpu_budget.used == 4
        await coordinator.release_task_cpus(("t",))
        assert await asyncio.wait_for(waiting, 1) == "shared"
        assert coordinator._task_cpu_budget.reserved == {"e1": 2, "e2": 2}
    finally:
        await coordinator.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["start", "cancel", "defer"])
async def test_runtime_acquires_once_before_starting_group(outcome):
    from unittest.mock import Mock

    from relax.agentic.pipeline import GroupInput
    from relax.agentic.pipeline.runtime import RuntimeDomain, _SessionShardBinding
    from relax.utils.types import Sample

    requested = asyncio.Event()
    allow_grant = asyncio.Event()

    async def acquire(group_id, costs, *, mode):
        requested.set()
        await allow_grant.wait()
        return "secondary"

    async def start(mode, group_id, specs, *, startup_metrics_scope):
        assert all(spec.task_cpu_pool == "secondary" and spec.require_resource_release for spec in specs)
        binding.group_streams[group_id].first_request_barrier.set_result(True)

    acquire_group = AsyncMock(side_effect=acquire)
    release = AsyncMock(return_value=False)
    launch = AsyncMock(side_effect=start)
    coordinator = SimpleNamespace(
        acquire_task_cpus=SimpleNamespace(remote=acquire_group), release_task_cpus=SimpleNamespace(remote=release)
    )
    binding = _SessionShardBinding("shard", SimpleNamespace(start_group=SimpleNamespace(remote=launch)))
    runtime = RuntimeDomain(
        _runtime_args(80, rollout_global_dataset=True),
        "train",
        [binding],
        concurrency=1,
        admission_coordinator=coordinator,
    )
    runtime._start_shard_observers = Mock()
    group = GroupInput("train:one", [Sample(prompt="example", metadata={"task_cpus": 2}) for _ in range(16)])
    decision = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(runtime.prepare_group(group, decision))
    await asyncio.wait_for(requested.wait(), 1)
    acquire_group.assert_awaited_once()
    group_id, costs = acquire_group.await_args.args
    assert group_id == "train:one" and len(costs) == 16 and sum(costs.values()) == 32
    launch.assert_not_called()
    assert not decision.done()
    if outcome != "start":
        if outcome == "defer":
            decision.set_result(False)
            assert await asyncio.wait_for(task, 1) is None
        else:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        release.assert_awaited_once_with(tuple(costs), cancelled=True)
        assert not binding.group_streams
        launch.assert_not_called()
    else:
        allow_grant.set()
        stream = await asyncio.wait_for(task, 1)
        assert decision.result()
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
    for capacity, pools in [(12, {"a": 4}), (12, {"a": -1, "b": 13}), (12, {}), (1, {True: 1})]:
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


@pytest.mark.parametrize("pools", [None, {"large": 2, "small": 1}])
def test_pending_train_group_cannot_block_eval_that_fits(pools):
    budget = TaskCpuBudget(3, pools)
    assert budget.reserve("paused", {"p": 2})["granted"]
    assert not budget.reserve("train", {"t": 2})["granted"]
    assert budget.reserve("eval", {"e": 1})["granted"]
    budget.release("p")
    assert not budget.reserve("later", {"l": 1})["granted"]
    assert budget.reserve("train", {"t": 2})["granted"]


@pytest.mark.asyncio
@pytest.mark.parametrize("infra_failed", [False, True])
async def test_missing_cpu_receipt_wakes_local_and_shared_waiters(cleanup_pair, infra_failed):
    from relax.agentic.pipeline import RuntimeGroupError

    owner, create = cleanup_pair
    runtime, stream = create("train", "running", concurrency=2)
    stream.recoverable_infra_failed = infra_failed
    await owner.acquire_task_cpus(stream.group_id, {"running": 2})
    await owner.acquire_task_cpus("tail", {"paused": 2})
    local = asyncio.create_task(runtime._acquire_task_cpus("train", {"t": 1}, None))
    shared = asyncio.create_task(owner.acquire_task_cpus("eval", {"e": 1}))
    async with asyncio.timeout(3):
        while len(owner._task_cpu_budget.waiting) != 2:
            await asyncio.sleep(0)
        await runtime._cleanup_group_rpc(stream, drop=False)
        with pytest.raises(RuntimeGroupError, match="cleanup failed"):
            await local
        with pytest.raises(RuntimeError, match="Unconfirmed task CPU"):
            await shared
    assert not owner._task_cpu_budget.waiting
    assert owner._task_cpu_budget.reserved == {"running": 2, "paused": 2}
    await owner.release_task_cpus(("running", "paused"))
    assert await asyncio.wait_for(owner.acquire_task_cpus("next", {"n": 4}), 1) == "default"


def test_unconfirmed_cpus_fail_waiters_without_counting_paused_groups_as_free():
    budget = TaskCpuBudget(6, {"large": 4, "small": 2})
    assert budget.reserve("lost", {"lost": 3})["pool"] == "large"
    assert budget.reserve("running", {"live": 2})["pool"] == "small"
    budget.mark_unconfirmed(("lost",))
    with pytest.raises(RuntimeError, match="Unconfirmed"):
        budget.reserve("blocked", {"b": 3})
    with pytest.raises(RuntimeError, match="Unconfirmed"):
        budget.reserve("waiting", {"w": 2})
    budget.release("live")
    assert budget.reserve("waiting", {"w": 2})["pool"] == "small"
    assert budget.reserved == {"lost": 3, "w": 2}


@pytest.mark.asyncio
@pytest.mark.parametrize("failures", [1, 3])
async def test_eval_withdraws_when_train_cannot_report_missing_receipt(failures):
    from ray.exceptions import ActorUnavailableError

    from relax.agentic.pipeline.runtime import (
        RuntimeDomain,
        RuntimeGroupError,
        RuntimeGroupStream,
        TaskCpuCleanupFailures,
        _SessionShardBinding,
    )

    waiting = asyncio.Event()

    async def acquire(group_id, costs, *, mode):
        waiting.set()
        await asyncio.Event().wait()

    async def report(session_ids):
        if notify.await_count <= failures:
            raise ActorUnavailableError("connection reset", None)

    notify = AsyncMock(side_effect=report)
    release = AsyncMock(return_value=False)
    coordinator = SimpleNamespace(
        acquire_task_cpus=SimpleNamespace(remote=acquire),
        release_task_cpus=SimpleNamespace(remote=release),
        mark_task_cpus_unconfirmed=SimpleNamespace(remote=notify),
    )
    shard = _SessionShardBinding(
        "shard", SimpleNamespace(release_group=SimpleNamespace(remote=AsyncMock(return_value=())))
    )
    failure = TaskCpuCleanupFailures()
    args = _runtime_args(4)
    train = RuntimeDomain(args, "train", [shard], 2, coordinator, task_cpu_failure=failure)
    evaluation = RuntimeDomain(args, "eval", [shard], 1, coordinator, task_cpu_failure=failure)
    stream = RuntimeGroupStream(
        "first", shard, asyncio.get_running_loop().create_future(), (), task_cpu_sessions={"t"}
    )
    async with asyncio.timeout(3):
        pending = asyncio.create_task(evaluation._acquire_task_cpus("eval", {"e": 1}, None))
        await waiting.wait()
        train._schedule_group_cleanup(stream, drop=False)
        cleanup = train._group_cleanup_tasks["first"]
        with pytest.raises(RuntimeGroupError, match="cleanup failed"):
            await pending
        if failures == 3:
            with pytest.raises(ActorUnavailableError):
                await cleanup
        else:
            await cleanup
        with pytest.raises(RuntimeGroupError, match="cleanup failed"):
            await evaluation._acquire_task_cpus("next", {"e2": 1}, None)
    assert notify.await_count == min(failures + 1, 3)
    release.assert_awaited_once_with(("e",), cancelled=True)
    assert stream.task_cpu_sessions == {"t"}


@pytest.fixture
def cleanup_pair():
    from relax.agentic.pipeline.runtime import (
        RuntimeDomain,
        RuntimeGroupStream,
        TaskCpuCleanupFailures,
        _SessionShardBinding,
    )
    from relax.agentic.session.admission_coordinator import AdmissionCoordinator

    owner = object.__new__(AdmissionCoordinator.__ray_metadata__.modified_class)
    owner._task_cpu_budget = TaskCpuBudget(4)
    owner._task_cpu_changed = asyncio.Event()
    coordinator = SimpleNamespace(
        acquire_task_cpus=SimpleNamespace(remote=owner.acquire_task_cpus),
        release_task_cpus=SimpleNamespace(remote=owner.release_task_cpus),
        mark_task_cpus_unconfirmed=SimpleNamespace(remote=owner.mark_task_cpus_unconfirmed),
        mark_task_cpus_leased=SimpleNamespace(remote=owner.mark_task_cpus_leased),
        confirm_task_cpu_withdrawal=SimpleNamespace(remote=owner.confirm_task_cpu_withdrawal),
    )
    failure = TaskCpuCleanupFailures()

    def create(mode, sid, concurrency=1, *, shared=True, **overrides):
        handle = SimpleNamespace(
            release_group=SimpleNamespace(remote=AsyncMock(return_value=())),
            forget_resource_receipt=SimpleNamespace(remote=AsyncMock()),
            trim_memory=SimpleNamespace(remote=AsyncMock()),
            retire_first_request_metrics=SimpleNamespace(remote=AsyncMock()),
        )
        shard = _SessionShardBinding("shard", handle)
        args = _runtime_args(4, **overrides)
        runtime = RuntimeDomain(
            args, mode, [shard], concurrency, coordinator, task_cpu_failure=failure if shared else None
        )
        stream = RuntimeGroupStream(
            mode, shard, asyncio.get_running_loop().create_future(), (), task_cpu_sessions={sid}
        )
        return runtime, stream

    return owner, create


@pytest.mark.asyncio
async def test_prelaunch_blocks_serial_eval_only_until_lease(cleanup_pair):
    from relax.agentic.pipeline import GroupInput
    from relax.agentic.pipeline.prepare import PrepareDomain
    from relax.utils.types import Sample
    from tests.cpu.agentic.test_eager_session_generation import eventually

    owner, create = cleanup_pair
    owner._task_cpu_budget = TaskCpuBudget(8, {"a": 4, "b": 4})
    train, stream = create(
        "train",
        "unused",
        concurrency=2,
        agentic_prelaunch=True,
        agentic_runtime_groups=None,
        rollout_global_dataset=False,
    )
    evaluation, _ = create("eval", "unused")
    handle = stream.shard.handle
    handle.start_group = SimpleNamespace(remote=AsyncMock())
    handle.lease_group = SimpleNamespace(remote=AsyncMock())
    handle.wait_for_state_change = SimpleNamespace(remote=lambda revision: asyncio.Event().wait())
    prepare = PrepareDomain("train", None, train)
    prepare.open_step(prelaunch_next_step=True)
    async with asyncio.timeout(4):
        try:
            for gid in ("b", "c"):
                prepare._start_prepare(GroupInput(gid, [Sample(prompt="p", metadata={"task_cpus": 2})]))
            await eventually(lambda: prepare.ready_group_count == 2)
            prepare.collect()
            prepare.close_step()
            # Even after all other work finishes neither pool has room.
            with pytest.raises(RuntimeError, match="prelaunch"):
                await asyncio.wait_for(evaluation._acquire_task_cpus("eval", {"e": 4}, None), 1)
            assert await evaluation._acquire_task_cpus("small", {"s": 2}, None) in {"a", "b"}
            await owner.release_task_cpus(("s",))

            # A leased group can make progress. Eval must wait for its actual receipt.
            leased = prepare.take_ready(1)[0][0]
            await train.lease_group(leased, 1)
            waiting = asyncio.create_task(evaluation._acquire_task_cpus("retry", {"r": 4}, None))
            await eventually(lambda: "retry" in owner._task_cpu_budget.waiting or waiting.done())
            assert not waiting.done()
            await train._release_task_cpus(leased, tuple(leased.task_cpu_sessions))
            assert await waiting in {"a", "b"}
            await owner.release_task_cpus(("r",))
        finally:
            for group in stream.shard.group_streams.values():
                await train._release_task_cpus(group, tuple(group.task_cpu_sessions))
            handle.drop_group = SimpleNamespace(remote=AsyncMock(return_value=()))
            await train.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("delayed", [False, True])
async def test_task_cpu_withdrawal_retires_ids_after_acquire_settles(cleanup_pair, delayed):
    from tests.cpu.agentic.test_eager_session_generation import eventually

    owner, create = cleanup_pair
    train, _ = create("train", "unused")
    coordinator = train._admission_coordinator
    withdrawn = asyncio.Event()
    rejected = asyncio.Event()
    started = asyncio.Event()

    async def acquire(*args, **kwargs):
        started.set()
        if delayed:
            await withdrawn.wait()
        try:
            return await owner.acquire_task_cpus(*args, **kwargs)
        except RuntimeError as error:
            if "cancelled" in str(error):
                rejected.set()
            raise

    async def release(*args, **kwargs):
        result = await owner.release_task_cpus(*args, **kwargs)
        withdrawn.set()
        return result

    coordinator.acquire_task_cpus.remote = acquire
    coordinator.release_task_cpus.remote = release
    async with asyncio.timeout(3):
        if not delayed:
            await owner.acquire_task_cpus("running", {"busy": 4})
        decision = asyncio.get_running_loop().create_future()
        request = asyncio.create_task(train._acquire_task_cpus("g", {"x": 1, "y": 1}, decision))
        await started.wait()
        if not delayed:
            await eventually(lambda: "g" in owner._task_cpu_budget.waiting)
        decision.set_result(False)
        assert await request is None
        assert not owner._task_cpu_budget.closed
        assert rejected.is_set()
        await owner.release_task_cpus(("busy",))
        assert await owner.acquire_task_cpus("g", {"fresh": 4}) == "default"


@pytest.mark.asyncio
async def test_task_cpu_transport_error_does_not_allow_delayed_grant(cleanup_pair):
    from ray.exceptions import ActorUnavailableError

    owner, create = cleanup_pair
    train, _ = create("train", "unused")
    train._admission_coordinator.acquire_task_cpus.remote = AsyncMock(
        side_effect=ActorUnavailableError("connection reset", None)
    )
    with pytest.raises(ActorUnavailableError):
        await train._acquire_task_cpus("g", {"old": 4}, None)
    async with asyncio.timeout(2):
        with pytest.raises(RuntimeError, match="cancelled"):
            await owner.acquire_task_cpus("g", {"old": 4})
        assert not owner._task_cpu_budget.closed
        assert await owner.acquire_task_cpus("g", {"fresh": 4}) == "default"


@pytest.mark.asyncio
async def test_receipt_replay_clears_only_the_recovered_groups_failure(cleanup_pair):
    from relax.agentic.pipeline import RuntimeGroupError

    owner, create = cleanup_pair
    train, t = create("train", "t")
    evaluation, e = create("eval", "e")
    for runtime, stream, sid in [(train, t, "t"), (evaluation, e, "e")]:
        await owner.acquire_task_cpus(stream.group_id, {sid: 2})
        runtime._schedule_group_cleanup(stream, drop=False)
    await asyncio.gather(train._group_cleanup_tasks["train"], evaluation._group_cleanup_tasks["eval"])
    assert owner._task_cpu_budget.unconfirmed == {"t", "e"}

    t.shard.handle.release_group.remote.return_value = ("t",)
    await train.shutdown()
    assert owner._task_cpu_budget.unconfirmed == {"e"}
    later, _ = create("eval", "next")
    with pytest.raises(RuntimeGroupError, match="cleanup failed"):
        await later._acquire_task_cpus("next", {"next": 1}, None)

    e.shard.handle.release_group.remote.return_value = ("e",)
    await evaluation.shutdown()
    assert not owner._task_cpu_budget.reserved and not owner._task_cpu_budget.unconfirmed
    assert await asyncio.wait_for(later._acquire_task_cpus("next", {"next": 4}, None), 1) == "default"


@pytest.mark.asyncio
@pytest.mark.parametrize("coordinator_stalled", [False, True])
async def test_shutdown_timeout_wakes_peer_and_keeps_unconfirmed_debit(cleanup_pair, monkeypatch, coordinator_stalled):
    from relax.agentic.pipeline import RuntimeGroupError, runtime

    monkeypatch.setattr(runtime, "_RESOURCE_CLEANUP_GRACE_S", 0.05)
    monkeypatch.setattr(runtime, "_CLEANUP_GRACE_S", 0.05)
    owner, create = cleanup_pair
    train, _ = create("train", "t")
    evaluation, e = create("eval", "e")
    await owner.acquire_task_cpus("eval", {"e": 4})

    async def stall(*args, **kwargs):
        await asyncio.Event().wait()

    e.shard.handle.release_group.remote.side_effect = stall
    if coordinator_stalled:
        monkeypatch.setattr(evaluation._admission_coordinator.mark_task_cpus_unconfirmed, "remote", stall)
        monkeypatch.setattr(train._admission_coordinator.release_task_cpus, "remote", stall)
    evaluation._schedule_group_cleanup(e, drop=False)
    async with asyncio.timeout(2):
        waiting = asyncio.create_task(train._acquire_task_cpus("train", {"t": 1}, None))
        while not owner._task_cpu_budget.waiting:
            await asyncio.sleep(0)
        with pytest.raises(RuntimeGroupError, match="unconfirmed task CPU"):
            await evaluation.shutdown()
        with pytest.raises(RuntimeGroupError, match="withdrawal" if coordinator_stalled else "cleanup failed"):
            await waiting
    assert owner._task_cpu_budget.reserved == {"e": 4}
    if coordinator_stalled:
        assert owner._task_cpu_budget.waiting == {"train": {"t": 1}}
        with pytest.raises(RuntimeGroupError, match="withdrawal"):
            await asyncio.wait_for(train.shutdown(), 1)
    else:
        assert not owner._task_cpu_budget.waiting
        assert owner._task_cpu_budget.unconfirmed == {"e"}


@pytest.mark.asyncio
@pytest.mark.parametrize("defer", [True, False])
async def test_stalled_withdrawal_blocks_admission_until_shutdown_replay(cleanup_pair, monkeypatch, defer):
    from relax.agentic.pipeline import RuntimeGroupError, runtime

    monkeypatch.setattr(runtime, "_CLEANUP_GRACE_S", 0.05)
    owner, create = cleanup_pair
    train, _ = create("train", "t")
    peer, _ = create("eval", "e")
    granted = asyncio.Event()
    withdrawing = asyncio.Event()

    async def lost_reply(group, costs, *, mode):
        await owner.acquire_task_cpus(group, costs)
        granted.set()
        await asyncio.Event().wait()

    async def stall(session_ids, *, cancelled):
        assert cancelled
        withdrawing.set()
        await asyncio.Event().wait()

    coordinator = train._admission_coordinator
    coordinator.acquire_task_cpus.remote = lost_reply
    coordinator.release_task_cpus.remote = stall
    decision = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(train._acquire_task_cpus("train", {"t": 2}, decision))
    async with asyncio.timeout(2):
        await granted.wait()
        if defer:
            decision.set_result(False)
        else:
            task.cancel()
        await withdrawing.wait()
        task.cancel()
        with pytest.raises(RuntimeGroupError, match="withdrawal"):
            await task
        assert owner._task_cpu_budget.reserved == {"t": 2}
        with pytest.raises(RuntimeGroupError, match="cleanup failed"):
            await peer._acquire_task_cpus("eval", {"e": 1}, None)
        coordinator.release_task_cpus.remote = owner.release_task_cpus
        coordinator.acquire_task_cpus.remote = owner.acquire_task_cpus
        await train.shutdown()
        assert not owner._task_cpu_budget.reserved
        assert await peer._acquire_task_cpus("eval", {"e": 4}, None) == "default"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "unavailable"])
async def test_early_release_failure_keeps_observing_the_next_group(cleanup_pair, monkeypatch, failure):
    from ray.exceptions import ActorUnavailableError

    from relax.agentic.pipeline import GroupInput, SessionExportTransport, runtime
    from relax.utils.types import Sample

    monkeypatch.setattr(runtime, "_CLEANUP_GRACE_S", 0.05)
    owner, create = cleanup_pair
    domain, stream = create("eval", "unused", concurrency=2)
    domain.args.rollout_global_dataset = True
    shard = stream.shard
    progress = asyncio.Queue()
    receipts = {}
    resumed = asyncio.Event()

    async def start(mode, group_id, specs, **kwargs):
        receipts[group_id] = tuple(spec.session_id for spec in specs)

    async def observe(revision):
        if revision == 1:
            resumed.set()
        group_id = await progress.get()
        group = SimpleNamespace(
            group_id=group_id,
            interrupted=False,
            protected=False,
            all_first_ir_arrived=True,
            takeable_session_ids=receipts[group_id],
            resource_release_failed_session_ids=(),
            resource_released_session_ids=receipts[group_id],
        )
        return SimpleNamespace(revision=revision + 1, groups=(group,))

    async def release(session_ids, **kwargs):
        if release_rpc.await_count == 1:
            if failure == "unavailable":
                raise ActorUnavailableError("connection reset", None)
            await asyncio.Event().wait()
        await owner.release_task_cpus(session_ids, **kwargs)

    async def cleanup(group_id):
        # Require the observer to survive the failed early release before
        # the final receipt can admit the next group.
        await resumed.wait()
        return receipts[group_id]

    release_rpc = AsyncMock(side_effect=release)
    domain._admission_coordinator.release_task_cpus.remote = release_rpc
    shard.handle.wait_for_state_change = SimpleNamespace(remote=observe)
    shard.handle.start_group = SimpleNamespace(remote=start)
    shard.handle.take_session_results = SimpleNamespace(remote=AsyncMock(return_value=(SessionExportTransport(()),)))
    shard.handle.release_group.remote.side_effect = cleanup

    def group(group_id):
        return GroupInput(group_id, [Sample(prompt="example", metadata={"task_cpus": 4})])

    async with asyncio.timeout(3):
        first = await domain.prepare_group(group("a"))
        second = asyncio.create_task(domain.prepare_group(group("b")))
        while "b" not in owner._task_cpu_budget.waiting:
            await asyncio.sleep(0)
        await progress.put("a")
        assert (await domain.collect_group(first)).group_id == "a"
        next_stream = await second
        assert not shard.observer_task.done()
        await progress.put("b")
        assert (await domain.collect_group(next_stream)).group_id == "b"
        await domain.shutdown()
    assert release_rpc.await_args_list[0].args == release_rpc.await_args_list[1].args == (receipts["a"],)
    assert owner._task_cpu_budget.used == 0


@pytest.mark.asyncio
async def test_observer_failure_withdraws_unregistered_cpu_waiter(cleanup_pair):
    from relax.agentic.pipeline import GroupInput
    from relax.utils.types import Sample

    owner, create = cleanup_pair
    domain, stream = create("eval", "unused")
    domain.args.rollout_global_dataset = True
    shard = stream.shard
    await owner.acquire_task_cpus("running", {"busy": 4})

    async def fail_observer(revision):
        while "queued" not in owner._task_cpu_budget.waiting:
            await asyncio.sleep(0)
        raise RuntimeError("observer transport failed")

    shard.handle.wait_for_state_change = SimpleNamespace(remote=fail_observer)
    shard.handle.start_group = SimpleNamespace(remote=AsyncMock())
    group = GroupInput("queued", [Sample(prompt="example", metadata={"task_cpus": 4})])
    with pytest.raises(RuntimeError, match="observer transport failed"):
        await asyncio.wait_for(domain.prepare_group(group), 2)
    assert owner._task_cpu_budget.reserved == {"busy": 4}
    assert not owner._task_cpu_budget.waiting
    shard.handle.start_group.remote.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("persistent", [False, True])
async def test_paused_group_retries_cpu_receipt_without_another_revision(cleanup_pair, monkeypatch, persistent):
    from ray.exceptions import ActorUnavailableError

    from relax.agentic.pipeline import RuntimeGroupError, runtime

    monkeypatch.setattr(runtime, "_CLEANUP_GRACE_S", 0.05)
    owner, create = cleanup_pair
    train, stream = create("train", "done")
    evaluation, _ = create("eval", "eval")
    stream.task_cpu_sessions.add("paused")
    shard = stream.shard
    shard.group_streams[stream.group_id] = stream
    await owner.acquire_task_cpus(stream.group_id, {"done": 2, "paused": 2})
    progress = asyncio.Queue()
    listening = asyncio.Event()
    attempts = 0

    async def observe(revision):
        if revision:
            listening.set()
        await progress.get()
        group = SimpleNamespace(
            group_id=stream.group_id,
            interrupted=True,
            protected=False,
            all_first_ir_arrived=True,
            takeable_session_ids=(),
            resource_release_failed_session_ids=(),
            resource_released_session_ids=("done",),
        )
        return SimpleNamespace(revision=revision + 1, groups=(group,))

    async def release(session_ids, **kwargs):
        nonlocal attempts
        if session_ids == ("done",):
            attempts += 1
            if attempts == 1:
                await asyncio.Event().wait()
            if persistent and attempts <= 3:
                raise ActorUnavailableError("connection reset", None)
        return await owner.release_task_cpus(session_ids, **kwargs)

    shard.handle.wait_for_state_change = SimpleNamespace(remote=observe)
    train._admission_coordinator.release_task_cpus.remote = release
    train._start_shard_observers()
    async with asyncio.timeout(3):
        waiting = asyncio.create_task(evaluation._acquire_task_cpus("eval", {"e": 2}, None))
        while not owner._task_cpu_budget.waiting:
            await asyncio.sleep(0)
        await progress.put(None)
        await listening.wait()
        if persistent:
            with pytest.raises(RuntimeGroupError, match="cleanup failed"):
                await waiting
            assert attempts == 3
            assert owner._task_cpu_budget.reserved == {"done": 2, "paused": 2}
            assert owner._task_cpu_budget.unconfirmed == {"done"}
            # A later confirmed receipt must recover this group alone.
            await progress.put(None)
            while train._task_cpu_failures.is_set():
                await asyncio.sleep(0)
            assert not owner._task_cpu_budget.unconfirmed
        else:
            assert await waiting == "default"
            assert attempts == 2
            await owner.release_task_cpus(("e",))
        assert not shard.observer_task.done()
        assert owner._task_cpu_budget.reserved == {"paused": 2}
        assert stream.task_cpu_sessions == {"paused"}
        shard.handle.drop_group = SimpleNamespace(remote=AsyncMock(return_value=("done", "paused")))
        await train.shutdown()
    assert owner._task_cpu_budget.used == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("recover", [True, False])
async def test_paused_group_receipt_arriving_during_last_lost_ack(cleanup_pair, recover):
    from ray.exceptions import ActorUnavailableError

    owner, create = cleanup_pair
    train, stream = create("train", "a")
    # Serial evaluation relies on coordinator notification across loops.
    evaluation, _ = create("eval", "eval", shared=False)
    shard = stream.shard
    shard.group_streams[stream.group_id] = stream
    stream.task_cpu_sessions.update(("b", "paused"))
    await owner.acquire_task_cpus(stream.group_id, {"a": 1, "b": 1, "paused": 2})
    progress = asyncio.Queue()
    merged = asyncio.Event()
    calls = []

    async def observe(revision):
        if revision == 2:
            merged.set()
        group = SimpleNamespace(
            group_id=stream.group_id,
            interrupted=True,
            protected=False,
            all_first_ir_arrived=True,
            takeable_session_ids=(),
            resource_release_failed_session_ids=(),
            resource_released_session_ids=await progress.get(),
        )
        return SimpleNamespace(revision=revision + 1, groups=(group,))

    async def release(session_ids, **kwargs):
        if kwargs.get("cancelled") or "paused" in session_ids:
            return await owner.release_task_cpus(session_ids, **kwargs)
        calls.append(set(session_ids))
        if len(calls) == 3:
            await owner.release_task_cpus(session_ids)
            await progress.put(("a", "b"))
            await merged.wait()
            raise TimeoutError("lost release ACK")
        if not recover or len(calls) < 6:
            raise ActorUnavailableError("connection reset", None)
        await owner.release_task_cpus(session_ids)

    shard.handle.wait_for_state_change = SimpleNamespace(remote=observe)
    train._admission_coordinator.release_task_cpus.remote = release
    train._start_shard_observers()
    async with asyncio.timeout(4):
        waiting = asyncio.create_task(evaluation._acquire_task_cpus("eval", {"e": 2}, None))
        while not owner._task_cpu_budget.waiting:
            await asyncio.sleep(0)
        await progress.put(("a",))
        if recover:
            assert await waiting == "default"
            assert not train._task_cpu_failures.is_set()
            assert not stream.pending_cpu_receipts
            await owner.release_task_cpus(("e",))
        else:
            with pytest.raises(RuntimeError, match="Unconfirmed task CPU"):
                await waiting
            assert owner._task_cpu_budget.unconfirmed == {"b"}
            assert train._task_cpu_failures.is_set()
        assert calls == [{"a"}] * 3 + [{"a", "b"}] * 3
        shard.handle.drop_group = SimpleNamespace(remote=AsyncMock(return_value=("a", "b", "paused")))
        await train.shutdown()
    assert not train._task_cpu_failures.is_set()
    assert owner._task_cpu_budget.used == 0


@pytest.mark.asyncio
async def test_eval_cpu_waiter_on_separate_loop_observes_train_failure(cleanup_pair):
    from relax.agentic.pipeline import RuntimeGroupError

    _, create = cleanup_pair
    train, stream = create("train", "t")
    evaluation, _ = create("eval", "e")
    loop = asyncio.get_running_loop()
    waiting = asyncio.Event()

    async def acquire(*args, **kwargs):
        # The failure waiter is already scheduled. Notify training on
        # the next loop turn, once the wait is registered.
        asyncio.get_running_loop().call_soon(loop.call_soon_threadsafe, waiting.set)
        await asyncio.Event().wait()

    async def admit():
        async with asyncio.timeout(2):
            await evaluation._acquire_task_cpus("eval", {"e": 1}, None)

    evaluation._admission_coordinator.acquire_task_cpus.remote = acquire
    evaluation._admission_coordinator.release_task_cpus.remote = AsyncMock(return_value=False)
    pending = asyncio.create_task(asyncio.to_thread(asyncio.run, admit(), debug=False))
    await asyncio.wait_for(waiting.wait(), 2)
    train._task_cpu_failures.record(stream)
    with pytest.raises(RuntimeGroupError, match="cleanup failed"):
        await asyncio.wait_for(pending, 1)
    evaluation._admission_coordinator.release_task_cpus.remote.assert_awaited_once_with(("e",), cancelled=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("retry", [False, True], ids=["partial", "fully-async-retry"])
async def test_missing_receipt_wakes_eval_before_paused_sibling_finishes(cleanup_pair, retry, monkeypatch):
    from relax.agentic.pipeline import GroupInput, RuntimeGroupError, UnconfirmedPrefillTransport
    from relax.agentic.session import service
    from relax.utils.types import Sample
    from tests.cpu.agentic.test_eager_session_generation import eventually, harness

    owner, create = cleanup_pair
    evaluation, _ = create("eval", "e", shared=False)
    monkeypatch.setattr(service, "_RESOURCE_CLEANUP_TIMEOUT_S", 3)
    async with asyncio.timeout(6), AsyncExitStack() as stack:
        h = await stack.enter_async_context(
            harness(agentic={"task_cpu_budget": 4}, fully_async=retry, partial_rollout=not retry)
        )
        try:
            h.runtime._admission_coordinator = evaluation._admission_coordinator
            h.shard._resource_release_receipts = {}
            group = GroupInput("g", [Sample(prompt="p", index=i, metadata={"task_cpus": 2}) for i in range(2)])
            stream = await h.runtime.prepare_group(group)
            done, paused = h.shard._groups[stream.group_id].sessions
            h.processes[paused.session_id].resource_released = True
            pending = asyncio.create_task(evaluation._acquire_task_cpus("eval", {"e": 2}, None))
            await eventually(lambda: bool(owner._task_cpu_budget.waiting))
            outcome = UnconfirmedPrefillTransport("send failed") if retry else None
            await asyncio.wait_for(h.shard._finish_session(done, outcome), 1)
            assert not done.process_released.is_set()
            assert len(h.processes) == 2
            with pytest.raises(RuntimeError, match="Unconfirmed task CPU"):
                await asyncio.wait_for(pending, 2)
            with pytest.raises(RuntimeError, match="Unconfirmed task CPU"):
                await owner.acquire_task_cpus("blocked", {"blocked": 1})
            assert not paused.process_released.is_set()
        finally:
            with pytest.raises(RuntimeGroupError, match="shutdown has unconfirmed task CPU"):
                await stack.aclose()
        await _check_partial_release(owner, done.session_id)


async def _check_partial_release(owner, missing: str) -> None:
    async with asyncio.timeout(2):
        assert await owner.acquire_task_cpus("ready", {"ready": 2}) == "default"
        with pytest.raises(RuntimeError, match="Unconfirmed task CPU"):
            await owner.acquire_task_cpus("blocked", {"blocked": 1})
        await owner.release_task_cpus((missing,))
        assert await owner.acquire_task_cpus("recovered", {"recovered": 2}) == "default"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["missing", "pending", "join-error", "backend-error"])
async def test_partial_cleanup_receipt_releases_only_confirmed_members(cleanup_pair, monkeypatch, failure):
    from relax.agentic.pipeline import GroupInput
    from relax.agentic.session import service
    from relax.utils.types import Sample

    owner, create = cleanup_pair
    train, stream = create("train", "lost")
    stream.task_cpu_sessions.add("done")
    await owner.acquire_task_cpus("train", {"done": 2, "lost": 2})
    shard = object.__new__(service.AgenticSessionShard.__ray_metadata__.modified_class)
    cells = {sid: service._SessionResultCell() for sid in ("done", "lost")}
    group = service.ResidentGroup("train", "train", cells, [], requires_resource_release=True)
    group.resource_released_session_ids.add("done")
    monkeypatch.setattr(service, "_RESOURCE_CLEANUP_TIMEOUT_S", 0)
    if failure != "missing":
        task = asyncio.get_running_loop().create_future()
        group.resource_cleanup_tasks.add(task)
        if failure == "join-error":
            task.set_exception(TimeoutError("join failed"))
        elif failure == "backend-error":
            group.resource_released_session_ids.add("lost")
            task.set_exception(service.RuntimeGroupError("backend failed"))

    async def close(group_id):
        return await shard._collect_resource_release(group)

    stream.shard.handle.release_group.remote.side_effect = close
    await asyncio.wait_for(train._cleanup_group_rpc(stream, drop=False), 2)
    with pytest.raises(service.RuntimeGroupError, match="resource cleanup failed"):
        await train.prepare_group(GroupInput("next", [Sample(prompt="p", metadata={"task_cpus": 1})]))
    if failure == "backend-error":
        assert await asyncio.wait_for(owner.acquire_task_cpus("all", {"all": 4}), 2) == "default"
    else:
        await _check_partial_release(owner, "lost")


@pytest.mark.asyncio
async def test_router_cleanup_failure_preserves_cpu_receipts_across_ray():
    import httpx
    from ray.exceptions import RayError, RayTaskError

    from relax.agentic.pipeline import RuntimeGroupError
    from tests.cpu.agentic.test_eager_session_generation import harness

    async with harness(agent_env=["AGENT_REQUIRE_RESOURCE_RELEASE=1"], router_decode_policy="session_least_load") as h:
        stream = await h.prepare()
        h.shard._resource_release_receipts = {}
        h.shard._closed = True
        for process in h.processes.values():
            process.resource_released = True
        request = httpx.Request("POST", "http://router/session_routes/close")
        response = httpx.Response(503, request=request)

        async def fail_seal(session_id, *, timeout_s):
            response.raise_for_status()

        h.shard._generation_backend.release_routing_key = fail_seal
        with pytest.raises((httpx.HTTPStatusError, RuntimeGroupError)) as raised:
            await h.shard.drop_group(stream.group_id)
        envelope = RayTaskError("drop_group", "trace", raised.value)
        restored = RayError.from_bytes(envelope.to_bytes()).as_instanceof_cause()
        assert isinstance(restored, RuntimeGroupError)
        assert set(restored.released_session_ids) == set(h.processes)
