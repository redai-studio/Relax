# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio

import pytest

from relax.engine.inference.phases import PhaseCoordinator


@pytest.mark.asyncio
async def test_shared_rollout_allows_training_only_after_round_and_all_releases(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from relax.distributed.ray import rollout_worker

    entered, finish = asyncio.Event(), asyncio.Event()
    offload_started = asyncio.Event()
    release = asyncio.Event()

    async def generate(rollout_id):
        entered.set()
        await finish.wait()

    async def transition(owner, method):
        if method == "offload":
            offload_started.set()
            await release.wait()

    coordinator = PhaseCoordinator.__ray_metadata__.modified_class(
        {"inference": ("rollout",), "startup": ()}, "inference", transition
    )
    args = SimpleNamespace(
        _inference_phase_coordinator=SimpleNamespace(
            begin_round=SimpleNamespace(remote=coordinator.begin_round),
            complete_round=SimpleNamespace(remote=AsyncMock(side_effect=coordinator.complete_round)),
        ),
        tq_config=None,
    )
    monkeypatch.setattr(rollout_worker, "init_tracking", Mock())
    monkeypatch.setattr(rollout_worker, "init_http_client", Mock())
    monkeypatch.setattr(rollout_worker, "attach_tq_client", Mock())
    monkeypatch.setattr(rollout_worker, "RolloutWorkload", Mock(return_value=SimpleNamespace(generate=generate)))
    manager = SimpleNamespace(begin_rollout=SimpleNamespace(remote=AsyncMock()))
    worker = rollout_worker.RolloutWorker.__ray_metadata__.modified_class(args, None, manager)
    task = asyncio.create_task(worker.generate(0))
    await asyncio.wait_for(entered.wait(), 2)
    with pytest.raises(RuntimeError, match="before generation and scoring complete"):
        await coordinator.offload()
    finish.set()
    await asyncio.wait_for(task, 2)
    handoff = asyncio.create_task(coordinator.offload())
    await asyncio.wait_for(offload_started.wait(), 2)
    assert await coordinator.get_status() == "onload"
    release.set()
    await asyncio.wait_for(handoff, 2)
    assert await coordinator.get_status() == "offload"


@pytest.mark.asyncio
async def test_failed_handoff_allows_teardown_without_reopening_generation():
    calls = []
    failed = True

    async def call(owner, method):
        calls.append((owner, method))
        if owner == "teacher" and method == "onload" and failed:
            raise TimeoutError("partial onload")

    coordinator = PhaseCoordinator.__ray_metadata__.modified_class(
        {"inference": ("student",), "teacher": ("teacher",), "startup": ()}, "inference", call
    )
    with pytest.raises(TimeoutError):
        await coordinator.switch("teacher")
    failed = False
    await coordinator.switch("startup")
    assert calls[-2:] == [("student", "offload"), ("teacher", "offload")]
    with pytest.raises(RuntimeError, match="requires recovery"):
        await coordinator.switch("inference")
