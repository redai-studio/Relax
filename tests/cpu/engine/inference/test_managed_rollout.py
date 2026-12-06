# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
from types import SimpleNamespace

import pytest
import ray

from relax.distributed.ray.inference_handle import ManagedRolloutHandle, use_managed_rollout
from relax.distributed.ray.inference_manager import InferenceManager
from relax.engine.inference.types import LifecycleState, ModelSnapshot, ReplicaSnapshot, Role


class FakeBackend:
    def __init__(self):
        self.servers = {"default": object()}
        self._is_weight_updating = False
        self.rollout_engines = []
        self.status = "onload"

    async def offload(self):
        self.status = "offload"

    async def onload(self, tags=None):
        self.status = "onload"

    async def onload_kv(self):
        await self.onload()

    async def onload_weights(self):
        await self.onload(["weights"])

    def set_weight_updating(self, updating):
        self._is_weight_updating = updating
        return True

    def get_status(self):
        return self.status

    async def cancel_all_scale_out_requests(self):
        pass


class FakePool:
    def __init__(self):
        self.backend = FakeBackend()
        self.synced_actor_ids = set()

    def mark_synced(self, actor_ids):
        self.synced_actor_ids.update(actor_ids)

    def observe(self, *, ready, state):
        return (
            ModelSnapshot(
                "default",
                (ReplicaSnapshot("replica", state, "http://engine"),),
                "http://router",
                LifecycleState.READY if ready else state,
                admission=ready,
            ),
        )

    def route_target(self, name):
        return "http://router"

    def dispose(self):
        self.backend.status = "disposed"


def manager():
    instance = InferenceManager.__ray_metadata__.modified_class()
    instance.pool = FakePool()
    instance.memory_ready = True
    instance.state = LifecycleState.READY
    return instance


def test_standard_rollout_selects_managed_path():
    assert use_managed_rollout(SimpleNamespace())


def test_handle_survives_serialization_and_routes_by_owner():
    class Remote:
        def remote(self, *args, **kwargs):
            return args, kwargs

    manager_handle = SimpleNamespace(pool_call=Remote(), dispose=Remote())
    worker = SimpleNamespace(generate=Remote())
    handle = ray.cloudpickle.loads(ray.cloudpickle.dumps(ManagedRolloutHandle(manager_handle, worker)))
    assert handle.generate.remote(3) == ((3,), {})
    assert handle.offload.remote() == (("offload",), {})
    assert handle.set_train_parallel_config.remote({"tp": 2}) == (("set_train_parallel_config", {"tp": 2}), {})


@pytest.mark.asyncio
async def test_internal_generation_waits_for_weight_update_then_resumes():
    import httpx

    from relax.engine.inference.executor import InferenceRequestExecutor

    owner = manager()
    token = await owner.begin_weight_update()
    remote = SimpleNamespace(
        **{
            name: SimpleNamespace(remote=getattr(owner, name))
            for name in ("admit_request", "complete_request", "wait_ready")
        }
    )
    waiting = asyncio.Event()

    async def wait_ready(*args):
        waiting.set()
        await owner.wait_ready(*args)

    remote.wait_ready.remote = wait_ready
    sent = []

    def upstream(request):
        assert str(request.url) == "http://router/generate"
        assert request.headers["x-test"] == "worker"
        sent.append(request)
        return httpx.Response(200, json={"text": "continued"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        executor = InferenceRequestExecutor(Role.ROLLOUT, remote, client)
        generation = asyncio.create_task(executor.generate_json({"text": "hello"}, {"x-test": "worker"}))
        await asyncio.wait_for(waiting.wait(), timeout=2)
        assert not generation.done()
        assert not sent
        await owner.end_weight_update(token)
        assert await asyncio.wait_for(generation, 2) == {"text": "continued"}
    assert not owner.ledger.permits
