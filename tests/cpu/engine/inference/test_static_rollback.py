# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest

from relax.distributed.ray import inference_manager as module


def test_static_rollback_retains_owner_until_confirmed_cleanup(monkeypatch):
    owner = SimpleNamespace(dispose=SimpleNamespace(remote=lambda: object()))
    killed = []
    monkeypatch.setattr(module.ray, "kill", killed.append)

    def fail_get(*args, **kwargs):
        raise TimeoutError("cleanup timeout")

    monkeypatch.setattr(module.ray, "get", fail_get)
    try:
        with pytest.raises(TimeoutError, match="cleanup timeout"):
            module.rollback_static_inference_manager(owner)
        assert module._FAILED_ROLLBACK_OWNERS[id(owner)] is owner
        assert killed == []
        monkeypatch.setattr(module.ray, "get", lambda *args, **kwargs: None)
        module.rollback_static_inference_manager(owner)
        assert killed == [owner]
        assert id(owner) not in module._FAILED_ROLLBACK_OWNERS
    finally:
        module._FAILED_ROLLBACK_OWNERS.pop(id(owner), None)


@pytest.mark.asyncio
async def test_partial_static_start_and_failed_dispose_preserve_backend_and_fence(monkeypatch):
    from relax.distributed.ray.rollout import EngineGroup
    from relax.engine.inference.placement import ProbedPlacementGroup

    def partial_start(group):
        group.all_engines[0] = object()
        raise RuntimeError("engine startup failed")

    def failed_shutdown(group, indices):
        raise TimeoutError("subprocess exit unconfirmed")

    monkeypatch.setattr(EngineGroup, "start_engines", partial_start)
    monkeypatch.setattr(EngineGroup, "shutdown_engines", failed_shutdown)
    args = SimpleNamespace(
        genrm_model_path="judge", genrm_num_gpus_per_engine=1, genrm_num_gpus=1, num_gpus_per_node=1
    )
    binding = ProbedPlacementGroup("pg", [0], [0], ("node",))
    owner = module.InferenceManager.__ray_metadata__.modified_class(binding, args.num_gpus_per_node)
    with pytest.raises(TimeoutError, match="exit unconfirmed"):
        await owner.register_static("genrm", args, binding, {})
    with pytest.raises(RuntimeError, match="Unconfirmed model cleanup"):
        await owner.dispose()
    with pytest.raises(RuntimeError, match="closing"):
        await owner.dispatch("genrm", "default", "wait_ready")
    monkeypatch.setattr(EngineGroup, "shutdown_engines", lambda group, indices: None)
    await owner.dispose()
    assert not owner.models
