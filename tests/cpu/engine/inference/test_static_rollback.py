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
    from relax.distributed.ray.genrm import GenRMManager
    from relax.distributed.ray.rollout import GenRMEnginePool

    implementation = GenRMManager.__ray_metadata__.modified_class
    lock = object()
    shutdowns = []
    killed = []

    def partial_init(backend, *args, **kwargs):
        backend.all_engines = []
        backend.genrm_engine_lock = lock
        raise RuntimeError("engine startup failed")

    def failed_shutdown(backend):
        shutdowns.append(backend)
        raise TimeoutError("subprocess exit unconfirmed")

    monkeypatch.setattr(implementation, "__init__", partial_init)
    monkeypatch.setattr(implementation, "shutdown", failed_shutdown)
    monkeypatch.setattr(module.ray, "kill", killed.append)
    args = SimpleNamespace(
        genrm_model_path="judge-checkpoint",
        genrm_num_gpus_per_engine=1,
        genrm_num_gpus=1,
        genrm_engine_config={},
        genrm_sampling_config={},
        num_gpus_per_node=1,
    )
    owner = GenRMEnginePool()
    with pytest.raises(TimeoutError, match="exit unconfirmed"):
        await owner.initialize(args, None, {})
    backend = owner.static_backend
    assert shutdowns == [backend]
    assert backend.genrm_engine_lock is lock
    with pytest.raises(TimeoutError, match="exit unconfirmed"):
        await owner.dispose()
    assert owner.static_backend is backend
    assert "shutdown" in owner.ledger.fences
    assert killed == []
    with pytest.raises(RuntimeError, match="closing"):
        await owner.wait_ready()
    monkeypatch.setattr(implementation, "shutdown", lambda backend: None)
    await owner.dispose()
    assert owner.static_backend is None
    assert killed == [lock]
