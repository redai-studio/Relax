# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest

from relax.distributed.ray import shared_task_startup as module


@pytest.mark.parametrize("fail_release", [False, True])
def test_startup_confirms_release_before_constructing_next_owner(monkeypatch, fail_release):
    config = SimpleNamespace(colocate=True, hybrid=False)
    events = []

    def offload(*args):
        if fail_release:
            raise TimeoutError("release unconfirmed")
        events.append("released")

    task = SimpleNamespace(
        dispatch=SimpleNamespace(remote=offload),
        register_static=SimpleNamespace(remote=lambda *args: events.append("registered")),
        configure_phases=SimpleNamespace(remote=lambda *args: events.append("configured")),
    )
    monkeypatch.setattr(module.ray, "get", lambda ref: ref)
    monkeypatch.setattr(module, "rollback_static_inference_manager", lambda owner: events.append("rollback"))

    def start():
        config._shared_startup_pending_owners.append(task)
        return task

    item = ("teacher", config, None, {"phase": "teacher", "model_id": "math"})
    if fail_release:
        with pytest.raises(TimeoutError):
            module.start_shared_task(config, [item], start)
        assert events == ["rollback"]
    else:
        owner = module.start_shared_task(config, [item], start)
        assert owner is task
        assert events == ["released", "registered", "configured"]


@pytest.mark.parametrize("dedicated", [False, True])
def test_prepare_shared_mopd_preserves_source_models_and_offsets(monkeypatch, dedicated):
    observed = []
    task = SimpleNamespace(
        dispatch=SimpleNamespace(
            remote=lambda role, key, method: SimpleNamespace(
                models=[SimpleNamespace(replicas=[SimpleNamespace(base_url=f"http://{key}")])]
            )
        )
    )

    def start(args, static, create, **kwargs):
        observed.extend(static)
        return task

    monkeypatch.setattr(module, "start_shared_task", start)
    monkeypatch.setattr(module.ray, "get", lambda ref: ref)
    args = SimpleNamespace(
        _genrm_instances_resolved={},
        use_opd=True,
        opd_type="sglang",
        colocate=True,
        hybrid=False,
        teacher_hf_checkpoint=None,
        opd_teacher_routes='{"math":"math-model","code":"code-model"}',
        resource={"actor": [1, 8], "rollout": [1, 4], "teacher": [1, 4]},
        rollout_num_gpus=4,
        num_gpus_per_node=8,
        use_critic=False,
    )
    from relax.engine.inference.placement import ProbedPlacementGroup

    binding = ProbedPlacementGroup(object(), list(range(8)), list(range(8)), ("node",) * 8)
    teacher_binding = (
        ProbedPlacementGroup(object(), list(range(4)), list(range(4)), ("teacher-node",) * 4) if dedicated else binding
    )
    module.prepare_shared_task(args, binding, bindings={"teacher": teacher_binding})
    assert args._rollout_engine_manager is task
    assert all(role_binding is teacher_binding for _, _, role_binding, _ in observed)
    assert [options["bundle_offset"] for _, _, _, options in observed] == ([0, 2] if dedicated else [4, 6])
    assert [options["model_id"] for _, _, _, options in observed] == ["math", "code"]
    assert args._teacher_inference_managers == {"math": task, "code": task}
    assert args.opd_teacher_routes_map == {"math": ["http://math/generate"], "code": ["http://code/generate"]}


def test_partial_startup_retains_owner_on_config_until_cleanup_confirmed(monkeypatch):
    args = SimpleNamespace(num_gpus_per_node=1, colocate=True, hybrid=False)
    rollout = SimpleNamespace(dispatch=SimpleNamespace(remote=lambda *a: None))
    monkeypatch.setattr(module.ray, "get", lambda ref: ref)
    item = ("teacher", args, None, {"phase": "teacher", "model_id": "math"})

    def fail_construct(*args, **kwargs):
        raise RuntimeError("teacher start failed")

    def fail_cleanup(owner):
        assert args._shared_startup_pending_owners == [rollout]
        raise TimeoutError("cleanup unconfirmed")

    rollout.register_static = SimpleNamespace(remote=fail_construct)
    monkeypatch.setattr(module, "rollback_static_inference_manager", fail_cleanup)

    def start_rollout():
        args._shared_startup_pending_owners.append(rollout)
        return rollout

    with pytest.raises(RuntimeError, match="teacher start failed"):
        module.start_shared_task(args, [item], start_rollout)
    assert args._shared_startup_pending_owners == [rollout]
    with pytest.raises(TimeoutError, match="cleanup unconfirmed"):
        module.retry_shared_startup_cleanup(args)
    assert args._shared_startup_pending_owners == [rollout]
    with pytest.raises(RuntimeError, match="unconfirmed cleanup owners"):
        module.prepare_shared_task(args, None)
    cleaned = []
    monkeypatch.setattr(module, "rollback_static_inference_manager", cleaned.append)
    assert module.retry_shared_startup_cleanup(args)
    assert cleaned == [rollout]
    assert not hasattr(args, "_shared_startup_pending_owners")
