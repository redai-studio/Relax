# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from relax.hot_tune.control import UpdateControl, load_or_create_token
from relax.hot_tune.mode import configure_hot_tune, resolve_mode
from relax.hot_tune.sft.service import create_app
from relax.hot_tune.state import JobUpdateState


def test_mode_requires_explicit_job_choice(tmp_path):
    assert resolve_mode(Namespace()) is None
    with pytest.raises(ValueError, match="hot_tune.mode"):
        resolve_mode(Namespace(sft_updates={"directory": str(tmp_path)}))
    with pytest.raises(ValueError, match="hot_tune.mode"):
        resolve_mode(Namespace(hot_tune={"mode": "auto"}))
    mode = resolve_mode(Namespace(hot_tune={"mode": "runtime"}))
    load_or_create_token(tmp_path, mode)
    with pytest.raises(ValueError, match="hot_tune.mode"):
        load_or_create_token(tmp_path, "benchmark")


@pytest.mark.parametrize(
    "updates",
    [
        {"resident_context_parallel": True},
        {"resident_expert_parallel": True},
        {"parallel_topology": {"retain_workers": True}},
        {"parallel_topology": {"shard_cache_root": "weights"}},
    ],
)
def test_mode_rejects_removed_sft_layout_settings(tmp_path, updates):
    config = Namespace(hot_tune={"mode": "benchmark"}, sft_updates={"directory": str(tmp_path), **updates})
    with pytest.raises(ValueError, match="no longer supported"):
        configure_hot_tune(config)


def test_mode_only_allows_resident_reset_on_benchmark_sft(tmp_path):
    config = Namespace(
        hot_tune={"mode": "runtime"},
        loss_type="sft",
        sft_updates={"directory": str(tmp_path), "resident_reset": {"steps": 2}},
    )
    with pytest.raises(ValueError, match="benchmark SFT"):
        configure_hot_tune(config)
    config.hot_tune["mode"] = "benchmark"
    config.loss_type = "policy"
    with pytest.raises(ValueError, match="benchmark SFT"):
        configure_hot_tune(config)
    config.loss_type = "sft"
    configure_hot_tune(config)
    assert config._hot_tune.directory == tmp_path


def test_mode_standalone_sft_cannot_override_job(tmp_path):
    JobUpdateState(tmp_path).initialize()
    token = load_or_create_token(tmp_path, "runtime")
    body = dict(target="sft.packing", candidate={"max_tokens_per_gpu": 32}, expected_revision=0)
    with TestClient(create_app(tmp_path)) as client:
        assert client.post("/sft/updates/plan", json=body).status_code == 401
        client.headers["Authorization"] = f"Bearer {token}"
        result = client.post("/sft/updates/plan", json=body)
        assert result.status_code == 409
        assert result.json()["detail"]["code"] == "RUNTIME_GUARANTEE_UNAVAILABLE"
        assert client.post("/sft/updates/plan", json=dict(body, mode="benchmark")).status_code == 422
        assert not (tmp_path / "pending.json").exists()


def test_sft_explicit_artifacts_share_the_live_inbox_without_discovery(tmp_path):
    import hashlib

    from relax.hot_tune.api import HotTuneControl
    from relax.hot_tune.sft.service import SFTControl
    from relax.hot_tune.state import publish_json

    config = Namespace(
        custom_config_path=str(tmp_path / "job.yaml"),
        hot_tune={"mode": "benchmark"},
        sft_updates={"directory": "updates", "trusted_artifact_inbox": "artifacts"},
    )
    configure_hot_tune(config)
    directory = tmp_path / "updates"
    JobUpdateState(directory).initialize()
    inbox = tmp_path / "artifacts"
    inbox.mkdir()
    digest = hashlib.sha256(b"").hexdigest()
    (inbox / f"{digest}.py").touch()
    publish_json(directory / "call-sites.json", {"op": {"abi": "op-v1"}})
    api = HotTuneControl.func_or_class.__mro__[1](config._hot_tune, [], None)
    auth = f"Bearer {load_or_create_token(directory, 'benchmark')}"
    manifest = api.register_operator("actor", dict(call_site="op", abi="op-v1", sha256=digest), auth)
    assert SFTControl.from_config(config).artifact_status(manifest["id"]) == manifest


@pytest.mark.asyncio
async def test_sft_profile_remains_queryable_if_actor_notification_fails(tmp_path, monkeypatch):
    from ray import serve
    from ray.serve.exceptions import RayServeException

    from relax.hot_tune.api import HotTuneControl
    from relax.hot_tune.state import publish_json

    def unavailable(name):
        raise RayServeException("unavailable")

    monkeypatch.setattr(serve, "get_app_handle", unavailable)
    config = Namespace(
        hot_tune={"mode": "benchmark"},
        sft_updates={"directory": str(tmp_path), "parallel_topology": {"timeout": 60}},
    )
    configure_hot_tune(config)
    JobUpdateState(tmp_path).initialize()
    (tmp_path / "profiles").mkdir()
    publish_json(tmp_path / "profiles" / "capabilities.json", {"profilers": ["torch"], "world_size": 1})
    api = HotTuneControl.func_or_class.__mro__[1](config._hot_tune, [], None)
    auth = f"Bearer {load_or_create_token(tmp_path, 'benchmark')}"
    response = await api.profile(dict(profiler="torch", num_steps=1), auth)
    assert response["warning"]
    assert api.profile_status(response["id"], auth)["phase"] == "queued"


@pytest.mark.asyncio
async def test_role_reconfigure_waits_for_rollout_readiness_without_a_live_update_session(tmp_path):
    from relax.components.recovery import InferenceRecoveryState
    from relax.hot_tune.api import HotTuneControl

    config = Namespace(
        hot_tune={"mode": "benchmark", "directory": str(tmp_path), "maintenance_id": "test"},
        sglang_disable_radix_cache=False,
    )
    configure_hot_tune(config)
    state = InferenceRecoveryState.__ray_metadata__.modified_class(False)
    state.enable_maintenance(["rollout"], actor_config=config)
    state.rollout_ready(10)

    async def request(*args):
        return state.lifecycle_request(*args)

    handle = SimpleNamespace(lifecycle_request=SimpleNamespace(remote=request))
    api = HotTuneControl.func_or_class.__mro__[1](config._hot_tune, ["rollout"], handle)
    auth = f"Bearer {load_or_create_token(tmp_path, 'benchmark')}"
    candidate = {"sglang_disable_radix_cache": True}
    snapshot = await api.snapshot("rollout", auth)
    assert candidate.keys() <= set(snapshot["targets"]["role.reconfigure"]["fields"])
    body = dict(target="role.reconfigure", candidate=candidate, expected_revision=0)
    plan = await api.plan("rollout", body, auth, None)
    apply = dict(plan_id=plan["id"], expected_revision=0)
    update = await api.apply("rollout", apply, auth, "same-request")
    state.mark_stopped("rollout")
    assert state.control("rollout")["overrides"] == candidate
    state.resume(4)
    assert (await api.status("rollout", update["id"], auth))["phase"] == "starting"
    state.rollout_ready(10)
    assert await api.apply("rollout", apply, auth, "same-request") == update
    assert (await api.status("rollout", update["id"], auth))["phase"] == "applied"
    assert (await api.snapshot("rollout", auth))["settings"] == candidate
    rollback = await api.rollback("rollout", update["id"], {"expected_revision": 1}, auth, None)
    state.mark_stopped("rollout")
    assert not state.control("rollout")["overrides"]
    state.resume(5)
    state.rollout_ready(10)
    assert (await api.status("rollout", rollback["id"], auth))["phase"] == "rolled_back"


@pytest.mark.asyncio
async def test_mode_rejects_maintenance_before_draining(tmp_path):
    from relax.components.recovery import InferenceRecoveryState
    from relax.hot_tune.api import HotTuneControl

    mode = resolve_mode(Namespace(hot_tune={"mode": "runtime"}))
    state = InferenceRecoveryState.__ray_metadata__.modified_class(False, hot_tune_mode=mode)
    state.rollout_ready(0)
    config = Namespace(hot_tune={"mode": "runtime", "directory": str(tmp_path), "rollout": {}})
    configure_hot_tune(config)
    api = HotTuneControl.func_or_class.__mro__[1](config._hot_tune, ["rollout"], state)
    auth = f"Bearer {load_or_create_token(tmp_path, mode)}"
    body = dict(target="role.lifecycle", candidate={"action": "stop"}, expected_revision=0)
    with pytest.raises(HTTPException) as error:
        await api.plan("rollout", body, auth, None)
    assert error.value.detail["code"] == "RUNTIME_GUARANTEE_UNAVAILABLE"
    with pytest.raises(RuntimeError, match="RUNTIME_GUARANTEE_UNAVAILABLE"):
        state.rollout_control("stop")
    assert state.control("rollout")["phase"] == "running" and not state.paused


@pytest.mark.asyncio
async def test_mode_rejects_benchmark_requests_without_actor_control(tmp_path):
    from relax.hot_tune.api import HotTuneControl

    config = Namespace(hot_tune={"mode": "runtime", "directory": str(tmp_path), "rollout": {}})
    configure_hot_tune(config)
    api = HotTuneControl.func_or_class.__mro__[1](config._hot_tune, [], None)
    auth = f"Bearer {load_or_create_token(tmp_path, 'runtime')}"
    for role, target, candidate in (
        ("actor", "megatron.parallel_topology", {"cp": 2}),
        ("rollout", "role.reconfigure", {"sglang_disable_radix_cache": True}),
        ("actor", "megatron.fusions", {"bias_swiglu_fusion": True}),
        ("actor_fwd", "megatron.recompute", {"gdn": True}),
    ):
        body = dict(target=target, candidate=candidate, expected_revision=0)
        with pytest.raises(HTTPException) as error:
            await api.plan(role, body, auth, None)
        assert error.value.status_code == 409
        assert error.value.detail == {"code": "RUNTIME_GUARANTEE_UNAVAILABLE", "mode": "runtime"}
    with pytest.raises(HTTPException) as error:
        await api.profile({}, auth)
    assert error.value.status_code == 409 and error.value.detail["code"] == "RUNTIME_GUARANTEE_UNAVAILABLE"
    for request in (api.capture, lambda body, auth: api.register_operator("actor", body, auth)):
        with pytest.raises(HTTPException) as error:
            request({}, auth)
        assert error.value.status_code == 409 and error.value.detail["code"] == "RUNTIME_GUARANTEE_UNAVAILABLE"


@pytest.mark.asyncio
async def test_mode_only_resizes_dispatch_within_startup_limit(tmp_path):
    from relax.hot_tune.rollout.parallelism import RolloutParallelism
    from relax.hot_tune.rollout.session import RolloutUpdateSession

    args = Namespace(
        over_sampling_batch_size=8,
        hybrid=False,
        fully_async=True,
        train_backend="megatron",
        hot_tune={"mode": "runtime", "directory": str(tmp_path), "rollout": {}},
        sglang_server_concurrency=8,
        rollout_num_gpus_per_engine=1,
    )
    configure_hot_tune(args)
    group = SimpleNamespace(sglang_overrides={}, gpu_offset=0, num_gpus_per_engine=1, engines=[object()])
    server = SimpleNamespace(router_ip="localhost", router_port=1, engine_groups=[group], engines=group.engines)
    executor = RolloutParallelism(SimpleNamespace(args=args, server=server, training_weight_updating=True), [])
    gate = executor.dispatch
    session = RolloutUpdateSession(tmp_path, executor)
    control = UpdateControl(tmp_path, mode=args._hot_tune.mode, concurrency_limit=args._hot_tune.concurrency_limit)
    snapshot = control.snapshot(session.snapshot())
    assert snapshot["mode"] == "runtime" and set(snapshot["targets"]) == {"rollout.request_concurrency"}
    for target, candidate in [
        ("sglang.parallel_topology", {"tp": 2}),
        ("rollout.request_concurrency", {"request_concurrency": 9}),
    ]:
        with pytest.raises(HTTPException) as error:
            control.plan(dict(target=target, candidate=candidate, expected_revision=0), None)
        assert error.value.detail["code"] == "RUNTIME_GUARANTEE_UNAVAILABLE"
    assert not (tmp_path / "pending.json").exists()
    request = dict(target="rollout.request_concurrency", candidate={"request_concurrency": 4}, expected_revision=0)
    plan = control.plan(request, None)
    session.plan(plan["id"])
    applied = control.apply(dict(plan_id=plan["id"], expected_revision=0), None)
    await session.prepare()
    assert gate.capacity == 4
    assert not session.snapshot()["topology_update"]
    plan = control.plan(dict(request, expected_revision=1, candidate={"request_concurrency": 2}), None)
    session.plan(plan["id"])
    second = control.apply(dict(plan_id=plan["id"], expected_revision=1), None)
    await session.prepare()
    assert gate.capacity == 2
    control.rollback(second["id"], dict(expected_revision=2), None)
    await session.prepare()
    assert gate.capacity == 4
    control.rollback(applied["id"], dict(expected_revision=3), None)
    await session.prepare()
    assert gate.capacity == 8


def test_mode_rechecks_persisted_plan_on_apply(tmp_path):
    from relax.hot_tune.state import publish_json, request_file

    JobUpdateState(tmp_path).initialize()
    control = UpdateControl(tmp_path, mode="runtime", concurrency_limit=8)
    identifier = "a" * 32
    receipt = dict(phase="planned", active_revision=0, target="sglang.parallel_topology", candidate={"tp": 2})
    publish_json(request_file(tmp_path, identifier, "receipt"), receipt)
    with pytest.raises(HTTPException) as error:
        control.apply(dict(plan_id=identifier, expected_revision=0), None)
    assert error.value.detail["code"] == "RUNTIME_GUARANTEE_UNAVAILABLE"
    assert not (tmp_path / "pending.json").exists()


@pytest.mark.parametrize("mode", ["benchmark", "runtime"])
@pytest.mark.parametrize("flag", ["use_fault_tolerance", "use_health_check"])
def test_mode_rejects_automatic_recovery_before_controller_starts(tmp_path, mode, flag):
    from relax.core.controller import Controller

    config = Namespace(hot_tune={"mode": mode, "directory": str(tmp_path), "rollout": {}}, **{flag: True})
    with pytest.raises(ValueError, match="incompatible"):
        Controller(config)


def test_mode_maintenance_does_not_recover_failed_actor_fwd():
    from relax.components.recovery import InferenceRecoveryState

    state = InferenceRecoveryState.__ray_metadata__.modified_class(True, hot_tune_mode="benchmark")
    state.rollout_ready(0)
    state.report_error("actor_fwd", "worker exited")
    with pytest.raises(RuntimeError, match="Automatic recovery is disabled"):
        state.request_recovery("actor_fwd")
    assert state.attempts == 0


def test_mode_admits_only_one_scheduler_update_source(tmp_path):
    config = Namespace(
        custom_config_path=str(tmp_path / "job.yaml"),
        hot_tune={"mode": "runtime", "directory": "control", "rollout": {"target": "sglang.gdn_decode"}},
    )
    with pytest.raises(ValueError, match="RUNTIME_GUARANTEE_UNAVAILABLE"):
        configure_hot_tune(config)
    config.hot_tune["mode"] = "benchmark"
    config.hot_tune["rollout"]["running_capacity"] = 64
    with pytest.raises(ValueError, match="Choose one"):
        configure_hot_tune(config)
    del config.hot_tune["rollout"]["target"]
    configure_hot_tune(config)
    assert config._hot_tune.rollout == tmp_path / "control" / "rollout"
    assert config._hot_tune.scheduler_updates and config._hot_tune.running_capacity == 64
