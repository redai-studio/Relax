# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import importlib.util
import sys
import threading
from argparse import Namespace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest


@pytest.fixture
def controller_modules(monkeypatch):
    # Keep the real registry and Controller, replacing external services and
    # GPU components at their import boundaries.
    def stub(name, **attrs):
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    for name, cls in (
        ("actor", "Actor"),
        ("actor_fwd", "ActorFwd"),
        ("advantages", "Advantages"),
        ("critic", "Critic"),
        ("draft", "Draft"),
        ("rollout", "Rollout"),
        ("sft", "SFT"),
    ):
        stub(f"relax.components.{name}", **{cls: type(cls, (), {})})
    stub("ray", serve=Mock(), remote=Mock(), cluster_resources=lambda: {"GPU": 8})
    stub("ray.util.placement_group", remove_placement_group=Mock())
    stub(
        "ray.util.scheduling_strategies",
        NodeAffinitySchedulingStrategy=Mock(),
        PlacementGroupSchedulingStrategy=Mock(),
    )
    stub("transfer_queue", GRPOGroupNSampler=Mock(), SeqlenBalancedSampler=Mock(), StreamingTokenBudgetSampler=Mock())
    stub("omegaconf", OmegaConf=Mock())
    stub(
        "relax.agentic.session.service",
        deploy_agentic_chat_api_services=Mock(),
        shutdown_agentic_chat_api_services=Mock(),
    )
    stub(
        "relax.core.node_group_affinity",
        require_control_plane_resource=Mock(),
        with_control_plane_affinity=Mock(side_effect=lambda config, options=None: dict(options or {})),
    )
    stub("relax.core.service", Service=Mock(), create_placement_group=Mock())
    stub("relax.distributed.checkpoint_service.coordinator.service", create_dcs_deployment=Mock())
    stub("relax.distributed.coordination", PeerStepBarrier=Mock(), RolloutOffloadBarrier=Mock())
    device = stub("relax.utils.device", get_ray_accelerator_name=lambda: "GPU")
    from relax import utils

    monkeypatch.setattr(utils, "device", device, raising=False)
    monkeypatch.setattr(utils, "report_train_start", Mock())
    stub("relax.utils.async_utils", run=asyncio.run, shutdown_async_loop=Mock())
    stub("relax.utils.data.identity_window_sampler", IdentityWindowSampler=Mock())
    stub("relax.utils.health_system", HealthManager=Mock())
    stub("relax.utils.misc", load_function=Mock())
    stub(
        "relax.utils.opd.opd_utils",
        maybe_start_managed_opd_teacher=Mock(return_value=(None, None)),
        set_managed_opd_teacher_on_actor_service=AsyncMock(),
        shutdown_managed_opd_teacher=Mock(),
    )
    stub("relax.utils.training.ppo_utils", validate_ppo_config=Mock())
    stub("relax.utils.utils", compute_dp_size=Mock(), recovery_load_path=Mock())
    root = Path(__file__).resolve().parents[3]

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, root / path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    bootstrap = load("relax.engine.sft.bootstrap", "relax/engine/sft/bootstrap.py")
    for name in ("resolve_sft_num_rollout", "validate_sft_resource"):
        monkeypatch.setattr(bootstrap, name, Mock(wraps=getattr(bootstrap, name)))

    registry = load("relax.core.registry", "relax/core/registry.py")
    controller = load("relax.core.controller", "relax/core/controller.py")
    return registry, controller


@pytest.mark.parametrize(
    ("resource", "loss_type", "expected_algo", "expected_roles"),
    [
        ({"draft": [1, 8]}, "policy_loss", "draft", {"draft"}),
        ({"actor": [1, 8], "draft": [1, 8]}, "policy_loss", "grpo", {"actor", "critic", "rollout"}),
        ({"actor": [1, 8], "sft": [1, 0]}, "sft", "sft", {"actor", "sft"}),
    ],
)
def test_registry_selects_roles_from_resources(controller_modules, resource, loss_type, expected_algo, expected_roles):
    registry, module = controller_modules
    config = Namespace(
        resource=resource,
        loss_type=loss_type,
        advantage_estimator="grpo",
        debug_train_only=False,
        debug_rollout_only=False,
        hybrid=False,
        fully_async=False,
    )
    assert module.resolve_sft_algo_key(config) == expected_algo
    assert set(registry.process_role(config)) == expected_roles
    if expected_algo == "draft":
        assert set(registry.ALGOS[expected_algo]) == {"draft"}


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("loss_type", ["policy_loss", "sft"])
def test_controller_draft_only_skips_rl_services_and_awaits_backend(controller_modules, monkeypatch, fail, loss_type):
    _, module = controller_modules
    config = Namespace(
        resource={"draft": [1, 8]},
        loss_type=loss_type,
        advantage_estimator="grpo",
        fully_async=False,
        hybrid=False,
        colocate=False,
        enable_affinity=True,
        debug_train_only=False,
        debug_rollout_only=False,
        use_metrics_service=True,
        use_agentic_rollout=True,
        autoscaler_config="unused.yaml",
    )
    for method in ("_initialize_data_system", "_deploy_metrics_service", "_deploy_autoscaler_service"):
        monkeypatch.setattr(module.Controller, method, Mock(side_effect=AssertionError(f"unexpected {method}")))
    completed = []

    async def run_draft():
        await asyncio.sleep(0)
        if fail:
            raise RuntimeError("draft training failed")
        completed.append(True)

    service = SimpleNamespace(role="draft", deploy=Mock(), run=run_draft)
    module.Service.return_value = service
    ctrl = module.Controller(config, {"env_vars": {}})

    assert ctrl.dcs is None
    assert ctrl.config.coordinator_url is None
    assert ctrl._teacher_manager is None
    assert ctrl._autoscaler_config is None
    assert ctrl.serve_dict == {"draft": service}
    module.Service.assert_called_once()
    assert module.Service.call_args.kwargs["defer_deploy"] is True
    service.deploy.assert_called_once_with()
    for operation in (
        module.resolve_sft_num_rollout,
        module.create_dcs_deployment,
        module.deploy_agentic_chat_api_services,
        module.validate_ppo_config,
        module.maybe_start_managed_opd_teacher,
        module.validate_sft_resource,
    ):
        operation.assert_not_called()
    if fail:
        with pytest.raises(RuntimeError, match="draft training failed"):
            ctrl.training_loop()
    else:
        ctrl.training_loop()
        assert completed == [True]
    module.set_managed_opd_teacher_on_actor_service.assert_not_called()
    assert ctrl._pending_task_refs == []


@pytest.mark.parametrize(
    ("resource", "loss_type", "missing_sft"),
    [
        ({"actor": [1, 8]}, "policy_loss", False),
        ({"actor": [1, 4], "draft": [1, 4]}, "policy_loss", False),
        ({"actor": [1, 8], "sft": [1, 0]}, "sft", False),
        ({"actor": [1, 8]}, "sft", True),
    ],
)
def test_controller_training_preserves_bootstrap_and_autoscaler(
    controller_modules, monkeypatch, resource, loss_type, missing_sft
):
    _, module = controller_modules
    config = Namespace(
        resource=resource,
        loss_type=loss_type,
        advantage_estimator="grpo",
        fully_async=False,
        hybrid=False,
        colocate=False,
        debug_train_only=loss_type != "sft",
        debug_rollout_only=False,
        use_metrics_service=False,
        use_agentic_rollout=False,
        autoscaler_config="autoscaler.yaml",
        draft_backend_factory_path="backend.create" if "draft" in resource else None,
        custom_dataset_class_path="dataset.create",
        num_rollout=1,
        num_epoch=None,
    )
    data_system = Mock()
    deploy_autoscaler = Mock()
    monkeypatch.setattr(module.Controller, "_initialize_data_system", data_system)
    monkeypatch.setattr(module.Controller, "_deploy_autoscaler_service", deploy_autoscaler)
    module.create_dcs_deployment.return_value = (object(), "coordinator")
    module.Service.side_effect = lambda cls, **kwargs: SimpleNamespace(role=kwargs["role"], deploy=Mock())
    autoscaler = ModuleType("relax.utils.autoscaler.config")
    autoscaler.AutoscalerConfig = SimpleNamespace(from_yaml=Mock())
    monkeypatch.setitem(sys.modules, autoscaler.__name__, autoscaler)
    serve_url = Mock(return_value="rollout-url")
    monkeypatch.setattr(sys.modules["relax.utils.utils"], "get_serve_url", serve_url, raising=False)
    runtime_env = {"env_vars": {}}

    if missing_sft:
        with pytest.raises(ValueError, match="missing required role 'sft'"):
            module.Controller(config, runtime_env)
        module.Service.assert_not_called()
        deploy_autoscaler.assert_not_called()
    else:
        ctrl = module.Controller(config, runtime_env)
        assert set(ctrl.serve_dict) == set(resource)
        for service in ctrl.serve_dict.values():
            service.deploy.assert_called_once_with()
        serve_url.assert_called_once_with("/rollout")
        autoscaler.AutoscalerConfig.from_yaml.assert_called_once_with("autoscaler.yaml", "rollout-url")
        assert ctrl._autoscaler_config is autoscaler.AutoscalerConfig.from_yaml.return_value
        deploy_autoscaler.assert_called_once_with()

    data_system.assert_called_once_with()
    module.resolve_sft_num_rollout.assert_called_once_with(config)
    module.validate_sft_resource.assert_called_once_with(config)
    module.maybe_start_managed_opd_teacher.assert_called_once_with(config, runtime_env=runtime_env)
    module.with_control_plane_affinity.assert_called_once_with(config, {"num_cpus": 1})
    module.create_dcs_deployment.assert_called_once_with(ray_actor_options={"num_cpus": 1})


@pytest.mark.parametrize("fully_async", [False, True])
def test_controller_training_wires_services_before_running(controller_modules, fully_async):
    _, module = controller_modules
    actor = SimpleNamespace(
        role="actor",
        run=AsyncMock(),
        set_genrm_manager=AsyncMock(),
        set_rollout_manager=AsyncMock(),
        set_barriers=AsyncMock(),
        update_weights_fully_async=AsyncMock(),
        get_step=AsyncMock(return_value=7),
        set_step=AsyncMock(),
    )
    rollout_manager = object()
    rollout = SimpleNamespace(
        role="rollout",
        run=AsyncMock(),
        get_rollout_manager=AsyncMock(return_value=rollout_manager),
        set_step=AsyncMock(),
    )
    managers = [object(), object()]
    genrm = SimpleNamespace(
        role="genrm", run=AsyncMock(), get_genrm_manager=AsyncMock(side_effect=managers), set_step=AsyncMock()
    )
    ctrl = module.Controller.__new__(module.Controller)
    ctrl.config = Namespace(
        resource={"actor": [1, 8], "rollout": [1, 8], "genrm": [1, 8]},
        fully_async=fully_async,
        hybrid=False,
        debug_train_only=False,
        debug_rollout_only=False,
        disable_eval_async_judge=True,
        _genrm_instances_resolved={"first": {}, "second": {}},
    )
    ctrl.serve_dict = {"actor": actor, "rollout": rollout, "genrm": genrm}
    ctrl._teacher_manager = None
    ctrl._pending_task_refs = []
    ctrl._pending_task_refs_lock = threading.Lock()
    ctrl._training_wait_done = threading.Event()
    ctrl._fault_events = ctrl._fault_recovery = None
    ctrl._restart_lock = threading.RLock()
    ctrl._terminal_eval_error = ctrl._inference_recovery = None
    ctrl._restarting = False
    ctrl._metrics_service_enabled = False

    async def run_actor():
        actor.set_rollout_manager.assert_awaited_once_with(rollout_manager)
        for service in ctrl.serve_dict.values():
            service.set_step.assert_awaited_once_with(7)
        if fully_async:
            actor.update_weights_fully_async.assert_awaited_once_with(rollout_only=True, recovery_token=None)
            actor.set_genrm_manager.assert_not_awaited()
            actor.set_barriers.assert_not_awaited()
        else:
            actor.set_genrm_manager.assert_awaited_once_with(managers)
            assert [call.args for call in genrm.get_genrm_manager.await_args_list] == [("first",), ("second",)]
            actor.set_barriers.assert_awaited_once_with(rollout=module.RolloutOffloadBarrier.return_value)
            actor.update_weights_fully_async.assert_not_awaited()

    actor.run.side_effect = run_actor
    ctrl.training_loop()

    for service in ctrl.serve_dict.values():
        service.run.assert_awaited_once_with()
    module.set_managed_opd_teacher_on_actor_service.assert_awaited_once_with(actor, None, ctrl.config)
    assert ctrl._pending_task_refs == []
