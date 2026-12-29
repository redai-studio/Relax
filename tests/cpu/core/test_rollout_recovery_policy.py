# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from relax.core import controller as inference_recovery
from relax.core.registry import process_role
from relax.utils.env import Envs, known_env_names, validate_env


def configure_recovery(config):
    controller = object.__new__(inference_recovery.Controller)
    controller.config = config
    return controller._create_inference_recovery_state()


def role_config(*, hybrid=False):
    return SimpleNamespace(
        debug_rollout_only=False,
        debug_train_only=False,
        loss_type="policy_loss",
        advantage_estimator="grpo",
        fully_async=False,
        true_on_policy_mode=True,
        hybrid=hybrid,
        use_fault_tolerance=True,
        tq_config={"backend": {"storage_backend": "SimpleStorage"}},
        train_backend="megatron",
        kl_coef=0,
        use_kl_loss=False,
        colocate=hybrid,
        offload_train=False,
        offload_rollout=False,
        enable_weights_backuper=True,
        autoscaler_config=None,
        enable_affinity=True,
        rollout_function_path="relax.engine.rollout.sglang_rollout.generate_rollout",
    )


@pytest.fixture
def constructor(monkeypatch):
    constructor = Mock()
    monkeypatch.delenv("RELAX_INFERENCE_RECOVERY_MAX_ATTEMPTS", raising=False)
    monkeypatch.setattr(inference_recovery, "InferenceRecoveryState", constructor)
    return constructor


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(
    "fully_async,hybrid,colocate",
    [(True, False, False), (True, True, True), (False, True, True), (False, False, True)],
)
def test_fault_tolerance_selects_component_recovery_without_changing_roles(
    constructor, enabled, fully_async, hybrid, colocate
):
    config = role_config(hybrid=hybrid)
    config.use_fault_tolerance = enabled
    config.fully_async, config.colocate = fully_async, colocate
    config.true_on_policy_mode = False
    if colocate and not hybrid:
        config.offload_train = config.offload_rollout = True
    roles_before = list(process_role(config))

    state = configure_recovery(config)

    assert config.use_fault_tolerance is enabled
    assert config.inference_recovery is enabled
    assert state is config.inference_recovery_state
    if enabled:
        assert state is constructor.options.return_value.remote.return_value
        constructor.options.return_value.remote.assert_called_once_with(
            fully_async and not hybrid, max_attempts=3, hot_tune_mode=None
        )
    else:
        assert state is None
        constructor.options.assert_not_called()
    assert list(process_role(config)) == roles_before


@pytest.mark.parametrize(
    "mode,backend,expected",
    [("required", "MooncakeStore", False), ("auto", "MooncakeStore", False), ("auto", "SimpleStorage", True)],
)
def test_controller_selects_recovery_after_tq_initialization(monkeypatch, constructor, mode, backend, expected):
    config = role_config()
    config.fully_async = True
    config.tq_rdma_mode = mode
    config.inference_recovery_state = object()
    config.inference_recovery = True
    config.use_agentic_rollout = False
    monkeypatch.setattr(inference_recovery, "require_control_plane_resource", Mock())
    monkeypatch.setattr(inference_recovery, "HealthManager", Mock())
    monkeypatch.setattr(inference_recovery, "create_dcs_deployment", Mock(return_value=(None, None)))
    controller_type = inference_recovery.Controller

    def clean_stale_caches(controller):
        assert controller.config.inference_recovery_state is None
        assert controller.config.inference_recovery is False

    def initialize_tq(controller):
        controller.config.tq_config = {"backend": {"storage_backend": backend}}

    def deploy(controller):
        assert controller.config.use_fault_tolerance
        assert controller.config.inference_recovery is expected
        assert (controller._inference_recovery is not None) is expected

    monkeypatch.setattr(controller_type, "_remove_stale_model_caches_before_startup", clean_stale_caches)
    monkeypatch.setattr(controller_type, "_initialize_data_system", initialize_tq)
    monkeypatch.setattr(controller_type, "register_all_serve", deploy)
    controller_type(config)


def test_true_on_policy_recovery_does_not_add_forward_receiver(constructor):
    config = role_config()
    config.fully_async = True

    assert configure_recovery(config) is constructor.options.return_value.remote.return_value
    constructor.options.return_value.remote.assert_called_once_with(False, max_attempts=3, hot_tune_mode=None)


@pytest.mark.parametrize("loss_type", ["sft", "dpo", "rm"])
def test_offline_training_does_not_create_inference_recovery_state(constructor, loss_type):
    config = role_config()
    config.fully_async = True
    config.loss_type = loss_type

    assert configure_recovery(config) is None
    assert config.inference_recovery is False
    assert config.inference_recovery_state is None
    assert config.use_fault_tolerance is True
    constructor.options.assert_not_called()


@pytest.mark.parametrize("budget,expected", [("", 3), (" ", 3), ("0", 0), ("1", 1), ("5", 5)])
def test_recovery_budget_env_is_passed_to_state(monkeypatch, constructor, budget, expected):
    monkeypatch.setenv("RELAX_INFERENCE_RECOVERY_MAX_ATTEMPTS", budget)
    config = role_config(hybrid=True)

    configure_recovery(config)

    constructor.options.return_value.remote.assert_called_once_with(False, max_attempts=expected, hot_tune_mode=None)


@pytest.mark.parametrize("budget", ["-1", "1.5", "bad"])
def test_invalid_recovery_budget_fails_before_creating_state(monkeypatch, constructor, budget):
    monkeypatch.setenv("RELAX_INFERENCE_RECOVERY_MAX_ATTEMPTS", budget)
    config = role_config(hybrid=True)

    with pytest.raises(ValueError, match="RELAX_INFERENCE_RECOVERY_MAX_ATTEMPTS"):
        configure_recovery(config)

    constructor.options.assert_not_called()


@pytest.mark.parametrize(
    "name,default,raw,expected",
    [
        ("RELAX_INFERENCE_RECOVERY_MAX_ATTEMPTS", 3, "5", 5),
        ("RELAX_INFERENCE_RECOVERY_DRAIN_TIMEOUT", 180.0, "2.5", 2.5),
    ],
)
def test_recovery_env_registered_with_typed_defaults(monkeypatch, name, default, raw, expected):
    assert name in known_env_names()
    monkeypatch.delenv(name, raising=False)
    assert getattr(Envs, name) == default
    monkeypatch.setenv(name, " ")
    assert getattr(Envs, name) == default
    monkeypatch.setenv(name, raw)
    assert getattr(Envs, name) == expected


def test_startup_validation_rejects_invalid_budget_even_when_recovery_disabled():
    with pytest.raises(ValueError, match="RELAX_INFERENCE_RECOVERY_MAX_ATTEMPTS"):
        validate_env({"RELAX_INFERENCE_RECOVERY_MAX_ATTEMPTS": "bad"})


@pytest.mark.parametrize("enabled", [None, False])
def test_disabled_fault_tolerance_ignores_budget_env(monkeypatch, constructor, enabled):
    monkeypatch.setenv("RELAX_INFERENCE_RECOVERY_MAX_ATTEMPTS", "bad")
    config = role_config(hybrid=True)
    if enabled is None:
        del config.use_fault_tolerance
    else:
        config.use_fault_tolerance = enabled

    assert configure_recovery(config) is None
    constructor.options.assert_not_called()


@pytest.mark.parametrize("offload", ["offload_train", "offload_rollout"])
def test_hybrid_offload_keeps_engine_recovery(constructor, offload):
    config = role_config(hybrid=True)
    config.fully_async = True
    setattr(config, offload, True)

    assert configure_recovery(config) is None
    constructor.options.assert_not_called()
    assert config.use_fault_tolerance is True
    assert config.inference_recovery is False
    assert config.inference_recovery_state is None


@pytest.mark.parametrize(
    "conflict,value",
    [("fully_async", False), ("train_backend", "fsdp"), ("rollout_external", True), ("use_routing_replay", True)],
)
def test_unsupported_component_recovery_keeps_engine_recovery(constructor, conflict, value):
    config = role_config()
    config.fully_async = True
    setattr(config, conflict, value)

    assert configure_recovery(config) is None
    assert config.use_fault_tolerance is True
    assert config.inference_recovery is False
    assert config.inference_recovery_state is None
    constructor.options.assert_not_called()


@pytest.mark.parametrize("mode,expected_local", [("colocate", False), ("hybrid", False), ("fully_async", True)])
def test_keep_old_actor_recovery_policy(constructor, mode, expected_local):
    config = role_config(hybrid=mode == "hybrid")
    config.keep_old_actor = True
    config.true_on_policy_mode = False
    config.fully_async = mode != "colocate"
    config.colocate = mode != "fully_async"
    config.offload_train = config.offload_rollout = mode == "colocate"

    configure_recovery(config)

    assert config.use_fault_tolerance
    assert config.inference_recovery is expected_local


@pytest.mark.parametrize("references,expected_local", [("1", False), ("0", True)])
def test_colocate_routing_replay_recovery_policy(monkeypatch, constructor, references, expected_local):
    monkeypatch.setenv("RELAX_REPLAY_REFERENCES", references)
    config = role_config()
    config.colocate = config.offload_train = config.offload_rollout = True
    config.use_routing_replay = config.use_rollout_routing_replay = True

    configure_recovery(config)

    assert config.use_fault_tolerance
    assert config.inference_recovery is expected_local


def test_colocate_without_offload_or_backup_keeps_engine_recovery(constructor):
    config = role_config()
    config.colocate, config.enable_weights_backuper = True, False

    assert configure_recovery(config) is None
    assert config.use_fault_tolerance is True
    assert config.inference_recovery is False
    constructor.options.assert_not_called()


def test_rollout_maintenance_rejects_unsupported_jobs(tmp_path, constructor):
    config = role_config(hybrid=True)
    config.hot_tune = {"mode": "benchmark", "directory": str(tmp_path), "maintenance_id": "manual"}
    with pytest.raises(ValueError, match="--use-fault-tolerance"):
        inference_recovery.configure_hot_tune(config)
    config.use_fault_tolerance = False
    config.offload_train = True
    inference_recovery.configure_hot_tune(config)
    with pytest.raises(ValueError, match="eligible SimpleStorage"):
        configure_recovery(config)
    constructor.options.assert_not_called()


def test_hybrid_combines_rollout_updates_with_job_level_maintenance(constructor, tmp_path):
    config = role_config(hybrid=True)
    config.use_fault_tolerance = False
    config.hot_tune = {"mode": "benchmark", "directory": str(tmp_path), "rollout": {}, "maintenance_id": "manual"}
    inference_recovery.configure_hot_tune(config)
    assert configure_recovery(config) is not None
    assert config._hot_tune.rollout != config._hot_tune.directory
    assert constructor.options.return_value.remote.call_args.kwargs["max_attempts"] == 0
    assert not inference_recovery.inference_recovery_enabled(config)
