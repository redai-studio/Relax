# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import importlib.util
import sys
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

from relax.utils import utils as runtime_module


@pytest.mark.parametrize("rollout_args", [{}, {"rollout_batch_size": None, "n_samples_per_prompt": 8}])
def test_post_process_env_standalone_propagates_common_settings(monkeypatch, rollout_args):
    repo_dir = str(Path(__file__).resolve().parents[3])
    monkeypatch.setenv("PYTHONPATH", "/driver:/shared")
    monkeypatch.setenv("RELAX_EXTRA_MODULES", "test_extension")
    monkeypatch.setenv("RELAX_PROPAGATE_ENV_VARS", "DSPARK_TEST_VALUE,DSPARK_MISSING_VALUE")
    monkeypatch.setenv("DSPARK_TEST_VALUE", "driver")
    monkeypatch.setenv("RAY_DEBUG", "1")
    env = {"env_vars": {"PYTHONPATH": "/shared:/config", "DSPARK_TEST_VALUE": "config"}}

    result = runtime_module.post_process_env(Namespace(resource={"draft": [1, 8]}, **rollout_args), env)

    assert result is env
    variables = result["env_vars"]
    assert variables["PYTHONPATH"] == f"{repo_dir}:/driver:/shared:/config"
    assert variables["RELAX_EXTRA_MODULES"] == "test_extension"
    assert variables["DSPARK_TEST_VALUE"] == "config"
    assert "DSPARK_MISSING_VALUE" not in variables
    assert variables["RAY_DEBUG"] == variables["RAY_DEBUG_POST_MORTEM"] == "1"
    assert "TQ_PRE_ALLOC_SAMPLE_NUM" not in variables
    assert "TQ_ZERO_COPY_SERIALIZATION" not in variables
    assert "SLIME_HOST_IP" not in variables


@pytest.mark.parametrize(
    ("fully_async", "dynamic", "partial", "expected"),
    [(False, False, False, "32"), (False, False, True, "48"), (True, True, True, "32")],
)
@pytest.mark.parametrize("resource", [{"actor": [1, 8]}, {"actor": [1, 8], "draft": [1, 8]}])
def test_post_process_env_training_preserves_queue_capacity(
    monkeypatch, fully_async, dynamic, partial, expected, resource
):
    monkeypatch.setenv("MASTER_ADDR", "192.0.2.1")
    args = Namespace(
        fully_async=fully_async,
        use_dynamic_batch_size=dynamic,
        partial_rollout=partial,
        use_dynamic_global_batch_size=partial,
        rollout_batch_size=4,
        over_sampling_batch_size=6,
        n_samples_per_prompt=8,
        resource=resource,
    )

    variables = runtime_module.post_process_env(args, {})["env_vars"]

    assert variables["TQ_PRE_ALLOC_SAMPLE_NUM"] == expected
    assert variables["TQ_ZERO_COPY_SERIALIZATION"] == "true"
    assert variables["SLIME_HOST_IP"] == "192.0.2.1"


def test_post_process_env_standalone_validates_environment():
    with pytest.raises(ValueError):
        runtime_module.post_process_env(
            Namespace(resource={"draft": [1, 8]}), {"env_vars": {"RELAX_TGD_PROFILE": "invalid-boolean"}}
        )


@pytest.mark.parametrize("standalone", [False, True])
@pytest.mark.parametrize("ray_initialized", [False, True])
def test_train_uses_common_environment(monkeypatch, standalone, ray_initialized):
    monkeypatch.delenv("RELAX_KERNEL_CACHE_DIR", raising=False)
    ray = ModuleType("ray")
    monkeypatch.setitem(sys.modules, "ray", ray)
    ray.is_initialized = lambda: ray_initialized
    ray.init = Mock()
    ray.serve = Namespace(start=Mock())
    monkeypatch.setitem(sys.modules, "relax.utils.utils", runtime_module)
    tracking = ModuleType("relax.utils.tracking_utils")
    tracking.init_tracking = Mock()
    monkeypatch.setitem(sys.modules, tracking.__name__, tracking)
    affinity = ModuleType("relax.core.node_group_affinity")
    affinity.maybe_pin_baseline_to_stable = Mock()
    monkeypatch.setitem(sys.modules, affinity.__name__, affinity)
    controller = ModuleType("relax.core.controller")
    instances = []

    class Controller:
        def __init__(self, args, runtime_env):
            instances.append((args, runtime_env, self))
            self.training_loop = Mock()

    controller.Controller = Controller
    monkeypatch.setitem(sys.modules, controller.__name__, controller)
    arguments = ModuleType("relax.utils.arguments")
    arguments.parse_args = Mock(side_effect=AssertionError("main receives already parsed args"))
    monkeypatch.setitem(sys.modules, arguments.__name__, arguments)
    monkeypatch.setenv("RELAX_TELEMETRY_HOOK", "")
    source = Path(__file__).resolve().parents[3] / "relax/entrypoints/train.py"
    spec = importlib.util.spec_from_file_location("train_under_test", source)
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    monkeypatch.setattr(train.signal, "signal", Mock())
    monkeypatch.setattr(train.atexit, "register", Mock())
    monkeypatch.setattr(train, "_graceful_shutdown", Mock())
    args = (
        Namespace(resource={"draft": [1, 8]})
        if standalone
        else Namespace(
            resource={"actor": [1, 8], "draft": [1, 8]},
            rollout_batch_size=4,
            n_samples_per_prompt=8,
            partial_rollout=False,
        )
    )

    args.fault_events_enabled = False
    args.fully_async = False
    monkeypatch.setattr(train, "configure_training_replay", Mock())
    train.main(args)
    assert train.configure_training_replay.called is not standalone

    assert len(instances) == 1
    passed_args, runtime_env, ctrl = instances[0]
    assert passed_args is args
    variables = runtime_env["env_vars"]
    assert str(source.parents[2]) in variables["PYTHONPATH"].split(":")
    assert ("TQ_PRE_ALLOC_SAMPLE_NUM" in variables) is not standalone
    if ray_initialized:
        ray.init.assert_not_called()
    else:
        ray.init.assert_called_once_with(runtime_env=runtime_env)
        ray.serve.start.assert_called_once()
    assert tracking.init_tracking.called is not standalone
    assert affinity.maybe_pin_baseline_to_stable.called is not standalone
    ctrl.training_loop.assert_called_once_with()
    train._graceful_shutdown.assert_called_once_with(exit_code=0)
