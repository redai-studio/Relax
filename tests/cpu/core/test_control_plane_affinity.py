# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import sys
from argparse import Namespace
from types import ModuleType
from unittest.mock import MagicMock

import pytest
import transfer_queue

from relax.distributed.ray import placement_group as placement_group_module
from relax.utils import health_system
from tests.cpu.core.controller_test_utils import load_controller_with_stubbed_dependencies


def _elastic_args(tmp_path, **kwargs):
    config_path = tmp_path / "autoscaler.yaml"
    config_path.write_text("enabled: true\n")
    values = {"autoscaler_config": str(config_path), "enable_affinity": True, "train_backend": "megatron"}
    values.update(kwargs)
    return Namespace(**values)


class _FakeActorClass:
    options_seen = None

    @classmethod
    def options(cls, **options):
        cls.options_seen = options
        return cls

    @classmethod
    def remote(cls, *args, **kwargs):
        return MagicMock()


@pytest.mark.parametrize(
    ("autoscaler_enabled", "expected_resource"),
    [(True, "stable_cpu"), (False, None)],
)
def test_transfer_queue_required_node_resource(
    monkeypatch,
    tmp_path,
    autoscaler_enabled,
    expected_resource,
):
    controller_module = load_controller_with_stubbed_dependencies("_test_tq_control_plane_affinity_controller")

    config = _elastic_args(
        tmp_path,
        fully_async=False,
        use_dynamic_batch_size=False,
        balance_data=False,
        polling_mode=False,
        num_data_storage_units=2,
    )
    if not autoscaler_enabled:
        config.autoscaler_config = None
    captured = {}
    monkeypatch.setattr(controller_module, "resolve_sft_algo_key", lambda _: "dapo")
    monkeypatch.setattr(controller_module, "compute_dp_size", lambda _: 1)
    monkeypatch.setattr(controller_module, "IdentityWindowSampler", lambda **_: object())
    monkeypatch.setattr(controller_module, "reap_unusable_tq_controller", lambda: None)

    def init_transfer_queue(conf):
        captured["conf"] = conf
        return conf

    monkeypatch.setattr(controller_module.tq, "init", init_transfer_queue)
    controller = object.__new__(controller_module.Controller)
    controller.config = config

    controller._initialize_data_system()

    assert captured["conf"].controller.required_node_resource == expected_resource
    assert captured["conf"].backend.SimpleStorage.required_node_resource == expected_resource


def test_health_status_requests_stable_cpu(monkeypatch, tmp_path):
    fake = type("FakeHealthStatus", (_FakeActorClass,), {})
    monkeypatch.setattr(health_system, "HealthStatus", fake)

    health_system.HealthManager(config=_elastic_args(tmp_path))

    assert fake.options_seen == {"resources": {"stable_cpu": 1}}


def test_dcs_preserves_base_options_and_stable_cpu(monkeypatch):
    from relax.distributed.checkpoint_service.coordinator import service as dcs_service

    fake = type("FakeDCS", (_FakeActorClass,), {"bind": classmethod(lambda cls, **kwargs: "deployment")})
    monkeypatch.setattr(dcs_service, "DCSCoordinator", fake)
    monkeypatch.setattr(dcs_service.serve, "run", lambda *args, **kwargs: MagicMock())

    dcs_service.create_dcs_deployment(
        ray_actor_options={"num_cpus": 1, "resources": {"stable_cpu": 1}},
    )

    assert fake.options_seen == {"ray_actor_options": {"num_cpus": 1, "resources": {"stable_cpu": 1}}}


def test_rollout_data_source_requests_stable_cpu(monkeypatch, tmp_path):
    if not hasattr(transfer_queue, "StreamingTokenBudgetSampler"):
        pytest.skip("controller requires a TransferQueue build with StreamingTokenBudgetSampler")

    controller_module = load_controller_with_stubbed_dependencies("_test_control_plane_affinity_controller")

    captured = {}

    class FakeRemoteClass:
        def options(self, **options):
            captured["options"] = options
            return self

        def remote(self, config):
            captured["config"] = config
            return "data-source"

    monkeypatch.setattr(controller_module.ray, "remote", lambda **kwargs: lambda cls: FakeRemoteClass())
    args = _elastic_args(tmp_path)

    assert controller_module.create_data_source_actor(args, object) == "data-source"
    assert captured["options"] == {"resources": {"stable_cpu": 1}}
    assert captured["config"] is args


@pytest.mark.parametrize("loss_type,logical_cpus", [("sft", 0), ("sft", 8), ("dpo", 8), ("rm", 8)])
def test_rollout_manager_keeps_node_affinity_and_requests_matching_marker(
    monkeypatch, tmp_path, loss_type, logical_cpus
):
    captured = {}
    node_id = "a" * 56
    rollout_module = ModuleType("relax.distributed.ray.rollout")

    class FakeRolloutManager(_FakeActorClass):
        @classmethod
        def options(cls, **options):
            captured["options"] = options
            return cls

    rollout_module.RolloutManager = FakeRolloutManager
    monkeypatch.setitem(sys.modules, "relax.distributed.ray.rollout", rollout_module)
    monkeypatch.setattr(placement_group_module, "_get_head_node_id", lambda: node_id)
    monkeypatch.setattr(
        placement_group_module.ray,
        "nodes",
        lambda: [
            {
                "NodeID": node_id,
                "Alive": True,
                "Resources": {"stable_cpu": 8, **({"CPU": logical_cpus} if logical_cpus else {})},
            }
        ],
    )
    args = _elastic_args(
        tmp_path,
        loss_type=loss_type,
        num_rollout_per_epoch=1,
        check_weight_update_equal=False,
        offload_rollout=False,
    )

    placement_group_module.create_rollout_manager(args, "pg", runtime_env={"env_vars": {"A": "B"}})

    assert captured["options"]["resources"] == {"stable_cpu": 1}
    assert captured["options"]["num_cpus"] == min(1, logical_cpus)
    assert captured["options"]["runtime_env"] == {"env_vars": {"A": "B"}}
    assert captured["options"]["scheduling_strategy"].node_id == node_id


def test_genrm_manager_requests_stable_cpu(monkeypatch, tmp_path):
    captured = {}
    genrm_module = ModuleType("relax.distributed.ray.genrm")

    class FakeGenRMManager(_FakeActorClass):
        @classmethod
        def options(cls, **options):
            captured["options"] = options
            return cls

    genrm_module.GenRMManager = FakeGenRMManager
    monkeypatch.setitem(sys.modules, "relax.distributed.ray.genrm", genrm_module)
    args = _elastic_args(tmp_path, offload_rollout=False)

    placement_group_module.create_genrm_manager(args, "pg", runtime_env={"env_vars": {"A": "B"}})

    assert captured["options"] == {
        "name": "relax_genrm_manager",
        "num_cpus": 1,
        "num_gpus": 0,
        "runtime_env": {"env_vars": {"A": "B"}},
        "resources": {"stable_cpu": 1},
    }


@pytest.mark.parametrize(
    "num_epoch, num_rollout, expected", [(3, 100, 21), (3, 10, 10), (3, None, 21), (None, 10, 10)]
)
def test_rollout_manager_records_startup_after_resolving_epoch_cap(
    monkeypatch, tmp_path, num_epoch, num_rollout, expected
):
    from relax.utils.agentic_obs import startup

    monkeypatch.setattr(startup, "submit_background", lambda function, *args, **kwargs: function(*args))
    rollout_module = ModuleType("relax.distributed.ray.rollout")
    rollout_module.RolloutManager = type("FakeRolloutManager", (_FakeActorClass,), {})
    monkeypatch.setitem(sys.modules, "relax.distributed.ray.rollout", rollout_module)
    monkeypatch.setattr(placement_group_module, "_get_head_node_id", lambda: "a" * 56)
    monkeypatch.setattr(
        placement_group_module.ray,
        "nodes",
        lambda: [{"NodeID": "a" * 56, "Alive": True, "Resources": {"CPU": 1}}],
    )
    monkeypatch.setattr(placement_group_module.ray, "get", lambda ref: 7)
    args = Namespace(
        num_epoch=num_epoch,
        num_rollout=num_rollout,
        check_weight_update_equal=False,
        offload_rollout=False,
        dump_agentic_obs=str(tmp_path),
        agentic_obs_run_id="run-1",
        dump_agentic_obs_media=False,
        rollout_batch_size=16,
        n_samples_per_prompt=4,
        global_batch_size=32,
        start_rollout_id=0,
        reward_key=None,
        autoscaler_config=None,
        enable_affinity=True,
        advantage_estimator="grpo",
        train_backend="megatron",
    )

    placement_group_module.create_rollout_manager(args, "pg")

    path = tmp_path / "run-1/stages/startup.jsonl"
    start, completed = [json.loads(line) for line in path.read_text().splitlines()]
    assert start["status"] == "start"
    plan = completed["run_config"]
    assert plan["num_epoch"] == num_epoch
    assert plan["num_rollout"] == expected
    assert plan["num_rollout_per_epoch"] == 7
    assert plan["planned_epoch_equivalents"] == expected / 7
    assert plan["rollout_batch_size"] == 16
    assert plan["n_samples_per_prompt"] == 4
    assert plan["global_batch_size"] == 32


@pytest.mark.parametrize(
    "offload,debug,elastic", [(False, False, False), (True, False, False), (False, True, False), (False, False, True)]
)
def test_genrm_managers_wait_for_route_only_when_serving(monkeypatch, tmp_path, offload, debug, elastic):
    genrm_module = ModuleType("relax.distributed.ray.genrm")
    genrm_module.GenRMManager = _FakeActorClass
    monkeypatch.setitem(sys.modules, "relax.distributed.ray.genrm", genrm_module)
    wait = MagicMock()
    monkeypatch.setattr(placement_group_module.ray, "get", wait)
    args = _elastic_args(
        tmp_path,
        offload_rollout=offload,
        debug_train_only=debug,
        genrm_elastic=elastic,
        _genrm_instances_resolved={"__default__": {}},
    )
    manager = placement_group_module.create_genrm_managers(args, "pg")["__default__"]
    if offload or debug or elastic:
        manager.get_genrm_route.remote.assert_not_called()
    else:
        manager.get_genrm_route.remote.assert_called_once_with()
        wait.assert_called_once_with([manager.get_genrm_route.remote.return_value])


def test_multi_genrm_managers_have_route_specific_names(monkeypatch, tmp_path):
    captured_options = []
    captured_ctor_kwargs = []
    genrm_module = ModuleType("relax.distributed.ray.genrm")

    class FakeGenRMManager(_FakeActorClass):
        @classmethod
        def options(cls, **options):
            captured_options.append(options)
            return cls

        @classmethod
        def remote(cls, *args, **kwargs):
            captured_ctor_kwargs.append(kwargs)
            return MagicMock()

    genrm_module.GenRMManager = FakeGenRMManager
    monkeypatch.setitem(sys.modules, "relax.distributed.ray.genrm", genrm_module)
    spec = {
        "model_path": "/model",
        "num_gpus": 1,
        "num_gpus_per_engine": 1,
        "engine_config": {},
        "sampling_config": {},
    }
    args = _elastic_args(
        tmp_path,
        offload_rollout=False,
        debug_train_only=False,
        _genrm_instances_resolved={"quality": dict(spec), "safety": dict(spec)},
    )

    wait = MagicMock()
    monkeypatch.setattr(placement_group_module.ray, "get", wait)
    managers = placement_group_module.create_genrm_managers(args, "pg")
    wait.assert_called_once_with([m.get_genrm_route.remote.return_value for m in managers.values()])

    assert [options["name"] for options in captured_options] == [
        "relax_genrm_manager_quality",
        "relax_genrm_manager_safety",
    ]
    assert [kwargs["port_window_index"] for kwargs in captured_ctor_kwargs] == [0, 1]


def test_dcs_proxy_requests_stable_cpu(monkeypatch, tmp_path):
    from relax.distributed.checkpoint_service.backends import device_direct

    captured = {}

    class FakeRolloutEngine(_FakeActorClass):
        @classmethod
        def options(cls, **options):
            captured["options"] = options
            return cls

    monkeypatch.setattr(device_direct, "RolloutEngine", FakeRolloutEngine)
    backend = object.__new__(device_direct.DeviceDirectBackend)
    backend.args = _elastic_args(tmp_path)
    backend.rollout_engines = {}

    backend._create_rollout_engines({0: {"ip": "127.0.0.1", "port": 8000}})

    assert captured["options"] == {"resources": {"stable_cpu": 1}}


@pytest.mark.parametrize("configured_ip", ["192.0.2.99", "127.0.0.1"])
def test_router_placement_rejects_missing_explicit_remote_ip(monkeypatch, configured_ip):
    from types import SimpleNamespace

    monkeypatch.setattr(placement_group_module, "Envs", SimpleNamespace(SLIME_HOST_IP=configured_ip))
    monkeypatch.setattr(placement_group_module.ray, "nodes", lambda: [])
    monkeypatch.setattr(
        placement_group_module.ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "local")
    )
    if configured_ip == "127.0.0.1":
        assert placement_group_module._get_head_node_id() == "local"
    else:
        with pytest.raises(RuntimeError, match=configured_ip):
            placement_group_module._get_head_node_id()


@pytest.mark.parametrize("elastic", [False, True])
@pytest.mark.parametrize("accelerator", ["GPU", "CPU"])
def test_gpu_capacity_precheck_allows_elastic_demand(monkeypatch, elastic, accelerator):
    from types import SimpleNamespace

    module = load_controller_with_stubbed_dependencies("_test_elastic_gpu_capacity")
    controller = object.__new__(module.Controller)
    controller.config = SimpleNamespace(_relax_elastic_rollout_enabled=elastic)
    monkeypatch.setattr(module.ray, "cluster_resources", lambda: {"GPU": 8} if accelerator == "GPU" else {"CPU": 16})
    monkeypatch.setattr(module.device_utils, "get_ray_accelerator_name", lambda: accelerator)
    roles = [("actor", object, 4, None), ("rollout", object, 6, None)]
    if elastic:
        controller._validate_gpu_resources(roles, False, [])
    else:
        with pytest.raises(RuntimeError, match=f"10 GPUs required but only {8 if accelerator == 'GPU' else 0}"):
            controller._validate_gpu_resources(roles, False, [])


@pytest.mark.parametrize(
    "nodes,expected_ip",
    [
        (
            [
                {
                    "state": "ALIVE",
                    "is_head_node": True,
                    "node_ip": "192.0.2.1",
                    "resources_total": {"CPU": 0, "GPU": 0, "stable_cpu": 8},
                },
                {
                    "state": "ALIVE",
                    "is_head_node": False,
                    "node_ip": "192.0.2.2",
                    "resources_total": {"CPU": 160, "GPU": 8, "stable_cpu": 160},
                },
            ],
            "192.0.2.2",
        ),
        (
            [
                {
                    "state": "ALIVE",
                    "is_head_node": True,
                    "node_ip": "192.0.2.1",
                    "resources_total": {"CPU": 0, "GPU": 0, "stable_cpu": 8},
                },
                {
                    "state": "ALIVE",
                    "is_head_node": False,
                    "node_ip": "192.0.2.2",
                    "resources_total": {"CPU": 40, "GPU": 2, "elastic_cpu": 40},
                },
            ],
            "192.0.2.1",
        ),
        (
            [
                {
                    "state": "ALIVE",
                    "is_head_node": True,
                    "node_ip": "192.0.2.1",
                    "resources_total": {"CPU": 0, "GPU": 0},
                },
                {
                    "state": "ALIVE",
                    "is_head_node": False,
                    "node_ip": "192.0.2.3",
                    "resources_total": {"CPU": 40, "GPU": 2, "elastic_cpu": 40},
                },
                {
                    "state": "ALIVE",
                    "is_head_node": False,
                    "node_ip": "192.0.2.2",
                    "resources_total": {"CPU": 160, "GPU": 8, "elastic_cpu": 160},
                },
            ],
            "192.0.2.2",
        ),
        (
            [
                {
                    "state": "ALIVE",
                    "is_head_node": False,
                    "node_ip": "192.0.2.2",
                    "resources_total": {"CPU": 160, "GPU": 8},
                },
                {
                    "state": "ALIVE",
                    "is_head_node": True,
                    "node_ip": "192.0.2.1",
                    "resources_total": {"CPU": 160, "GPU": 8},
                },
            ],
            "192.0.2.1",
        ),
        (
            [
                {
                    "state": "ALIVE",
                    "is_head_node": True,
                    "node_ip": "192.0.2.1",
                    "resources_total": {"CPU": 8, "GPU": 0, "stable_cpu": 8},
                },
                {
                    "state": "ALIVE",
                    "is_head_node": False,
                    "node_ip": "192.0.2.2",
                    "resources_total": {"CPU": 1, "GPU": 1, "stable_cpu": 1},
                },
            ],
            "192.0.2.1",
        ),
        (
            [
                {
                    "state": "ALIVE",
                    "is_head_node": True,
                    "node_ip": "192.0.2.1",
                    "resources_total": {"CPU": 8, "GPU": 0},
                },
                {
                    "state": "ALIVE",
                    "is_head_node": False,
                    "node_ip": "192.0.2.2",
                    "resources_total": {"CPU": 1, "GPU": 1},
                },
            ],
            "192.0.2.1",
        ),
        (
            [
                {
                    "state": "ALIVE",
                    "is_head_node": True,
                    "node_ip": "192.0.2.1",
                    "resources_total": {"CPU": 0, "GPU": 0},
                },
                {
                    "state": "ALIVE",
                    "is_head_node": False,
                    "node_ip": "192.0.2.10",
                    "resources_total": {"CPU": 160, "GPU": 8, "elastic_cpu": 160},
                },
                {
                    "state": "ALIVE",
                    "is_head_node": False,
                    "node_ip": "192.0.2.20",
                    "resources_total": {"CPU": 160, "GPU": 8},
                },
            ],
            "192.0.2.20",
        ),
        (
            # Ray filters before returning its first 100 matching nodes.
            [
                {
                    "state": "DEAD",
                    "is_head_node": False,
                    "node_ip": f"192.0.2.{i}",
                    "resources_total": {"CPU": 160, "GPU": 8, "stable_cpu": 160},
                }
                for i in range(3, 102)
            ]
            + [
                {
                    "state": "ALIVE",
                    "is_head_node": False,
                    "node_ip": "192.0.2.2",
                    "resources_total": {"CPU": 40, "GPU": 2},
                },
                {
                    "state": "ALIVE",
                    "is_head_node": True,
                    "node_ip": "192.0.2.1",
                    "resources_total": {"CPU": 0, "GPU": 0},
                },
            ],
            "192.0.2.2",
        ),
        (
            [
                {
                    "state": "ALIVE",
                    "is_head_node": True,
                    "node_ip": "192.0.2.1",
                    "resources_total": {"CPU": 0, "GPU": 0},
                },
            ],
            "192.0.2.1",
        ),
    ],
)
def test_ray_job_master_addr_prefers_schedulable_stable_then_baseline_gpu(tmp_path, monkeypatch, nodes, expected_ip):
    import json
    import os
    import shutil
    import subprocess
    from pathlib import Path

    if shutil.which("jq") is None:
        pytest.skip("jq is required to test ray-job.sh MASTER_ADDR selection")

    entrypoint = Path(__file__).resolve().parents[3] / "scripts/entrypoint/ray-job.sh"
    ray = tmp_path / "ray"
    ray.write_text(
        """#!/usr/bin/env python3
import argparse, json, os

parser = argparse.ArgumentParser()
parser.add_argument("--filter", action="append", default=[])
parser.add_argument("--limit", type=int, default=100)
args, _ = parser.parse_known_args()
with open(os.environ["TEST_RAY_NODES"]) as f:
    rows = json.load(f)
for predicate in args.filter:
    key, value = predicate.split("=")
    rows = [row for row in rows if str(row[key]).lower() == value.lower()]
print(json.dumps(rows[:args.limit]))
"""
    )
    ray.chmod(0o755)
    node_file = tmp_path / "nodes.json"
    node_file.write_text(json.dumps(nodes))
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("TEST_RAY_NODES", str(node_file))
    monkeypatch.setenv("RELAX_SKIP_CLUSTER_CLEANUP", "1")
    for name in (
        "RELAX_ENTRYPOINT_MODE",
        "RELAX_KERNEL_CACHE_DIR",
        "RELAX_INITIAL_NODE_GROUP",
        "RELAX_ELASTIC_NODE_GROUP",
        "_RAY_JOB_RUN_SCRIPT",
    ):
        monkeypatch.delenv(name, raising=False)
    result = subprocess.run(
        [
            "bash",
            "-c",
            'nvidia-smi() { return 1; }; source "$1"; '
            'python3 -c \'import json, os; print(json.dumps([os.environ["MASTER_ADDR"], json.loads(os.environ["RUNTIME_ENV_JSON"])["env_vars"]["MASTER_ADDR"]]))\'',
            "test-ray-job",
            str(entrypoint),
        ],
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    assert json.loads(result.stdout.splitlines()[-1]) == ["192.0.2.1", expected_ip]
