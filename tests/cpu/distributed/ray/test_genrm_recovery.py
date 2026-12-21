# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""GenRM placement and dead-engine classification for recovery.

``_is_engine_dead`` decides whether a failure from an engine means "the process
is gone, retire and rebuild it" or "this is a real bug, let it propagate". Both
directions matter: too broad and a genuine bug is silently swallowed into a
pointless ~1.5 min engine rebuild; too narrow and a dead engine escalates to the
global restart the whole recovery path exists to avoid.

The subtle case is the resume path. ``resume_memory_occupation`` goes through
``GenRMEngine._make_request``, which uses ``requests`` -- and
``requests.exceptions.ConnectionError`` is an ``OSError`` subclass but *not* a
builtin ``ConnectionError``, so it has to be listed explicitly.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests


try:
    import ray

    from relax.distributed.ray import genrm as genrm_module
    from relax.distributed.ray.genrm import GenRMManager, _is_engine_dead
    from relax.distributed.ray.genrm_elastic import ElasticReplica
    from relax.distributed.ray.placement_group import create_genrm_managers

    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False


pytestmark = pytest.mark.skipif(not HAS_DEPS, reason="requires ray + the full relax training deps")


def _ray_task_error(cause: BaseException) -> BaseException:
    """Build what ``ray.get`` actually raises for a failed remote call.

    Ray re-raises as a class inheriting from *both* ``RayTaskError`` and the
    original cause (``ray/exceptions.py::as_instanceof_cause``), so a
    classifier based on ``isinstance`` only works if it survives that wrapping.
    """
    err = ray.exceptions.RayTaskError(
        function_name="release_memory_occupation",
        traceback_str="Traceback (most recent call last):\n" + repr(cause),
        cause=cause,
    )
    return err.as_instanceof_cause()


def test_drain_connection_error_is_dead():
    """``GenRMEngine.release_memory_occupation`` raises builtin ConnectionError
    from its dead-server fast-fail; it must survive the trip through
    ray.get."""
    cause = ConnectionError(
        "GenRM engine unreachable while draining before release "
        "(3 consecutive connection errors) — the server process is most likely dead."
    )
    exc = _ray_task_error(cause)
    assert isinstance(exc, ray.exceptions.RayTaskError), "sanity: still a RayTaskError"
    assert _is_engine_dead(exc)


def test_drain_timeout_is_dead():
    assert _is_engine_dead(_ray_task_error(TimeoutError("Timeout while draining GenRM before release.")))


def test_dead_ray_actor_is_dead():
    assert _is_engine_dead(ray.exceptions.RayActorError())


def test_requests_transport_errors_are_dead():
    """The resume path fails with ``requests`` exceptions, not builtin ones.

    Without these listed, an engine that died during the offloaded window --
    only observable at onload, because offload short-circuits when already
    offloaded -- is misclassified as a real bug and re-raised, taking the whole
    job down.
    """
    assert not issubclass(requests.exceptions.ConnectionError, ConnectionError), "premise of this test"
    assert _is_engine_dead(_ray_task_error(requests.exceptions.ConnectionError("Connection refused")))
    assert _is_engine_dead(_ray_task_error(requests.exceptions.ReadTimeout("read timed out")))


@pytest.mark.parametrize(
    "cause",
    [
        ValueError("bad tags"),
        KeyError("missing"),
        RuntimeError("CUDA error: an illegal memory access was encountered"),
        AssertionError("invariant broken"),
        # A 5xx from a server that answered is a bug in the engine, not a
        # liveness failure -- rebuilding would only hide it.
        requests.exceptions.HTTPError("500 Server Error"),
    ],
)
def test_real_bugs_are_not_swallowed_as_dead_engines(cause):
    assert not _is_engine_dead(cause)
    assert not _is_engine_dead(_ray_task_error(cause))


def test_oserror_does_not_over_match():
    """ConnectionError is an OSError subclass, so the check must not widen to
    OSError -- a disk problem inside a healthy engine is not a dead process."""
    assert not _is_engine_dead(OSError("No space left on device"))
    assert _is_engine_dead(ConnectionResetError("peer reset"))  # is a ConnectionError


def test_genrm_worker_env_is_per_instance():
    manager_cls = GenRMManager.__ray_metadata__.modified_class
    manager = object.__new__(manager_cls)
    manager.args = SimpleNamespace(fp16=True, genrm_engine_config={})
    legacy_env = manager._build_engine_env_vars()
    assert legacy_env["SGLANG_MAMBA_CONV_DTYPE"] == "float16"

    explicit = {"SGLANG_EXTERNAL_MODEL_PACKAGE": "judge.package", "SGLANG_DSV4_FP4_EXPERTS": "1"}
    manager.args.genrm_engine_config = {"inherit_rollout_config": False, "env_vars": explicit}
    judge_env = manager._build_engine_env_vars()
    assert {name: judge_env[name] for name in explicit} == explicit
    assert "SGLANG_MAMBA_CONV_DTYPE" not in judge_env
    assert "SGLANG_EXTERNAL_MODEL_PACKAGE" not in legacy_env


@pytest.mark.parametrize("bundle_offset", [0, 4], ids=["first-instance", "second-instance"])
@pytest.mark.parametrize(
    ("colocate", "fully_async", "shared_with_rollout", "region_start"),
    [
        (False, False, False, 0),
        (False, True, False, 0),
        (True, True, False, 0),
        (True, False, False, 4),
        (True, False, True, 0),
    ],
    ids=["dedicated-sync", "fully-async", "hybrid", "colocate-split", "colocate-shared"],
)
def test_genrm_placement_keeps_engines_inside_their_gpu_region(
    colocate, fully_async, shared_with_rollout, region_start, bundle_offset
):
    manager_cls = GenRMManager.__ray_metadata__.modified_class
    manager = object.__new__(manager_cls)
    # Two TP=2 engines occupy four bundles. A later instance starts after
    # the previous instance's four bundles, within the same GenRM region.
    pg_size = region_start + bundle_offset + 4
    manager.pg = (object(), list(range(pg_size)), list(range(pg_size)))
    manager.args = SimpleNamespace(
        colocate=colocate,
        fully_async=fully_async,
        _genrm_colocate_with_rollout=shared_with_rollout,
        rollout_num_gpus=pg_size if shared_with_rollout else 4,
    )
    manager.num_gpu_per_engine = 2
    manager.bundle_offset = bundle_offset

    for rank, expected_index in enumerate((region_start + bundle_offset, region_start + bundle_offset + 2)):
        pg, owns_pg, gpu_index = manager._resolve_placement(rank)
        assert pg is manager.pg
        assert owns_pg is False
        assert gpu_index == expected_index
        assert gpu_index + manager.num_gpu_per_engine <= len(pg[1])


@pytest.mark.parametrize(
    ("elastic_config", "expected_width", "expected_memory_fraction"),
    [
        (None, 4, 0.35),
        ({"num_gpus_per_engine": 2, "engine_config": {"mem_fraction_static": 0.8, "attn_dp_size": 2}}, 2, 0.8),
    ],
    ids=["inherit-fixed-spec", "elastic-spec"],
)
def test_genrm_scale_out_uses_same_width_for_placement_and_engine(
    monkeypatch, elastic_config, expected_width, expected_memory_fraction
):
    from relax.backends.sglang.sglang_engine import _compute_genrm_server_args
    from relax.utils.arguments import _resolve_genrm_instances

    args = SimpleNamespace(
        genrm_instances=None,
        genrm_model_path="/judge",
        hf_checkpoint="/policy",
        debug_train_only=False,
        rollout_engine_init_timeout=60,
        genrm_elastic=True,
        genrm_num_gpus=4,
        genrm_num_gpus_per_engine=4,
        genrm_engine_config={"base_gpu_id": 0, "mem_fraction_static": 0.35, "context_length": 16384},
        genrm_sampling_config=None,
        genrm_elastic_config=elastic_config,
        num_gpus_per_node=8,
        enable_affinity=False,
        offload_rollout=False,
        enable_mtp_training=False,
        use_rollout_routing_replay=False,
        fp16=False,
        seed=42,
    )
    args._genrm_instances_resolved = _resolve_genrm_instances(args)
    manager_actor = Mock()
    monkeypatch.setattr(genrm_module, "GenRMManager", manager_actor)
    create_genrm_managers(args, "fixed-pg")
    manager = object.__new__(GenRMManager.__ray_metadata__.modified_class)
    manager.args = manager_actor.options.return_value.remote.call_args.args[0]
    manager.port_window_index = 0

    # The new PG occupies different GPUs from the fixed engine.
    allocate = Mock(return_value=("extra-pg", list(range(expected_width)), list(range(4, 4 + expected_width))))
    endpoint = ("localhost", 16500)
    monkeypatch.setattr(genrm_module, "allocate_replica", allocate)
    monkeypatch.setattr(genrm_module._GenRMEnginePool, "start_elastic", Mock())
    monkeypatch.setattr(genrm_module._GenRMEnginePool, "get_engine_hosts_ports", Mock(return_value=[endpoint]))
    replica = ElasticReplica(rank=1)
    manager._bring_up_elastic(replica, deadline=10.0)

    engine_args = replica.pool.args
    pg, _, index = replica.pool._resolve_placement(0)
    server_args, _ = _compute_genrm_server_args(engine_args, 0, None, 16501, *endpoint, base_gpu_id=pg[2][index])
    assert server_args["base_gpu_id"] == 4
    assert server_args["attn_dp_size"] == (2 if elastic_config else 1)
    assert allocate.call_args.args[1] == engine_args.genrm_num_gpus == server_args["tp_size"] == expected_width
    assert server_args["mem_fraction_static"] == expected_memory_fraction
    assert server_args["context_length"] == 16384
    assert manager.args.genrm_num_gpus_per_engine == 4
    assert manager.args.genrm_engine_config == {"base_gpu_id": 0, "mem_fraction_static": 0.35, "context_length": 16384}


def test_genrm_sleep_comm_uses_instance_env_before_graph_default(monkeypatch):
    monkeypatch.delenv("SGLANG_MEMORY_SAVER_CUDA_GRAPH", raising=False)
    monkeypatch.setenv("SGLANG_NPU_SLEEP_COMM", "0")
    manager = object.__new__(GenRMManager.__ray_metadata__.modified_class)
    manager.args = SimpleNamespace(fp16=False, genrm_engine_config={"env_vars": {"SGLANG_NPU_SLEEP_COMM": "1"}})
    assert manager._build_engine_env_vars()["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] == "false"
    manager.args.genrm_engine_config["env_vars"]["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] = "true"
    assert manager._build_engine_env_vars()["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] == "true"


def test_genrm_extra_env_vars_scoped_to_genrm_engines(monkeypatch):
    monkeypatch.delenv("SGLANG_MEMORY_SAVER_CUDA_GRAPH", raising=False)
    monkeypatch.setenv("SGLANG_NPU_SLEEP_COMM", "0")
    # Whitespace around the separator is tolerated, like the rollout parser.
    monkeypatch.setenv("RELAX_GENRM_EXTRA_ENV_VARS", "SGLANG_NPU_SLEEP_COMM=1, SGLANG_MEMORY_SAVER_CUDA_GRAPH=0")
    manager = object.__new__(GenRMManager.__ray_metadata__.modified_class)
    manager.args = SimpleNamespace(fp16=False, genrm_engine_config={})
    env = manager._build_engine_env_vars()
    assert env["SGLANG_NPU_SLEEP_COMM"] == "1"
    # SLEEP_COMM makes finalize_engine_env default the graph saver off; the
    # explicit pair above must still win (the comm tag owns the graph
    # lifecycle under SLEEP_COMM).
    assert env["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] == "0"


def test_genrm_extra_env_vars_do_not_shadow_engine_config(monkeypatch):
    monkeypatch.setenv("RELAX_GENRM_EXTRA_ENV_VARS", "SGLANG_NPU_SLEEP_COMM=1")
    manager = object.__new__(GenRMManager.__ray_metadata__.modified_class)
    manager.args = SimpleNamespace(fp16=False, genrm_engine_config={"env_vars": {"SGLANG_NPU_SLEEP_COMM": "0"}})
    # The per-instance config is the more specific intent; the env baseline
    # only fills in knobs the config does not set.
    assert manager._build_engine_env_vars()["SGLANG_NPU_SLEEP_COMM"] == "0"


def test_genrm_extra_env_vars_unset_leaves_engine_env_alone(monkeypatch):
    monkeypatch.delenv("RELAX_GENRM_EXTRA_ENV_VARS", raising=False)
    monkeypatch.delenv("SGLANG_MEMORY_SAVER_CUDA_GRAPH", raising=False)
    monkeypatch.delenv("SGLANG_NPU_SLEEP_COMM", raising=False)
    manager = object.__new__(GenRMManager.__ray_metadata__.modified_class)
    manager.args = SimpleNamespace(fp16=False, genrm_engine_config={})
    env = manager._build_engine_env_vars()
    assert "SGLANG_NPU_SLEEP_COMM" not in env
    assert env["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] == "true"
