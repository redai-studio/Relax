# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import sys
import threading
from copy import copy
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import transfer_queue

from tests.cpu.core.controller_test_utils import load_controller_with_stubbed_dependencies


if not hasattr(transfer_queue, "StreamingTokenBudgetSampler"):
    pytest.skip(
        "controller cleanup tests require a TransferQueue build with StreamingTokenBudgetSampler",
        allow_module_level=True,
    )

controller = load_controller_with_stubbed_dependencies("_test_controller_s3_model_cleanup_controller")
ROLES = controller.ROLES


def controller_shell():
    instance = controller.Controller.__new__(controller.Controller)
    instance._model_cache_node_ids = set()
    instance._inference_recovery = None
    instance._terminal_eval_error = None
    instance._restart_lock = threading.Lock()
    instance._training_wait_done = threading.Event()
    instance._metrics_service_enabled = False
    instance._startup_abort_event = threading.Event()
    instance._startup_services = []
    return instance


def test_train_start_config_attaches_remote_model_config_without_mutating_args(monkeypatch):
    config = SimpleNamespace(model_source=SimpleNamespace(uri="s3://bucket/model/"))
    model_config = {"model_type": "qwen3", "hidden_size": 4096}
    monkeypatch.setattr(controller, "read_s3_model_config", lambda args: model_config)

    start_config = controller._build_train_start_config(config)

    assert start_config is not config
    assert start_config._model_source_config is model_config
    assert not hasattr(config, "_model_source_config")


def test_train_start_config_fails_open_when_remote_config_is_unavailable(monkeypatch):
    config = SimpleNamespace(model_source=SimpleNamespace(uri="s3://bucket/model/"))
    warnings = []
    monkeypatch.setattr(
        controller,
        "read_s3_model_config",
        lambda _args: (_ for _ in ()).throw(RuntimeError("not found")),
    )
    monkeypatch.setattr(controller.logger, "warning", warnings.append)

    start_config = controller._build_train_start_config(config)

    assert start_config is not config
    assert not hasattr(start_config, "_model_source_config")
    assert len(warnings) == 1
    assert "RuntimeError" in warnings[0]
    assert "not found" not in warnings[0]
    assert "s3://" not in warnings[0]


def test_train_start_config_does_not_read_local_model(monkeypatch):
    config = SimpleNamespace(model_source=SimpleNamespace(uri="/models/qwen3"))
    monkeypatch.setattr(
        controller,
        "read_s3_model_config",
        lambda _args: pytest.fail("local model must not use the S3 client"),
    )

    start_config = controller._build_train_start_config(config)

    assert start_config is not config
    assert not hasattr(start_config, "_model_source_config")


class _FakeCleanupTask:
    def __init__(self):
        self.node_ids = []

    def options(self, *, scheduling_strategy):
        self.node_ids.append(scheduling_strategy.node_id)
        return self

    def remote(self, config):
        return f"cleanup-{self.node_ids[-1]}"


def test_controller_s3_cleanup_runs_once_on_each_alive_node(monkeypatch):
    monkeypatch.setenv("RELAX_S3_MODEL_CLEANUP_TASK_TIMEOUT_S", "17.5")
    config = SimpleNamespace(model_source=SimpleNamespace(uri="s3://bucket/model/"), disable_s3_model_cleanup=False)
    instance = controller_shell()
    instance.config = config
    instance.serve_dict = {}
    cleanup_task = _FakeCleanupTask()
    node_a = "a" * 56
    node_b = "b" * 56

    remote_options = {}

    def fake_remote(**kwargs):
        remote_options.update(kwargs)
        return lambda _func: cleanup_task

    monkeypatch.setattr(controller.ray, "remote", fake_remote)
    monkeypatch.setattr(
        controller.ray,
        "nodes",
        lambda: [
            {"Alive": True, "NodeID": node_a},
            {"Alive": False, "NodeID": "c" * 56},
            {"Alive": True, "NodeID": node_b},
        ],
    )
    monkeypatch.setattr(
        controller.ray,
        "wait",
        lambda refs, *, num_returns, timeout: (refs, []) if num_returns == 2 and timeout == 17.5 else None,
    )
    monkeypatch.setattr(controller.ray, "get", lambda refs: [(2, 10), (1, 5)] if len(refs) == 2 else None)

    instance._cleanup_s3_model_weights_after_init()
    assert cleanup_task.node_ids == [node_a, node_b]
    assert remote_options == {"num_cpus": 0, "max_retries": 0}


def test_controller_s3_cleanup_skips_shm_backed_rollout():
    config = SimpleNamespace(
        model_source=SimpleNamespace(),
        sglang_load_format="auto",
        rollout_external=False,
        sglang_config=None,
    )

    assert not controller._can_cleanup_s3_model_weights(config, {"rollout": object()})
    config.sglang_load_format = "dummy"
    assert controller._can_cleanup_s3_model_weights(config, {"rollout": object()})
    config.sglang_load_format = "runai_streamer"
    assert controller._can_cleanup_s3_model_weights(config, {"rollout": object()})
    config.sglang_load_format = "remote"
    assert not controller._can_cleanup_s3_model_weights(config, {"rollout": object()})
    config.sglang_load_format = "full"
    assert not controller._can_cleanup_s3_model_weights(config, {"rollout": object()})
    config.sglang_load_format = "dummy"
    config.sglang_config = "/tmp/sglang.yaml"
    assert not controller._can_cleanup_s3_model_weights(config, {"rollout": object()})
    config.sglang_config = None
    config.rollout_external = True
    assert not controller._can_cleanup_s3_model_weights(config, {"rollout": object()})


def test_controller_s3_cleanup_without_rollout_is_safe():
    config = SimpleNamespace(
        model_source=SimpleNamespace(),
        sglang_load_format="auto",
        rollout_external=False,
        sglang_config=None,
    )

    assert controller._can_cleanup_s3_model_weights(config, {"actor": object()})


def test_controller_s3_cleanup_skips_debug_rollout_only():
    config = SimpleNamespace(
        model_source=SimpleNamespace(),
        debug_rollout_only=True,
        sglang_load_format="dummy",
        rollout_external=False,
        sglang_config=None,
    )

    assert not controller._can_cleanup_s3_model_weights(config, {"rollout": object()})


def test_controller_s3_cleanup_requires_model_source():
    config = SimpleNamespace(
        model_source=None,
        sglang_load_format="runai_streamer",
        rollout_external=False,
        sglang_config=None,
    )

    assert not controller._can_cleanup_s3_model_weights(config, {})
    assert not controller._can_cleanup_s3_model_weights(config, {"rollout": object()})


def test_controller_s3_cleanup_timeout_cancels_pending_tasks(monkeypatch):
    monkeypatch.setenv("RELAX_S3_MODEL_CLEANUP_CANCEL_TIMEOUT_S", "2.5")
    config = SimpleNamespace(model_source=SimpleNamespace(uri="s3://bucket/model/"), disable_s3_model_cleanup=False)
    instance = controller_shell()
    instance.config = config
    instance.serve_dict = {}
    cleanup_task = _FakeCleanupTask()
    pending_ref = object()
    cancelled = []
    wait_calls = []

    monkeypatch.setattr(controller.ray, "remote", lambda **_kwargs: lambda _func: cleanup_task)
    monkeypatch.setattr(controller.ray, "nodes", lambda: [{"Alive": True, "NodeID": "a" * 56}])

    def fake_wait(refs, **kwargs):
        wait_calls.append((refs, kwargs))
        return ([], [pending_ref]) if len(wait_calls) == 1 else ([pending_ref], [])

    monkeypatch.setattr(controller.ray, "wait", fake_wait)
    monkeypatch.setattr(controller.ray, "cancel", lambda ref, *, force: cancelled.append((ref, force)))

    with pytest.raises(TimeoutError, match="1 of 1 node tasks pending"):
        instance._cleanup_s3_model_weights_after_init()
    assert cancelled == [(pending_ref, True)]
    assert wait_calls[1] == (
        [pending_ref],
        {
            "num_returns": 1,
            "timeout": 2.5,
        },
    )


def test_controller_s3_cleanup_timeout_raises_when_cancel_remains_pending(monkeypatch):
    config = SimpleNamespace(model_source=SimpleNamespace(uri="s3://bucket/model/"), disable_s3_model_cleanup=False)
    instance = controller_shell()
    instance.config = config
    instance.serve_dict = {}
    cleanup_task = _FakeCleanupTask()
    pending_ref = object()
    cancelled = []

    monkeypatch.setattr(controller.ray, "remote", lambda **_kwargs: lambda _func: cleanup_task)
    monkeypatch.setattr(controller.ray, "nodes", lambda: [{"Alive": True, "NodeID": "a" * 56}])
    monkeypatch.setattr(controller.ray, "wait", lambda _refs, **_kwargs: ([], [pending_ref]))
    monkeypatch.setattr(controller.ray, "cancel", lambda ref, *, force: cancelled.append((ref, force)))

    with pytest.raises(TimeoutError, match="cancellation did not reach 1 of 1 pending node tasks"):
        instance._cleanup_s3_model_weights_after_init()
    assert cancelled == [(pending_ref, True)]


@pytest.mark.parametrize("value", ["0", "-1"])
def test_controller_s3_cleanup_rejects_non_positive_task_timeout(monkeypatch, value):
    monkeypatch.setenv("RELAX_S3_MODEL_CLEANUP_TASK_TIMEOUT_S", value)
    config = SimpleNamespace(model_source=SimpleNamespace(uri="s3://bucket/model/"), disable_s3_model_cleanup=False)
    instance = controller_shell()
    instance.config = config
    instance.serve_dict = {}
    cleanup_task = _FakeCleanupTask()

    monkeypatch.setattr(controller.ray, "remote", lambda **_kwargs: lambda _func: cleanup_task)
    monkeypatch.setattr(controller.ray, "nodes", lambda: [{"Alive": True, "NodeID": "a" * 56}])

    with pytest.raises(ValueError, match="RELAX_S3_MODEL_CLEANUP_TASK_TIMEOUT_S must be greater than 0"):
        instance._cleanup_s3_model_weights_after_init()


def test_controller_s3_cleanup_disable_skips_node_discovery(monkeypatch):
    config = SimpleNamespace(model_source=SimpleNamespace(), disable_s3_model_cleanup=True)
    instance = controller_shell()
    instance.config = config
    monkeypatch.setattr(controller.ray, "nodes", lambda: (_ for _ in ()).throw(AssertionError("must not run")))

    instance._cleanup_s3_model_weights_after_init()


def test_controller_local_model_source_skips_node_discovery(monkeypatch):
    config = SimpleNamespace(
        model_source=SimpleNamespace(uri="/models/local"),
        disable_s3_model_cleanup=False,
    )
    instance = controller_shell()
    instance.config = config
    monkeypatch.setattr(controller.ray, "nodes", lambda: (_ for _ in ()).throw(AssertionError("must not run")))

    instance._cleanup_s3_model_weights_after_init()


@pytest.mark.parametrize(
    ("role", "load_format", "shares_actor_pg", "expected"),
    [
        ("actor", "runai_streamer", False, controller.ModelCompleteness.FULL),
        ("rollout", "dummy", False, controller.ModelCompleteness.METADATA),
        ("rollout", "runai_streamer", True, controller.ModelCompleteness.NONE),
        ("rollout", "auto", False, controller.ModelCompleteness.NONE),
        ("rollout", "auto", True, controller.ModelCompleteness.FULL),
        ("genrm", "auto", True, controller.ModelCompleteness.NONE),
    ],
)
def test_policy_model_completeness(role, load_format, shares_actor_pg, expected):
    config = SimpleNamespace(
        sglang_load_format=load_format,
        rollout_external=False,
        sglang_config=None,
    )

    assert (
        controller.Controller._policy_model_completeness(
            config,
            role,
            shares_actor_pg=shares_actor_pg,
        )
        == expected
    )


def test_controller_prepares_then_deploys_service(monkeypatch):
    events = []

    class FakeService:
        def __init__(self, _cls, **kwargs):
            events.append(("prepare", kwargs["defer_deploy"]))
            self.pgs = ("pg", [0], [0])

        def deploy(self):
            events.append(("deploy", self.pgs))

    instance = controller_shell()
    instance.config = SimpleNamespace()
    instance.runtime_env = None
    instance._health_manager = SimpleNamespace(status=object())
    monkeypatch.setattr(controller, "Service", FakeService)

    role, service, error = instance._create_service_task(
        "actor",
        object(),
        1,
        None,
        None,
        defer_deploy=True,
    )
    assert (role, error) == ("actor", None)
    assert events == [("prepare", True)]

    role, deployed, error = instance._deploy_service_task(role, service)
    assert (role, deployed, error) == ("actor", service, None)
    assert events == [("prepare", True), ("deploy", service.pgs)]


def test_controller_service_phase_preserves_fully_async_concurrency():
    instance = controller_shell()
    instance.config = SimpleNamespace(fully_async=True)
    barrier = threading.Barrier(2)

    def task(role):
        barrier.wait(timeout=2)
        return (role, f"service-{role}", None)

    assert instance._run_service_phase(
        controller.ServiceStartupPhase.ALLOCATE_RESOURCES,
        task,
        [("actor",), ("rollout",)],
    ) == {
        "actor": "service-actor",
        "rollout": "service-rollout",
    }


@pytest.mark.parametrize(
    ("model_source", "expected"),
    [
        (None, False),
        (SimpleNamespace(uri="/models/qwen"), False),
        (SimpleNamespace(uri="s3://bucket/qwen"), True),
    ],
)
def test_controller_uses_staged_startup_only_for_s3(model_source, expected):
    assert controller._uses_s3_model_prefetch(SimpleNamespace(model_source=model_source)) is expected


def test_controller_local_model_uses_constructor_immediate_deploy(monkeypatch):
    instance = controller_shell()
    instance.config = SimpleNamespace(model_source=SimpleNamespace(uri="/models/qwen"))
    instance.serve_dict = {}
    service = object()
    service_args = [("actor", object(), 1, None, None, ["actor"])]
    phases = []

    def fake_run(phase, task, task_args):
        phases.append((phase, task, task_args))
        return {"actor": service}

    monkeypatch.setattr(instance, "_run_service_phase", fake_run)
    monkeypatch.setattr(
        instance,
        "_start_model_prefetch",
        lambda _pgs: (_ for _ in ()).throw(AssertionError("local models must not prefetch")),
    )

    assert instance._start_services(service_args) == []
    assert instance.serve_dict == {"actor": service}
    assert phases == [(controller.ServiceStartupPhase.DEPLOY, instance._create_service_task, service_args)]


def test_controller_s3_model_allocates_prefetches_then_deploys(monkeypatch):
    instance = controller_shell()
    instance.config = SimpleNamespace(model_source=SimpleNamespace(uri="s3://bucket/qwen"))
    instance.serve_dict = {}
    prepared = SimpleNamespace(pgs=("pg", [0], [0]))
    deployed = object()
    service_args = [("actor", object(), 1, None, None, ["actor"])]
    events = []

    def fake_run(phase, task, task_args):
        if phase == controller.ServiceStartupPhase.ALLOCATE_RESOURCES:
            assert isinstance(task, partial)
            assert task.func == instance._create_service_task
            assert task.keywords == {"defer_deploy": True}
            assert task_args == service_args
            events.append("allocate")
            return {"actor": prepared}
        assert phase == controller.ServiceStartupPhase.DEPLOY
        assert task == instance._deploy_service_task
        assert task_args == [("actor", prepared)]
        events.append("deploy")
        return {"actor": deployed}

    def fake_prefetch(service_pgs):
        assert service_pgs == {"actor": prepared.pgs}
        events.append("prefetch")
        return ["prefetch-ref"]

    monkeypatch.setattr(instance, "_run_service_phase", fake_run)
    monkeypatch.setattr(instance, "_start_model_prefetch", fake_prefetch)

    assert instance._start_services(service_args) == ["prefetch-ref"]
    assert events == ["allocate", "prefetch", "deploy"]
    assert instance.serve_dict == {"actor": deployed}


def test_controller_s3_cleanup_runs_after_initial_sync_before_service_run(monkeypatch):
    events = []

    class Service:
        def __init__(self, role):
            self.role = role

        async def get_rollout_manager(self):
            return object()

        async def set_rollout_manager(self, _manager):
            events.append("set_rollout_manager")

        def update_weights_fully_async(self, *, rollout_only, recovery_token=None):
            assert not rollout_only

            async def update():
                events.append("update_weights")

            return update()

        def recv_weight_fully_async(self, recovery_token=None):
            async def receive():
                events.append(f"receive_{self.role.value}")

            return receive()

        async def get_step(self):
            return 0

        async def set_step(self, _step):
            events.append(f"set_step_{self.role.value}")

        def run(self):
            events.append(f"run_{self.role.value}")
            return None

    instance = controller_shell()
    instance.config = SimpleNamespace(
        debug_train_only=False,
        debug_rollout_only=False,
        fully_async=True,
        hybrid=False,
    )
    instance.serve_dict = {
        ROLES.actor: Service(ROLES.actor),
        ROLES.rollout: Service(ROLES.rollout),
        ROLES.actor_fwd: Service(ROLES.actor_fwd),
        ROLES.reference: Service(ROLES.reference),
    }
    instance._teacher_manager = None
    instance._pending_task_refs = []
    instance._pending_task_refs_lock = threading.Lock()
    instance._restarting = False
    monkeypatch.setattr(controller, "set_managed_opd_teacher_on_actor_service", lambda *_args: _async_noop())
    monkeypatch.setattr(instance, "_cleanup_s3_model_weights_after_init", lambda: events.append("cleanup"))

    instance.training_loop()

    cleanup_index = events.index("cleanup")
    assert events.index("update_weights") < cleanup_index
    assert events.index("set_step_actor") < cleanup_index
    assert cleanup_index < events.index("run_actor")


async def _async_noop():
    return None


@pytest.mark.parametrize("use_agentic_rollout", [False, True])
def test_controller_startup_preserves_tokenizer_caches(monkeypatch, tmp_path, use_agentic_rollout):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    from relax.utils import s3_model_loader
    from relax.utils.data.processing_utils import load_tokenizer
    from relax.utils.model_source import ModelSource

    # Keep real cache publication, cleanup and tokenizer loading. Only the S3
    # transport and Ray scheduling/service boundaries are replaced.
    source = tmp_path / "source"
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]")),
        unk_token="[UNK]",
    )
    tokenizer.save_pretrained(source)
    (source / "config.json").write_text('{"model_type": "bert"}')
    objects = {f"model/{path.name}": path.read_bytes() for path in source.iterdir()}
    client = SimpleNamespace(
        get_paginator=lambda _name: SimpleNamespace(
            paginate=lambda **_kwargs: [{"Contents": [{"Key": k, "Size": len(v)} for k, v in objects.items()]}]
        ),
        head_object=lambda **kwargs: {"ContentLength": len(objects[kwargs["Key"]])},
        get_object=lambda **kwargs: {
            "Body": SimpleNamespace(iter_chunks=lambda **_kwargs: [objects[kwargs["Key"]]], close=lambda: None)
        },
    )
    monkeypatch.setattr(s3_model_loader, "_make_s3_client", lambda **_kwargs: client)
    cache_root = tmp_path / "shm"
    cache_root.mkdir()
    stale = cache_root / "relax_model_0123456789abcdef"
    stale.mkdir()
    (stale / "abandoned.part").write_bytes(b"old job")

    config = SimpleNamespace(
        model_source=ModelSource(uri="s3://bucket/model/"),
        hf_checkpoint="s3://bucket/model/",
        s3_model_shm_root=str(cache_root),
        s3_model_download_workers=1,
        advantage_estimator="grpo",
        loss_type="policy_loss",
        use_agentic_rollout=use_agentic_rollout,
        debug_train_only=False,
        debug_rollout_only=True,
        colocate=False,
        fully_async=False,
        hybrid=False,
        resource={ROLES.rollout: (1, 0)},
        data_source_path="test.data_source",
        num_rollout=2,
        autoscaler_config=None,
        enable_affinity=True,
    )
    agentic_paths = []

    def create_data_source(args, _cls):
        # Resume a shard reader before a later data-source download could hide
        # an intervening deletion by republishing the same cache path.
        for path in agentic_paths:
            assert load_tokenizer(path, local_files_only=True).encode("hello") == [1]
        return s3_model_loader.prepare_model_maybe_update_args(copy(args), completeness="metadata").path

    def deploy_agentic(*, config, runtime_env):
        agentic_paths.append(create_data_source(config, None))

    class Task:
        def __init__(self, func):
            self.func = func

        def options(self, **_kwargs):
            return self

        def remote(self, *args):
            return partial(self.func, *args)

    class Service:
        def __init__(self, _cls, *, data_source, **_kwargs):
            self.pgs = None
            self.path = data_source

        def deploy(self):
            # Resume the asynchronous data-source constructor after resource
            # allocation/prefetch. A late stale cleanup deletes this path.
            self.tokens = load_tokenizer(self.path, local_files_only=True).encode("hello")

    monkeypatch.setattr(controller.ray, "remote", lambda **_kwargs: Task)
    monkeypatch.setattr(controller.ray, "get", lambda refs: [ref() for ref in refs])
    monkeypatch.setattr(
        controller.ray, "nodes", lambda: [{"Alive": True, "NodeID": "a" * 56, "Resources": {"GPU": 1}}]
    )
    monkeypatch.setattr(controller.device_utils, "get_ray_accelerator_name", lambda: "GPU")
    monkeypatch.setattr(controller, "Service", Service)
    monkeypatch.setattr(
        controller,
        "HealthManager",
        lambda **_kwargs: SimpleNamespace(status=None, mark_healthy=lambda _role: None),
    )
    monkeypatch.setattr(controller.Controller, "_initialize_data_system", lambda self: None)
    monkeypatch.setattr(controller, "create_dcs_deployment", lambda **_kwargs: (None, "test-coordinator"))
    monkeypatch.setattr(controller, "deploy_agentic_chat_api_services", deploy_agentic)
    monkeypatch.setitem(
        sys.modules,
        "relax.core.registry",
        SimpleNamespace(resolve_algorithm=lambda _config: {ROLES.rollout: object}),
    )
    monkeypatch.setattr(controller, "maybe_start_managed_opd_teacher", lambda *_args, **_kwargs: (None, None))
    monkeypatch.setattr(controller, "load_function", lambda _path: object)
    monkeypatch.setattr(controller, "create_data_source_actor", create_data_source)
    monkeypatch.setattr(controller.relax_utils, "report_train_start", lambda _config: None)
    monkeypatch.setattr(controller, "_build_train_start_config", lambda args: args)
    monkeypatch.setattr(controller.Controller, "_cleanup_aborted_service", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(controller.Controller, "_validate_gpu_resources", lambda *_args: None)

    instance = controller.Controller(config)

    service = instance.serve_dict[ROLES.rollout]
    assert service.tokens == [1]
    assert Path(service.path, "tokenizer.json").is_file()
    assert not stale.exists()
    assert len(agentic_paths) == int(use_agentic_rollout)
    for path in agentic_paths:
        assert load_tokenizer(path, local_files_only=True).encode("hello") == [1]


@pytest.mark.parametrize("outcome", ["success", "pending", ROLES.actor, ROLES.actor_fwd])
def test_recovery_initial_sync_observes_results_before_cleanup_and_training(monkeypatch, outcome):
    events = []
    roles = (ROLES.actor, ROLES.actor_fwd)
    started, release = asyncio.Event(), asyncio.Event()
    if outcome != "pending":
        release.set()

    async def submit(role, recovery_token=None, rollout_only=False):
        events.append(("submit", role))

        async def result():
            assert all(("submit", peer) in events for peer in roles)
            events.append(("result", role))
            if all(("result", peer) in events for peer in roles):
                started.set()
            if outcome == role:
                raise ValueError(f"initial-sync-{role.value}")
            await release.wait()

        await asyncio.sleep(0)
        return await result()

    def begin_sync(*, maintenance):
        assert maintenance is True
        events.append("begin")
        return True

    async def get_step():
        return 0

    async def drive(coro):
        task = asyncio.create_task(coro)
        await asyncio.wait_for(started.wait(), timeout=1)
        assert events[:3] == ["begin", *(("submit", role) for role in roles)]
        assert events.count("begin") == 1
        if outcome == "pending":
            assert not task.done()
            assert "end" not in events and "cleanup" not in events
            assert not any(("run", role) in events for role in roles)
            release.set()
        return await task

    instance = controller_shell()
    instance.config = SimpleNamespace(debug_train_only=False, debug_rollout_only=False, fully_async=True, hybrid=False)
    instance._inference_recovery = SimpleNamespace(
        begin_sync=SimpleNamespace(remote=begin_sync),
        end_sync=SimpleNamespace(remote=lambda: events.append("end")),
    )
    instance.serve_dict = {
        role: SimpleNamespace(
            role=role,
            update_weights_fully_async=partial(submit, role),
            recv_weight_fully_async=partial(submit, role),
            get_step=get_step,
            set_step=lambda _step: _async_noop(),
            run=partial(events.append, ("run", role)),
        )
        for role in roles
    }
    instance._teacher_manager = None
    instance._pending_task_refs, instance._pending_task_refs_lock = [], threading.Lock()
    instance._restarting = False
    monkeypatch.setattr(instance, "_cleanup_s3_model_weights_after_init", lambda: events.append("cleanup"))
    monkeypatch.setattr(instance, "_report_error_to_metrics_service", lambda _error: None)
    monkeypatch.setattr(controller, "set_managed_opd_teacher_on_actor_service", lambda *_args: _async_noop())
    monkeypatch.setattr(controller.ray, "get", lambda value: value)
    monkeypatch.setattr(controller, "run", lambda coro: asyncio.run(drive(coro)))

    if outcome in roles:
        with pytest.raises(ValueError, match=f"initial-sync-{outcome.value}"):
            instance.training_loop()
        assert "end" not in events and "cleanup" not in events
        assert not any(("run", role) in events for role in roles)
    else:
        instance.training_loop()
        assert events.index("end") < events.index("cleanup")
        assert all(events.index("cleanup") < events.index(("run", role)) for role in roles)


def test_local_hybrid_reserves_actor_before_rollout_then_deploys_concurrently(monkeypatch):
    instance = controller_shell()
    instance.config = SimpleNamespace(model_source=SimpleNamespace(uri="/models/qwen"), fully_async=True, hybrid=True)
    instance.runtime_env = None
    instance._health_manager = SimpleNamespace(status=object())
    instance.serve_dict = {}
    allocated = []
    deployed = []
    deployment_barrier = threading.Barrier(2)
    executor_type = controller.concurrent.futures.ThreadPoolExecutor

    class PreparedService:
        def __init__(self, _cls, *, role, defer_deploy, **_kwargs):
            assert defer_deploy
            self.role = role
            self.pgs = (f"pg-{role}", [0], [0])
            allocated.append(role)

        def deploy(self):
            assert allocated == ["actor", "rollout"]
            deployment_barrier.wait(timeout=5)
            deployed.append(self.role)

    def deploy_executor(*args, **kwargs):
        # No concurrent PG requests before the larger actor group is reserved.
        assert allocated == ["actor", "rollout"]
        return executor_type(*args, **kwargs)

    monkeypatch.setattr(controller, "Service", PreparedService)
    monkeypatch.setattr(controller.concurrent.futures, "ThreadPoolExecutor", deploy_executor)
    monkeypatch.setattr(
        instance,
        "_start_model_prefetch",
        lambda _pgs: pytest.fail("local hybrid must not use S3 prefetch"),
    )
    service_args = [
        ("actor", object(), 8, None, None),
        ("rollout", object(), 1, None, None),
    ]

    assert instance._start_services(service_args) == []
    assert allocated == ["actor", "rollout"]
    assert sorted(deployed) == ["actor", "rollout"]
    assert set(instance.serve_dict) == {"actor", "rollout"}
