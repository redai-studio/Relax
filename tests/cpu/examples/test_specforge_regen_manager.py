# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Ray orchestration contracts with fake ObjectRefs and engine actors."""

import asyncio
import os
import signal
import threading
from types import SimpleNamespace

import pytest

from examples.specforge.regen import manager as module
from examples.specforge.regen.__main__ import parse_args, run_with_signals
from examples.specforge.regen.config import GenerationConfig
from examples.specforge.regen.managed import GenerationServerError, ManagedGeneration, ServerConfig


class Ref:
    def __init__(self, value=None, *, error=None, pending=False):
        self.value, self.error, self.pending = value, error, pending


@pytest.fixture
def fake_ray(monkeypatch):
    state = SimpleNamespace(
        connected=False, created=[], killed=[], removed=[], init=[], options=[], bundles=None, groups=[]
    )
    state.nodes = [
        {"Alive": True, "NodeManagerAddress": f"node-{i}", "Resources": {"CPU": 16, "GPU": 8, f"node:node-{i}": 1}}
        for i in range(4)
    ]
    state.hosts = None
    state.fail = None
    state.cancel = None

    class Engine:
        def __init__(self, rank, ctor):
            self.rank, self.ctor, self.calls = rank, ctor, []

        def __getattr__(self, method):
            def call(*args, **kwargs):
                self.calls.append((method, kwargs))
                if method == "_get_current_node_ip_and_free_port":
                    host = state.hosts[self.rank] if state.hosts else f"node-{self.rank}"
                    return Ref((host, kwargs["start_port"]), pending=state.fail == "ports")
                if method == "get_url":
                    return Ref(f"http://node-{self.rank}:{dict(self.calls)['init']['port']}")
                if method == "init" and state.fail == "init":
                    if state.cancel:
                        state.cancel.set()
                    return Ref(pending=True)
                return Ref(True)

            return SimpleNamespace(remote=call)

    class Actor:
        @staticmethod
        def options(**kwargs):
            state.options.append(kwargs)

            def create(args, *, rank, **ctor):
                if state.fail == "actor" and rank == 1:
                    raise RuntimeError("actor creation failed")
                engine = Engine(rank, ctor)
                state.created.append(engine)
                return engine

            return SimpleNamespace(remote=create)

    def initialize(**kwargs):
        state.init.append(kwargs)
        state.connected = True

    def pg(bundles, *, strategy):
        state.bundles, state.strategy = bundles, strategy
        group = SimpleNamespace(
            ready=lambda: Ref(True, pending=state.fail == "placement"), bundles=bundles, strategy=strategy
        )
        state.groups.append(group)
        return group

    def get(ref, **kwargs):
        if isinstance(ref, list):
            return [get(r) for r in ref]
        if ref.error:
            raise ref.error
        assert not ref.pending
        return ref.value

    def wait(refs, **kwargs):
        ready = [ref for ref in refs if not ref.pending][:1]
        if not ready and state.cancel:
            state.cancel.set()
        return ready, [ref for ref in refs if ref not in ready]

    monkeypatch.setattr(module.ray, "is_initialized", lambda: state.connected)
    monkeypatch.setattr(module.ray, "init", initialize)
    monkeypatch.setattr(module.ray, "nodes", lambda: state.nodes)
    monkeypatch.setattr(module.ray, "shutdown", lambda: setattr(state, "connected", False))
    monkeypatch.setattr(module.ray, "remote", lambda cls: Actor)
    monkeypatch.setattr(module.ray, "get", get)
    monkeypatch.setattr(module.ray, "wait", wait)
    monkeypatch.setattr(module.ray, "kill", state.killed.append)
    monkeypatch.setattr(module, "placement_group", pg)
    monkeypatch.setattr(module, "remove_placement_group", state.removed.append)
    monkeypatch.setattr(module, "placement_group_table", lambda pg: {"state": "REMOVED"})
    monkeypatch.setattr(module.secrets, "randbelow", lambda upper: 0)
    return state


def make_manager(config, cancel=None):
    return module.RegenManager(
        GenerationConfig("qwen-dflash", "model", "revision"), config, 4, cancel or threading.Event()
    )


@pytest.mark.parametrize("max_length", [None, 4096])
def test_manager_keeps_model_context_and_disables_silent_truncation(fake_ray, max_length):
    generation = GenerationConfig("qwen-dflash", "model", "revision", max_new_tokens=128, max_length=max_length)
    manager = module.RegenManager(generation, ServerConfig(1), 4, threading.Event())
    try:
        manager.start()
        overrides = fake_ray.created[0].ctor["sglang_overrides"]
        assert overrides["context_length"] == max_length
        assert overrides["allow_auto_truncate"] is False
    finally:
        manager.close()


@pytest.mark.parametrize("visible_devices", ["2,5", "GPU-example-a,GPU-example-b", "MIG-a/1/0,MIG-b/1/0"])
def test_manager_uses_shared_engines_and_complete_gpu_bundles(fake_ray, monkeypatch, visible_devices):
    monkeypatch.setenv("RAY_ADDRESS", "must-not-connect")
    monkeypatch.setenv("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", "1")
    manager = make_manager(ServerConfig(2))
    assert manager.start() == "http://node-0:20000"
    assert fake_ray.init == [{"address": "local"}]
    assert fake_ray.bundles == [{"CPU": 1, "GPU": 2}]
    assert fake_ray.strategy == "STRICT_PACK"
    options = fake_ray.options[0]
    assert options["num_gpus"] == 2 and options["max_concurrency"] == 2
    assert options["runtime_env"]["env_vars"]["RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"] == "0"
    # Arbitrary physical IDs assigned by Ray must map to logical devices 0,1.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible_devices)
    from relax.backends.sglang.sglang_engine import _compute_server_args

    kwargs, _ = _compute_server_args(
        manager.args, 0, "node-0:20002", 20001, "node-0", 20000, base_gpu_id=0, sglang_overrides=manager.overrides
    )
    assert kwargs["base_gpu_id"] == 0 and kwargs["tp_size"] == 2
    assert kwargs["load_format"] == "auto" and not kwargs["enable_memory_saver"]
    assert manager.engine_actor_cls is module.SGLangEngine
    manager.close()
    manager.close()
    assert fake_ray.killed == fake_ray.created and len(fake_ray.removed) == 1


def test_manager_multinode_starts_all_slots_and_only_exports_head(fake_ray):
    manager = make_manager(ServerConfig(8, nnodes=2, ray_address="auto"))
    manager.start()
    assert fake_ray.bundles == [{"CPU": 1, "GPU": 4}] * 2
    assert fake_ray.strategy == "STRICT_SPREAD"
    initializations = [dict(engine.calls)["init"] for engine in fake_ray.created]
    assert {cfg["dist_init_addr"] for cfg in initializations} == {"node-0:20002"}
    assert all(cfg["skip_router_registration"] and cfg["skip_dcs_registration"] for cfg in initializations)
    assert all(cfg["router_ip"] == "" and cfg["router_port"] == 0 for cfg in initializations)
    assert not any(method == "get_url" for method, _ in fake_ray.created[1].calls)
    manager.check_health()
    manager.close()
    assert len(fake_ray.killed) == 2 and len(fake_ray.removed) == 1


@pytest.mark.parametrize("stage", ["placement", "ports", "init", "actor"])
def test_manager_startup_failure_releases_only_owned_resources(fake_ray, stage):
    fake_ray.fail = stage
    manager = make_manager(ServerConfig(2, nnodes=2, ray_address="auto", startup_timeout=0.02))
    with pytest.raises((GenerationServerError, RuntimeError)):
        manager.start()
    assert set(fake_ray.killed) == set(fake_ray.created)
    assert len(fake_ray.removed) == 1 and not fake_ray.connected


@pytest.mark.parametrize("stage", ["placement", "ports", "init"])
def test_manager_startup_cancel_releases_resources(fake_ray, stage):
    fake_ray.fail = stage
    fake_ray.cancel = threading.Event()
    manager = make_manager(ServerConfig(1), fake_ray.cancel)
    with pytest.raises(GenerationServerError, match="cancelled"):
        manager.start()
    assert len(fake_ray.removed) == 1 and not fake_ray.connected
    assert set(fake_ray.killed) == set(fake_ray.created)


def test_manager_rejects_borrowed_ray_connection_without_disconnecting(fake_ray):
    fake_ray.connected = True
    manager = make_manager(ServerConfig(1))
    with pytest.raises(GenerationServerError, match="own Ray connection"):
        manager.start()
    manager.close()
    assert fake_ray.connected and not fake_ray.init and not fake_ray.created


async def test_managed_startup_cancellation_waits_for_start_thread(monkeypatch):
    started, finished = threading.Event(), threading.Event()
    instances = []

    class Manager:
        def __init__(self, generation, config, concurrency, cancel):
            self.cancel = cancel
            instances.append(self)

        def start(self):
            started.set()
            self.cancel.wait(5)
            finished.set()
            raise GenerationServerError("cancelled")

        def close(self):
            assert finished.is_set()

    monkeypatch.setattr(module, "RegenManager", Manager)
    server = ManagedGeneration(GenerationConfig("qwen-dflash", "model", "rev"), ServerConfig(1), 4)
    task = asyncio.create_task(server.__aenter__())
    assert await asyncio.to_thread(started.wait, 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished.is_set() and instances[0].cancel.is_set()


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
async def test_cli_signal_waits_for_cleanup_and_restores_handler(signum):
    old = signal.getsignal(signum)
    cleaned = False

    async def operation():
        nonlocal cleaned
        try:
            os.kill(os.getpid(), signum)
            await asyncio.Future()
        finally:
            await asyncio.sleep(0.01)
            cleaned = True

    assert await run_with_signals(operation()) == 128 + signum
    assert cleaned and signal.getsignal(signum) == old


@pytest.mark.parametrize("profile", ["qwen-dflash", "deepseek-v4-dspark"])
def test_cli_requires_managed_target_and_rejects_external_url(profile):
    argv = [
        "--profile",
        profile,
        "--target-model-path",
        "model",
        "--model-revision",
        "rev",
        "--data-path",
        "data.jsonl",
        "--output-dir",
        "out",
        "--sglang-tp-size",
        "1",
    ]
    assert str(parse_args(argv).output_dir) == "out"
    without_output = argv[: argv.index("--output-dir")] + argv[argv.index("--output-dir") + 2 :]
    assert parse_args(without_output).output_dir is None
    assert parse_args(argv).ray_address == "local"
    assert parse_args(argv).max_new_tokens == 32768
    assert parse_args(argv).max_length is None
    assert parse_args(argv + ["--max-length", "auto"]).max_length is None
    assert parse_args(argv + ["--max-length", "4096"]).max_length == 4096
    assert parse_args(argv + ["--max-new-tokens", "auto"]).max_new_tokens is None
    assert parse_args(argv + ["--max-new-tokens", "4096"]).max_new_tokens == 4096
    for invalid in ("0", "-1", "invalid"):
        with pytest.raises(SystemExit):
            parse_args(argv + ["--max-new-tokens", invalid])
    with pytest.raises(SystemExit):
        parse_args(argv + ["--server-url", "http://test"])
    with pytest.raises(SystemExit):
        parse_args(argv + ["--served-model-path", "remote-model"])


@pytest.mark.parametrize("profile,default_backend", [("deepseek-v4-dspark", "marlin"), ("qwen-dflash", "auto")])
@pytest.mark.parametrize("backend", [None, "auto", "triton"])
@pytest.mark.parametrize("entrypoint", ["cli", "python"])
def test_profile_moe_backend_reaches_each_engine(fake_ray, profile, default_backend, backend, entrypoint):
    generation = GenerationConfig(profile, "model", "revision")
    if entrypoint == "cli":
        argv = [
            "--profile",
            profile,
            "--target-model-path",
            "model",
            "--model-revision",
            "revision",
            "--data-path",
            "data.jsonl",
            "--output-dir",
            "out",
            "--sglang-tp-size",
            "1",
            "--sglang-num-replicas",
            "2",
        ]
        if backend is not None:
            argv.extend(["--sglang-moe-runner-backend", backend])
        parsed = parse_args(argv)
        config = ServerConfig(
            **{
                key: getattr(parsed, key if key == "ray_address" else f"sglang_{key}")
                for key in ServerConfig.__dataclass_fields__
            }
        )
    else:
        overrides = {} if backend is None else {"moe_runner_backend": backend}
        config = ServerConfig(tp_size=1, num_replicas=2, **overrides)
    manager = module.RegenManager(generation, config, 4, threading.Event())
    try:
        manager.start()
        assert len(fake_ray.created) == 2
        assert all(
            engine.ctor["sglang_overrides"]["moe_runner_backend"] == (default_backend if backend is None else backend)
            for engine in fake_ray.created
        )
    finally:
        manager.close()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tp_size": 0},
        {"tp_size": 3, "nnodes": 2, "ray_address": "auto"},
        {"tp_size": 2, "nnodes": 2},
        {"tp_size": 1, "startup_timeout": float("nan")},
    ],
)
def test_server_config_rejects_invalid_topology_and_timeouts(kwargs):
    with pytest.raises(ValueError):
        ServerConfig(**kwargs)


async def test_finish_thread_survives_repeated_cancellation():
    from examples.specforge.regen.managed import finish_thread

    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    def work():
        entered.set()
        release.wait(3)
        finished.set()

    operation = asyncio.create_task(asyncio.to_thread(work))
    waiter = asyncio.create_task(finish_thread(operation))
    assert await asyncio.to_thread(entered.wait, 2)
    try:
        waiter.cancel()
        await asyncio.sleep(0)
        waiter.cancel()
        await asyncio.sleep(0)
        assert not waiter.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert finished.is_set()


def test_manager_ray_initialization_failure_disconnects_owned_client(fake_ray, monkeypatch):
    def initialize(**kwargs):
        fake_ray.connected = True
        raise RuntimeError("connection failed")

    monkeypatch.setattr(module.ray, "init", initialize)
    manager = make_manager(ServerConfig(1))
    with pytest.raises(RuntimeError, match="connection failed"):
        manager.start()
    assert not fake_ray.connected and not fake_ray.created and not fake_ray.removed


@pytest.mark.parametrize("failure", ["placement", "disconnect"])
def test_manager_failed_cleanup_does_not_repeat_detached_ray_operations(fake_ray, monkeypatch, failure):
    manager = make_manager(ServerConfig(1))
    manager.start()
    operations = []

    def remove(pg):
        operations.append("remove")
        assert fake_ray.connected  # Calling Ray here after disconnect could auto-init it.
        if failure == "placement":
            raise RuntimeError("PG removal failed")

    def disconnect():
        operations.append("disconnect")
        fake_ray.connected = False
        if failure == "disconnect":
            raise RuntimeError("disconnect failed")

    monkeypatch.setattr(module, "remove_placement_group", remove)
    monkeypatch.setattr(module.ray, "shutdown", disconnect)
    with pytest.raises(RuntimeError):
        manager.close()
    manager.close()
    assert operations == ["remove", "disconnect"]
    assert manager.pg is None and not manager._owns_ray


def test_manager_startup_error_survives_failed_placement_cleanup(fake_ray, monkeypatch):
    fake_ray.fail = "actor"
    manager = make_manager(ServerConfig(2, nnodes=2, ray_address="auto"))

    def remove(pg):
        raise RuntimeError("cleanup failed")

    monkeypatch.setattr(module, "remove_placement_group", remove)
    with pytest.raises(RuntimeError, match="actor creation failed"):
        manager.start()
    assert not fake_ray.connected and manager.pg is None


@pytest.mark.parametrize("failure", ["startup", "body", "cleanup"])
async def test_managed_cleanup_preserves_primary_failure(monkeypatch, failure):
    class Manager:
        headers = {}
        urls = ["http://test"]

        def __init__(self, *args):
            pass

        def start(self):
            if failure == "startup":
                raise ValueError("startup failed")
            return "http://test"

        def close(self):
            raise RuntimeError("cleanup failed")

    monkeypatch.setattr(module, "RegenManager", Manager)
    server = ManagedGeneration(GenerationConfig("qwen-dflash", "model", "rev"), ServerConfig(1), 4)
    expected = RuntimeError if failure == "cleanup" else ValueError
    with pytest.raises(expected, match=f"{failure} failed"):
        async with server:
            if failure == "body":
                raise ValueError("body failed")


def test_independent_managers_spread_port_probes_within_bounded_windows(fake_ray, monkeypatch):
    choices = iter([0, 9900])
    monkeypatch.setattr(module.secrets, "randbelow", lambda upper: next(choices))
    urls = []
    for _ in range(2):
        manager = make_manager(ServerConfig(1))
        urls.append(manager.start())
        manager.close()
    assert len(set(urls)) == 2
    probes = [dict(engine.calls)["_get_current_node_ip_and_free_port"] for engine in fake_ray.created]
    assert probes == [
        {"start_port": 20000, "consecutive": 3, "max_port": 20099},
        {"start_port": 29900, "consecutive": 3, "max_port": 29999},
    ]


@pytest.mark.parametrize("nodes,tp,hosts", [(1, 1, ["same-host"] * 4), (2, 4, ["a", "b", "a", "b"])])
def test_multiple_replicas_have_independent_placement_ports_and_rendezvous(fake_ray, nodes, tp, hosts):
    replicas = 4 // nodes
    fake_ray.hosts = hosts
    manager = make_manager(ServerConfig(tp, nnodes=nodes, num_replicas=replicas, ray_address="auto"))
    manager.start()
    assert len(manager.urls) == replicas
    assert len(fake_ray.groups) == replicas
    assert all(len(group.bundles) == nodes for group in fake_ray.groups)
    assert all(
        bundle["GPU"] == tp // nodes and bundle["CPU"] == 1 for group in fake_ray.groups for bundle in group.bundles
    )
    configs = [dict(engine.calls)["init"] for engine in fake_ray.created]
    for rank, options in enumerate(fake_ray.options):
        placement = options["scheduling_strategy"]
        assert placement.placement_group is fake_ray.groups[rank // nodes]
        assert placement.placement_group_bundle_index == rank % nodes
        assert options["num_gpus"] == tp // nodes
        assert configs[rank]["dist_init_addr"] == configs[(rank // nodes) * nodes]["dist_init_addr"]
    assert len({configs[rank]["dist_init_addr"] for rank in range(0, 4, nodes)}) == replicas
    assert len({(cfg["host"], cfg["port"]) for cfg in configs}) == 4
    assert manager.overrides["max_running_requests"] == 4 // replicas
    manager.close()
    assert fake_ray.removed == fake_ray.groups and fake_ray.killed == fake_ray.created
    assert not fake_ray.connected


def test_capacity_rejects_gpu_fragmentation_before_creating_groups(fake_ray):
    fake_ray.nodes = [{"Alive": True, "Resources": {"CPU": 16, "GPU": 1}}] * 4
    manager = make_manager(ServerConfig(2, num_replicas=2, ray_address="auto"))
    with pytest.raises(GenerationServerError, match="node slot capacities"):
        manager.start()
    assert not fake_ray.groups and not fake_ray.connected


def test_cleanup_attempts_all_groups_when_one_removal_fails(fake_ray, monkeypatch):
    manager = make_manager(ServerConfig(1, num_replicas=3, ray_address="auto"))
    manager.start()

    def remove(group):
        fake_ray.removed.append(group)
        if group is fake_ray.groups[0]:
            raise RuntimeError("remove failed")

    monkeypatch.setattr(module, "remove_placement_group", remove)
    with pytest.raises(GenerationServerError, match="remove failed"):
        manager.close()
    manager.close()
    assert fake_ray.removed == fake_ray.groups
    assert fake_ray.killed == fake_ray.created and not fake_ray.connected


def test_shutdown_uses_one_deadline_for_all_replicas(fake_ray, monkeypatch):
    manager = make_manager(ServerConfig(1, num_replicas=3, ray_address="auto"))
    manager.start()
    clock, timeouts = [0.0], []
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])

    def get(ref, *, timeout):
        timeouts.append(timeout)
        clock[0] += timeout
        raise TimeoutError("shutdown timed out")

    monkeypatch.setattr(module.ray, "get", get)
    with pytest.raises(GenerationServerError, match="shutdown timed out"):
        manager.close()
    assert timeouts == [40.0, 0, 0]
    assert fake_ray.killed == fake_ray.created and fake_ray.removed == fake_ray.groups


def test_concurrency_must_cover_each_replica():
    with pytest.raises(ValueError, match="concurrency"):
        make_manager(ServerConfig(1, num_replicas=5))


def test_multinode_replica_plan_avoids_stranding_last_group(fake_ray):
    fake_ray.nodes = fake_ray.nodes[:3]
    for node in fake_ray.nodes:
        node["Resources"]["GPU"] = 2
    manager = make_manager(ServerConfig(2, nnodes=2, num_replicas=3, ray_address="auto"))
    manager.start()
    usage = {}
    for group in fake_ray.groups:
        selected = [next(key for key in bundle if key.startswith("node:")) for bundle in group.bundles]
        assert len(set(selected)) == 2
        for key in selected:
            usage[key] = usage.get(key, 0) + 1
    assert sorted(usage.values()) == [2, 2, 2]
    manager.close()


def test_cleanup_waits_until_owned_placement_groups_are_removed(fake_ray, monkeypatch):
    manager = make_manager(ServerConfig(1, num_replicas=2, ray_address="auto"))
    manager.start()
    polls = []

    def table(group):
        polls.append(group)
        return {"state": "CREATED" if len(polls) <= 2 else "REMOVED"}

    monkeypatch.setattr(module, "placement_group_table", table)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    manager.close()
    assert len(polls) == 4 and not fake_ray.connected
    assert fake_ray.removed == fake_ray.groups


def test_cleanup_bounds_placement_removal_and_disconnects(fake_ray, monkeypatch):
    manager = make_manager(ServerConfig(1))
    manager.start()
    clock = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(module.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setattr(module, "placement_group_table", lambda group: {"state": "REMOVING"})
    with pytest.raises(GenerationServerError, match="releasing target placement groups"):
        manager.close()
    assert 10 <= clock[0] < 11 and not fake_ray.connected
    manager.close()
    assert len(fake_ray.removed) == 1
