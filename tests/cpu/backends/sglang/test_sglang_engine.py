# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import argparse
import copy
import ctypes
import functools
import json
import multiprocessing
import os
import signal
import sys
import time
from dataclasses import make_dataclass
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import psutil
import pytest
from safetensors.numpy import save_file
from sglang.srt.arg_groups import serving_hook
from sglang.srt.observability import trace

import relax.utils
from relax.backends.sglang import model_launch_adapters
from relax.backends.sglang.admin_auth import get_engine_admin_headers, prepare_rollout_admin_key
from relax.backends.sglang.arguments import ServerArgs, add_sglang_arguments
from relax.backends.sglang.weight_loader import EXPERT_SLICE_LOADER, NATIVE_SYNC_FENCE_LOADER
from relax.distributed.replay_manager.backend.sglang import run_reference_detokenizer, run_reference_scheduler
from relax.utils.env import Envs
from relax.utils.opd.opd_utils import build_teacher_engine_args, build_teacher_overrides
from tests.cpu.backends.sglang.test_router_registration import sglang_engine_module as sglang_engine_module


@pytest.mark.parametrize(
    ("policy", "overrides", "error"),
    [
        (True, {}, None),
        (False, {}, None),
        (True, {"load_format": "auto"}, "dummy initialization"),
        (True, {"model_path": "other"}, "model_path"),
    ],
)
def test_qwen4_ple_preload_is_scoped_to_policy_engines(
    monkeypatch, sglang_engine_module, tmp_path, policy, overrides, error
):
    module = sglang_engine_module
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    args = SimpleNamespace(
        hf_checkpoint=str(tmp_path),
        sglang_router_ip=None,
        sglang_router_port=None,
        rollout_external=False,
        train_backend="megatron",
        optimize_routing_replay=False,
        sglang_external_model_package=None,
        warm_hf_checkpoint_page_cache=False,
        sglang_qwen4_preload_ple=True,
        qwen_ple_skip_frozen_sync=True,
        sglang_load_format="dummy",
        _fsdp_turbo_policy_engine=policy,
    )
    engine = module.SGLangEngine(args, rank=0)
    monkeypatch.setattr(module.Envs, "RELAX_OPD_PER_POS_TOKEN_IDS", False, raising=False)
    monkeypatch.setattr(module, "ServerArgs", SimpleNamespace)
    launch = Mock()
    monkeypatch.setattr(module, "launch_server_process", launch)
    server = dict(
        host="localhost",
        port=8001,
        node_rank=0,
        model_path=f"{tmp_path}/.",
        load_format="dummy",
        dp_size=1,
        qwen4_preload_ple=True,
    )
    server.update(overrides)
    monkeypatch.setattr(module, "_compute_server_args", lambda *a, **kw: (server, []))
    monkeypatch.setattr(engine, "get_pid_and_node_id", lambda: {}, raising=False)
    options = dict(skip_router_registration=True, skip_dcs_registration=True)
    if error:
        with pytest.raises(ValueError, match=error):
            engine.init("localhost:8000", 8001, 8002, **options)
        launch.assert_not_called()
        return
    engine.init("localhost:8000", 8001, 8002, **options)
    assert vars(launch.call_args.args[0]).get("qwen4_preload_ple", False) is policy


@pytest.mark.parametrize(
    ("role", "loss_type", "lora_rank", "merged", "expected"),
    [
        ("other_model", "policy_loss", 0, False, "1"),
        ("policy", "policy_loss", 0, False, "0"),
        ("s3_stream", "policy_loss", 0, False, "0"),
        ("external", "policy_loss", 0, False, "reject"),
        ("attach", "policy_loss", 0, False, "reject"),
        ("external", "policy_loss", 8, False, "1"),
        ("policy", "policy_loss", 8, True, "0"),
        ("policy", "policy_loss", 8, False, None),
        ("rollout_only", "policy_loss", 0, False, "1"),
        ("policy", "sft", 0, False, "0"),
        ("teacher", "policy_loss", 0, False, "1"),
        ("delta_teacher", "policy_loss", 0, False, "0"),
    ],
)
def test_minimax_policy_passes_fusion_override_at_launch(
    monkeypatch, sglang_engine_module, tmp_path, role, loss_type, lora_rank, merged, expected
):
    module = sglang_engine_module
    model_type = "qwen3" if role == "other_model" else "minimax_m3_vl"
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    args = SimpleNamespace(
        hf_checkpoint=str(tmp_path),
        teacher_hf_checkpoint=str(tmp_path),
        sglang_router_ip=None,
        sglang_router_port=None,
        rollout_external=role == "external",
        opd_teacher_delta_dir="/bank" if role == "delta_teacher" else None,
        loss_type=loss_type,
        sft_predict_interval=1 if loss_type == "sft" else None,
        debug_rollout_only=role == "rollout_only",
        lora_rank=lora_rank,
        lora_merge_mode=merged,
        train_backend="megatron",
        optimize_routing_replay=False,
        sglang_external_model_package=None,
        warm_hf_checkpoint_page_cache=False,
    )
    server_args = dict(
        host="localhost", port=1234, node_rank=0, model_path=args.hf_checkpoint, load_format="auto", dp_size=1
    )
    if role in ("s3_stream", "attach"):
        args.model_source = module.ModelSource("s3://bucket/policy/")
        args.hf_checkpoint = args.model_source.uri
        server_args.update(model_path=args.model_source.uri, load_format="runai_streamer")
        monkeypatch.setattr(
            module,
            "resolve_s3_model_metadata_to_shm",
            lambda path, args: str(tmp_path) if path == args.model_source.uri else path,
        )
    if role in ("teacher", "delta_teacher"):
        overrides = build_teacher_overrides(args)
        args = build_teacher_engine_args(args, overrides)
        server_args.update(overrides)
    engine = module.SGLangEngine(args, rank=0)
    monkeypatch.setattr(module, "_compute_server_args", lambda *args, **kwargs: (server_args, []))
    monkeypatch.setattr(engine, "get_pid_and_node_id", lambda: {}, raising=False)
    monkeypatch.setattr(engine, "_init_external", Mock())
    if expected is None:
        monkeypatch.delenv("SGLANG_OPT_FUSE_MINIMAX_QKV_INDEX", raising=False)
    else:
        monkeypatch.setenv("SGLANG_OPT_FUSE_MINIMAX_QKV_INDEX", "1")
    monkeypatch.setattr(module.Envs, "RELAX_OPD_PER_POS_TOKEN_IDS", False, raising=False)
    monkeypatch.setattr(module, "ServerArgs", SimpleNamespace)
    inherited = []

    def launch(server, **kwargs):
        if role == "s3_stream":
            assert server.model_path == args.model_source.uri
            assert server.tokenizer_path == str(tmp_path)
        inherited.append(os.getenv("SGLANG_OPT_FUSE_MINIMAX_QKV_INDEX"))

    monkeypatch.setattr(module, "launch_server_process", launch)

    options = dict(host="localhost", skip_router_registration=True, skip_dcs_registration=True)
    if role == "attach":
        options["init_external_kwargs"] = {"external_engine_need_check_fields": ["tp_size"]}
    if expected == "reject":
        with pytest.raises(ValueError, match="--rollout-external"):
            engine.init("localhost:8000", 8001, 8002, **options)
        engine._init_external.assert_not_called()
        assert not inherited
        return
    engine.init("localhost:8000", 8001, 8002, **options)
    if args.rollout_external:
        engine._init_external.assert_called_once()
        assert os.environ["SGLANG_OPT_FUSE_MINIMAX_QKV_INDEX"] == expected
    else:
        assert inherited == [expected]


@pytest.mark.parametrize(
    ("external", "rollout_only", "policy", "adapter_mode", "expected"),
    [
        (False, False, True, False, "0"),
        (False, False, True, True, "0"),
        (False, True, True, False, "1"),
        (True, False, True, False, "1"),
        (False, False, False, False, "1"),
    ],
)
def test_deepseek_v41_disables_cached_projections_for_local_weight_updates(
    monkeypatch, tmp_path, external, rollout_only, policy, adapter_mode, expected
):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
    monkeypatch.setenv("SGLANG_OPT_DEEPGEMM_HC_PRENORM", "1")
    args = argparse.Namespace(
        debug_rollout_only=rollout_only, lora_rank=8 if adapter_mode else 0, lora_adapter_mode=adapter_mode
    )
    for adapter in model_launch_adapters(str(tmp_path), hook="configure_weight_reload"):
        adapter.configure_weight_reload(args, {}, is_policy_engine=policy, external=external)

    assert os.environ["SGLANG_OPT_DEEPGEMM_HC_PRENORM"] == expected


def _shutdown_process_case(module, zombie):
    # A separate subreaper owns adopted descendants; pytest and PID 1 never
    # acquire the deliberately unreaped zombie used by this regression.
    assert ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) == 0  # PR_SET_CHILD_SUBREAPER
    subreaper_pid = os.getpid()
    context = multiprocessing.get_context("fork")

    def interrupted(*_args):
        raise TimeoutError("Subreaper interrupted; cleaning up descendants")

    signal.signal(signal.SIGTERM, interrupted)

    def exercise():
        receiver, sender = context.Pipe(duplex=False)

        def server():
            child = os.fork()
            if child == 0:
                while True:
                    signal.pause()
            sender.send(child)
            while True:
                signal.pause()

        process = context.Process(target=server)
        process.start()
        assert receiver.poll(2), "Server did not publish its child"
        child = psutil.Process(receiver.recv())

        def terminate_owned_tree(owned, *, timeout):
            assert owned is process
            if zombie:
                child.kill()
            process.kill()
            process.join(timeout=2)
            assert not process.is_alive()
            deadline = time.monotonic() + 2
            expected = psutil.STATUS_ZOMBIE if zombie else psutil.STATUS_SLEEPING
            while child.ppid() != subreaper_pid or child.status() != expected:
                assert time.monotonic() < deadline, "Descendant was not adopted in the expected state"
                time.sleep(0.01)
            assert child.is_running()  # psutil also reports this for real zombies.

        engine = module.SGLangEngine(SimpleNamespace(rollout_external=False), rank=0)
        engine.process = process
        engine.server_host, engine.server_port = "127.0.0.1", 0
        engine.unregister_from_router = lambda **_kwargs: None
        # Isolate the process shutdown boundary using actual signals and ownership;
        # process discovery, status, wait_procs and the product method are real.
        module.stop_server_process = terminate_owned_tree
        try:
            if zombie:
                engine.shutdown_for_recovery(timeout=0.1)
            else:
                with pytest.raises(RuntimeError, match="SGLang server processes did not exit"):
                    engine.shutdown_for_recovery(timeout=0.1)
                assert child.status() == psutil.STATUS_SLEEPING
        finally:
            engine.process = None

    caller = context.Process(target=exercise)
    try:
        caller.start()
        caller.join(timeout=6)
        assert not caller.is_alive(), "Shutdown subprocess timed out"
        assert caller.exitcode == 0
    finally:
        # This disposable subreaper owns all descendants even if an assertion
        # failed before publishing their PIDs. Kill, then reap every child.
        deadline = time.monotonic() + 3
        while True:
            descendants = psutil.Process().children(recursive=True)
            for process in descendants:
                try:
                    process.kill()
                except psutil.NoSuchProcess:
                    pass
            try:
                pid, _ = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            assert time.monotonic() < deadline, "Experiment children were not reaped"
            if not pid:
                time.sleep(0.01)
        assert not any(process.is_running() for process in descendants)


@pytest.mark.skipif(sys.platform != "linux", reason="Requires Linux child subreaper and fork")
@pytest.mark.parametrize("zombie", [True, False], ids=["exited-zombie", "live-orphan"])
def test_sglang_engine_shutdown_for_recovery_counts_only_running_processes(sglang_engine_module, zombie):
    process = multiprocessing.get_context("fork").Process(
        target=_shutdown_process_case, args=(sglang_engine_module, zombie)
    )
    process.start()
    try:
        process.join(timeout=12)
        assert not process.is_alive(), "Isolated subreaper timed out"
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=3)
        process.close()


def test_colocate_shutdown_owns_server_during_health_wait(monkeypatch, sglang_engine_module):
    module = sglang_engine_module
    engine = module.SGLangEngine(SimpleNamespace(colocate=True, rollout_external=False), rank=1)
    process = Mock(pid=123)
    stop = Mock()
    monkeypatch.setattr(module.multiprocessing, "set_start_method", Mock())
    monkeypatch.setattr(module.multiprocessing, "Process", Mock(return_value=process))
    monkeypatch.setattr(module, "stop_server_process", stop)

    monkeypatch.setattr(module.Envs, "RELAX_OPTIMIZE_ROUTING_REPLAY", False, raising=False)
    monkeypatch.setattr(module.Envs, "RELAX_OPD_PER_POS_TOKEN_IDS", False, raising=False)

    def stop_during_wait(*args, **kwargs):
        engine.shutdown(wait_for_exit=2)
        stop.assert_called_once_with(process, timeout=2)
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr(module.requests.Session, "get", stop_during_wait)
    with pytest.raises(RuntimeError, match="cancelled"):
        module.launch_server_process(
            SimpleNamespace(node_rank=0, api_key=None, url=lambda: "http://test"),
            on_started=engine._set_server_process,
            process_lock=engine._process_lock,
            cancel_event=engine._startup_cancel,
        )
    process.start.assert_called_once()
    assert engine.process is None


@pytest.mark.parametrize("node_rank,gated", [(0, False), (1, False), (0, True)])
def test_launch_server_process_only_waits_for_ungated_head(monkeypatch, sglang_engine_module, node_rank, gated):
    module = sglang_engine_module
    events = []

    process = Mock()
    process.start.side_effect = lambda: events.append("start")
    process.is_alive.return_value = True
    multiprocessing = SimpleNamespace(set_start_method=Mock(), Process=Mock(return_value=process))

    wait = Mock(side_effect=lambda **_kwargs: events.append("wait"))
    monkeypatch.setattr(module, "multiprocessing", multiprocessing)
    monkeypatch.setattr(module, "_wait_server_healthy", wait)
    monkeypatch.setattr(module.os, "getpid", lambda: 123)
    monkeypatch.setattr(module.Envs, "RELAX_OPTIMIZE_ROUTING_REPLAY", False, raising=False)
    monkeypatch.setattr(module.Envs, "RELAX_OPD_PER_POS_TOKEN_IDS", False, raising=False)
    server_args = SimpleNamespace(node_rank=node_rank, url=lambda: "http://worker:8000", api_key="api_key")

    gate = Mock() if gated else None
    assert module.launch_server_process(server_args, launch_gate=gate) is process

    multiprocessing.set_start_method.assert_called_once_with("spawn", force=True)
    multiprocessing.Process.assert_called_once_with(
        target=module._launch_server_with_patches, args=(server_args, 123, False, gate, False, None)
    )
    process.start.assert_called_once_with()
    if node_rank == 0 and not gated:
        assert events == ["start", "wait"]
        wait.assert_called_once()
        assert wait.call_args.kwargs["base_url"] == "http://worker:8000"
        assert wait.call_args.kwargs["api_key"] == "api_key"
        assert wait.call_args.kwargs["is_process_alive"]()
        process.is_alive.assert_called_once_with()
    else:
        assert events == ["start"]
        wait.assert_not_called()


@pytest.mark.parametrize("nodes,ip,expected", [(1, "", ""), (2, "", "192.0.2.2"), (2, "192.0.2.3", "192.0.2.3")])
def test_genrm_child_waits_for_ownership_before_launch(monkeypatch, sglang_engine_module, nodes, ip, expected):
    module = sglang_engine_module
    events = []
    monkeypatch.setenv("HOST_IP", "192.0.2.1")
    monkeypatch.setenv("SGLANG_HOST_IP", ip)
    monkeypatch.setattr(module, "get_host_info", lambda: ("worker", "192.0.2.2"))
    monkeypatch.setattr(module, "multiprocessing", Mock())
    monkeypatch.setattr(module.os, "setsid", lambda: events.append("session"))
    monkeypatch.setattr(module.Envs, "RELAX_OPTIMIZE_ROUTING_REPLAY", False, raising=False)
    monkeypatch.setattr(sys.modules["sglang.srt.utils"], "kill_itself_when_parent_died", lambda: None, raising=False)
    server = ModuleType("sglang.srt.entrypoints.http_server")
    server.launch_server = lambda *args, **kwargs: events.append(("launch", os.environ["SGLANG_HOST_IP"]))
    monkeypatch.setitem(sys.modules, server.__name__, server)
    gate = SimpleNamespace(acquire=lambda: events.append("gate"))
    module._launch_server_with_patches(SimpleNamespace(nnodes=nodes), os.getppid(), launch_gate=gate)
    assert events == ["session", "gate", ("launch", expected)]


def test_launch_server_process_uses_env_admin_key_for_health_flush(monkeypatch, sglang_engine_module):
    module = sglang_engine_module
    process = Mock()
    process.start = Mock()
    process.is_alive.return_value = True
    multiprocessing = SimpleNamespace(set_start_method=Mock(), Process=Mock(return_value=process))
    wait = Mock()
    monkeypatch.setattr(module, "multiprocessing", multiprocessing)
    monkeypatch.setattr(module, "_wait_server_healthy", wait)
    monkeypatch.setattr(module.os, "getpid", lambda: 123)
    monkeypatch.setattr(module.Envs, "RELAX_OPTIMIZE_ROUTING_REPLAY", False, raising=False)
    monkeypatch.setattr(module.Envs, "RELAX_OPD_PER_POS_TOKEN_IDS", False, raising=False)
    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "env-admin-key")
    server_args = SimpleNamespace(node_rank=0, url=lambda: "http://worker:8000", api_key="api-key")

    module.launch_server_process(server_args)

    assert wait.call_args.kwargs["api_key"] == "api-key"
    assert wait.call_args.kwargs["admin_api_key"] == "env-admin-key"


@pytest.mark.parametrize(
    ("routing_replay", "memory_history", "parent_alive", "references", "reference_publication", "disaggregation_mode"),
    [
        (False, False, True, False, False, "null"),
        (True, False, True, False, False, "null"),
        (False, True, True, False, False, "null"),
        (True, True, True, False, False, "null"),
        (False, False, False, False, False, "null"),
        (False, True, False, False, False, "null"),
        (False, False, True, True, True, "null"),
        (True, False, True, True, True, "null"),
        (False, True, True, True, True, "null"),
        (False, False, True, True, False, "prefill"),
    ],
    ids=[
        "plain-launch",
        "routing-replay",
        "memory-history",
        "routing-replay-and-memory-history",
        "parent-exited",
        "memory-history-parent-exited",
        "references",
        "references-optimized",
        "memory-history-references",
        "pd-native",
    ],
)
def test_server_child_installs_parent_guard_before_check_and_preserves_patches(
    monkeypatch,
    sglang_engine_module,
    routing_replay,
    memory_history,
    parent_alive,
    references,
    reference_publication,
    disaggregation_mode,
):
    module = sglang_engine_module
    events = []
    http_server = ModuleType("sglang.srt.entrypoints.http_server")
    http_server.launch_server = Mock(side_effect=lambda *_args, **_kwargs: events.append("launch"))
    monkeypatch.setitem(sys.modules, "sglang.srt.entrypoints.http_server", http_server)
    monkeypatch.setattr(
        sys.modules["sglang.srt.utils"],
        "kill_itself_when_parent_died",
        lambda: events.append("guard"),
        raising=False,
    )

    route_install = Mock(side_effect=lambda: events.append("route"))
    memory_snapshot = ModuleType("relax.backends.sglang.memory_snapshot")
    memory_snapshot.install_dump_memory_snapshot_route = route_install
    monkeypatch.setitem(sys.modules, memory_snapshot.__name__, memory_snapshot)

    def getppid():
        events.append("parent_check")
        return 123 if parent_alive else 1

    monkeypatch.setattr(module.os, "getppid", getppid)
    monkeypatch.setattr(module.Envs, "RELAX_OPTIMIZE_ROUTING_REPLAY", routing_replay, raising=False)
    monkeypatch.setattr(module.Envs, "RELAX_SGLANG_RECORD_MEMORY_HISTORY", memory_history, raising=False)
    monkeypatch.setattr(module.Envs, "RELAX_REPLAY_REFERENCES", references)
    server_args = SimpleNamespace(disaggregation_mode=disaggregation_mode, nnodes=1)
    module._launch_server_with_patches(server_args, 123, reference_publication)

    if parent_alive:
        expected = ["guard", "parent_check"]
        if memory_history:
            expected.append("route")
        expected.append("launch")
        assert events == expected
        # functools.partial never defines __eq__, so compare the chain
        # structurally: what the scheduler entry is, and what memory history
        # wrapped it with.
        expected_entry = None
        if reference_publication:
            expected_entry = run_reference_scheduler
        elif routing_replay:
            expected_entry = module._patched_run_scheduler_process
        http_server.launch_server.assert_called_once()
        assert http_server.launch_server.call_args.args == (server_args,)
        call_kwargs = http_server.launch_server.call_args.kwargs
        assert call_kwargs.get("run_detokenizer_process_func") is (
            run_reference_detokenizer if reference_publication else None
        )
        scheduler_func = call_kwargs.get("run_scheduler_process_func")
        if memory_history:
            # Memory history is its own layer, wrapping even the reference
            # scheduler (previously it was silently skipped by it).
            assert isinstance(scheduler_func, functools.partial)
            assert scheduler_func.func is module._run_scheduler_with_memory_history
            assert scheduler_func.keywords == {"scheduler_entrypoint": expected_entry}
        else:
            assert scheduler_func is expected_entry
        if memory_history:
            route_install.assert_called_once_with()
        else:
            route_install.assert_not_called()
    else:
        assert events == ["guard", "parent_check"]
        http_server.launch_server.assert_not_called()
        route_install.assert_not_called()


@pytest.mark.parametrize("routing_replay", [False, True], ids=["plain", "routing-replay"])
def test_patched_run_scheduler_process_applies_routing_replay(monkeypatch, sglang_engine_module, routing_replay):
    module = sglang_engine_module
    monkeypatch.setattr(module.Envs, "RELAX_OPTIMIZE_ROUTING_REPLAY", routing_replay, raising=False)
    monkeypatch.setattr(module.Envs, "RELAX_SGLANG_RECORD_MEMORY_HISTORY", False, raising=False)

    routing_events = []
    routing_patch = ModuleType("relax.backends.sglang.routing_replay_patch")
    routing_patch.apply_patch = lambda: routing_events.append("apply")
    monkeypatch.setitem(sys.modules, routing_patch.__name__, routing_patch)

    scheduler = ModuleType("sglang.srt.managers.scheduler")
    scheduler.run_scheduler_process = lambda *args, **kwargs: routing_events.append("run")
    monkeypatch.setitem(sys.modules, scheduler.__name__, scheduler)

    assert module._patched_run_scheduler_process(1, config="x") is None
    assert routing_events == (["apply", "run"] if routing_replay else ["run"])


@pytest.mark.parametrize(
    ("memory_history", "fails", "with_entrypoint"),
    [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, False, True),
        (True, True, True),
    ],
    ids=[
        "plain",
        "memory-history",
        "memory-history-scheduler-crash",
        "memory-history-reference-entry",
        "memory-history-reference-crash",
    ],
)
def test_run_scheduler_with_memory_history_composes(
    monkeypatch, sglang_engine_module, memory_history, fails, with_entrypoint
):
    """Recording is its own layer: it wraps the plain scheduler entry, an
    explicitly chained entrypoint (the reference scheduler previously skipped
    recording silently), and dumps while a crash is still unwinding."""
    module = sglang_engine_module
    monkeypatch.setattr(module.Envs, "RELAX_SGLANG_RECORD_MEMORY_HISTORY", memory_history, raising=False)
    monkeypatch.setattr(module.Envs, "RELAX_OPTIMIZE_ROUTING_REPLAY", False, raising=False)

    recorder = Mock()
    recorder.start.return_value = True
    memory_snapshot = ModuleType("relax.backends.sglang.memory_snapshot")
    memory_snapshot.scheduler_card_selected = Mock(return_value=True)
    memory_snapshot.install_crash_dump_on_scheduler_class = Mock(return_value=True)
    memory_snapshot.SGLangMemoryHistory = Mock()
    memory_snapshot.SGLangMemoryHistory.from_env.return_value = recorder
    monkeypatch.setitem(sys.modules, memory_snapshot.__name__, memory_snapshot)

    native_calls = []
    scheduler = ModuleType("sglang.srt.managers.scheduler")

    def run_scheduler_process(server_args, port_args, gpu_id, tp_rank, pipe_writer):
        native_calls.append("native")
        if fails:
            raise RuntimeError("scheduler crashed")

    scheduler.run_scheduler_process = run_scheduler_process
    monkeypatch.setitem(sys.modules, scheduler.__name__, scheduler)

    entry_calls = []

    def reference_entrypoint(*args, **kwargs):
        entry_calls.append("entry")
        if fails:
            raise RuntimeError("scheduler crashed")

    def call():
        module._run_scheduler_with_memory_history(
            "server-args",
            "port-args",
            3,
            1,
            "writer",
            scheduler_entrypoint=reference_entrypoint if with_entrypoint else None,
        )

    if fails:
        with pytest.raises(RuntimeError, match="scheduler crashed"):
            call()
        if memory_history:
            recorder.dump_on_error.assert_called_once_with()
    else:
        assert call() is None
        recorder.dump_on_error.assert_not_called()

    # The chained entrypoint replaces the native one; otherwise the native
    # scheduler runs directly.
    assert entry_calls == (["entry"] if with_entrypoint else [])
    assert native_calls == ([] if with_entrypoint else ["native"])

    if memory_history:
        memory_snapshot.SGLangMemoryHistory.from_env.assert_called_once_with()
        recorder.start.assert_called_once_with()
        # The scheduler's gpu_id (third positional parameter on every pinned
        # sglang release) drives the card filter.
        memory_snapshot.scheduler_card_selected.assert_called_once_with(3)
        memory_snapshot.install_crash_dump_on_scheduler_class.assert_called_once_with(recorder)
    else:
        memory_snapshot.SGLangMemoryHistory.from_env.assert_not_called()
        recorder.start.assert_not_called()
        memory_snapshot.scheduler_card_selected.assert_not_called()


def test_run_scheduler_with_memory_history_skips_unselected_cards(monkeypatch, sglang_engine_module):
    module = sglang_engine_module
    monkeypatch.setattr(module.Envs, "RELAX_SGLANG_RECORD_MEMORY_HISTORY", True, raising=False)
    monkeypatch.setattr(module.Envs, "RELAX_OPTIMIZE_ROUTING_REPLAY", False, raising=False)

    native_calls = []
    scheduler = ModuleType("sglang.srt.managers.scheduler")
    scheduler.run_scheduler_process = lambda server_args, port_args, gpu_id, tp_rank, pipe_writer: native_calls.append(
        "native"
    )
    monkeypatch.setitem(sys.modules, scheduler.__name__, scheduler)

    memory_snapshot = ModuleType("relax.backends.sglang.memory_snapshot")
    memory_snapshot.scheduler_card_selected = Mock(return_value=False)
    memory_snapshot.install_crash_dump_on_scheduler_class = Mock(return_value=False)
    memory_snapshot.SGLangMemoryHistory = Mock()
    monkeypatch.setitem(sys.modules, memory_snapshot.__name__, memory_snapshot)

    module._run_scheduler_with_memory_history("server-args", "port-args", 4, 0, "writer")
    memory_snapshot.scheduler_card_selected.assert_called_once_with(4)
    memory_snapshot.SGLangMemoryHistory.from_env.assert_not_called()
    assert native_calls == ["native"]


@pytest.mark.parametrize(
    ("layout", "args", "kwargs"),
    [
        # sglang v0.5.21 / v1.0.0: gpu_id is the third positional parameter.
        (
            "modern",
            ("server-args", "port-args", 4, 0, 0, None, "writer"),
            {},
        ),
        (
            "modern",
            ("server-args", "port-args"),
            {"gpu_id": 5, "tp_rank": 1, "pp_rank": 0, "dp_rank": None, "pipe_writer": "w"},
        ),
        # sglang v0.5.15: CP/DP/EP ranks sit between tp_rank and pp_rank.
        (
            "0515",
            ("server-args", "port-args", 7, 2, 0, 0, 0, 0, None, "writer"),
            {},
        ),
    ],
    ids=["modern-positional", "modern-keyword", "0515-positional"],
)
def test_extract_scheduler_gpu_id_binds_pinned_sglang_signatures(
    monkeypatch, sglang_engine_module, layout, args, kwargs
):
    module = sglang_engine_module
    # Pin the visible-device env so the index-to-card mapping is a no-op
    # (unset var keeps the id as-is) regardless of the host running the suite.
    monkeypatch.setattr(module.device_utils, "get_visible_devices_env_var", lambda: "CUDA_VISIBLE_DEVICES")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def run_modern(server_args, port_args, gpu_id, tp_rank, pp_rank, dp_rank, pipe_writer):
        pass

    def run_0515(
        server_args, port_args, gpu_id, tp_rank, attn_cp_rank, moe_dp_rank, moe_ep_rank, pp_rank, dp_rank, pipe_writer
    ):
        pass

    entrypoint = run_modern if layout == "modern" else run_0515
    expected = kwargs.get("gpu_id") or args[2]
    assert module._extract_scheduler_gpu_id(entrypoint, args, kwargs) == expected


def test_extract_scheduler_gpu_id_falls_back_to_base_plus_tp_rank(monkeypatch, sglang_engine_module):
    """Older layouts without a gpu_id parameter keep the base + tp_rank
    approximation (exact for single-node TP), and so do unbindable calls."""
    module = sglang_engine_module

    def run_legacy(server_args, port_args, tp_rank, pipe_writer):
        pass

    monkeypatch.setattr(module.device_utils, "get_visible_devices_env_var", lambda: "CUDA_VISIBLE_DEVICES")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(module.Envs, "RELAX_SGLANG_BASE_GPU_ID", 8, raising=False)
    assert module._extract_scheduler_gpu_id(run_legacy, ("server-args", "port-args", 3, "writer"), {}) == 11
    assert module._extract_scheduler_gpu_id(run_legacy, ("server-args", "port-args", "writer"), {"tp_rank": 3}) == 11


def test_extract_scheduler_gpu_id_maps_visible_device_index_to_physical_card(monkeypatch, sglang_engine_module):
    """``run_scheduler_process``'s ``gpu_id`` is an index into the process's
    visible device list (``CUDA_VISIBLE_DEVICES=4,5`` -> 0/1;
    ``SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS`` -> always 0), while
    ``RELAX_PROFILE_RANKS`` selects host card numbers: translate through the
    visible list when it holds plain indices; UUID lists and unset vars keep
    the local index."""
    module = sglang_engine_module

    def run_modern(server_args, port_args, gpu_id, tp_rank, pp_rank, dp_rank, pipe_writer):
        pass

    monkeypatch.setattr(module.device_utils, "get_visible_devices_env_var", lambda: "CUDA_VISIBLE_DEVICES")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
    assert module._extract_scheduler_gpu_id(run_modern, ("s", "p", 0, 0, 0, None, "w"), {}) == 4
    assert module._extract_scheduler_gpu_id(run_modern, ("s", "p", 1, 1, 0, None, "w"), {}) == 5
    # A single visible card (one device per process) maps every scheduler's
    # gpu_id=0 to that host card.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6")
    assert module._extract_scheduler_gpu_id(run_modern, ("s", "p", 0, 0, 0, None, "w"), {}) == 6
    # Unset: gpu_id already is the host card number.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert module._extract_scheduler_gpu_id(run_modern, ("s", "p", 4, 0, 0, None, "w"), {}) == 4
    # GPU-UUID entries and out-of-range ids keep the local index as-is.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaa,GPU-bbbb")
    assert module._extract_scheduler_gpu_id(run_modern, ("s", "p", 1, 1, 0, None, "w"), {}) == 1
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
    assert module._extract_scheduler_gpu_id(run_modern, ("s", "p", 9, 0, 0, None, "w"), {}) == 9


@pytest.mark.parametrize(
    ("endpoint", "enable_trace", "traces_protocol", "expected_exporter"),
    [
        ("http://collector:4318/v1/traces", True, None, "http/protobuf"),
        ("collector:4317", True, "grpc", "grpc"),
        ("http://collector:4318/v1/traces", False, None, None),
        (None, True, None, "grpc"),
        ("", True, None, "grpc"),
    ],
)
def test_server_trace_endpoint_after_engine_group_overrides(
    request, monkeypatch, tmp_path, endpoint, enable_trace, traces_protocol, expected_exporter
):
    from relax.distributed.ray.rollout import SglangConfig

    monkeypatch.setenv("RELAX_TRACING_ENABLED", "false")
    monkeypatch.setenv("RL_LENS_EXPORTER", "file")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", traces_protocol or "")
    if traces_protocol is None:
        monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL")
    if endpoint is None:
        monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    else:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", endpoint)
    config = tmp_path / "sglang.yaml"
    config.write_text(
        "sglang:\n- name: policy\n  engine_groups:\n  - num_gpus: 1\n    worker_type: regular\n"
        f"    overrides:\n      enable_trace: {str(enable_trace).lower()}\n      otlp_traces_endpoint: localhost:4317\n"
    )
    group = SglangConfig.from_yaml(str(config)).models[0].engine_groups[0]
    args = _compute_engine_server_args(request, monkeypatch, "policy", "regular", 1, 1, [], group.overrides)
    module = request.getfixturevalue("sglang_engine_module")
    monkeypatch.setattr(module, "Envs", Envs)
    # SGLang imports both transports optionally; exercise its selector without opening a connection.
    exporters = {"grpc": Mock(), "http/protobuf": Mock()}
    monkeypatch.setattr(
        trace, "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", raising=False
    )
    monkeypatch.setattr(trace, "GRPCSpanExporter", exporters["grpc"], raising=False)
    monkeypatch.setattr(trace, "HTTPSpanExporter", exporters["http/protobuf"], raising=False)
    http_server = ModuleType("sglang.srt.entrypoints.http_server")
    http_server.launch_server = Mock(
        side_effect=lambda args: trace.get_otlp_span_exporter(args.otlp_traces_endpoint) if args.enable_trace else None
    )
    monkeypatch.setitem(sys.modules, http_server.__name__, http_server)
    monkeypatch.setattr(sys.modules["sglang.srt.utils"], "kill_itself_when_parent_died", lambda: None, raising=False)

    module._launch_server_with_patches(SimpleNamespace(**args), os.getppid())

    launched = http_server.launch_server.call_args.args[0]
    assert launched.otlp_traces_endpoint == (endpoint if enable_trace and endpoint else "localhost:4317")
    assert launched.enable_trace is enable_trace
    if expected_exporter:
        assert exporters[expected_exporter].call_args.kwargs["endpoint"] == launched.otlp_traces_endpoint
    else:
        assert os.environ.get("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL") == traces_protocol


@pytest.mark.parametrize(
    ("isolated", "offload", "expect_backup", "judge_type"),
    [
        (False, False, True, "deepseek_v41"),
        (True, False, False, "deepseek_v41"),
        (True, True, True, "deepseek_v41"),
        (False, False, True, "qwen3"),
    ],
    ids=["legacy", "isolated", "isolated-offload", "different-architecture"],
)
def test_genrm_launch_respects_instance_config(
    monkeypatch, sglang_engine_module, isolated, offload, expect_backup, judge_type, tmp_path
):
    module = sglang_engine_module
    policy = tmp_path / "policy"
    policy.mkdir()
    (policy / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v41",
                "text_config": {"model_type": "deepseek_v41_text"},
                "vision_config": {"hidden_size": 128},
                "quantization_config": {"quant_method": "fp8", "expert_dtype": "fp4"},
            }
        )
    )
    judge = policy
    if judge_type != "deepseek_v41":
        judge = tmp_path / "judge"
        judge.mkdir()
        (judge / "config.json").write_text(json.dumps({"model_type": judge_type}))
    monkeypatch.setattr(os, "environ", os.environ.copy())
    fields = (
        "model_path node_rank host port dp_size admin_api_key load_format tokenizer_path enable_return_routed_experts "
        "enable_memory_saver enable_weights_cpu_backup engram_config"
    )
    server_args_type = make_dataclass("ServerArgs", [(name, object, None) for name in fields.split()])
    monkeypatch.setattr(module, "ServerArgs", server_args_type)
    policy_package = ModuleType("policy.package")
    policy_package.__path__ = []
    monkeypatch.setitem(sys.modules, policy_package.__name__, policy_package)
    monkeypatch.setattr(module.Envs, "RELAX_OPD_PER_POS_TOKEN_IDS", False, raising=False)
    monkeypatch.setenv("SGLANG_EXTERNAL_MODEL_PACKAGE", "judge.package")
    monkeypatch.setenv("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE", "policy.package")
    monkeypatch.setenv("SGLANG_DSV4_FP4_DEQUANT", "1")
    monkeypatch.setenv("SGLANG_DSV4_FP4_EXPERTS", "1")
    launch = Mock()
    monkeypatch.setattr(module, "launch_server_process", launch)

    config = {
        "inherit_rollout_config": False,
        "engram_config": {"placement": "gpu"},
        "env_vars": {"SGLANG_EXTERNAL_MODEL_PACKAGE": "judge.package", "SGLANG_DSV4_FP4_EXPERTS": "1"},
    }
    args = SimpleNamespace(
        genrm_num_gpus_per_engine=8,
        enable_mtp_training=False,
        warm_hf_checkpoint_page_cache=False,
        optimize_routing_replay=False,
        num_gpus_per_node=8,
        train_backend="megatron",
        hf_checkpoint=str(policy),
        genrm_model_path=str(judge),
        genrm_engine_config=config if isolated else {},
        seed=1,
        offload_rollout=offload,
        use_rollout_routing_replay=True,
        fp16=False,
        rollout_external=False,
        record_memory_history=True,
        sglang_tokenizer_path="/models/policy",
        sglang_engram_config={"placement": "cpu"},
        sglang_external_model_package="policy.package",
        sglang_load_format="dummy",
    )
    engine = module.GenRMEngine(args, rank=0, base_gpu_id=0)
    engine.init("127.0.0.1:1234", 1235, 1236, host="127.0.0.1")

    (server_args,) = launch.call_args.args
    assert server_args.model_path == str(judge)
    assert server_args.load_format == "auto"
    assert server_args.enable_memory_saver is offload
    assert server_args.enable_weights_cpu_backup is expect_backup
    assert server_args.tokenizer_path == (None if isolated else "/models/policy")
    expected_engram = {"placement": "gpu" if isolated else "cpu"} if judge_type == "deepseek_v41" else None
    assert server_args.engram_config == expected_engram
    assert bool(server_args.enable_return_routed_experts) == (not isolated)
    assert os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] == ("judge.package" if isolated else "policy.package")
    assert os.environ.get("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE") == (None if isolated else "policy.package")
    assert (os.environ.get("SGLANG_DSV4_FP4_DEQUANT") == "1") == (not isolated)
    assert os.environ["SGLANG_DSV4_FP4_EXPERTS"] == "1"
    # The judge never joins the rollout router, so no dump request can reach
    # it: recording must be cleared instead of carrying the overhead.
    assert engine.args.record_memory_history is False
    assert os.environ.get("RELAX_SGLANG_RECORD_MEMORY_HISTORY") is None


@pytest.mark.parametrize("reward_type", ["qwen3", "deepseek_v41"])
def test_auxiliary_engine_uses_its_own_checkpoint(monkeypatch, sglang_engine_module, tmp_path, reward_type):
    module = sglang_engine_module
    policy = tmp_path / "policy"
    reward = tmp_path / "reward"
    policy.mkdir()
    reward.mkdir()
    (policy / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
    save_file({"embed.weight": np.zeros(1, dtype=np.float32)}, policy / "model.safetensors")
    (policy / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"embed.weight": "model.safetensors"}})
    )
    (reward / "config.json").write_text(
        json.dumps({"model_type": reward_type, "quantization_config": {"quant_method": "fp8"}})
    )

    package = "relax.backends.sglang.deepseekv41"
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setenv("SGLANG_EXTERNAL_MODEL_PACKAGE", package)
    monkeypatch.setenv("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE", package)
    monkeypatch.setenv("SGLANG_DSV4_FP4_EXPERTS", "0")
    monkeypatch.setattr(module.Envs, "RELAX_OPD_PER_POS_TOKEN_IDS", False, raising=False)
    fields = "model_path node_rank host port dp_size admin_api_key load_format engram_config"
    monkeypatch.setattr(
        module, "ServerArgs", make_dataclass("ServerArgs", [(name, object, None) for name in fields.split()])
    )
    launch = Mock()
    monkeypatch.setattr(module, "launch_server_process", launch)
    args = SimpleNamespace(
        hf_checkpoint=str(policy),
        rollout_num_gpus_per_engine=1,
        num_gpus_per_node=1,
        seed=1,
        sglang_dp_size=1,
        sglang_pp_size=1,
        use_shard_p2p_weight_sync=False,
        sglang_ep_size=1,
        sglang_router_ip=None,
        sglang_router_port=None,
        sglang_external_model_package=package,
        sglang_engram_config={"placement": "cpu"},
        train_backend="megatron",
        rollout_external=False,
        enable_mtp_training=False,
        offload_rollout=False,
        use_rollout_routing_replay=False,
        use_rollout_indexer_replay=False,
        fp16=False,
        optimize_routing_replay=False,
        warm_hf_checkpoint_page_cache=False,
        qwen_ple_skip_frozen_sync=False,
    )
    overrides = {"model_path": str(reward)}
    if reward_type == "deepseek_v41":
        overrides["engram_config"] = {"placement": "gpu"}
    options = dict(host="localhost", skip_router_registration=True, skip_dcs_registration=True)

    policy_engine = module.SGLangEngine(args, 0, base_gpu_id=0, sglang_overrides=overrides)
    with pytest.raises(ValueError, match="BF16"):
        policy_engine.init("localhost:8000", 8001, 8002, **options)

    args._fsdp_turbo_policy_engine = False
    auxiliary = module.SGLangEngine(args, 1, base_gpu_id=0, sglang_overrides=overrides)
    monkeypatch.setattr(auxiliary, "get_pid_and_node_id", lambda: {}, raising=False)
    auxiliary.init("localhost:8000", 8001, 8002, **options)
    server_args = launch.call_args.args[0]
    assert server_args.model_path == str(reward)
    assert server_args.engram_config == overrides.get("engram_config")
    expected_package = package if reward_type == "deepseek_v41" else None
    assert os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE") == expected_package
    assert os.environ.get("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE") == expected_package
    assert "SGLANG_DSV4_FP4_EXPERTS" not in os.environ


@pytest.mark.parametrize("server_key,env_key", [("genrm-admin", None), (None, "genrm-env")])
def test_genrm_engine_configures_admin_requests(monkeypatch, sglang_engine_module, server_key, env_key):
    module = sglang_engine_module
    server_args = {"node_rank": 0, "host": "127.0.0.1", "port": 5000}
    if server_key is not None:
        server_args["admin_api_key"] = server_key
    if env_key is not None:
        monkeypatch.setenv("SGLANG_ADMIN_API_KEY", env_key)
    else:
        monkeypatch.delenv("SGLANG_ADMIN_API_KEY", raising=False)
    monkeypatch.setattr(module, "_compute_genrm_server_args", lambda *_args, **_kwargs: (server_args, []))
    engine = module.GenRMEngine(
        SimpleNamespace(
            train_backend="megatron",
            rollout_external=False,
            genrm_engine_config={},
            optimize_routing_replay=False,
            sglang_external_model_package=None,
            warm_hf_checkpoint_page_cache=False,
        ),
        rank=0,
    )
    engine._init_normal = Mock()
    engine.init("127.0.0.1:6000", 5000, 6001, host="127.0.0.1")
    expected_key = server_key or env_key
    assert engine._admin_request_kwargs.get("headers") == (
        {"Authorization": f"Bearer {expected_key}"} if expected_key else None
    )


@pytest.mark.parametrize("admin_auth", [False, True])
def test_local_genrm_does_not_start_reference_scheduler(monkeypatch, sglang_engine_module, tmp_path, admin_auth):
    module = sglang_engine_module
    key = tmp_path / "admin.key"
    key.write_text("genrm-test-key")
    key.chmod(0o600)
    monkeypatch.setenv("FSDPTURBO_ADMIN_KEY_FILE", str(key))
    monkeypatch.setattr(module.Envs, "RELAX_REPLAY_REFERENCES", True)
    monkeypatch.setattr(module.Envs, "RELAX_OPTIMIZE_ROUTING_REPLAY", False, raising=False)
    monkeypatch.setattr(module.Envs, "RELAX_OPD_PER_POS_TOKEN_IDS", False, raising=False)
    monkeypatch.setattr(module, "ServerArgs", SimpleNamespace)
    monkeypatch.setattr(
        module,
        "_compute_genrm_server_args",
        Mock(
            return_value=(
                {"node_rank": 0, "host": "127.0.0.1", "port": 5000, "dp_size": 1, "disaggregation_mode": "null"},
                [],
            )
        ),
    )

    http_server = ModuleType("sglang.srt.entrypoints.http_server")
    http_server.launch_server = Mock()
    monkeypatch.setitem(sys.modules, http_server.__name__, http_server)
    monkeypatch.setattr(sys.modules["sglang.srt.utils"], "kill_itself_when_parent_died", lambda: None, raising=False)
    process = SimpleNamespace(pid=123, is_alive=lambda: False)

    def launch(server_args, *, reference_publication=False, launch_gate=None, on_started, **kwargs):
        assert launch_gate is None
        on_started(process)
        server_args.nnodes = 1
        module._launch_server_with_patches(server_args, module.os.getppid(), reference_publication)
        return process

    monkeypatch.setattr(module, "launch_server_process", launch)
    engine = module.GenRMEngine(
        SimpleNamespace(
            train_backend="fsdp_turbo" if admin_auth else "megatron",
            rollout_external=False,
            genrm_engine_config={},
            optimize_routing_replay=False,
            sglang_external_model_package=None,
            warm_hf_checkpoint_page_cache=False,
        ),
        rank=0,
    )
    engine.init("127.0.0.1:6000", 5000, 6001, host="127.0.0.1")
    assert engine.process is process
    effective = http_server.launch_server.call_args.args[0]
    if admin_auth:
        assert effective.admin_api_key == "genrm-test-key"
    else:
        assert effective.admin_api_key and effective.admin_api_key != "genrm-test-key"
    assert engine._admin_request_kwargs == {"headers": {"Authorization": f"Bearer {effective.admin_api_key}"}}


def test_genrm_abort_reports_waiting_time_without_counting_generation(monkeypatch, sglang_engine_module):
    from relax.utils.genrm_metrics import JudgeRequest

    received = []

    class Scheduler:
        def send_abort_output(self, abort_req, req):
            received.append(abort_req.finished_reason)

    def run():
        for forward in (0, 11):
            stats = SimpleNamespace(wait_queue_entry_time=10, last_forward_entry_time=forward, queue_duration_s=1)
            abort = SimpleNamespace(finished_reason=None, abort_message="step ended")
            Scheduler().send_abort_output(abort, SimpleNamespace(time_stats=stats))
        Scheduler().send_abort_output(SimpleNamespace(finished_reason={"type": "abort", "status_code": 499}), None)

    scheduler = SimpleNamespace(Scheduler=Scheduler, run_scheduler_process=run)
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.scheduler", scheduler)
    monkeypatch.setattr(sglang_engine_module, "time", SimpleNamespace(perf_counter=lambda: 12))
    sglang_engine_module._run_scheduler_with_genrm_queue_time()
    assert received[-1] == {"type": "abort", "status_code": 499}
    for reason, expected in zip(received, (3, 1, None), strict=True):
        request = JudgeRequest("http://judge", start=0)
        request.finish({"meta_info": {"finish_reason": reason, "e2e_latency": 99}})
        assert request.queue == expected


@pytest.fixture
def expert_sync_engine_module(monkeypatch, sglang_engine_module):
    misc = ModuleType("relax.utils.misc")
    misc.get_hf_config = Mock()
    monkeypatch.setitem(sys.modules, misc.__name__, misc)
    monkeypatch.setattr(relax.utils, "misc", misc, raising=False)
    return sglang_engine_module


@pytest.mark.parametrize(
    "external, attach_kwargs, disaggregation",
    [(True, None, "null"), (False, {"server_url": "http://worker"}, "null"), (False, None, "prefill")],
    ids=["external", "attached", "prefill-decode"],
)
def test_engine_rejects_mm_replay_without_local_capture(
    monkeypatch, sglang_engine_module, external, attach_kwargs, disaggregation
):
    module = sglang_engine_module
    args = SimpleNamespace(
        custom_megatron_init_path=None,
        use_rollout_indexer_replay=False,
        enable_mtp_training=False,
        rollout_external=external,
        use_rollout_mm_embedding_replay=True,
        sglang_router_ip=None,
        sglang_router_port=None,
        train_backend="megatron",
    )
    engine = module.SGLangEngine(args, rank=0)
    monkeypatch.setattr(module.Envs, "RELAX_REPLAY_REFERENCES", True)
    monkeypatch.setattr(
        module, "_compute_server_args", lambda *args, **kwargs: ({"disaggregation_mode": disaggregation}, [])
    )
    monkeypatch.setattr(engine, "_init_normal", Mock())
    monkeypatch.setattr(engine, "_init_external", Mock())
    with pytest.raises(ValueError, match="requires local SGLang capture"):
        engine.init("127.0.0.1:6000", 5000, 6001, host="127.0.0.1", init_external_kwargs=attach_kwargs)
    engine._init_normal.assert_not_called()
    engine._init_external.assert_not_called()


@pytest.mark.parametrize(
    ("enable_mtp_training", "speculative_algorithm", "overrides", "expected"),
    [
        (True, "EAGLE", None, False),
        (False, None, None, False),
        (False, "EAGLE", None, True),
        (False, None, {"speculative_algorithm": "EAGLE"}, True),
        (False, "EAGLE", {"speculative_algorithm": None}, False),
    ],
)
def test_draft_weights_cpu_backup_follows_mtp_and_speculative_config(
    enable_mtp_training, speculative_algorithm, overrides, expected
):
    from relax.backends.sglang.sglang_engine import _enable_draft_weights_cpu_backup

    args = SimpleNamespace(
        enable_mtp_training=enable_mtp_training,
        sglang_speculative_algorithm=speculative_algorithm,
    )

    assert _enable_draft_weights_cpu_backup(args, overrides) is expected


@pytest.mark.parametrize("kind", ["qwen_ple", "disabled", "reject_override"])
def test_skipped_weights_survive_rollout_offload_configuration(monkeypatch, sglang_engine_module, kind):
    module = sglang_engine_module
    # Offload may be configured only in the training actor's environment.
    monkeypatch.delenv("QWEN38_PLE_CPU_OFFLOAD", raising=False)
    monkeypatch.setattr(
        module,
        "ServerArgs",
        make_dataclass("ServerArgs", [("model_path", str), ("enable_weights_cpu_backup", bool, False)]),
    )
    monkeypatch.setattr(module, "_to_local_gpu_id", lambda gpu_id: gpu_id)
    args = SimpleNamespace(
        rollout_num_gpus_per_engine=2,
        num_gpus_per_node=8,
        hf_checkpoint="/test/model",
        seed=42,
        offload_rollout=True,
        sglang_pp_size=1,
        use_shard_p2p_weight_sync=False,
        sglang_dp_size=1,
        sglang_ep_size=1,
        use_rollout_routing_replay=False,
        use_rollout_indexer_replay=False,
        enable_mtp_training=False,
        fp16=False,
        qwen_ple_skip_frozen_sync=kind != "disabled",
    )
    overrides = {"enable_weights_cpu_backup": False} if kind == "reject_override" else None
    if kind == "reject_override":
        with pytest.raises(ValueError, match="requires enable_weights_cpu_backup"):
            module._compute_server_args(
                args, 0, "localhost:8000", 8001, "localhost", 8002, base_gpu_id=0, sglang_overrides=overrides
            )
    else:
        result, checked = module._compute_server_args(
            args, 0, "localhost:8000", 8001, "localhost", 8002, base_gpu_id=0
        )
        if kind == "disabled":
            assert "enable_weights_cpu_backup" not in result
        else:
            assert result["enable_weights_cpu_backup"] is True
        assert ("enable_weights_cpu_backup" in checked) is (kind != "disabled")


@pytest.mark.parametrize("omni", [False, True])
def test_expert_sync_layout_uses_runtime_overrides(monkeypatch, expert_sync_engine_module, omni):
    from relax.utils import misc

    module = expert_sync_engine_module
    engine = object.__new__(module.SGLangEngine)
    engine.node_rank = 0
    engine.worker_type = "regular"
    engine.server_host, engine.server_port = "localhost", 1234
    response = Mock()
    response.json.return_value = {
        "model_path": "/test/runtime-model",
        "tp_size": 16,
        "ep_size": 16,
        "enable_eplb": True,
        "moe_dp_size": 1,
        "ignored_server_field": "ignored",
        "json_model_override_args": "{}",
        "custom_weight_loader": ["relax.backends.sglang.weight_loader.load_expert_slices"],
        "speculative_draft_model_path": "/test/runtime-model",
    }
    get = Mock(return_value=response)
    text = SimpleNamespace(num_experts=896, n_shared_experts=1)
    quantization = {"quant_method": "fp8"}
    if omni:
        text.quantization_config = quantization
        hf_config = SimpleNamespace(thinker_config=SimpleNamespace(text_config=text))
    else:
        hf_config = SimpleNamespace(text_config=text, quantization_config=quantization)
    config = Mock(return_value=hf_config)
    monkeypatch.setattr(module.requests, "get", get)
    monkeypatch.setattr(misc, "get_hf_config", config)
    result = engine.get_expert_weight_sync_layout()
    assert result["enable_eplb"] is True
    assert result["num_experts"] == 896
    assert result["num_shared_experts"] == 1
    assert result["quantization_config"] == quantization
    assert result["speculative_draft_model_path"] == "/test/runtime-model"
    assert result["custom_weight_loader"] == ["relax.backends.sglang.weight_loader.load_expert_slices"]
    assert "ignored_server_field" not in result
    config.assert_called_once_with("/test/runtime-model")
    get.assert_called_once_with("http://localhost:1234/server_info", timeout=30)
    response.raise_for_status.assert_called_once()


def test_server_info_layout_serves_pd_engines(monkeypatch, expert_sync_engine_module):
    """The server-info layout carries no regular-only restriction.

    fsdp_turbo's coverage negotiation queries every colocated engine group,
    including P/D disaggregated ones, so a decode worker on its group's node 0
    must answer the layout fields; the megatron expert-routing entry point
    keeps its regular-only guard on top of the same helper.
    """
    module = expert_sync_engine_module
    engine = object.__new__(module.SGLangEngine)
    engine.node_rank, engine.worker_type = 0, "decode"
    engine.server_host, engine.server_port = "localhost", 1234
    response = Mock()
    response.json.return_value = {"model_path": "/test/runtime-model", "tp_size": 4, "ep_size": 2}
    monkeypatch.setattr(module.requests, "get", Mock(return_value=response))

    layout, info = engine.get_server_info_layout()

    assert layout["tp_size"] == 4
    assert layout["ep_size"] == 2
    assert info is response.json.return_value
    with pytest.raises(ValueError, match="regular"):
        engine.get_expert_weight_sync_layout()


def test_expert_sync_layout_loads_revision_and_overrides_with_runtime_config(monkeypatch, expert_sync_engine_module):
    module = expert_sync_engine_module
    engine = object.__new__(module.SGLangEngine)
    engine.node_rank, engine.worker_type = 0, "regular"
    engine.server_host, engine.server_port = "localhost", 1234
    response = Mock()
    response.json.return_value = {
        "model_path": "/test/runtime-model",
        "revision": "checkpoint-revision",
        "json_model_override_args": '{"num_experts": 128}',
    }
    monkeypatch.setattr(module.requests, "get", Mock(return_value=response))
    config_module = ModuleType("sglang.srt.hf_transformers.config")
    config_module.get_config = Mock(return_value=SimpleNamespace(num_experts=128))
    monkeypatch.setitem(sys.modules, config_module.__name__, config_module)

    result = engine.get_expert_weight_sync_layout()

    assert result["num_experts"] == 128
    config_module.get_config.assert_called_once_with(
        "/test/runtime-model",
        trust_remote_code=True,
        revision="checkpoint-revision",
        model_override_args={"num_experts": 128},
    )


@pytest.mark.parametrize(
    ("revision", "overrides"),
    [
        pytest.param(None, {}, id="native-qwen4-without-overrides"),
        pytest.param("runtime-commit", {}, id="explicit-revision"),
        pytest.param(None, {"language_only": True}, id="runtime-overrides"),
    ],
)
def test_expert_sync_layout_uses_sglang_config(monkeypatch, expert_sync_engine_module, revision, overrides):
    from relax.utils import misc

    module = expert_sync_engine_module
    engine = object.__new__(module.SGLangEngine)
    engine.node_rank, engine.worker_type = 0, "regular"
    engine.server_host, engine.server_port = "localhost", 1234
    native_qwen4 = not (revision or overrides)
    model_path = "/test/native-qwen4" if native_qwen4 else "/test/runtime-model"
    info = dict(
        model_path=model_path,
        tp_size=4,
        ep_size=4,
        trust_remote_code=False,
        revision=revision,
        json_model_override_args=json.dumps(overrides),
    )
    response = Mock()
    response.json.return_value = info
    monkeypatch.setattr(module.requests, "get", Mock(return_value=response))
    if native_qwen4:
        misc.get_hf_config.side_effect = ValueError("Transformers does not recognize `qwen4_moe`")

    config_module = ModuleType("sglang.srt.hf_transformers.config")
    text_config = SimpleNamespace(num_experts=256, hidden_size=2048, moe_intermediate_size=512)
    config_module.get_config = Mock(return_value=SimpleNamespace(text_config=text_config))
    monkeypatch.setitem(sys.modules, config_module.__name__, config_module)

    layout = engine.get_expert_weight_sync_layout()

    assert layout["num_experts"] == 256
    assert layout["hidden_size"] == 2048
    assert layout["moe_intermediate_size"] == 512
    config_module.get_config.assert_called_once_with(
        model_path, trust_remote_code=False, revision=revision, model_override_args=overrides
    )
    if native_qwen4:
        misc.get_hf_config.assert_called_once_with(model_path)
    else:
        misc.get_hf_config.assert_not_called()


@pytest.mark.parametrize(
    ("enable_mtp_training", "algorithm", "draft_model_path", "draft_revision", "external_draft", "selector"),
    [
        (False, "NEXTN", None, None, None, "all"),
        (False, "NEXTN", "/policy", None, None, "all"),
        (False, "NEXTN", "/policy", "other-revision", None, None),
        (False, "NEXTN", "/separate-draft", None, None, None),
        (False, "NEXTN", None, None, "/policy", "all"),
        (False, "NEXTN", None, None, "/separate-draft", None),
        (False, "EAGLE", None, None, None, None),
        (True, "EAGLE", None, None, None, "all"),
        (True, "EAGLE", "/policy/", None, None, "all"),
        (True, "EAGLE", None, "other-revision", None, None),
        (True, "EAGLE", "/policy", "other-revision", None, None),
        (True, "EAGLE", "/separate-draft", None, None, None),
        (True, "EAGLE", None, None, "/policy", "all"),
        (True, "EAGLE", None, None, "/separate-draft", None),
        (False, None, None, None, None, None),
    ],
)
def test_distributed_update_selects_same_checkpoint_nextn_runners(
    monkeypatch,
    sglang_engine_module,
    enable_mtp_training,
    algorithm,
    draft_model_path,
    draft_revision,
    external_draft,
    selector,
):
    module = sglang_engine_module
    args = SimpleNamespace(
        custom_megatron_init_path=None,
        use_rollout_indexer_replay=False,
        enable_mtp_training=enable_mtp_training,
        rollout_external=external_draft is not None,
        sglang_router_ip=None,
        sglang_router_port=None,
        fully_async=True,
        rollout_num_gpus_per_engine=1,
        coordinator_url="http://dcs",
        train_backend="megatron",
    )
    create_client = Mock()
    monkeypatch.setattr(module, "create_client", create_client)
    engine = module.SGLangEngine(args, rank=0)
    server_args = {
        "node_rank": 0,
        "host": "127.0.0.1",
        "port": 5000,
        "model_path": "/policy",
        "speculative_algorithm": algorithm,
        "speculative_draft_model_path": draft_model_path,
        "speculative_draft_model_revision": draft_revision,
    }
    monkeypatch.setattr(module, "_compute_server_args", Mock(return_value=(server_args, [])))
    monkeypatch.setattr(engine, "_init_normal", Mock())
    monkeypatch.setattr(engine, "get_pid_and_node_id", Mock(return_value={}), raising=False)
    if external_draft is not None:
        actual = {**server_args, "speculative_algorithm": "EAGLE", "speculative_draft_model_path": external_draft}
        monkeypatch.setattr(module, "_wait_server_healthy", Mock())
        monkeypatch.setattr(module.requests, "get", Mock(return_value=Mock(json=Mock(return_value=actual))))
    engine.init("127.0.0.1:6000", 5000, 6001, host="127.0.0.1", skip_router_registration=True)
    if external_draft is None:
        engine._init_normal.assert_called_once_with(server_args, reference_publication=False)
    assert create_client.call_args.kwargs["metadata"]["sync_nextn_draft"] is (selector == "all")

    request = Mock(return_value={"success": True})
    monkeypatch.setattr(engine, "_make_request", request)
    engine.update_weights_from_distributed(
        ["mtp.layers.0.o_proj.weight_scale_inv"], ["torch.float32"], [[1, 1]], "rollout", weight_version="7"
    )
    payload = {
        "names": ["mtp.layers.0.o_proj.weight_scale_inv"],
        "dtypes": ["float32"],
        "shapes": [[1, 1]],
        "group_name": "rollout",
        "flush_cache": False,
        "weight_version": "7",
    }
    if selector is not None:
        payload["selector"] = selector
    request.assert_called_once_with("update_weights_from_distributed", payload, timeout=None)


def test_expert_sync_version_commit_does_not_abort_again(monkeypatch, sglang_engine_module):
    engine = object.__new__(sglang_engine_module.SGLangEngine)
    request = Mock(return_value={"success": True})
    monkeypatch.setattr(engine, "_make_request", request)
    assert engine.update_weight_version("7") == {"success": True}
    request.assert_called_once_with("update_weight_version", {"new_version": "7", "abort_all_requests": False})


@pytest.mark.parametrize(
    ("runtime", "accelerator", "local_engine", "expected_backend"),
    [
        ({}, "cuda", True, "triton"),
        ({"quantization": "fp8"}, "cuda", True, "auto"),
        ({"moe_runner_backend": "triton"}, "cuda", True, "triton"),
        ({"moe_runner_backend": "flashinfer_trtllm"}, "cuda", True, "flashinfer_trtllm"),
        ({"moe_runner_backend": "triton_kernel"}, "cuda", True, "triton_kernel"),
        ({"moe_runner_backend": "deep_gemm"}, "cuda", True, "deep_gemm"),
        ({"moe_runner_backend": "flashinfer_cutlass"}, "cuda", True, "flashinfer_cutlass"),
        ({"moe_runner_backend": "deep_gemm"}, "rocm", True, "deep_gemm"),
        ({"moe_a2a_backend": "deepep"}, "cuda", True, "triton"),
        ({"device": "cpu"}, "cuda", True, "auto"),
        ({}, "rocm", True, "auto"),
        (None, "cuda", True, "auto"),
        ({}, "cuda", False, "auto"),
        ({"moe_runner_backend": "deep_gemm"}, "cuda", False, "deep_gemm"),
        ({"moe_runner_backend": "flashinfer_cutlass"}, "cuda", False, "flashinfer_cutlass"),
    ],
)
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_expert_sync_auto_uses_scheduler_config_and_dtype_resolver(
    monkeypatch, expert_sync_engine_module, runtime, accelerator, local_engine, expected_backend, dtype
):
    from relax.utils import misc

    module = expert_sync_engine_module
    engine = object.__new__(module.SGLangEngine)
    engine.node_rank, engine.worker_type = 0, "regular"
    engine.server_host, engine.server_port = "localhost", 1234
    if local_engine:
        engine.process = Mock(is_alive=Mock(return_value=False))
    startup = dict(
        model_path="/test/model",
        dtype="auto",
        device="cuda",
        moe_runner_backend="auto",
        moe_a2a_backend="none",
        disable_shared_experts_fusion=True,
    )
    states = [] if runtime is None else [startup | runtime]
    response = Mock()
    response.json.return_value = startup | {"internal_states": states}
    monkeypatch.setattr(module.requests, "get", Mock(return_value=response))
    text_config = SimpleNamespace(num_experts=256, dtype=dtype)
    monkeypatch.setattr(misc, "get_hf_config", lambda _: SimpleNamespace(text_config=text_config))
    model_config = ModuleType("sglang.srt.configs.model_config")
    resolver = Mock(return_value=f"torch.{dtype}")
    model_config._get_and_verify_dtype = resolver
    monkeypatch.setitem(sys.modules, model_config.__name__, model_config)
    monkeypatch.setattr(module.device_utils, "get_accelerator_type", lambda: accelerator, raising=False)
    monkeypatch.setattr(module.device_utils, "AcceleratorType", SimpleNamespace(CUDA="cuda"), raising=False)

    layout = engine.get_expert_weight_sync_layout()

    assert layout["moe_runner_backend"] == expected_backend
    assert layout["is_cuda"] is (
        local_engine and accelerator == "cuda" and (runtime or {}).get("device", "cuda") == "cuda"
    )
    assert layout["dtype"] == dtype
    assert layout["disable_shared_experts_fusion"] is True
    resolver.assert_called_once_with(text_config, "auto")
    assert module.requests.get.call_count == (2 if runtime is None else 1)
    assert startup["dtype"] == startup["moe_runner_backend"] == "auto"


@pytest.mark.parametrize(
    "field,value",
    [
        ("dtype", "float16"),
        ("disable_shared_experts_fusion", False),
        ("ep_size", 2),
        ("moe_dp_size", 2),
        ("dwdp_size", 2),
        ("elastic_ep_backend", "mooncake"),
    ],
)
def test_expert_sync_rejects_inconsistent_scheduler_layouts(monkeypatch, expert_sync_engine_module, field, value):
    module = expert_sync_engine_module
    engine = object.__new__(module.SGLangEngine)
    engine.node_rank, engine.worker_type = 0, "regular"
    engine.server_host, engine.server_port = "localhost", 1234
    startup = dict(model_path="/test/model", dtype="bfloat16", disable_shared_experts_fusion=True)
    response = Mock()
    response.json.return_value = startup | {"internal_states": [startup, startup | {field: value}]}
    monkeypatch.setattr(module.requests, "get", Mock(return_value=response))

    with pytest.raises(ValueError, match="schedulers disagree"):
        engine.get_expert_weight_sync_layout()


@pytest.mark.parametrize(
    ("supported", "offload", "global_backend", "overrides", "expected"),
    [
        (True, True, None, {}, "disabled"),
        (True, False, None, {}, None),
        (True, True, "breakable", {}, "breakable"),
        (True, True, "disabled", {"cuda_graph_backend_prefill": "breakable"}, "breakable"),
        (True, True, None, {"enable_memory_saver": False}, None),
        (True, False, None, {"enable_memory_saver": True}, "disabled"),
        (False, True, None, {}, None),
    ],
)
def test_genrm_prefill_cuda_graph_respects_memory_saver_and_overrides(
    monkeypatch, sglang_engine_module, supported, offload, global_backend, overrides, expected
):
    module = sglang_engine_module
    fields = [("enable_memory_saver", bool, False)]
    if supported:
        fields.append(("cuda_graph_backend_prefill", str, None))
    monkeypatch.setattr(module, "ServerArgs", make_dataclass("ServerArgs", fields))
    monkeypatch.setattr(module, "_to_local_gpu_id", lambda gpu_id: gpu_id)
    args = SimpleNamespace(
        custom_megatron_init_path=None,
        use_rollout_indexer_replay=False,
        enable_mtp_training=False,
        genrm_num_gpus_per_engine=1,
        num_gpus_per_node=8,
        genrm_model_path="/test/genrm",
        genrm_engine_config=overrides,
        hf_checkpoint=None,
        seed=42,
        offload_rollout=offload,
        use_rollout_routing_replay=False,
        fp16=False,
        sglang_cuda_graph_backend_prefill=global_backend,
    )

    result, _ = module._compute_genrm_server_args(args, 0, "localhost:8000", 8001, "localhost", 8002, base_gpu_id=0)

    assert result.get("cuda_graph_backend_prefill") == expected
    if not supported:
        assert "cuda_graph_backend_prefill" not in result


@pytest.mark.parametrize(
    ("enforce", "overrides", "expected_disabled"),
    [
        (False, None, True),
        (True, None, False),
        (False, {"disable_shared_experts_fusion": False}, False),
        (False, {"disable_shared_experts_fusion": True}, True),
        (False, {"enforce_shared_experts_fusion": True}, False),
    ],
)
def test_policy_shared_experts_default_respects_explicit_overrides(
    monkeypatch, sglang_engine_module, enforce, overrides, expected_disabled
):
    module = sglang_engine_module
    server_args = make_dataclass(
        "ServerArgs",
        [
            ("model_path", str, ""),
            ("disable_shared_experts_fusion", bool, False),
            ("enforce_shared_experts_fusion", bool, False),
        ],
    )
    monkeypatch.setattr(module, "ServerArgs", server_args)
    monkeypatch.setattr(module, "_to_local_gpu_id", lambda gpu_id: gpu_id)
    args = SimpleNamespace(
        custom_megatron_init_path=None,
        enable_mtp_training=False,
        rollout_num_gpus_per_engine=2,
        num_gpus_per_node=8,
        hf_checkpoint="/test/model",
        seed=42,
        offload_rollout=True,
        sglang_pp_size=1,
        use_shard_p2p_weight_sync=False,
        sglang_dp_size=1,
        sglang_ep_size=1,
        use_rollout_routing_replay=False,
        fp16=False,
        sglang_disable_shared_experts_fusion=False,
        sglang_enforce_shared_experts_fusion=enforce,
        use_rollout_indexer_replay=False,
        qwen_ple_skip_frozen_sync=False,
    )

    result, _ = module._compute_server_args(
        args, 0, "localhost:8000", 8001, "localhost", 8002, base_gpu_id=0, sglang_overrides=overrides
    )

    assert result["disable_shared_experts_fusion"] is expected_disabled


@pytest.mark.parametrize(
    "existing", [None, [], ["custom.loader"], ["relax.backends.sglang.weight_loader.load_expert_slices"]]
)
def test_expert_slice_loader_registration_preserves_user_loaders(monkeypatch, sglang_engine_module, existing):
    module = sglang_engine_module
    monkeypatch.setattr(
        module,
        "ServerArgs",
        make_dataclass("ServerArgs", [("model_path", str, ""), ("custom_weight_loader", list, None)]),
    )
    monkeypatch.setattr(module, "_to_local_gpu_id", lambda value: value)
    args = SimpleNamespace(
        custom_megatron_init_path=None,
        enable_mtp_training=False,
        rollout_num_gpus_per_engine=2,
        num_gpus_per_node=8,
        hf_checkpoint="/test/model",
        seed=42,
        offload_rollout=True,
        sglang_pp_size=1,
        use_shard_p2p_weight_sync=False,
        sglang_dp_size=1,
        sglang_ep_size=1,
        use_rollout_routing_replay=False,
        fp16=False,
        use_rollout_indexer_replay=False,
        qwen_ple_skip_frozen_sync=False,
        colocate=True,
    )
    result, _ = module._compute_server_args(
        args,
        0,
        "localhost:8000",
        8001,
        "localhost",
        8002,
        base_gpu_id=0,
        sglang_overrides={"custom_weight_loader": existing},
    )

    expected = list(dict.fromkeys([*(existing or []), EXPERT_SLICE_LOADER, NATIVE_SYNC_FENCE_LOADER]))
    assert result["custom_weight_loader"] == expected
    assert result["custom_weight_loader"] is not existing


@pytest.mark.parametrize("worker_type", ["prefill", "decode"])
def test_policy_pd_routing_replay_accepts_configured_topology(monkeypatch, sglang_engine_module, worker_type):
    module = sglang_engine_module
    monkeypatch.setattr(
        module,
        "ServerArgs",
        make_dataclass(
            "ServerArgs",
            [
                ("model_path", str, ""),
                ("disaggregation_mode", str, "null"),
                ("enable_return_routed_experts", bool, False),
            ],
        ),
    )
    monkeypatch.setattr(module, "_to_local_gpu_id", lambda gpu_id: gpu_id)
    args = SimpleNamespace(
        custom_megatron_init_path=None,
        enable_mtp_training=False,
        rollout_num_gpus_per_engine=2,
        num_gpus_per_node=8,
        hf_checkpoint="/test/model",
        seed=42,
        offload_rollout=True,
        sglang_pp_size=1,
        use_shard_p2p_weight_sync=False,
        sglang_dp_size=1,
        sglang_ep_size=1,
        use_rollout_routing_replay=True,
        sglang_disaggregation_mode=None,
        fp16=False,
        use_rollout_indexer_replay=False,
        qwen_ple_skip_frozen_sync=False,
    )
    result, _ = module._compute_server_args(
        args,
        0,
        "localhost:8000",
        8001,
        "localhost",
        8002,
        worker_type=worker_type,
        disaggregation_bootstrap_port=8003,
        base_gpu_id=0,
        sglang_overrides=None,
    )

    assert result["disaggregation_mode"] == worker_type
    assert result["enable_return_routed_experts"] is True


@pytest.mark.parametrize("engine_class,actual_mode", [("SGLangEngine", "prefill"), ("GenRMEngine", "decode")])
def test_external_pd_routing_replay_registers_native_worker(
    monkeypatch, sglang_engine_module, engine_class, actual_mode
):
    module = sglang_engine_module
    engine = object.__new__(getattr(module, engine_class))
    engine.args = SimpleNamespace(use_rollout_routing_replay=True)
    engine.rank, engine.worker_type = 0, "regular"
    engine.server_host, engine.server_port = "localhost", 8000
    engine._skip_router_registration = False
    engine.process = None
    engine.register_to_router = Mock()
    response = Mock()
    response.json.return_value = {"disaggregation_mode": actual_mode}
    monkeypatch.setattr(module.requests, "get", Mock(return_value=response))
    monkeypatch.setattr(module, "_wait_server_healthy", Mock())
    # Actual PD topology is accepted for both policy and independent GenRM engines.
    engine._init_external({}, external_engine_need_check_fields=[])
    engine.register_to_router.assert_called_once_with()


@pytest.mark.parametrize(
    "client_nodes,client_config,server_nodes,server_config,accepted",
    [
        (4, {"placement": "cpu", "replication": "none"}, 4, {"placement": "cpu"}, True),
        (1, {"placement": "cpu", "replication": "per_node"}, 1, {"placement": "cpu", "replication": "none"}, False),
        (1, {"placement": "cpu"}, 4, {"placement": "cpu"}, True),
        (1, {"placement": "gpu"}, 1, None, False),
        (1, None, 1, {"placement": "cpu"}, True),
    ],
    ids=["same-shards", "shared-vs-sharded", "different-node-defaults", "unreported-layout", "no-requirement"],
)
def test_external_engram_layout_registration(
    monkeypatch, client_nodes, client_config, server_nodes, server_config, accepted
):
    from relax.backends.sglang import sglang_engine

    engine = object.__new__(sglang_engine.SGLangEngine)
    engine.rank, engine.server_host, engine.server_port = 0, "localhost", 8000
    engine._skip_router_registration = False
    engine.register_to_router = Mock()
    response = Mock()
    response.json.return_value = {"nnodes": server_nodes, "engram_config": server_config}
    monkeypatch.setattr(sglang_engine.requests, "get", Mock(return_value=response))
    monkeypatch.setattr(sglang_engine, "_wait_server_healthy", Mock())
    expected = {"nnodes": client_nodes, "engram_config": client_config}
    if accepted:
        engine._init_external(expected, external_engine_need_check_fields=[])
        engine.register_to_router.assert_called_once_with()
    else:
        with pytest.raises(AssertionError, match="engram_config"):
            engine._init_external(expected, external_engine_need_check_fields=[])
        engine.register_to_router.assert_not_called()


@pytest.mark.parametrize(
    "engine,worker,gpus,engine_gpus,cli,overrides,expected",
    [
        ("policy", "regular", 2, None, [], {}, "cuda_ipc"),
        ("policy", "prefill", 32, None, [], {}, None),
        ("policy", "decode", 32, None, [], {}, None),
        ("policy", "regular", 32, 2, [], {}, "cuda_ipc"),
        ("genrm", "regular", 32, 2, [], {}, "cuda_ipc"),
        ("genrm", "regular", 2, 32, [], {}, None),
        ("genrm", "regular", 2, 2, [], {"nnodes": 4}, None),
        ("genrm", "regular", 2, 2, [], {"mm_feature_transport": None}, None),
        ("policy", "regular", 2, None, ["--sglang-mm-feature-transport", "cpu"], {}, "cpu"),
        (
            "policy",
            "regular",
            32,
            None,
            ["--sglang-mm-feature-transport", "cuda_ipc"],
            {"mm_feature_transport": "cpu"},
            "cpu",
        ),
        ("policy", "regular", 32, None, ["--sglang-mm-feature-transport", "cuda_ipc"], {}, "cuda_ipc"),
    ],
)
def test_transport_respects_engine_topology_and_native_validation(
    request, monkeypatch, engine, worker, gpus, engine_gpus, cli, overrides, expected
):
    actual = _compute_engine_server_args(request, monkeypatch, engine, worker, gpus, engine_gpus, cli, overrides)
    assert actual["mm_feature_transport"] == expected
    _check_native_transport_validation(monkeypatch, actual, expected)


@pytest.mark.parametrize("engine", ["policy", "genrm"])
def test_transport_keeps_sglang_auto_policy_on_rocm(request, monkeypatch, engine):
    # SGLang rejects CUDA IPC on ROCm, so a single-node ROCm engine keeps the auto policy.
    actual = _compute_engine_server_args(request, monkeypatch, engine, "regular", 2, 2, [], {}, is_rocm=True)
    assert actual["mm_feature_transport"] is None


def _compute_engine_server_args(
    request, monkeypatch, engine, worker, gpus, engine_gpus, cli, overrides, is_rocm=False
):
    # Keep the real CLI and SGLang validation; isolate only hardware/model discovery.
    parser = add_sglang_arguments(argparse.ArgumentParser(add_help=False))
    parsed = parser.parse_args(cli)
    args = SimpleNamespace(
        custom_megatron_init_path=None,
        use_rollout_indexer_replay=False,
        enable_mtp_training=False,
        rollout_num_gpus_per_engine=gpus,
        genrm_num_gpus_per_engine=engine_gpus or 2,
        num_gpus_per_node=8,
        hf_checkpoint="policy-model",
        genrm_model_path="reward-model",
        genrm_engine_config=overrides,
        seed=42,
        offload_rollout=True,
        sglang_pp_size=1,
        use_shard_p2p_weight_sync=False,
        sglang_dp_size=1,
        sglang_ep_size=1,
        use_rollout_routing_replay=False,
        fp16=False,
        qwen_ple_skip_frozen_sync=False,
        colocate=False,
        sglang_mm_feature_transport=parsed.sglang_mm_feature_transport,
        sglang_device=getattr(parsed, "sglang_device", None),
    )
    module = request.getfixturevalue("sglang_engine_module")
    monkeypatch.setattr(module, "ServerArgs", ServerArgs)
    monkeypatch.setattr(module, "_to_local_gpu_id", lambda gpu: gpu)
    # The fixture stubs relax.utils.device, so the flag may not exist yet.
    monkeypatch.setattr(module.device_utils, "is_rocm", is_rocm, raising=False)
    monkeypatch.setattr(module.device_utils, "is_npu_available", False, raising=False)
    compute = module._compute_genrm_server_args if engine == "genrm" else module._compute_server_args
    options = {} if engine == "genrm" else {"sglang_overrides": overrides, "num_gpus_per_engine": engine_gpus}
    actual, _ = compute(
        args,
        0,
        "localhost:1234",
        1235,
        "localhost",
        1236,
        worker_type=worker,
        disaggregation_bootstrap_port=1237,
        base_gpu_id=0,
        **options,
    )
    return actual


def test_v1_attention_dp_splits_within_tp_and_genrm_has_independent_topology(sglang_engine_module):
    args = SimpleNamespace(sglang_attn_dp_size=2, sglang_dp_size=1, sglang_pp_size=1, sglang_ep_size=4)
    parallel = sglang_engine_module._server_parallel_args
    policy = parallel(args, 8, {"pp_size": 2})
    assert policy == {"tp_size": 4, "pp_size": 2, "ep_size": 4, "dp_size": 1, "attn_dp_size": 2}
    assert parallel(args, 1, {}, genrm=True)["attn_dp_size"] == 1
    assert parallel(args, 8, {"pp_size": 2, "attn_dp_size": 4}, genrm=True)["tp_size"] == 4
    for genrm in (False, True):
        topology = {"tp_size": 4, "pp_size": 2, "attn_dp_size": 4}
        assert parallel(args, 8, topology, genrm=genrm)["tp_size"] == 4
        with pytest.raises(ValueError, match="tp_size.*must match"):
            parallel(args, 8, {**topology, "tp_size": 2}, genrm=genrm)
    with pytest.raises(ValueError, match="attn_dp_size"):
        parallel(args, 4, {"attn_dp_size": 3})
    with pytest.raises(ValueError, match="dp_size=1"):
        parallel(args, 4, {"dp_size": 2})
    with pytest.raises(ValueError, match="pp_size"):
        parallel(args, 4, {"pp_size": 3})


def test_lora_adapter_rejects_attention_dp_override(sglang_engine_module):
    args = SimpleNamespace(lora_rank=8, lora_adapter_mode=True)
    parallel = sglang_engine_module._server_parallel_args
    with pytest.raises(ValueError, match="attn_dp_size"):
        parallel(args, 2, {"attn_dp_size": 2})
    assert parallel(args, 2, {})["tp_size"] == 2
    assert parallel(args, 2, {"attn_dp_size": 2}, genrm=True)["attn_dp_size"] == 2


def _check_native_transport_validation(monkeypatch, actual, expected):
    cfg = SimpleNamespace(
        **{"encoder_only": False, "tokenizer_worker_num": 1, "disaggregation_mode": "null", **actual}
    )
    monkeypatch.delenv("SGLANG_USE_CUDA_IPC_TRANSPORT", raising=False)
    monkeypatch.setattr(serving_hook, "resolving_view", lambda _: cfg)
    monkeypatch.setattr(serving_hook, "model_config_of", lambda _: SimpleNamespace(is_multimodal=True))
    monkeypatch.setattr(serving_hook, "get_platform", lambda: SimpleNamespace(is_cuda=True))
    monkeypatch.setattr(serving_hook, "is_mnnvl_fabric_device", lambda: False)
    monkeypatch.setattr(serving_hook, "declare_resolution", lambda _, __, **values: vars(cfg).update(values))
    validate_transport = serving_hook.handle_multimodal_feature_transport
    native_default = "cpu"
    if expected == "cuda_ipc" and actual["nnodes"] > 1:
        # Explicit incompatible user choices must still receive SGLang's error.
        with pytest.raises(ValueError, match="only supports a single node"):
            validate_transport(cfg)
    else:
        validate_transport(cfg)
        assert cfg.mm_feature_transport == (expected or native_default)


@pytest.mark.parametrize("mismatch", [False, True])
def test_external_engine_diagnostics_do_not_disclose_credentials(monkeypatch, sglang_engine_module, caplog, mismatch):
    module = sglang_engine_module
    secret, actual_secret = "expected-private-admin-key", "actual-private-api-key"
    engine = module.SGLangEngine(SimpleNamespace(train_backend="megatron"), 0)
    engine.server_host, engine.server_port = "worker", 8000
    engine._skip_router_registration = True
    expected = {"admin_api_key": secret, "api_key": actual_secret, "model_path": "expected"}
    engine._configure_admin_auth(expected, external=True)
    actual = {"api_key": actual_secret, "model_path": "different" if mismatch else "expected"}
    response = Mock()
    response.json.return_value = actual
    monkeypatch.setattr(module.requests, "get", Mock(return_value=response))
    health = Mock()
    monkeypatch.setattr(module, "_wait_server_healthy", health)
    with caplog.at_level("INFO"):
        if mismatch:
            with pytest.raises(AssertionError, match="model_path") as caught:
                engine._init_external(expected, ["model_path"])
            assert secret not in str(caught.value) and actual_secret not in str(caught.value)
        else:
            engine._init_external(expected, ["model_path"])
    assert secret not in caplog.text and actual_secret not in caplog.text
    assert health.call_args.kwargs["api_key"] == actual_secret
    assert health.call_args.kwargs["admin_api_key"] == secret
    assert module.requests.get.call_args.kwargs["headers"] == {"Authorization": f"Bearer {actual_secret}"}
    if not mismatch:
        engine.node_rank = 0
        response.json.return_value = {"weight_version": "17"}
        assert engine.get_weight_version() == "17"
        module.requests.get.assert_called_with(
            "http://worker:8000/model_info", timeout=10, headers={"Authorization": f"Bearer {actual_secret}"}
        )


@pytest.mark.parametrize(
    "explicit_key,turbo_key,env_key,expected",
    [
        (None, None, None, None),
        (None, None, "env-admin", "env-admin"),
        ("explicit-admin", None, "env-admin", "explicit-admin"),
        (None, "turbo-admin", "env-admin", "turbo-admin"),
        ("explicit-admin", "turbo-admin", "env-admin", "explicit-admin"),
    ],
)
def test_engine_admin_headers_resolve_configured_credentials(
    monkeypatch, tmp_path, explicit_key, turbo_key, env_key, expected
):
    monkeypatch.delenv("FSDPTURBO_ADMIN_KEY_FILE", raising=False)
    monkeypatch.delenv("SGLANG_ADMIN_API_KEY", raising=False)
    if env_key:
        monkeypatch.setenv("SGLANG_ADMIN_API_KEY", env_key)
    if turbo_key:
        key_file = tmp_path / "admin.key"
        key_file.write_text(turbo_key)
        key_file.chmod(0o600)
        monkeypatch.setenv("FSDPTURBO_ADMIN_KEY_FILE", str(key_file))
    args = SimpleNamespace(train_backend="fsdp_turbo" if turbo_key else "megatron", sglang_admin_api_key=explicit_key)
    expected_headers = {"Authorization": f"Bearer {expected}"} if expected else None
    assert get_engine_admin_headers(args) == expected_headers


@pytest.mark.parametrize("colocate", [True, False])
def test_rollout_and_engine_share_the_launch_key_for_admin_requests(monkeypatch, sglang_engine_module, colocate):
    module = sglang_engine_module
    monkeypatch.delenv("SGLANG_ADMIN_API_KEY", raising=False)
    server_args = {"node_rank": 0, "host": "worker", "port": 8000}
    monkeypatch.setattr(module, "_compute_server_args", lambda *_args, **_kwargs: (server_args, []))
    args = SimpleNamespace(
        colocate=colocate,
        rollout_external=False,
        sglang_router_ip=None,
        sglang_router_port=None,
        train_backend="megatron",
    )
    prepare_rollout_admin_key(args)
    engine = module.SGLangEngine(copy.copy(args), 0)
    engine._init_normal = Mock()
    engine.get_pid_and_node_id = lambda: {}
    engine.init("worker:8001", 8000, 8002, host="worker", skip_dcs_registration=True)

    key = engine._init_normal.call_args.args[0]["admin_api_key"]
    assert key
    assert get_engine_admin_headers(args) == {"Authorization": f"Bearer {key}"}
    monkeypatch.setattr(module.requests, "get", Mock(return_value=Mock(status_code=200)))
    engine.flush_cache(timeout_s=2)
    assert module.requests.get.call_args.kwargs["headers"] == {"Authorization": f"Bearer {key}"}

    # A standalone manager must never forward its generated key to a new external peer.
    with pytest.raises(ValueError, match="shared SGLang admin key"):
        engine._configure_admin_auth({}, external=True)


@pytest.mark.parametrize("suffix", [".json", ".yaml", ".toml", ".yaml-date"])
@pytest.mark.parametrize("enabled", [False, True])
def test_file_hicache_config_enables_versioned_weight_control(
    monkeypatch, sglang_engine_module, tmp_path, suffix, enabled
):
    module = sglang_engine_module
    config = tmp_path / ("cache" + (".yaml" if suffix == ".yaml-date" else suffix))
    contents = {
        ".json": json.dumps({"relax_weight_versioned_cache": enabled, "extra_backend_tag": "run-layout"}),
        ".yaml": f"relax_weight_versioned_cache: {str(enabled).lower()}\nextra_backend_tag: run-layout\n",
        ".toml": f'relax_weight_versioned_cache = {str(enabled).lower()}\nextra_backend_tag = "run-layout"\n',
        ".yaml-date": f"relax_weight_versioned_cache: {str(enabled).lower()}\nextra_backend_tag: 2026-12-04\n",
    }
    config.write_text(contents[suffix])
    key = tmp_path / "admin.key"
    key.write_text("shared-test-admin")
    key.chmod(0o600)
    monkeypatch.setenv("RELAX_HICACHE_ADMIN_KEY_FILE", str(key))
    server_args = {
        "hicache_storage_backend": "mooncake",
        "hicache_storage_backend_extra_config": "@" + str(config),
        "node_rank": 0,
        "host": "worker",
        "port": 8000,
    }
    monkeypatch.setattr(module, "_compute_server_args", lambda *_args, **_kwargs: (server_args, []))
    args = SimpleNamespace(
        fully_async=True,
        rollout_external=True,
        sglang_router_ip="router",
        sglang_router_port=30000,
        train_backend="megatron",
    )
    engine = module.SGLangEngine(args, 0, worker_type="prefill")
    engine._init_external = Mock()
    engine.get_pid_and_node_id = lambda: {}
    engine.init("worker:8001", 8000, 8002, host="worker", skip_dcs_registration=True)
    assert engine._weight_versioned_hicache is enabled
    effective = engine._init_external.call_args.args[0]
    assert effective.get("admin_api_key") == ("shared-test-admin" if enabled else None)
    if enabled:
        assert json.loads(effective["hicache_storage_backend_extra_config"]) == {
            "relax_weight_versioned_cache": True,
            "extra_backend_tag": "2026-12-04" if suffix == ".yaml-date" else "run-layout",
        }
    else:
        assert effective["hicache_storage_backend_extra_config"] == f"@{config}"
    response = Mock(status_code=200)
    monkeypatch.setattr(module.requests, "get", Mock(return_value=response))
    engine.flush_cache(timeout_s=2)
    assert module.requests.get.call_args.kwargs.get("headers") == (
        {"Authorization": "Bearer shared-test-admin"} if enabled else None
    )


@pytest.mark.parametrize(
    "admin_key,env_key",
    [(None, None), ("normal-admin-key", None), (None, "env-admin-key")],
)
def test_normal_engine_reuses_server_admin_key_for_control_requests(
    monkeypatch, sglang_engine_module, admin_key, env_key
):
    module = sglang_engine_module
    server_args = {"node_rank": 0, "host": "worker", "port": 8000}
    if admin_key is not None:
        server_args["admin_api_key"] = admin_key
    if env_key is not None:
        monkeypatch.setenv("SGLANG_ADMIN_API_KEY", env_key)
    else:
        monkeypatch.delenv("SGLANG_ADMIN_API_KEY", raising=False)
    monkeypatch.setattr(module, "_compute_server_args", lambda *_args, **_kwargs: (server_args, []))
    args = SimpleNamespace(
        train_backend="megatron",
        fully_async=True,
        rollout_external=True,
        sglang_router_ip="router",
        sglang_router_port=30000,
    )
    engine = module.SGLangEngine(args, 0)
    engine._init_external = Mock()
    engine.get_pid_and_node_id = lambda: {}
    engine.init("worker:8001", 8000, 8002, host="worker", skip_dcs_registration=True)

    expected_key = admin_key or env_key
    expected_headers = {"Authorization": f"Bearer {expected_key}"} if expected_key else None
    assert engine._admin_request_kwargs.get("headers") == expected_headers

    response = Mock()
    post = Mock(return_value=response)
    monkeypatch.setattr(module.requests, "post", post)
    engine._make_request("begin_weight_update", {})
    assert post.call_args.kwargs.get("headers") == expected_headers


@pytest.mark.parametrize(
    ("override", "error"),
    [
        ({"load_format": "dummy"}, "auto loading"),
        ({"enable_weights_cpu_backup": False}, "CPU backup"),
        ({"model_path": "other"}, "policy engine"),
    ],
)
def test_frozen_ple_rejects_incompatible_policy_before_launch(sglang_engine_module, tmp_path, override, error):
    engine = object.__new__(sglang_engine_module.SGLangEngine)
    engine._is_scaled_out = False
    engine.is_policy_engine = True
    engine.args = SimpleNamespace(rollout_load_frozen_ple_from_hf=True, hf_checkpoint=str(tmp_path))
    server_args = {"load_format": "auto", "enable_weights_cpu_backup": True, "model_path": str(tmp_path)}
    with pytest.raises(ValueError, match=error):
        engine._init_normal(server_args | override)


@pytest.mark.parametrize("turbo_config", ["present", None])
def test_debug_rollout_only_applies_turbo_override_only_with_config(
    monkeypatch, sglang_engine_module, tmp_path, turbo_config
):
    # Dropping the launch script's --sglang-json-model-override-args left the
    # engine's Turbo-config recomputation as the only override source; a
    # rollout-only debug launch that explicitly passes --turbo-config must
    # still apply it, while the config-less debug path stays untouched.
    module = sglang_engine_module
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}))
    args = SimpleNamespace(
        hf_checkpoint=str(tmp_path),
        teacher_hf_checkpoint=str(tmp_path),
        sglang_router_ip=None,
        sglang_router_port=None,
        rollout_external=False,
        opd_teacher_delta_dir=None,
        loss_type="policy_loss",
        sft_predict_interval=None,
        debug_rollout_only=True,
        lora_rank=0,
        lora_merge_mode=False,
        train_backend="fsdp_turbo",
        optimize_routing_replay=False,
        sglang_external_model_package=None,
        warm_hf_checkpoint_page_cache=False,
        turbo_config=str(tmp_path / "turbo.yaml") if turbo_config else None,
    )
    server_args = dict(
        host="localhost", port=1234, node_rank=0, model_path=str(tmp_path), load_format="auto", dp_size=1
    )
    engine = module.SGLangEngine(args, rank=0)
    monkeypatch.setattr(module, "_compute_server_args", lambda *a, **k: (server_args, []))
    monkeypatch.setattr(engine, "get_pid_and_node_id", lambda: {}, raising=False)
    monkeypatch.setattr(module, "resolve_s3_model_metadata_to_shm", lambda path, _args: path)
    captured = {}

    def fake_override(config_path, model_path, existing=None):
        captured["config"] = config_path
        return '{"num_hidden_layers": 2}'

    monkeypatch.setattr("relax.backends.fsdp_turbo.turbo_config_utils.get_turbo_sglang_model_override", fake_override)
    monkeypatch.setattr(module.Envs, "RELAX_OPD_PER_POS_TOKEN_IDS", False, raising=False)
    monkeypatch.setattr(module, "ServerArgs", SimpleNamespace)
    launched = {}
    monkeypatch.setattr(module, "launch_server_process", lambda server, **kwargs: launched.update(vars(server)))
    engine.init(
        "localhost:8000", 8001, 8002, host="localhost", skip_router_registration=True, skip_dcs_registration=True
    )

    if turbo_config:
        assert captured["config"] == str(tmp_path / "turbo.yaml")
        assert launched["json_model_override_args"] == '{"num_hidden_layers": 2}'
    else:
        assert not captured
        assert "json_model_override_args" not in launched
