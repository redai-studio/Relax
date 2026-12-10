# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def node_command():
    path = Path(__file__).resolve().parents[3] / "scripts/tools/run_on_each_ray_node.py"
    spec = importlib.util.spec_from_file_location("_test_node_command", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("node_failure", ["departed", "pending"])
def test_node_commands_preserve_success_and_bound_missing_node(monkeypatch, capsys, node_command, node_failure):
    module = node_command
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: SimpleNamespace(
            timeout=2, list=False, command=["echo", "ready"], include_cpu=False, node_id=None, with_gpu=False
        ),
    )
    monkeypatch.setattr(module.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        module.ray,
        "nodes",
        lambda: [
            {"Alive": True, "NodeID": "a" * 56, "NodeManagerAddress": "192.0.2.1", "Resources": {"GPU": 1}},
            {"Alive": True, "NodeID": "b" * 56, "NodeManagerAddress": "192.0.2.2", "Resources": {"GPU": 1}},
        ],
    )
    command = Mock()
    command.options.return_value.remote.side_effect = ["good", "lost"]
    monkeypatch.setattr(module, "run_command", command)
    waits = [(["good"], ["lost"]), (["lost"], []) if node_failure == "departed" else ([], ["lost"])]
    monkeypatch.setattr(module.ray, "wait", Mock(side_effect=waits))
    monkeypatch.setattr(module.time, "monotonic", lambda: 0)

    def get(ref):
        if ref == "lost":
            raise module.ray.exceptions.TaskUnschedulableError("node left")
        return {"node": "192.0.2.1", "success": True, "stdout": "ready", "stderr": "", "error": ""}

    monkeypatch.setattr(module.ray, "get", get)
    cancel = Mock()
    monkeypatch.setattr(module.ray, "cancel", cancel)
    with pytest.raises(RuntimeError, match=r"1 task\(s\) failed"):
        module.main()

    assert "ready" in capsys.readouterr().out
    assert [call.kwargs["scheduling_strategy"].node_id for call in command.options.call_args_list] == [
        "a" * 56,
        "b" * 56,
    ]
    assert all(not call.kwargs["scheduling_strategy"].soft for call in command.options.call_args_list)
    assert all(call.args[-1] == 2 for call in command.options.return_value.remote.call_args_list)
    if node_failure == "pending":
        cancel.assert_called_once_with("lost", force=False)
    else:
        cancel.assert_not_called()


def test_remote_command_honors_explicit_timeout(node_command, monkeypatch):
    monkeypatch.setenv("RAY_CMD_TIMEOUT", "300")
    result = node_command.run_command._function("sleep 10", timeout=1)
    assert result["success"] is False
    assert "timed out after 1 seconds" in result["error"]


def test_cancelled_worker_reaps_command_process_group(node_command, tmp_path):
    import ctypes
    import json
    import multiprocessing
    import os
    import shlex
    import signal
    import sys
    import time

    ready = tmp_path / "command.json"
    code = (
        "import json,os,subprocess,sys; from pathlib import Path; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
        f"Path({str(ready)!r}).write_text(json.dumps([os.getpid(),child.pid])); child.wait()"
    )
    command = f"exec {shlex.quote(sys.executable)} -c {shlex.quote(code)}"

    def worker():
        # Own and reap the command's descendants even after its parent is killed.
        assert ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) == 0
        signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            node_command.run_command._function(command, timeout=30)
        except KeyboardInterrupt:
            pass
        while True:
            try:
                os.waitpid(-1, 0)
            except ChildProcessError:
                break

    process = multiprocessing.get_context("fork").Process(target=worker)
    process.start()
    command_pids = []
    try:
        deadline = time.monotonic() + 5
        while not ready.exists():
            assert time.monotonic() < deadline, "Command did not start"
            time.sleep(0.01)
        command_pids = json.loads(ready.read_text())
        os.kill(process.pid, signal.SIGINT)
        process.join(timeout=3)
        assert not process.is_alive(), "Cancelled worker left its command group running"
        assert process.exitcode == 0
        for pid in command_pids:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
    finally:
        if command_pids:
            try:
                os.killpg(command_pids[0], signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.join(timeout=3)
        if process.is_alive():
            process.kill()
            process.join(timeout=3)
