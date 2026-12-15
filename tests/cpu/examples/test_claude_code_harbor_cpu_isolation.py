# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise the sandbox launch boundary and the real xdist worker planner."""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux sandbox affinity")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "inherited_cpus,expected_workers",
    [
        ({98, 101, 107, 110, 146, 191}, 4),
        ({98, 191}, 2),
    ],
)
async def test_harbor_launch_caps_xdist_auto_to_the_sandbox_affinity(
    tmp_path, monkeypatch, inherited_cpus, expected_workers
):
    pytest.importorskip("harbor.environments.singularity")
    pytest.importorskip("xdist")
    from examples.claude_code_harbor.harbor_environment import BoundedApptainerEnvironment

    environment = object.__new__(BoundedApptainerEnvironment)
    environment.trial_paths = SimpleNamespace(trial_dir=tmp_path / "trial")
    environment.environment_dir = tmp_path / "task" / "environment"
    environment._sif_cache_root = tmp_path / "cache"
    environment._sif_path = tmp_path / "task.sif"
    environment._exec_token = "synthetic-test-token"
    environment._http_client = None
    environment._image_lease = SimpleNamespace(lock_path=tmp_path / "image.lock")
    environment._mounts = []
    environment._pids_limit = 64
    environment._workdir = "/workspace"
    environment._resource_value = {"cpu": 4, "memory": 64}.__getitem__
    environment._resource_guard = SimpleNamespace(
        required=False, before_start=lambda: None, supervisor_environment=lambda: {}
    )
    environment.logger = logging.getLogger(__name__)

    task_tests = environment.environment_dir.parent / "tests"
    task_tests.mkdir(parents=True)
    (task_tests / "git_targets.json").write_text("{}\n")
    runtime_tmp = environment._sif_cache_root / "runtime" / "tmp"
    runtime_tmp.mkdir(parents=True)
    (runtime_tmp / "claude_srt_wrapper.sh").write_text(
        'REAL="${SRT_WRAP_REAL:-/usr/local/bin/claude.real}"\n'
        '"denyWrite": ["/opt/mimo-verifier-state"]\n'
        'exec "$SRT_BIN" --settings "$SETTINGS" -- "$REAL" "$@"\n'
    )
    launched = []

    async def capture_supervisor(*args, **_kwargs):
        launched.append(args)
        return SimpleNamespace(pid=123)

    async def server_ready():
        pass

    environment._wait_for_server = server_ready
    monkeypatch.setenv("RELAX_SESSION_ID", "sandbox-affinity-test")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: inherited_cpus)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", capture_supervisor)
    try:
        await environment._start_server()
    finally:
        if environment._http_client is not None:
            await environment._http_client.aclose()

    (supervisor,) = launched
    apptainer = supervisor[supervisor.index("apptainer") :]
    assert float(apptainer[apptainer.index("--cpus") + 1]) == 4
    cpu_list = apptainer[apptainer.index("--cpuset-cpus") + 1]
    cpus = set()
    for part in cpu_list.split(","):
        start, _, end = part.partition("-")
        cpus.update(range(int(start), int(end or start) + 1))
    assert cpus <= inherited_cpus and len(cpus) == expected_workers
    sandbox_env = dict(value.split("=", 1) for flag, value in zip(apptainer, apptainer[1:]) if flag == "--env")

    # xdist already creates the worker specifications by this hook, but has
    # not spawned workers. Even the unbounded old setting remains cheap to probe.
    probe = """
from pathlib import Path
import pytest

class WorkerProbe:
    def pytest_xdist_setupnodes(self, config, specs):
        Path("worker-count").write_text(str(len(specs)))
        pytest.exit("captured xdist worker plan", returncode=0)

raise SystemExit(pytest.main(
    ["-p", "xdist.plugin", "-n", "auto", "-p", "no:cacheprovider", "test_probe.py"],
    plugins=[WorkerProbe()],
))
"""
    (tmp_path / "test_probe.py").write_text("def test_probe(): pass\n")
    env = os.environ.copy()
    for key in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTEST_XDIST_AUTO_NUM_WORKERS"):
        env.pop(key, None)
    env.update(sandbox_env, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    result = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-c", probe],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert int((tmp_path / "worker-count").read_text()) == expected_workers
