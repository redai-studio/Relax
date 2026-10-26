# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Capture package entry points and scheduler subprocess compatibility."""

import pickle
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "module,flag",
    [
        ("examples.specforge.capture", "--validate-only"),
        ("examples.specforge.capture.client", "--validate-only"),
        ("examples.specforge.capture.server", "--aux-layer-ids"),
        ("examples.specforge.capture_server", "--aux-layer-ids"),
    ],
)
def test_capture_entrypoints_expose_cli(module: str, flag: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", module, "--help"], cwd=ROOT, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert flag in result.stdout
    assert "RuntimeWarning" not in result.stderr


def test_capture_package_preserves_client_helpers() -> None:
    from examples.specforge import capture
    from examples.specforge.capture import client

    for name in capture.__all__:
        assert getattr(capture, name) is getattr(client, name)
    with pytest.raises(AttributeError):
        getattr(capture, "unknown_capture_option")


def test_capture_config_import_does_not_load_client_or_gpu_dependencies() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from examples.specforge.capture.config import capture_engine_options\n"
            "assert capture_engine_options(2048, 1, 32768)['context_length'] == 2056\n"
            "assert not {'torch', 'sglang', 'examples.specforge.capture.client'}.intersection(sys.modules)\n",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_capture_scheduler_hook_unpickles_in_fresh_process() -> None:
    from examples.specforge.capture.patch import run_scheduler_process_with_capture

    # SGLang passes this callable to spawned scheduler workers by module name.
    payload = pickle.dumps(run_scheduler_process_with_capture)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import pickle, sys\n"
            "callback = pickle.loads(sys.stdin.buffer.read())\n"
            "from examples.specforge.capture.patch import run_scheduler_process_with_capture\n"
            "assert callback is run_scheduler_process_with_capture\n",
        ],
        input=payload,
        cwd=ROOT,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr.decode()
