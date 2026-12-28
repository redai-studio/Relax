# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def launch(tmp_path):
    # Copy the real launcher but isolate it from the entrypoint that stops local processes.
    root = Path(__file__).resolve().parents[3]
    script = Path("scripts/training/sft/run-kimi-k3.1-pro-sft-fsdp-turbo-512xnpu.sh")
    for path in (script, Path("configs/turbo_config/kimi_k31_pro.yaml")):
        (tmp_path / path).parent.mkdir(parents=True)
        shutil.copy(root / path, tmp_path / path)
    entry = tmp_path / "scripts/entrypoint/local-npu-multinode.sh"
    entry.parent.mkdir()
    entry.write_text('echo bootstrap\nexport RUNTIME_ENV_JSON=\'{"env_vars":{"EXISTING":"1"}}\'\n')
    for name in (
        "model.safetensors.index.json",
        "train.jsonl",
        "fsdp_turbo/fsdp_turbo_config.py",
        "fsdp_turbo/models/kimi/kimi_k31_pro/adapter.py",
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()

    def run(**settings):
        stub = r"""
            export HF_CHECKPOINT=$PWD FSDPTURBO_ROOT=$PWD DATA_PATH=$PWD/train.jsonl
            export POD_NAME=${POD_NAME:-head} MASTER_ADDR=${MASTER_ADDR:-head} WORLD_SIZE=${WORLD_SIZE:-64}
            ulimit() { :; }
            ray() { printf '%s\n' "$@"; return "${RAY_EXIT:-0}"; }
            source "$1"
        """
        cmd = ["bash", "-c", stub, "test", str(script)]
        env = {"PATH": os.environ["PATH"], **settings}
        return subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15)

    return run


def test_only_ray_head_submits(launch):
    existing = launch(MASTER_ADDR="127.0.0.1", FSDP_TURBO_D2H_WINDOW="")
    assert existing.returncode == 0 and existing.stdout.startswith("job\nsubmit\n")
    train_env = json.loads(existing.stdout.split("--train-env-vars\n")[1].splitlines()[0])
    assert "FSDP_TURBO_D2H_WINDOW" not in train_env
    worker = launch(MASTER_ADDR="127.0.0.1", HOST_IP="127.0.0.2", POD_NAME="worker")
    assert worker.returncode != 0 and not worker.stdout
    worker = launch(START_LOCAL_RAY="1", POD_NAME="worker", HOST_IP="127.0.0.2")
    assert worker.returncode == 0 and worker.stdout == "bootstrap\n"
    head = launch(START_LOCAL_RAY="1", HOST_IP="127.0.0.1")
    assert head.returncode == 0 and head.stdout.startswith("bootstrap\njob\nsubmit\n")
    env = json.loads(head.stdout.split("--runtime-env-json=")[1].splitlines()[0])["env_vars"]
    assert env["MASTER_ADDR"] == "127.0.0.1" and env["EXISTING"] == "1"


@pytest.mark.parametrize("key", ["RAY_ADDRESS", "RAY_DASHBOARD_ADDRESS", "RELAX_ENTRYPOINT_MODE", "WORLD_SIZE"])
def test_reject_unsafe_bootstrap_before_sourcing(launch, key):
    result = launch(START_LOCAL_RAY="1", HOST_IP="127.0.0.1", **{key: "2" if key == "WORLD_SIZE" else "external"})
    assert result.returncode != 0 and not result.stdout
    assert ("WORLD_SIZE" if key == "WORLD_SIZE" else "externally managed") in result.stderr


def test_submission_log_preserves_ray_failure(launch, tmp_path):
    result = launch(LOG_DIR="output", RAY_EXIT="17")
    assert result.returncode == 17
    (log,) = (tmp_path / "output").glob("*.log")
    assert log.read_text() == result.stdout
