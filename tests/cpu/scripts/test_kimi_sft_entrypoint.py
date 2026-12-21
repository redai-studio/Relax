# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def launch(tmp_path):
    # Copy just the launcher. The real entrypoint stops processes on the host.
    script = Path("scripts/training/sft/run-kimi-k3.1-pro-sft-fsdp-turbo-1024xnpu.sh")
    launcher = tmp_path / script
    launcher.parent.mkdir(parents=True)
    shutil.copy(Path(__file__).resolve().parents[3] / script, launcher)
    entry = tmp_path / "scripts/entrypoint/local-npu-multinode.sh"
    entry.parent.mkdir()
    entry.write_text('echo bootstrap\nexport RUNTIME_ENV_JSON=\'{"env_vars":{"EXISTING":"1"}}\'\n')
    adapter = tmp_path / "fsdp_turbo/models/kimi/kimi_k31_pro/adapter.py"
    adapter.parent.mkdir(parents=True)
    adapter.touch()
    config = Path("configs/turbo_config/kimi_k31_pro.yaml")
    (tmp_path / config).parent.mkdir(parents=True)
    shutil.copy(Path(__file__).resolve().parents[3] / config, tmp_path / config)
    for name in ("model.safetensors.index.json", "fsdp_turbo/fsdp_turbo_config.py", "train.jsonl"):
        (tmp_path / name).touch()

    def run(**overrides):
        env = dict(
            PATH=os.environ["PATH"],
            HF_CHECKPOINT=str(tmp_path),
            FSDPTURBO_ROOT=str(tmp_path),
            DATA_PATH=str(tmp_path / "train.jsonl"),
            POD_NAME="head",
            MASTER_ADDR="head",
            HOST_IP="127.0.0.1",
            WORLD_SIZE="64",
        )
        env.update(overrides)
        stub = 'ulimit() { :; }; ray() { printf "%s\\n" "$@"; }; source "$1"'
        return subprocess.run(
            ["bash", "-c", stub, "test", str(launcher)], env=env, capture_output=True, text=True, timeout=15
        )

    return run


def test_ray_submission_modes(launch):
    existing = launch(MASTER_ADDR="127.0.0.1")
    assert existing.returncode == 0 and existing.stdout.startswith("job\nsubmit\n")
    worker = launch(START_LOCAL_RAY="1", POD_NAME="worker")
    assert worker.returncode == 0 and worker.stdout == "bootstrap\n"
    head = launch(START_LOCAL_RAY="1")
    assert head.returncode == 0 and head.stdout.startswith("bootstrap\njob\nsubmit\n")
    env = json.loads(head.stdout.split("--runtime-env-json=")[1].splitlines()[0])["env_vars"]
    assert env["MASTER_ADDR"] == "127.0.0.1" and env["EXISTING"] == "1"


@pytest.mark.parametrize(
    "settings", [{"RAY_ADDRESS": "auto"}, {"RELAX_ENTRYPOINT_MODE": "ray-job"}, {"WORLD_SIZE": "2"}]
)
def test_reject_unsafe_bootstrap_before_sourcing(launch, settings):
    result = launch(START_LOCAL_RAY="1", **settings)
    assert result.returncode != 0 and not result.stdout
