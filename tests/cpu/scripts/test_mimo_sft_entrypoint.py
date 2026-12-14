# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
PRO_BENCHMARK = "pro-opensearch-vl-sft-70layer-128xgpu"
PRO_LONG_CONTEXT = "pro-vl-sft-128k-70layer-160xgpu"


@pytest.fixture
def launch(tmp_path):
    recipes = tmp_path / "scripts/training/sft"
    recipes.mkdir(parents=True)
    for recipe in (SCRIPTS / "training/sft").glob("*mimo-v2.6-*.sh"):
        shutil.copy(recipe, recipes)
    (tmp_path / "scripts/models").symlink_to(SCRIPTS / "models", target_is_directory=True)
    entry = tmp_path / "scripts/entrypoint"
    entry.mkdir()
    # A regression must never run the local launcher's real process cleanup.
    (entry / "local.sh").write_text("echo local-entrypoint >&2; exit 23\n")
    (entry / "ray-job.sh").write_text('export RELAX_ENTRYPOINT_MODE=ray-job RUNTIME_ENV_JSON="{}"; exec bash "$@"\n')
    for name, code in {
        "timeout": 'shift; exec "$@"',
        "ray": (
            'if [ "$1" = status ]; then exit "${STATUS:-0}"; fi\nprintf "%s\\n" "${RAY_API_SERVER_ADDRESS:-}" "$@"'
        ),
    }.items():
        cmd = tmp_path / name
        cmd.write_text("#!/bin/sh\n" + code + "\n")
        cmd.chmod(0o755)
    checkpoint = tmp_path / "full checkpoint"
    checkpoint.mkdir()

    def run(recipe, **env):
        config = dict(num_hidden_layers=48, n_routed_experts=256, moe_layer_freq=[1] * 48)
        if recipe.startswith("pro-"):
            config = dict(
                num_hidden_layers=70,
                hidden_size=6144,
                intermediate_size=16384,
                num_attention_heads=128,
                num_key_value_heads=8,
                head_dim=192,
                v_head_dim=128,
                partial_rotary_factor=0.334,
                rope_theta=10000000,
                layernorm_epsilon=1e-5,
                vocab_size=152576,
                n_routed_experts=384,
                moe_intermediate_size=2048,
                num_experts_per_tok=8,
                moe_layer_freq=[0] + [1] * 69,
            )
        (checkpoint / "config.json").write_text(json.dumps(config))
        return subprocess.run(
            [
                "bash",
                recipes / f"run-mimo-v2.6-{recipe}.sh",
                checkpoint,
                "input data",
                "save dir",
                "--seed",
                "42",
            ],
            env={
                "PATH": f"{tmp_path}:{os.defpath}",
                "PYTHON": sys.executable,
                **env,
            },
            cwd=tmp_path,
            text=True,
            capture_output=True,
            timeout=15,
        )

    return run


@pytest.mark.parametrize(
    ("recipe", "actor_gpus"),
    [
        ("flash-opensearch-vl-sft-48layer-64xgpu", 64),
        ("flash-kimi-sft-48layer-64xgpu", 64),
        (PRO_BENCHMARK, 128),
        (PRO_LONG_CONTEXT, 160),
    ],
)
def test_multinode_avoids_local_startup(launch, recipe, actor_gpus):
    for env in ({}, {"RAY_ADDRESS": "head:6379", "STATUS": "1"}, {"RELAX_ENTRYPOINT_MODE": "local"}):
        result = launch(recipe, **env)
        assert result.returncode == 1 and "Multi-node MiMo SFT" in result.stderr
        assert "local-entrypoint" not in result.stderr and "submit" not in result.stdout

    for env in ({"RAY_ADDRESS": "head:6379"}, {"RELAX_ENTRYPOINT_MODE": "spmd-multinode", "RUNTIME_ENV_JSON": "{}"}):
        result = launch(recipe, RAY_DASHBOARD_ADDRESS="http://head:8265", **env)
        assert result.returncode == 0, result.stderr
        args = result.stdout.splitlines()
        assert args.count("submit") == 1 and "--address=http://head:8265" in args
        assert json.loads(args[args.index("--resource") + 1])["actor"] == [1, actor_gpus]
        assert args[args.index("--prompt-data") + 1] == "input data"
        assert args[-2:] == ["--seed", "42"]


@pytest.mark.parametrize("api_address", ["", "https://jobs.example.org"])
def test_mimo_pro_job_submission_uses_http_endpoint_with_gcs_address(launch, api_address):
    dashboard = "https://dashboard.example.org"
    result = launch(
        PRO_LONG_CONTEXT,
        RAY_ADDRESS="head:6379",
        RAY_DASHBOARD_ADDRESS=dashboard,
        RAY_API_SERVER_ADDRESS=api_address,
    )
    assert result.returncode == 0, result.stderr
    # Ray Jobs resolves the environment before the CLI flag, including the GCS address.
    submitted_api, *args = result.stdout.splitlines()
    assert args[:2] == ["job", "submit"]
    assert submitted_api == (api_address or dashboard)
    assert f"--address={submitted_api}" in args


def test_mimo_pro_existing_ray_job_propagates_driver_failure(launch, tmp_path):
    # Only replace the training process. The recipe must run it directly inside a Ray Job.
    driver = tmp_path / "relax/entrypoints/train.py"
    driver.parent.mkdir(parents=True)
    (tmp_path / "relax/__init__.py").touch()
    driver.write_text('import sys\nprint(*sys.argv[1:], sep="\\n")\nsys.exit(17)\n')
    result = launch(PRO_BENCHMARK, RAY_JOB_CONFIG_JSON_ENV_VAR="{}")
    assert result.returncode == 17, result.stderr
    args = result.stdout.splitlines()
    assert "submit" not in args
    assert args[args.index("--prompt-data") + 1] == "input data"
    assert args[-2:] == ["--seed", "42"]
