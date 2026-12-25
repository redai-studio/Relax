# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Render the image-native recipe without submitting a Ray job."""

import json
import os
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]


def test_optimized_launcher_uses_stable_checkpoints_and_image_dependencies():
    environment = dict(
        os.environ,
        MODEL_DIR="/model",
        DATA_DIR="/data",
        SAVE_DIR="/checkpoints",
        EXP_NAME="cpu-validation",
        DRY_RUN="1",
        RUNTIME_ENV_JSON="{}",
    )
    environment.pop("QWEN35_WHOLEPACK", None)
    script = ROOT / "scripts/training/sft/run-qwen35-optimized-64xblackwell.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    outputs = [
        json.loads(subprocess.check_output(["bash", str(script)], env=environment, text=True)) for _ in range(2)
    ]
    for output in outputs:
        argv = output["argv"]
        assert argv[argv.index("--load") + 1] == argv[argv.index("--save") + 1] == "/checkpoints/cpu-validation"
        assert "--sft-wholepack" in argv
        assert "--sft-packing-strategy" not in argv
        assert "--save-interval" in argv
        worker_env = output["runtime_env"]["env_vars"]
        assert json.loads(argv[argv.index("--train-env-vars") + 1]) == worker_env
        assert "RELAX_SFT_WHOLEPACK" not in worker_env
        assert worker_env["EP_DISABLE_GIN"] == "1"
        preloads = worker_env["LD_PRELOAD"].split(":")
        assert not any(Path(path).name.startswith("libcublas") for path in preloads)


def test_optimized_shell_preserves_worker_environment_and_argument_overrides():
    environment = dict(
        os.environ,
        MODEL_DIR="/model with spaces",
        DATA_DIR="/data with spaces.jsonl",
        SAVE_DIR="/checkpoints with spaces",
        EXP_NAME="cpu-validation",
        DRY_RUN="1",
        RUNTIME_ENV_JSON=json.dumps(
            {"env_vars": {"CUSTOM_WORKER_KEY": "preserved", "NCCL_ALGO": "Ring"}, "pip": ["example-package"]}
        ),
    )
    script = ROOT / "scripts/training/sft/run-qwen35-optimized-64xblackwell.sh"
    output = json.loads(
        subprocess.check_output(["bash", str(script), "--num-rollout", "3"], env=environment, text=True)
    )
    argv = output["argv"]
    assert argv[-2:] == ["--num-rollout", "3"]
    assert argv[argv.index("--hf-checkpoint") + 1] == "/model with spaces"
    assert argv[argv.index("--prompt-data") + 1] == "/data with spaces.jsonl"
    for flag in ("--load", "--save"):
        assert argv[argv.index(flag) + 1] == "/checkpoints with spaces/cpu-validation"
    # The shared model definition sets alltoall; the recipe's later flex setting must win.
    dispatch = [argv[i + 1] for i, value in enumerate(argv) if value == "--moe-token-dispatcher-type"]
    assert dispatch[-1] == "flex"
    assert argv[argv.index("--moe-flex-dispatcher-backend") + 1] == "deepepv2"
    assert output["runtime_env"]["pip"] == ["example-package"]
    assert output["runtime_env"]["env_vars"]["CUSTOM_WORKER_KEY"] == "preserved"
    assert "NCCL_ALGO" not in output["runtime_env"]["env_vars"]


def test_multimodal_recipe_configures_training_args_and_worker_env():
    environment = dict(os.environ, MODEL_DIR="/model", DATA_DIR="/data", SAVE_DIR="/checkpoints", DRY_RUN="1")
    script = ROOT / "scripts/training/sft/run-qwen35-optimized-64xblackwell.sh"
    output = json.loads(
        subprocess.check_output(
            ["bash", str(script), "--multimodal", "--num-rollout", "15"], env=environment, text=True
        )
    )
    argv = output["argv"]
    assert "--multimodal" not in argv
    assert argv[-2:] == ["--num-rollout", "15"]
    values = {arg: argv[i + 1] for i, arg in enumerate(argv[:-1]) if arg.startswith("--")}
    assert json.loads(values["--multimodal-keys"]) == {"image": "images"}
    assert values["--sft-invalid-multimodal-strategy"] == "error"
    runtime = output["runtime_env"]["env_vars"]
    train = json.loads(values["--train-env-vars"])
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        assert 0 < int(runtime[key]) < int(train[key])
        assert key in runtime["RELAX_PROPAGATE_ENV_VARS"].split(",")
    assert train["RELAX_DISABLE_VISION_BRANCH_SYNC"] == "0"
    assert train["RELAX_LOGPROB_FAST_PATH"] == "0"


@pytest.mark.parametrize(
    "entry",
    [
        "scripts/training/sft/run-qwen35-optimized-64xblackwell.sh",
        "scripts/training/cpt/run-qwen3.6-35B-A3B-cpt-256k-64xgpu.sh",
    ],
)
@pytest.mark.parametrize("wholepack", ["0", "1"])
def test_wholepack_can_be_disabled_without_disabling_model_optimizations(entry, wholepack):
    environment = dict(
        os.environ,
        MODEL_DIR="/model",
        DATA_DIR="/data",
        SAVE_DIR="/checkpoints",
        DRY_RUN="1",
        QWEN35_WHOLEPACK=wholepack,
        GLOBAL_BATCH_SIZE="2048",
    )
    script = ROOT / entry
    output = json.loads(subprocess.check_output(["bash", str(script)], env=environment, text=True))
    argv = output["argv"]
    assert argv[argv.index("--global-batch-size") + 1] == "2048"
    assert ("--sft-wholepack" in argv) is (wholepack == "1")
    if wholepack == "0":
        assert argv[argv.index("--sft-packing-strategy") + 1] == "binpack"
    assert argv[argv.index("--custom-megatron-before-train-step-hook-path") + 1] == (
        "relax.models.qwen3_5.recipe.before_step"
    )
    assert "--overlap-dispatch-backward-with-experts-wgrad" in argv
