# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Execute recipe shells at the CLI boundary without contacting Ray or CUDA."""

import json
import os
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts/training/sft"
QWEN38_SCRIPTS = ROOT / "examples/models/qwen3.8-flash-next/scripts"


def run_recipe(tmp_path, *, script="run-qwen38-long-context.sh", extra=(), **overrides):
    env = os.environ.copy()
    for name in (
        "CONTEXT_LENGTH",
        "QWEN38_BACKEND_PROFILE",
        "LOAD_DIR",
        "DATA_MODE",
        "RESUME",
        "EXP_NAME",
        "MAX_TOKENS_PER_GPU",
        "QWEN38_PLE_INPUT_HALO_TRANSPORT",
        "RUNTIME_ENV_JSON",
        "RAY_NO_WAIT",
        "RAY_API_SERVER_ADDRESS",
        "RAY_JOBS_ADDRESS",
        "RELAX_QSA_EXACT_FRESH_MODE",
        "RELAX_QWEN38_QSA_SELECTOR_BACKEND",
    ):
        env.pop(name, None)
    env.update(
        DRY_RUN="1",
        MODEL_DIR=str(tmp_path / "model"),
        DATA_DIR=str(tmp_path / "data.jsonl"),
        SAVE_DIR=str(tmp_path / "save"),
        MEGATRON=env.get("MEGATRON", "/run/ci-megatron"),
        RELAX_HYBRID_EP_COMMIT="recipe-test",
        RELAX_ENTRYPOINT_MODE="test",
        SUBMISSION_ID="recipe-test-job",
    )
    env.update(overrides)
    # These cases exercise recipe/manifest behavior, not the external GPU cluster.
    # Intercept only the architecture probe; all actual recipe Python still runs.
    import shlex
    import sys

    shim = tmp_path / "python-boundary"
    shim.mkdir(exist_ok=True)
    executable = shim / "python3"
    probe = ROOT / "scripts/tools/validate_mok_architecture.py"
    probe_code = (
        "import json,os\nfrom pathlib import Path\n"
        "if path := os.environ.get('CAPTURE_ARCHITECTURE_PROBE'):\n"
        " Path(path).write_text(json.dumps({'address':os.environ.get('RAY_ADDRESS')}))\n"
    )
    executable.write_text(
        f'#!/bin/sh\nif [ "$1" = {shlex.quote(str(probe))} ]; then '
        f"exec {shlex.quote(sys.executable)} -c {shlex.quote(probe_code)}; fi\n"
        f'exec {shlex.quote(sys.executable)} "$@"\n'
    )
    executable.chmod(0o755)
    env["PATH"] = str(shim) + os.pathsep + env["PATH"]
    return subprocess.run(["bash", str(SCRIPTS / script), *extra], env=env, capture_output=True, text=True, timeout=60)


def option(argv, name):
    values = [
        arg.split("=", 1)[1] if arg.startswith(name + "=") else argv[i + 1]
        for i, arg in enumerate(argv)
        if arg == name or arg.startswith(name + "=")
    ]
    return values[-1]


def parse_recipe_args(monkeypatch, payload):
    # Parse actual emitted arguments. Only HF files and the GPU architecture
    # query are bypassed: no weights, CUDA context, or cluster is needed.
    pytest.importorskip("megatron.training.arguments")
    import sys
    from unittest.mock import patch

    from relax.utils.arguments import parse_args

    for key, value in payload["runtime_env"]["env_vars"].items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(
        sys, "argv", ["recipe-test", *payload["argv"][3:], "--skip-hf-validate", "--disable-s3-model-download"]
    )
    with patch("megatron.training.arguments.get_device_arch_version", return_value=10):
        return parse_args()


@pytest.mark.parametrize(
    "context,seq,cp,budget,mode",
    [
        ("512k", 524288, 8, 65536, "full"),
        ("1m", 1048576, 16, 32768, "adaptive"),
    ],
)
def test_native_recipe_cli_and_real_parser(tmp_path, monkeypatch, context, seq, cp, budget, mode):
    result = run_recipe(tmp_path, CONTEXT_LENGTH=context, QWEN38_BACKEND_PROFILE="native")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    argv, env = payload["argv"], payload["runtime_env"]["env_vars"]
    assert option(argv, "--seq-length") == str(seq)
    assert option(argv, "--context-parallel-size") == str(cp)
    assert option(argv, "--max-tokens-per-gpu") == str(budget)
    assert "--custom-dataset-class" not in argv
    assert option(argv, "--num-rollout") == "200"
    assert option(argv, "--load").endswith(f"qwen38-{context}-32gpu")
    assert "--save" not in argv and "--use-clearml" not in argv
    assert env["QWEN38_PLE_INPUT_HALO_TRANSPORT"] == mode
    assert json.loads(option(argv, "--train-env-vars"))["QWEN38_PLE_INPUT_HALO_TRANSPORT"] == mode
    assert not (tmp_path / "save").exists()
    import torch

    args = parse_recipe_args(monkeypatch, payload)
    assert (args.seq_length, args.context_parallel_size, args.pipeline_model_parallel_size) == (seq, cp, 2)
    assert (args.tensor_model_parallel_size, args.expert_model_parallel_size, args.global_batch_size) == (1, 8, 32)
    assert args.num_layers == 48 and args.mtp_num_layers == 1
    assert args.empty_unused_memory_level == 0
    assert args.num_epoch is None
    assert args.custom_dataset_class_path is None
    assert args.sft_oversize_strategy == "custom"
    assert args.max_tokens_per_gpu == budget
    assert args.resource["actor"] == [1, 32]
    # Exercise native dataset sizing with real input records, without rendering
    # or opening any GPU context. A single epoch must not shorten NUM_STEPS.
    from relax.engine.sft.bootstrap import resolve_sft_num_rollout

    data = tmp_path / "data.jsonl"
    data.write_text((json.dumps({"messages": [{"role": "user", "content": "hello"}]}) + "\n") * 32)
    resolve_sft_num_rollout(args)
    assert args.num_rollout == 200
    assert args.num_rollout_per_epoch == 1
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize(
    "script,context",
    [("run-qwen38-512k-cp.sh", "512k"), ("run-qwen38-1m-cp.sh", "1m")],
)
def test_wrappers_and_argument_forwarding(tmp_path, script, context):
    result = run_recipe(tmp_path, script=script, extra=("--lr", "1e-5"))
    assert result.returncode == 0, result.stderr
    argv = json.loads(result.stdout)["argv"]
    assert option(argv, "--load").endswith(f"qwen38-{context}-32gpu")
    assert option(argv, "--lr") == "1e-5"


@pytest.mark.parametrize(
    "overrides,fragment",
    [
        ({"CONTEXT_LENGTH": "unknown"}, "CONTEXT_LENGTH must"),
        ({"MAX_TOKENS_PER_GPU": "0"}, "Require positive"),
        ({"MAX_TOKENS_PER_GPU": "65537"}, "Require positive"),
        ({"CONTEXT_LENGTH": "1m", "MAX_TOKENS_PER_GPU": "131073"}, "Require positive"),
        ({"RESUME": "yes"}, "RESUME must"),
        ({"RESUME": "1"}, "Set EXP_NAME"),
        ({"RESUME": "1", "EXP_NAME": "saved"}, "original checkpoint tracker"),
        ({"RELAX_SKIP_NONFINITE_GRAD": "1"}, "incompatible with MoK/FSDP"),
    ],
)
def test_invalid_recipe_rejected_without_submission(tmp_path, overrides, fragment):
    result = run_recipe(tmp_path, **overrides)
    assert result.returncode != 0
    assert fragment in result.stderr


def test_checkpoint_identity_and_resume_scheduler(tmp_path):
    # Capture the real submission command at the Ray executable boundary.
    # All recipe setup and checkpoint-identity handling execute normally.
    executable = tmp_path / "bin/ray"
    executable.parent.mkdir()
    executable.write_text(
        "#!/usr/bin/env python3\nimport json,os,sys\nfrom pathlib import Path\n"
        "Path(os.environ['CAPTURE_RAY']).write_text(json.dumps(sys.argv[1:]))\n"
    )
    executable.chmod(0o755)
    capture = tmp_path / "ray.json"
    result = run_recipe(
        tmp_path,
        QWEN38_BACKEND_PROFILE="native",
        DRY_RUN="0",
        EXP_NAME="saved",
        SAVE_INTERVAL="100",
        CAPTURE_RAY=str(capture),
        PATH=str(executable.parent) + os.pathsep + os.environ["PATH"],
    )
    assert result.returncode == 0, result.stderr
    submitted = json.loads(capture.read_text())
    assert submitted[:2] == ["job", "submit"]
    assert "--no-wait" not in submitted
    checkpoint = tmp_path / "save/saved"
    assert (checkpoint / "recipe-config.json").is_file()
    (checkpoint / "latest_checkpointed_iteration.txt").write_text("99\n")
    fresh = run_recipe(tmp_path, QWEN38_BACKEND_PROFILE="native", EXP_NAME="saved")
    assert fresh.returncode != 0 and "Checkpoint already exists" in fresh.stderr
    resumed = run_recipe(
        tmp_path,
        QWEN38_BACKEND_PROFILE="native",
        RESUME="1",
        EXP_NAME="saved",
        NUM_STEPS="210",
        extra=("--ckpt-step", "99"),
    )
    assert resumed.returncode == 0, resumed.stderr
    argv = json.loads(resumed.stdout)["argv"]
    assert "--use-checkpoint-opt_param-scheduler" in argv
    assert option(argv, "--ckpt-step") == "99"
    assert option(argv, "--num-rollout") == "210"
    for changed in ({"CONTEXT_LENGTH": "1m"}, {"GBS": "16"}, {"SEED": "1"}, {"MAX_TOKENS_PER_GPU": "32768"}):
        mismatch = run_recipe(tmp_path, QWEN38_BACKEND_PROFILE="native", RESUME="1", EXP_NAME="saved", **changed)
        assert mismatch.returncode != 0 and "differs from the saved" in mismatch.stderr


@pytest.mark.parametrize(
    "context,enabled,history",
    [
        ("512k", True, "runtime"),
        ("1m", False, "runtime"),
        ("512k", True, "missing"),
        ("1m", False, "missing"),
        ("1m", False, "truncated"),
        ("1m", False, "worker-empty"),
        ("1m", False, "worker-other-env"),
    ],
)
def test_legacy_checkpoint_preserves_selective_logits_across_resumes(tmp_path, context, enabled, history):
    checkpoint = tmp_path / "save/saved"
    logs = checkpoint / "logs"
    logs.mkdir(parents=True)
    (checkpoint / "latest_checkpointed_iteration.txt").write_text("99\n")
    manifest = checkpoint / "recipe-config.json"
    effective = logs / "effective-config.json"
    # Main cc9e465e recorded the recipe identity and the worker environment separately.
    legacy_identity = dict(
        context_length=context,
        model=str(tmp_path / "model"),
        data=str(tmp_path / "data.jsonl"),
        seq_length="524288" if context == "512k" else "1048576",
        cp="8" if context == "512k" else "16",
        packing_budget="65536" if context == "512k" else "32768",
        gbs="32",
        seed="9714",
        ple_transport="full" if context == "512k" else "adaptive",
        lr="2e-5",
        min_lr="2e-6",
        pipeline_layout="Et*24|t*24mL",
        extra_args=["--log-interval", "2"],
    )
    legacy_key = "RELAX_SFT_SELECTIVE_LOGITS"
    worker_override = history.startswith("worker")
    legacy_env = {legacy_key: str(int(enabled or worker_override))}
    common_args = ("--log-interval", "2")
    if worker_override:
        worker_env = {"CUDA_DEVICE_MAX_CONNECTIONS": "2"} if history == "worker-other-env" else {}
        legacy_identity["extra_args"] += [
            "--train-env-vars",
            json.dumps({legacy_key: "1"}),
            "--train-env-vars=" + json.dumps({**worker_env, legacy_key: "0"}),
        ]
        common_args += ("--train-env-vars={}", "--train-env-vars", json.dumps(worker_env))
    manifest.write_text(json.dumps(legacy_identity))
    if history == "truncated":
        effective.write_text('{"argv": [')
    elif history != "missing":
        effective.write_text(json.dumps(dict(argv=legacy_identity["extra_args"], env_vars=legacy_env)))
    flag, opposite = "--sft-selective-logits", "--no-sft-selective-logits"
    if not enabled:
        flag, opposite = opposite, flag
    resume = dict(CONTEXT_LENGTH=context, QWEN38_BACKEND_PROFILE="native", RESUME="1", EXP_NAME="saved")

    if history in ("missing", "truncated"):
        unknown = run_recipe(tmp_path, extra=common_args, **resume)
        assert unknown.returncode != 0 and "Confirm the original setting" in unknown.stderr
    else:
        changed = run_recipe(tmp_path, extra=(*common_args, opposite), **resume)
        assert changed.returncode != 0 and "differs from the saved" in changed.stderr
    if worker_override:
        missing_override = run_recipe(tmp_path, extra=("--log-interval", "2", flag), **resume)
        assert missing_override.returncode != 0 and "differs from the saved" in missing_override.stderr

    ray = tmp_path / "bin/ray"
    ray.parent.mkdir()
    ray.write_text("#!/bin/sh\nexit 0\n")
    ray.chmod(0o755)
    matching = run_recipe(
        tmp_path,
        extra=(*common_args, opposite, flag),
        **resume,
        DRY_RUN="0",
        PATH=str(ray.parent) + os.pathsep + os.environ["PATH"],
    )
    assert matching.returncode == 0, matching.stderr
    recorded = json.loads(effective.read_text())
    assert [arg for arg in recorded["argv"] if arg in (opposite, flag)] == [opposite, flag]
    assert legacy_key not in recorded["env_vars"]
    if worker_override:
        assert json.loads(option(recorded["argv"], "--train-env-vars")) == worker_env
    assert json.loads(manifest.read_text()) == legacy_identity

    inherited = run_recipe(tmp_path, extra=common_args, **resume)
    assert inherited.returncode == 0, inherited.stderr
    argv = json.loads(inherited.stdout)["argv"]
    assert [arg for arg in argv if arg in (opposite, flag)] == [flag]
    changed = run_recipe(tmp_path, extra=(*common_args, opposite), **resume)
    assert changed.returncode != 0 and "differs from the saved" in changed.stderr
    if worker_override:
        retired_override = run_recipe(tmp_path, extra=(*legacy_identity["extra_args"], flag), **resume)
        assert (
            retired_override.returncode != 0
            and f"Remove {legacy_key} from --train-env-vars" in retired_override.stderr
        )


@pytest.mark.parametrize("extra", [("--load", "/other"), ("--load=/other",), ("--save", "/other"), ("--save=/other",)])
def test_checkpoint_path_override_rejected(tmp_path, extra):
    result = run_recipe(tmp_path, extra=extra)
    assert result.returncode != 0
    assert "Use SAVE_DIR, EXP_NAME and SAVE_INTERVAL" in result.stderr
    assert not (tmp_path / "save").exists()


@pytest.mark.parametrize("no_wait,exit_code", [(None, 0), ("", 0), ("1", 0), (None, 23)])
def test_submission_wait_and_failure_status(tmp_path, no_wait, exit_code):
    executable = tmp_path / "bin/ray"
    executable.parent.mkdir()
    executable.write_text(
        "#!/usr/bin/env python3\nimport json,os,sys\nfrom pathlib import Path\n"
        "Path(os.environ['CAPTURE_RAY']).write_text(json.dumps(sys.argv[1:]))\n"
        "sys.exit(int(os.environ['FAKE_RAY_EXIT']))\n"
    )
    executable.chmod(0o755)
    capture = tmp_path / "ray.json"
    overrides = {} if no_wait is None else {"RAY_NO_WAIT": no_wait}
    result = run_recipe(
        tmp_path,
        DRY_RUN="0",
        CAPTURE_RAY=str(capture),
        FAKE_RAY_EXIT=str(exit_code),
        PATH=str(executable.parent) + os.pathsep + os.environ["PATH"],
        **overrides,
    )
    assert result.returncode == exit_code, result.stderr
    submitted = json.loads(capture.read_text())
    assert ("--no-wait" in submitted) == bool(no_wait)


@pytest.mark.parametrize("core_address", ["192.0.2.20:6379", "http://192.0.2.20:8265"])
def test_node_discovery_and_submission_share_ray_address(tmp_path, core_address):
    # Run the real shared entrypoint; replace only external executables. No Ray
    # service, GPU query, cleanup, or kernel-cache agent is started by this test.
    binary = tmp_path / "bin"
    binary.mkdir()
    executable = binary / "ray"
    executable.write_text(
        "#!/usr/bin/env python3\nimport json,os,sys\nfrom pathlib import Path\n"
        "with Path(os.environ['CAPTURE_RAY']).open('a') as f:\n"
        " f.write(json.dumps({'argv':sys.argv[1:],'address':os.environ.get('RAY_API_SERVER_ADDRESS')})+'\\n')\n"
        "if sys.argv[1:3]==['list','nodes']:\n"
        " print(json.dumps([{'state':'ALIVE','resources_total':{'GPU':8},'is_head_node':True,'node_ip':'192.0.2.1'}]))\n"
    )
    executable.chmod(0o755)
    gpu = binary / "nvidia-smi"
    gpu.write_text("#!/bin/sh\nexit 1\n")
    gpu.chmod(0o755)
    jq = binary / "jq"
    jq.write_text("#!/usr/bin/env python3\nimport sys\nsys.stdin.read()\nprint('192.0.2.1')\n")
    jq.chmod(0o755)
    capture = tmp_path / "ray.jsonl"
    address = "http://192.0.2.20:8265"
    probe_capture = tmp_path / "probe.json"
    result = run_recipe(
        tmp_path,
        DRY_RUN="0",
        RELAX_ENTRYPOINT_MODE="",
        RELAX_SKIP_CLUSTER_CLEANUP="1",
        RELAX_KERNEL_CACHE_DIR="",
        RAY_NO_WAIT="1",
        RAY_API_SERVER_ADDRESS=address,
        RAY_ADDRESS=core_address,
        CAPTURE_ARCHITECTURE_PROBE=str(probe_capture),
        CAPTURE_RAY=str(capture),
        PATH=str(binary) + os.pathsep + os.environ["PATH"],
    )
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in capture.read_text().splitlines()]
    assert [call["argv"][:2] for call in calls] == [["list", "nodes"], ["job", "submit"]]
    assert all(call["address"] == address for call in calls)
    assert json.loads(probe_capture.read_text())["address"] == core_address


@pytest.mark.parametrize(
    "recipe,cp,selector,worker_backend,exact_mode",
    [
        ("128k-text", 4, "", "dosa", "ordinal-full"),
        ("128k-mm", 4, "", "dosa", "ordinal-full"),
        ("256k", 8, "", "dosa", "ordinal-full"),
        ("512k", 16, "", "dosa", "ordinal-full"),
        ("1m", 32, "", "dosa", "ordinal-full"),
        ("256k", 8, "boundary-topk", "dosa", "boundary-topk"),
        ("1m", 32, "torch", "torch", "torch"),
    ],
)
def test_qwen38_indexer_sft_recipes(tmp_path, monkeypatch, recipe, cp, selector, worker_backend, exact_mode):
    result = run_recipe(
        tmp_path,
        script=QWEN38_SCRIPTS / "run-qwen38-sft-indexer-optimized.sh",
        extra=[recipe],
        NUM_STEPS="30",
        RELAX_QWEN38_QSA_SELECTOR_BACKEND=selector,
    )
    assert result.returncode == 0, result.stderr
    args = parse_recipe_args(monkeypatch, json.loads(result.stdout))
    assert args.train_env_vars["RELAX_QSA_EXACT_FRESH_MODE"] == exact_mode
    assert args.train_env_vars["RELAX_QWEN38_QSA_SELECTOR_BACKEND"] == worker_backend
    assert args.qwen38_sft_mok_packing and args.colocate and args.loss_type == "sft"
    assert (args.tensor_model_parallel_size, args.pipeline_model_parallel_size, args.context_parallel_size) == (
        1,
        1,
        cp,
    )
    assert args.seq_length == cp * 32768 and args.global_batch_size == (512 if cp == 4 else 32)
    assert args.num_rollout == 30 and args.mtp_num_layers == 1
    assert args.optimizer == "muon" and args.use_layer_wise_distributed_optimizer
    assert args.moe_megakernel_backend == "mok" and args.fp8_recipe == "mxfp8"
    assert args.moe_megakernel_backend_config["fixed_num_local_tokens"] == 32768
    assert args.max_tokens_per_gpu == (16384 if recipe == "1m" else 32768)
    assert args.vision_dp_when_tp == (recipe == "256k")
    assert args.multimodal_keys == (None if recipe == "128k-text" else {"image": "images"})


def test_original_qwen38_sft_launcher_keeps_existing_packing(tmp_path):
    script = QWEN38_SCRIPTS / "run-qwen38-sft-32xgpu-muon.sh"
    result = run_recipe(tmp_path, script=script)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert "--qwen38-sft-mok-packing" not in payload["argv"]
    assert option(payload["argv"], "--pipeline-model-parallel-size") == "4"
    assert "RELAX_QSA_EXACT_FRESH_MODE" not in json.loads(option(payload["argv"], "--train-env-vars"))


@pytest.mark.parametrize("context,sequence", [("128k", 131072), ("256k", 262144), ("512k", 524288), ("1m", 1048576)])
def test_default_recipe_uses_real_parser_without_hybridep(tmp_path, monkeypatch, context, sequence):
    result = run_recipe(tmp_path, CONTEXT_LENGTH=context, RELAX_HYBRID_EP_COMMIT="")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert not (tmp_path / "save").exists()
    args = parse_recipe_args(monkeypatch, payload)
    assert (args.seq_length, args.pipeline_model_parallel_size, args.context_parallel_size) == (sequence, 1, 8)
    assert args.use_megatron_fsdp and args.data_parallel_sharding_strategy == "optim_grads_params"
    assert args.ckpt_format == "fsdp_dtensor" and not args.gradient_accumulation_fusion
    assert args.moe_megakernel_backend == "mok"
    assert args.moe_megakernel_backend_config["fsdp_bf16"] is True
    assert args.moe_megakernel_backend_config["fixed_num_local_tokens"] == sequence // 8


def test_mok_resume_preserves_training_horizon_and_allows_separate_output(tmp_path):
    executable = tmp_path / "bin/ray"
    executable.parent.mkdir()
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)
    settings = dict(CONTEXT_LENGTH="512k")
    created = run_recipe(
        tmp_path,
        DRY_RUN="0",
        EXP_NAME="reference",
        SAVE_INTERVAL="180",
        NUM_STEPS="200",
        PATH=str(executable.parent) + os.pathsep + os.environ["PATH"],
        **settings,
    )
    assert created.returncode == 0, created.stderr
    source = tmp_path / "save/reference"
    (source / "latest_checkpointed_iteration.txt").write_text("199\n")
    resumed = run_recipe(
        tmp_path,
        RESUME="1",
        EXP_NAME="resumed",
        LOAD_DIR=str(source),
        NUM_STEPS="200",
        extra=("--ckpt-step", "179"),
        **settings,
    )
    assert resumed.returncode == 0, resumed.stderr
    payload = json.loads(resumed.stdout)
    assert option(payload["argv"], "--load") == str(source)
    assert option(payload["argv"], "--ckpt-step") == "179"
    assert not (tmp_path / "save/resumed").exists()
    for changed in (
        {"NUM_STEPS": "210"},
        {"RELAX_QWEN38_HC_HEAD_RECOMPUTE": "0"},
        {"QWEN38_BACKEND_PROFILE": "native"},
    ):
        invalid = run_recipe(tmp_path, RESUME="1", EXP_NAME="resumed", LOAD_DIR=str(source), **settings, **changed)
        assert invalid.returncode != 0 and "differs from the saved" in invalid.stderr


@pytest.mark.parametrize("profile", ["native", "mok-fsdp-bf16"])
def test_resume_accepts_symlink_to_existing_output(tmp_path, profile):
    executable = tmp_path / "bin/ray"
    executable.parent.mkdir()
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)
    settings = dict(
        DRY_RUN="0",
        EXP_NAME="saved",
        SAVE_INTERVAL="100",
        QWEN38_BACKEND_PROFILE=profile,
        PATH=str(executable.parent) + os.pathsep + os.environ["PATH"],
    )
    created = run_recipe(tmp_path, **settings)
    assert created.returncode == 0, created.stderr
    source = tmp_path / "save/saved"
    (source / "latest_checkpointed_iteration.txt").write_text("99\n")
    manifest = source / "recipe-config.json"
    original = manifest.read_bytes()
    alias = tmp_path / "checkpoint-alias"
    alias.symlink_to(source, target_is_directory=True)
    resumed = run_recipe(tmp_path, RESUME="1", LOAD_DIR=str(alias), **settings)
    assert resumed.returncode == 0, resumed.stderr
    assert manifest.read_bytes() == original


@pytest.mark.parametrize("extra", [("--save-interval", "200"), ("--save-interval=200",)])
def test_mok_resume_allows_cli_save_interval_change(tmp_path, extra):
    executable = tmp_path / "bin/ray"
    executable.parent.mkdir()
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)
    created = run_recipe(
        tmp_path,
        DRY_RUN="0",
        EXP_NAME="reference",
        SAVE_INTERVAL="180",
        PATH=str(executable.parent) + os.pathsep + os.environ["PATH"],
        extra=("--save-interval", "180"),
    )
    assert created.returncode == 0, created.stderr
    source = tmp_path / "save/reference"
    (source / "latest_checkpointed_iteration.txt").write_text("179\n")
    # Legacy 95d9e9d manifests duplicate CLI extras alongside semantic profile.argv.
    manifest = source / "recipe-config.json"
    legacy = json.loads(manifest.read_text())
    legacy["extra_args"] = ["--save-interval", "180"]
    # Pre-migration MoK/FSDP manifests stored the CE choices as worker features.
    legacy.pop("sft_selective_logits")
    legacy["profile"].pop("cross_entropy_backend")
    legacy["profile"]["features"].update(RELAX_SFT_SELECTIVE_LOGITS="0", RELAX_SFT_FUSED_LINEAR_CE="1")
    manifest.write_text(json.dumps(legacy))
    (source / "logs/effective-config.json").unlink()
    settings = dict(RESUME="1", EXP_NAME="resumed", LOAD_DIR=str(source), SAVE_INTERVAL="200")
    resumed = run_recipe(tmp_path, extra=extra, **settings)
    assert resumed.returncode == 0, resumed.stderr
    argv = json.loads(resumed.stdout)["argv"]
    assert option(argv, "--save-interval") == "200"
    assert "--no-sft-selective-logits" in argv
    assert option(argv, "--cross-entropy-backend") == "fused_linear_ce"
    assert json.loads(manifest.read_text()) == legacy
    changed = run_recipe(tmp_path, extra=(*extra, "--sft-selective-logits"), **settings)
    assert changed.returncode != 0 and "differs from the saved" in changed.stderr
    changed = run_recipe(tmp_path, extra=(*extra, "--lr", "1e-4"), **settings)
    assert changed.returncode != 0 and "differs from the saved" in changed.stderr
    worker_env = '{"RELAX_QWEN38_QSA_SELECTOR_BACKEND":"torch"}'
    for override in (("--train-env-vars", worker_env), (f"--train-env-vars={worker_env}",)):
        changed = run_recipe(tmp_path, extra=(*extra, *override), **settings)
        assert changed.returncode != 0 and "differs from the saved" in changed.stderr


@pytest.mark.parametrize(
    "overrides,expected_backend",
    [
        ({}, "native"),
        ({"RELAX_LOGPROB_CE_IMPL": "te", "RELAX_MTP_CE_IMPL": "te"}, "te"),
        ({"RELAX_LOGPROB_CE_IMPL": "te"}, None),
    ],
)
def test_mok_resume_preserves_legacy_worker_ce_backend(tmp_path, overrides, expected_backend):
    ray = tmp_path / "bin/ray"
    ray.parent.mkdir()
    ray.write_text("#!/bin/sh\nexit 0\n")
    ray.chmod(0o755)
    created = run_recipe(
        tmp_path,
        DRY_RUN="0",
        EXP_NAME="reference",
        SAVE_INTERVAL="100",
        PATH=str(ray.parent) + os.pathsep + os.environ["PATH"],
    )
    assert created.returncode == 0, created.stderr
    source = tmp_path / "save/reference"
    (source / "latest_checkpointed_iteration.txt").write_text("99\n")
    manifest = source / "recipe-config.json"
    # Before #868 the MoK profile recorded recipe defaults. Ray merged the last
    # worker override after the job environment, so the effective fused flag was off.
    legacy = json.loads(manifest.read_text())
    legacy.pop("sft_selective_logits")
    legacy["profile"].pop("cross_entropy_backend")
    recipe_env = {"RELAX_SFT_SELECTIVE_LOGITS": "1", "RELAX_SFT_FUSED_LINEAR_CE": "1"}
    legacy["profile"]["features"].update(recipe_env)
    worker_env = {"RELAX_SFT_FUSED_LINEAR_CE": "0", **overrides}
    legacy["extra_args"] = ["--train-env-vars", json.dumps(worker_env)]
    manifest.write_text(json.dumps(legacy))
    (source / "logs/effective-config.json").write_text(
        json.dumps(
            {"argv": ["--train-env-vars", json.dumps(recipe_env), *legacy["extra_args"]], "env_vars": recipe_env}
        )
    )
    settings = dict(RESUME="1", EXP_NAME="resumed", LOAD_DIR=str(source))
    retired = run_recipe(tmp_path, extra=legacy["extra_args"], **settings)
    assert retired.returncode != 0 and "Remove RELAX_SFT_FUSED_LINEAR_CE from --train-env-vars" in retired.stderr

    worker_args = ("--train-env-vars={}",)
    resumed = run_recipe(tmp_path, extra=worker_args, **settings)
    if expected_backend is None:
        assert resumed.returncode != 0 and "Resume this checkpoint with the original Relax revision" in resumed.stderr
    else:
        assert resumed.returncode == 0, resumed.stderr
        argv = json.loads(resumed.stdout)["argv"]
        assert option(argv, "--cross-entropy-backend") == expected_backend
        assert json.loads(option(argv, "--train-env-vars")) == {}
        explicit = run_recipe(tmp_path, extra=(*worker_args, "--cross-entropy-backend", expected_backend), **settings)
        assert explicit.returncode == 0, explicit.stderr
        switched = run_recipe(tmp_path, extra=(*worker_args, "--cross-entropy-backend=fused_linear_ce"), **settings)
        assert switched.returncode != 0 and "differs from the saved" in switched.stderr
    assert json.loads(manifest.read_text()) == legacy
