# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check recipe submission failures and address wiring at external CLI
boundaries."""

import json
import os
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts/training/sft"


def run_recipe(tmp_path, *, script="run-qwen38-long-context.sh", extra=(), **overrides):
    env = os.environ.copy()
    for name in (
        "CONTEXT_LENGTH",
        "QWEN38_BACKEND_PROFILE",
        "MTP_NUM_LAYERS",
        "OPTIMIZER",
        "PRECISION",
        "USE_MXFP8",
        "FP8_PARAM_GATHER",
        "TRAIN_BACKEND",
        "PIPELINE_LAYOUT",
        "RELAX_SKIP_NONFINITE_GRAD",
        "QWEN_LONG_CONTEXT_MODEL",
        "USE_CLEARML",
        "EVAL_SIZE",
        "LOAD_DIR",
        "DATA_MODE",
        "RESUME",
        "EXP_NAME",
        "MAX_TOKENS_PER_GPU",
        "QWEN38_PLE_INPUT_HALO_TRANSPORT",
        "RUNTIME_ENV_JSON",
        "RELAX_PROCESSOR_POOL_SIZE",
        "WDM_MEDIA_BUNDLE_ROOTS",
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


@pytest.mark.parametrize("extra", [("--load", "/other"), ("--load=/other",), ("--save", "/other"), ("--save=/other",)])
def test_checkpoint_path_override_rejected(tmp_path, extra):
    result = run_recipe(tmp_path, extra=extra)
    assert result.returncode != 0
    assert "Use SAVE_DIR, EXP_NAME and SAVE_INTERVAL" in result.stderr
    assert not (tmp_path / "save").exists()


def capture_submission(tmp_path, exit_code=0, **overrides):
    executable = tmp_path / "bin/ray"
    executable.parent.mkdir()
    executable.write_text(
        "#!/usr/bin/env python3\nimport json,os,sys\nfrom pathlib import Path\n"
        "Path(os.environ['CAPTURE_RAY']).write_text(json.dumps(sys.argv[1:]))\n"
        "sys.exit(int(os.environ['FAKE_RAY_EXIT']))\n"
    )
    executable.chmod(0o755)
    capture = tmp_path / "ray.json"
    result = run_recipe(
        tmp_path,
        DRY_RUN="0",
        RAY_JOBS_ADDRESS="http://192.0.2.20:8265",
        CAPTURE_RAY=str(capture),
        FAKE_RAY_EXIT=str(exit_code),
        PATH=str(executable.parent) + os.pathsep + os.environ["PATH"],
        **overrides,
    )
    assert result.returncode == exit_code, result.stderr
    return json.loads(capture.read_text())


@pytest.mark.parametrize("setting,enabled", [(None, False), ("0", False), ("1", True)])
def test_32k_submission_respects_clearml_opt_in(tmp_path, setting, enabled):
    overrides = {} if setting is None else {"USE_CLEARML": setting}
    submitted = capture_submission(tmp_path, CONTEXT_LENGTH="32k", **overrides)
    assert ("--use-clearml" in submitted) is enabled


def test_128k_fresh_run_uses_hf_weights_and_skips_eval_without_data(tmp_path):
    submitted = capture_submission(tmp_path, CONTEXT_LENGTH="128k", EVAL_SIZE="none")
    assert submitted[submitted.index("--hf-checkpoint") + 1] == str(tmp_path / "model")
    assert "--load" not in submitted
    assert "--eval-size" not in submitted
    assert "--eval-interval" not in submitted


@pytest.mark.parametrize("no_wait,exit_code", [(None, 0), ("", 0), ("1", 0), (None, 23)])
def test_submission_wait_and_failure_status(tmp_path, no_wait, exit_code):
    overrides = {} if no_wait is None else {"RAY_NO_WAIT": no_wait}
    submitted = capture_submission(tmp_path, exit_code, **overrides)
    assert ("--no-wait" in submitted) == bool(no_wait)


def capture_ray_job(tmp_path, **overrides):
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
    probe_capture = tmp_path / "probe.json"
    result = run_recipe(
        tmp_path,
        DRY_RUN="0",
        RELAX_ENTRYPOINT_MODE="",
        RELAX_SKIP_CLUSTER_CLEANUP="1",
        RELAX_KERNEL_CACHE_DIR="",
        RAY_NO_WAIT="1",
        SCHEDULER_STEPS="557",
        CAPTURE_ARCHITECTURE_PROBE=str(probe_capture),
        CAPTURE_RAY=str(capture),
        PATH=str(binary) + os.pathsep + os.environ["PATH"],
        **overrides,
    )
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in capture.read_text().splitlines()]
    return calls, probe_capture


@pytest.mark.parametrize("length", ["32k", "256k"])
@pytest.mark.parametrize("pool_size", [None, "48"])
def test_ray_job_forwards_image_preprocessing_settings(tmp_path, length, pool_size):
    roots = str(tmp_path / "shared bundles")
    settings = {"RELAX_PROCESSOR_POOL_SIZE": pool_size} if pool_size else {}
    calls, _ = capture_ray_job(
        tmp_path,
        CONTEXT_LENGTH=length,
        RAY_JOBS_ADDRESS="http://192.0.2.20:8265",
        WDM_MEDIA_BUNDLE_ROOTS=roots,
        **settings,
    )
    submitted = calls[-1]["argv"]
    runtime = next(arg.split("=", 1)[1] for arg in submitted if arg.startswith("--runtime-env-json="))
    env = json.loads(runtime)["env_vars"]
    assert env.get("RELAX_PROCESSOR_POOL_SIZE") == pool_size
    assert env["WDM_MEDIA_BUNDLE_ROOTS"] == roots


@pytest.mark.parametrize(
    ("script", "core_address", "api_address", "jobs_address"),
    [
        ("run-qwen38-long-context.sh", "192.0.2.20:6379", "http://192.0.2.20:8265", ""),
        ("run-qwen38-long-context.sh", "http://192.0.2.20:8265", "http://192.0.2.20:8265", ""),
        ("run-qwen38-long-context.sh", "http://192.0.2.20:8265", "http://192.0.2.20:8265", "http://192.0.2.21:8265"),
        ("run-qwen4-35B-A3B-64xh800.sh", "192.0.2.99:6379", "http://192.0.2.99:8265", "http://192.0.2.20:8265"),
        ("run-qwen4-35B-A3B-64xh800.sh", "http://192.0.2.99:8265", "http://192.0.2.99:8265", "http://192.0.2.20:8265"),
    ],
)
def test_node_discovery_and_submission_share_ray_address(tmp_path, script, core_address, api_address, jobs_address):
    calls, probe_capture = capture_ray_job(
        tmp_path,
        script=script,
        RAY_API_SERVER_ADDRESS=api_address,
        RAY_JOBS_ADDRESS=jobs_address,
        RAY_ADDRESS=core_address,
    )
    # The launcher discovers the Jobs head and Router candidates separately.
    assert [call["argv"][:2] for call in calls] == [["list", "nodes"], ["list", "nodes"], ["job", "submit"]]
    assert all(call["address"] == (jobs_address or api_address) for call in calls)
    if script == "run-qwen38-long-context.sh":
        assert json.loads(probe_capture.read_text())["address"] == core_address


@pytest.mark.parametrize("model,length,rows", [("qwen38", "128k", "8192"), ("qwen4", "256k", "32768")])
def test_resume_uses_checkpoint_and_current_preset(tmp_path, model, length, rows):
    source = tmp_path / "checkpoint"
    source.mkdir()
    (source / "latest_checkpointed_iteration.txt").write_text("99\n")
    submitted = capture_submission(
        tmp_path,
        QWEN_LONG_CONTEXT_MODEL=model,
        CONTEXT_LENGTH=length,
        RESUME="1",
        LOAD_DIR=str(source),
        EXP_NAME="resumed",
    )
    assert submitted[submitted.index("--load") + 1] == str(source)
    assert "--use-checkpoint-opt_param-scheduler" in submitted
    assert submitted[submitted.index("--log-probs-chunk-size") + 1] == rows
    if model == "qwen4":
        assert submitted[submitted.index("--sft-prefetch-buffer-size") + 1] == "128"
        assert submitted[submitted.index("--sft-prefetch-chunk-size") + 1] == "64"


@pytest.mark.parametrize("backend,should_submit", [("ddp", True), ("fsdp", False)])
def test_nonfinite_skip_uses_selected_backend_before_submission(tmp_path, backend, should_submit):
    executable = tmp_path / "bin/ray"
    executable.parent.mkdir()
    executable.write_text(
        "#!/usr/bin/env python3\nimport os\nfrom pathlib import Path\n"
        "Path(os.environ['CAPTURE_RAY']).write_text('submitted\\n')\n"
    )
    executable.chmod(0o755)
    capture = tmp_path / "submitted.txt"
    result = run_recipe(
        tmp_path,
        DRY_RUN="0",
        TRAIN_BACKEND=backend,
        RELAX_SKIP_NONFINITE_GRAD="1",
        CAPTURE_RAY=str(capture),
        PATH=str(executable.parent) + os.pathsep + os.environ["PATH"],
    )
    if should_submit:
        assert result.returncode == 0, result.stderr
        assert capture.read_text() == "submitted\n"
    else:
        assert result.returncode != 0 and "incompatible with FSDP" in result.stderr
        assert not capture.exists()
        assert not (tmp_path / "save").exists()


@pytest.mark.parametrize("entry", ["multinode", "external", "default", "ray-job"])
def test_npu_submission_keeps_admin_key_out_of_trace(tmp_path, entry):
    """Keep admin keys out of traces for both sourced and exec launchers."""
    import shlex
    import shutil
    import sys

    # Use an allowlist so the entrypoint cannot reach the host's process cleanup tools.
    tools = tmp_path / "bin"
    tools.mkdir()
    for command in ("date", "dirname", "head", "awk", "grep", "seq", "mkdir", "tee", "bash", "basename", "readlink"):
        (tools / command).symlink_to(shutil.which(command))
    # Stub remote cleanup (python) but run the Ray wrapper (python3) with pytest's interpreter.
    for command in ("pkill", "sleep", "ping", "python"):
        (tools / command).symlink_to("/bin/true")
    python3 = tools / "python3"
    python3.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    python3.chmod(0o755)
    ray = tools / "ray"
    ray.write_text(
        "#!/bin/bash\n"
        'case "$1 $2" in\n'
        '    "status ") echo "0.0/16.0 NPU" ;;\n'
        '    "job submit") printf "%s\\n" "$@" > submitted ;;\n'
        "esac\n"
    )
    ray.chmod(0o755)
    (tmp_path / "model").mkdir()
    key = "test-only-override"
    env = dict(
        PATH=str(tools),
        MASTER_ADDR="head",
        POD_NAME="head",
        HOST_IP="127.0.0.1",
        WORLD_SIZE="1",
        MODEL_DIR=str(tmp_path),
        CKPT_NAME="model",
        EXP_DIR=str(tmp_path),
        DATA_DIR=str(tmp_path),
    )
    args = [SCRIPTS / "run-qwen38-flash-next-pokemon-mtp-64xnpu.sh"]
    if entry == "ray-job":
        jq = tools / "jq"
        jq.write_text("#!/bin/sh\necho 127.0.0.1\n")
        jq.chmod(0o755)
        args = [
            ROOT / "scripts/entrypoint/ray-job-npu.sh",
            ROOT / "scripts/training/text/run-qwen35-9B-8xgpu-async.sh",
        ]
        env.update(SGLANG_ADMIN_API_KEY=key, RAY_NO_WAIT="1")
    elif entry == "multinode":
        env["SGLANG_ADMIN_API_KEY"] = key
    elif entry == "external":
        env.update(
            RELAX_ENTRYPOINT_MODE="ray-job",
            MODEL_CONFIG_DIR=str(ROOT / "scripts/models"),
            RUNTIME_ENV_JSON=json.dumps({"env_vars": {"SGLANG_ADMIN_API_KEY": key}}),
        )
    result = subprocess.run(
        ["/bin/bash", *args],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert key not in result.stdout + result.stderr
    submitted = (tmp_path / "submitted").read_text()
    runtime, _ = json.JSONDecoder().raw_decode(submitted.split("--runtime-env-json=", 1)[1])
    if entry == "default":
        assert "SGLANG_ADMIN_API_KEY" not in runtime["env_vars"]
    else:
        assert runtime["env_vars"]["SGLANG_ADMIN_API_KEY"] == key
