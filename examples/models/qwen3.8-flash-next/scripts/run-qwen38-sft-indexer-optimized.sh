#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Run on 32 SM103 GPUs. Set MODEL_DIR, DATA_DIR, SAVE_DIR and RAY_JOBS_ADDRESS.
# Set SAVE_INTERVAL=none for a benchmark without checkpoint writes.
# DRY_RUN=1 prints the effective training command and Ray runtime environment.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
case "${1:-}" in
    128k-text|128k-mm|256k|512k|1m) ;;
    *)
        echo "Usage: bash ${0##*/} {128k-text|128k-mm|256k|512k|1m} [training args...]" >&2
        exit 2
        ;;
esac
case "${RELAX_QWEN38_QSA_SELECTOR_BACKEND:-full-topk}" in
    full-topk|boundary-topk|torch) ;;
    *)
        echo "RELAX_QWEN38_QSA_SELECTOR_BACKEND must be torch, full-topk or boundary-topk" >&2
        exit 2
        ;;
esac

: "${MODEL_DIR:?Set MODEL_DIR to the HF model directory}"
: "${DATA_DIR:?Set DATA_DIR to the prompt-data directory or file}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
export MEGATRON="${MEGATRON:-/root/Megatron-LM}"
export RELAX="${RELAX_ROOT}"
if [[ "${DRY_RUN:-0}" != 1 ]]; then
    : "${RAY_JOBS_ADDRESS:?Set RAY_JOBS_ADDRESS to the Ray Jobs HTTP endpoint}"
    if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
        export RELAX_SKIP_CLUSTER_CLEANUP="${RELAX_SKIP_CLUSTER_CLEANUP:-1}"
        exec bash "${RELAX_ROOT}/scripts/entrypoint/ray-job.sh" "${SCRIPT_DIR}/${BASH_SOURCE[0]##*/}" "$@"
    fi
fi

exec python3 - "$@" <<'PYPLAN'
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(os.environ["RELAX"])
scripts = root / "examples/models/qwen3.8-flash-next/scripts"
long_sft = root / "scripts/training/sft"
muon_script = scripts / "run-qwen38-sft-32xgpu-muon.sh"
recipe, *extra_args = sys.argv[1:]
source_script = {
    "128k-text": muon_script,
    "128k-mm": scripts / "run-qwen38-qsa-sft-32xgpu-blackwell.sh",
    "256k": scripts / "run-qwen38-qsa-sft-256k-32xgpu-blackwell.sh",
    "512k": long_sft / "run-qwen38-512k-cp.sh",
    "1m": long_sft / "run-qwen38-1m-cp.sh",
}[recipe]
is_text = recipe == "128k-text"
is_128k = recipe in ("128k-text", "128k-mm")
is_1m = recipe == "1m"
selector = os.environ.get("RELAX_QWEN38_QSA_SELECTOR_BACKEND") or "full-topk"
save_root = Path(os.environ["SAVE_DIR"])
if not os.environ.get("EXP_NAME"):
    # Keep implicit checkpoints separate from the original TP/PP recipes.
    save_root /= "pp1-cp32" if is_1m else recipe

training_command = ["python3", "-m", "relax.entrypoints.train"]
planner_env = dict(os.environ, DRY_RUN="1", RESUME="0", SAVE_INTERVAL="50", MOE_BACKEND="mok")
# This MXFP8/Muon recipe derives arguments from the legacy non-FSDP plan.
planner_env["QWEN38_BACKEND_PROFILE"] = "native"
planner_env["QWEN_LONG_CONTEXT_MODEL"] = "qwen38"
planner_env["QWEN38_SFT_MODALITY"] = "text" if is_text else "multimodal"
# Some original recipes require this field even when only generating argv.
planner_env["RELAX_HYBRID_EP_COMMIT"] = os.environ.get("RELAX_HYBRID_EP_COMMIT") or "dry-run"
for key in ("SEQ_LENGTH", "MAX_TOKENS_PER_GPU", "LOAD_DIR"):
    planner_env.pop(key, None)


def read_plan(script, output_root):
    env = dict(planner_env, SAVE_DIR=str(output_root))
    plan = json.loads(subprocess.check_output(["bash", str(script)], env=env, text=True))
    if plan["argv"][:3] != training_command:
        raise ValueError(f"Unexpected training command from {script}")
    # The repository recipes emit long flags. Keep caller overrides separate.
    args = {}
    values = None
    for token in plan["argv"][3:]:
        if token.startswith("--"):
            flag, equals, value = token.partition("=")
            values = [value] if equals else []
            args[flag] = values
        elif values is None:
            raise ValueError(f"Expected a training flag from {script}, got {token!r}")
        else:
            values.append(token)
    return args, plan["runtime_env"]


muon_args, runtime = read_plan(muon_script, save_root)
if source_script == muon_script:
    args = muon_args.copy()
    checkpoint = args["--load"][0]
else:
    # The original 512K/1M scripts validate PP2 checkpoint manifests even in
    # dry-run mode. Plan in an empty directory, then bind the PP1 paths below.
    with tempfile.TemporaryDirectory(prefix="qwen38-sft-plan-") as temp:
        args, _ = read_plan(source_script, temp)
        checkpoint = str(save_root / Path(args["--load"][0]).relative_to(temp))

for flag in (
    "--sequence-parallel", "--moe-flex-dispatcher-backend", "--moe-flex-dispatcher-num-sms",
    "--moe-hybridep-pad-variable-tokens", "--moe-shared-expert-overlap", "--no-store-param-remainders",
    "--chunked-optimizer-state-offload", "--optimizer-state-offload-fraction",
    "--optimizer-state-offload-chunk-size-mb", "--adam-eps", "--ckpt-format",
    "--use-precision-aware-optimizer", "--num-epoch",
):
    args.pop(flag, None)
for flag in ("--eval-size", "--eval-interval"):
    args.pop(flag, None)
    if recipe == "128k-mm":
        args[flag] = muon_args[flag]

for flag in (
    "--optimizer", "--no-use-precision-aware-optimizer", "--lr", "--min-lr",
    "--lr-decay-style", "--lr-warmup-fraction", "--lr-warmup-init", "--use-clearml", "--tb-project-name",
):
    args[flag] = muon_args[flag]
args.update({flag: values for flag, values in muon_args.items() if flag.startswith("--muon-")})
args.pop("--use-health-check", None)
if "--use-health-check" in muon_args:
    args["--use-health-check"] = muon_args["--use-health-check"]

seq_length = int(args["--seq-length"][0])
cp_size = seq_length // 32768
gbs = os.environ.get("GBS") or (512 if is_128k else 32)
steps = os.environ.get("NUM_STEPS") or (200 if is_128k or recipe == "512k" else 50)
capacity = seq_length // cp_size
overrides = {
    "--load": checkpoint,
    "--num-rollout": steps,
    "--tensor-model-parallel-size": 1,
    "--pipeline-model-parallel-size": 1,
    "--context-parallel-size": cp_size,
    "--pipeline-model-parallel-layout": "Et*48mL",
    "--linear-cp-mode": "chunkwise" if is_1m else "headwise",
    "--moe-token-dispatcher-type": "alltoall",
    "--moe-router-load-balancing-type": "global_aux_loss",
    "--moe-megakernel-backend": "mok",
    "--moe-megakernel-backend-config": json.dumps(
        {"shared_expert_mode": "native", "fixed_num_local_tokens": capacity}, separators=(",", ":"),
    ),
    "--qwen38-sft-mok-packing": None,
    "--fp8-format": "e4m3",
    "--fp8-recipe": "mxfp8",
    "--fp8-param-gather": None,
    "--reuse-grad-buf-for-mxfp8-param-ag": None,
    "--cuda-graph-impl": "none",
    "--empty-unused-memory-level": 0,
    "--global-batch-size": gbs,
    "--rollout-batch-size": gbs,
    "--n-samples-per-prompt": 1,
    "--max-tokens-per-gpu": 16384 if is_1m else 32768,
    "--lr-decay-iters": os.environ.get("LR_DECAY_ITERS") or (2023 if is_128k else 200),
    "--seed": os.environ.get("SEED") or (1234 if is_128k else 9714),
}
if is_text:
    overrides["--multimodal-keys"] = "null"
else:
    overrides.update({"--sft-tq-timeout-minutes": 120, "--max-global-restart": 0})
if not is_128k:
    overrides["--sft-invalid-multimodal-strategy"] = "error"
if recipe == "256k":
    overrides.update({"--image-max-token-num": 16384, "--vision-dp-when-tp": None})

save_interval = os.environ.get("SAVE_INTERVAL") or "50"
args.pop("--save", None)
args.pop("--save-interval", None)
if save_interval != "none":
    overrides.update({"--save": checkpoint, "--save-interval": save_interval})

worker_env = json.loads(muon_args["--train-env-vars"][0])
base_env = json.loads(os.environ.get("RUNTIME_ENV_JSON") or "{}").get("env_vars", {})
pythonpath = os.environ.get("PYTHONPATH")
worker_env.update(
    PYTHONPATH=worker_env["PYTHONPATH"] + (f":{pythonpath}" if pythonpath else ""),
    LD_LIBRARY_PATH=base_env.get("LD_LIBRARY_PATH", worker_env["LD_LIBRARY_PATH"]),
    RELAX_HYBRID_EP_COMMIT=os.environ.get("RELAX_HYBRID_EP_COMMIT", ""),
    RELAX_SKIP_NONFINITE_GRAD=os.environ.get("RELAX_SKIP_NONFINITE_GRAD") or "0",
    RELAX_QWEN38_RECORD_FUNCTION_TAGS=os.environ.get("RELAX_QWEN38_RECORD_FUNCTION_TAGS") or "0",
    RELAX_QWEN38_QSA_CP="1",
    RELAX_QWEN38_QSA_CP_TP_SELECTOR="0",
    RELAX_QWEN38_QSA_MIXED_LONG_BACKEND="cute",
    RELAX_QWEN38_QSA_SELECTOR_BACKEND="torch" if selector == "torch" else "dosa",
    QWEN38_DOSA_VARIANT="boundary",
    QWEN38_DOSA_INTERVAL_CONFIG='{"chunk_rows":512}',
    RELAX_QSA_EXACT_FRESH_MODE="ordinal-full" if selector == "full-topk" else selector,
    QWEN38_PLE_INPUT_HALO_CP="1",
    QWEN38_PLE_INPUT_HALO_TRANSPORT="adaptive",
    RELAX_QWEN38_PLE_CP_FUSED_CONV="0",
    RELAX_QWEN38_GDN_CP_PREBUILD_ROUTE="1" if is_1m else "0",
)
if is_128k:
    worker_env["RELAX_FLA_CONV_NB_MODE"] = os.environ.get("RELAX_FLA_CONV_NB_MODE") or "none"
else:
    worker_env["OPENBLAS_NUM_THREADS"] = "1"
if not is_text:
    worker_env.update(
        RELAX_QWEN38_HC_RECOMPUTE="1",
        RELAX_QWEN38_HC_OUTER_BYPASS_MAX_LOCAL_ROWS="16384" if is_1m else "65536",
    )
for key in ("CUDA_HOME", "CLEARML_OFFLINE_MODE", "RELAX_QWEN38_HC_TRITON_MIX"):
    if os.environ.get(key):
        worker_env[key] = os.environ[key]

overrides["--train-env-vars"] = json.dumps(worker_env)
runtime["env_vars"].update(worker_env, CUDA_DEVICE_MAX_CONNECTIONS="1")
args.update({key: [] if value is None else [str(value)] for key, value in overrides.items()})
argv = training_command + [part for flag, values in args.items() for part in (flag, *values)] + extra_args
if os.environ.get("DRY_RUN") == "1":
    print(json.dumps({"runtime_env": runtime, "argv": argv}, indent=2))
    sys.exit(0)

logs = save_root / "logs"
logs.mkdir(parents=True, exist_ok=True)
config_env = {
    key: value
    for key, value in worker_env.items()
    if key.startswith(("RELAX_QWEN38_", "QWEN38_DOSA_")) or key == "RELAX_QSA_EXACT_FRESH_MODE"
}
(logs / "effective-config.json").write_text(json.dumps({"argv": argv[3:], "env_vars": config_env}, indent=2) + "\n")
submit_id = os.environ.get("SUBMISSION_ID") or f"{args['--tb-experiment-name'][0]}-{os.getpid()}"
launch = ["ray", "job", "submit", "--address", os.environ["RAY_JOBS_ADDRESS"], "--submission-id", submit_id]
if os.environ.get("RAY_NO_WAIT"):
    launch.append("--no-wait")
if os.environ.get("WORKING_DIR"):
    launch.extend(("--working-dir", os.environ["WORKING_DIR"]))
launch.extend(("--runtime-env-json", json.dumps(runtime), "--", *argv))
log_path = (logs / f"{submit_id}.log").resolve()
os.chdir(root)
os.execvp("bash", ["bash", "-o", "pipefail", "-c", 'log=$1\nshift\n"$@" 2>&1 | tee "$log"',
                   "qwen38-sft", str(log_path), *launch])
PYPLAN
