#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# DeepSeek V4.1 Flash 1214 SFT on 16 hosts x 8 physical 910Cs (256 logical devices).
# Run once on the Ray head. See configs/turbo_config/deepseek_v41_flash.md.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
TURBO_CONFIG="${TURBO_CONFIG:-$RELAX_ROOT/configs/turbo_config/deepseek_v41_flash.yaml}"
HF_CHECKPOINT="${HF_CHECKPOINT:-${MODEL_DIR:?Set MODEL_DIR to the composite BF16 checkpoint directory}}"
DATA_PATH="${DATA_PATH:-${DATA_DIR:?Set DATA_DIR to the directory containing train.jsonl}/train.jsonl}"
EXP_NAME="${EXP_NAME:-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu}"
now=$(date +%Y%m%d-%H%M%S)

# A microbatch can hold several padded sequences. The 32K limit applies to each sequence.
read -r KV_CP MBS < <(python3 - "$TURBO_CONFIG" <<'PYCFG'
import sys

import yaml

with open(sys.argv[1]) as f:
    config = yaml.safe_load(f)
kv_cp = config.get("distributed", {}).get("kv_allgather_parallel_size", 1)
mbs = config.get("data", {}).get("batch_size", 1)
print(int(kv_cp), int(mbs))
PYCFG
)

RESOURCE_ARGS=(
    --resource '{"sft":[1,0],"actor":[1,256]}'
    --nnodes 16
    --num-gpus-per-node 16
    --colocate
)

BACKEND_ARGS=(
    --train-backend fsdp_turbo
    --turbo-config "$TURBO_CONFIG"
)

CKPT_ARGS=(
    --hf-checkpoint "$HF_CHECKPOINT"
)
if [[ -n "${LOAD_PATH:-}" ]]; then
    CKPT_ARGS+=(--load "$LOAD_PATH")
fi
if [[ -n "${SAVE_DIR:-}" ]]; then
    CKPT_ARGS+=(
        --save "$SAVE_DIR/$EXP_NAME"
        --save-interval "${SAVE_INTERVAL:-25}"
        --max-actor-ckpt-to-keep 2
    )
fi

SFT_ARGS=(
    --loss-type sft
    --num-rollout "${NUM_STEPS:-50}"
    --global-batch-size 512
    --micro-batch-size "${MICRO_BATCH_SIZE:-$MBS}"
    --max-tokens-per-gpu "$((36864 / KV_CP))"
    --context-parallel-size "$KV_CP"
    --seq-length 32768
    --rollout-max-context-len 32768
    --calculate-per-token-loss
    --manual-gc
    --manual-gc-interval 4
    --use-dynamic-batch-size
    --balance-data
    --sft-max-in-flight-steps 2
    --num-data-storage-units 16
)

DATA_ARGS=(
    --prompt-data "$DATA_PATH"
    --input-key messages
    --tool-key tools
    --apply-chat-template-kwargs '{"thinking_mode":"thinking","preserve_thinking":true}'
    --multimodal-keys '{"image":"images"}'
    --sft-invalid-multimodal-strategy error
    --sft-oversize-strategy skip
    --seed 1234
    --rollout-shuffle
    --image-min-token-num 1
    --image-max-token-num 256
    --data-pad-size-multiplier 128
    --sft-prefetch-num-workers 16
    --sft-prefetch-buffer-size 512
    --sft-tq-timeout-minutes 60
    --distributed-timeout-minutes 90
)

FREEZE_ARGS=(
    --freeze-params-name-list
    '^model[.]vision[.]'
    '^model[.]aligner[.]'
    '^model[.]image_'
    '[.]ffn[.]gate[.]'
    '[.]attn[.]indexer[.]'
    '[.]engram[.]embed[.]'
)

TRAIN_ARGS=(
    "${RESOURCE_ARGS[@]}"
    "${BACKEND_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${SFT_ARGS[@]}"
    "${DATA_ARGS[@]}"
    "${FREEZE_ARGS[@]}"
)
if [[ "${USE_CLEARML:-0}" == 1 ]]; then
    TRAIN_ARGS+=(
        --use-clearml
        --use-metrics-service
        --tb-project-name "${PROJECT_NAME:-Relax/sft/deepseek-v4.1}"
        --tb-experiment-name "$EXP_NAME-$now"
    )
fi
TRAIN_ARGS+=("$@")

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    exec python3 -c 'import json, sys; print(json.dumps({"model_type": "deepseek_v41", "argv": sys.argv[1:]}))' \
        python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
fi

FSDP_TURBO_ROOT="$(cd -- "${FSDP_TURBO_ROOT:-/root/FSDPTurbo}" && pwd)"
: "${GLOO_SOCKET_IFNAME:?Set GLOO_SOCKET_IFNAME to the inter-host interface shared by all hosts}"
export RAY_JOBS_ADDRESS="${RAY_JOBS_ADDRESS:-${RAY_JOB_ADDRESS:?Set RAY_JOB_ADDRESS to the Ray dashboard URL}}"
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
export RELAX="$RELAX_ROOT" FSDP_TURBO_ROOT
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-$GLOO_SOCKET_IFNAME}"
export TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME:-$GLOO_SOCKET_IFNAME}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
# Bound communication buffers alongside the tiled eager attention workspace.
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-128}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-900}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-900}"
test -r "$HF_CHECKPOINT/model.safetensors.index.json" || { echo "Missing checkpoint index" >&2; exit 1; }
test -r "$FSDP_TURBO_ROOT/fsdp_turbo/__init__.py" || { echo "Missing FSDPTurbo in $FSDP_TURBO_ROOT" >&2; exit 1; }
test -s "$DATA_PATH" || { echo "Missing training data" >&2; exit 1; }

# SFT writes its cursor before the first model save. Check the final paths, including CLI overrides.
python3 - "${TRAIN_ARGS[@]}" <<'PY'
import argparse
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
parser.add_argument("--save", type=Path)
parser.add_argument("--load", type=Path)
paths, _ = parser.parse_known_args()
if paths.save and paths.save.exists() and any(paths.save.iterdir()):
    if not paths.load or paths.load.resolve() != paths.save.resolve():
        raise SystemExit(
            f"Refusing to reuse non-empty checkpoint directory {paths.save}. "
            "Choose a fresh EXP_NAME or set LOAD_PATH to this directory to resume."
        )
PY

if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    export RELAX_SKIP_CLUSTER_CLEANUP=1
    # ray-job.sh builds a fresh runtime environment and can re-exec this script.
    export _V41_RUNTIME_ENV_JSON="${RUNTIME_ENV_JSON:-}"
    source "$RELAX_ROOT/scripts/entrypoint/ray-job.sh"
    set +x
fi

RUNTIME_ENV_JSON=$(python3 - <<'PY'
import json
import os
import sysconfig

runtime = json.loads(os.getenv("RUNTIME_ENV_JSON") or "{}")
overrides = json.loads(os.getenv("_V41_RUNTIME_ENV_JSON") or "{}")
custom_env = overrides.pop("env_vars", {})
runtime.update(overrides)
env = runtime.setdefault("env_vars", {})
paths = [
    os.environ["FSDP_TURBO_ROOT"], os.environ["RELAX"],
    os.environ.get("MEGATRON_BRIDGE_SRC", "/root/Megatron-Bridge/src"),
    os.environ.get("MINDSPEED", "/root/MindSpeed"),
    os.environ.get("MEGATRON", "/root/Megatron-LM"),
    custom_env.pop("PYTHONPATH", ""), env.get("PYTHONPATH", os.getenv("PYTHONPATH", "")),
]
env.update(custom_env)
env["FSDP_TURBO_ROOT"] = os.environ["FSDP_TURBO_ROOT"]
env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(p for part in paths for p in part.split(os.pathsep) if p))
# Use CANN's training operators and the libtorch shipped with the active interpreter.
env.setdefault("SGL_KERNEL_NPU_SKIP_STANDARD_OPP", "1")
# Both bundled ray-job launchers install the Ray CLI wrapper and inject generic defaults.
# A caller can also set ray-job mode directly with its own worker environment.
ray_launcher = os.environ["RELAX_ENTRYPOINT_MODE"] == "ray-job" and "RELAX_REAL_RAY" in os.environ
worker_overrides = custom_env if ray_launcher or "_V41_RUNTIME_ENV_JSON" in os.environ else env
# Without a submit-side path, let workers inherit the CANN libraries from Ray.
lib_path = worker_overrides.get("LD_LIBRARY_PATH", os.getenv("LD_LIBRARY_PATH"))
if lib_path:
    torch_lib = os.path.join(sysconfig.get_path("platlib"), "torch", "lib")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(filter(None, [*lib_path.split(os.pathsep), torch_lib])))
else:
    env.pop("LD_LIBRARY_PATH", None)
env["RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"] = "1"
env["RAY_OVERRIDE_JOB_RUNTIME_ENV"] = "1"
network = (
    "GLOO_SOCKET_IFNAME", "HCCL_SOCKET_IFNAME", "TP_SOCKET_IFNAME", "HCCL_NPU_SOCKET_PORT_RANGE",
    "HCCL_CONNECT_TIMEOUT", "HCCL_EXEC_TIMEOUT",
)
tuning = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTORCH_NPU_ALLOC_CONF", "HCCL_BUFFSIZE")
for key in network:
    env.setdefault(key, os.environ[key])
for key in tuning:
    env[key] = worker_overrides.get(key, os.environ[key])
# Reused Serve controllers only see explicit overrides. Leave each worker's vendor paths intact by default.
forwarded = env.get("RELAX_PROPAGATE_ENV_VARS", "").split(",")
worker_keys = (
    *network, *tuning, "FSDP_TURBO_ROOT", "SGL_KERNEL_NPU_SKIP_STANDARD_OPP", "ASCEND_CUSTOM_OPP_PATH", "LD_LIBRARY_PATH",
)
forwarded.extend(key for key in worker_keys if key in env)
env["RELAX_PROPAGATE_ENV_VARS"] = ",".join(dict.fromkeys(filter(None, forwarded)))
print(json.dumps(runtime))
PY
)

mkdir -p "$SCRIPT_DIR/log"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="$RAY_JOBS_ADDRESS" \
    --submission-id "${SUBMISSION_ID:-$EXP_NAME-$now}" \
    --runtime-env-json="$RUNTIME_ENV_JSON" \
    ${WORKING_DIR:+--working-dir "$WORKING_DIR"} \
    -- python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}" 2>&1 | tee "$SCRIPT_DIR/log/$EXP_NAME-$now.log"
