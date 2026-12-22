#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Fully async Qwen3-4B DAPO Math with four training and four rollout GPUs.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    source "${SCRIPT_DIR}/../../../../scripts/entrypoint/local.sh"
    set +x
fi
source "${MODEL_CONFIG_DIR}/qwen3-4B.sh"

: "${MODEL_DIR:?Set MODEL_DIR}"
: "${DATA_DIR:?Set DATA_DIR}"
: "${SAVE_DIR:?Set SAVE_DIR}"
now="$(date +%Y%m%d-%H%M%S)"
PROJECT_NAME="${PROJECT_NAME:-Relax/dev/dapo-math}"
EXP_NAME="${EXP_NAME:-qwen3-4b-fully-async-rollout-updates}"
run_dir="$(realpath -m -- "${SAVE_DIR}/${EXP_NAME}/updates-${now}-$$")"
mkdir -m 700 -p -- "${run_dir}"
cp -- "${SCRIPT_DIR}/../benchmark.yaml" "${run_dir}/training-config.yaml"
if [[ "$RELAX_ENTRYPOINT_MODE" == local ]]; then
    export no_proxy="${no_proxy:-${NO_PROXY:-}},localhost,127.0.0.1,${HOST_IP:-127.0.0.1}"
    export NO_PROXY="$no_proxy"
fi
RUNTIME_ENV_JSON="$(python3 - <<'PYRUNTIME'
import json
import os

runtime = json.loads(os.environ["RUNTIME_ENV_JSON"])
job_env = runtime.setdefault("env_vars", {})
for name in ("no_proxy", "NO_PROXY"):
    if name in os.environ:
        job_env[name] = os.environ[name]
print(json.dumps(runtime))
PYRUNTIME
)"
python3 - "${run_dir}/training-config.yaml" <<'PYCONFIG'
import sys
from pathlib import Path

import yaml

config = Path(sys.argv[1])
settings = yaml.safe_load(config.read_text())["hot_tune"]
root = (config.parent / settings["directory"]).resolve()
roles = settings.get("operator_roles", [])
if "actor" in roles or "actor_fwd" in roles:
    (root / "operators" / "actor" / "artifacts").mkdir(mode=0o700, parents=True)
if "rollout" in roles:
    (root / "rollout" / "artifacts").mkdir(mode=0o700, parents=True)
sys.stdout.write(f"Rollout update directory: {root / 'rollout'}\n")
PYCONFIG

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_DIR}/Qwen3-4B"
    --megatron-to-hf-mode bridge
    --load "${SAVE_DIR}/${EXP_NAME}/checkpoints"
    --save "${SAVE_DIR}/${EXP_NAME}/checkpoints"
    --save-interval 50
    --max-actor-ckpt-to-keep 2
)

ROLLOUT_ARGS=(
    --prompt-data "${DATA_DIR}/dapo-math-17k/dapo-math-17k.jsonl"
    --input-key prompt
    --label-key label
    --apply-chat-template
    --apply-chat-template-kwargs '{"enable_thinking": false}'
    --rollout-shuffle
    --rollout-batch-size 12
    --n-samples-per-prompt 4
    --global-batch-size 48
    --rollout-max-prompt-len 2048
    --rollout-max-response-len 1024
    --rollout-max-context-len 3072
    --rollout-temperature 0.8
    --num-rollout 12
    --num-iters-per-train-update 2
    --max-staleness 2
    --num-data-storage-units 1
    --rm-type dapo
    --reward-key score
)

TRAIN_ARGS=(
    --tensor-model-parallel-size 2
    --sequence-parallel
    --advantage-estimator grpo
    --optimizer adam
    --lr 1e-6
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --attention-backend flash
    --use-dynamic-batch-size
    --balance-data
    --max-tokens-per-gpu 4096
    --calculate-per-token-loss
)

SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 1
    --sglang-server-concurrency 8
    --sglang-context-length 3072
    --sglang-max-running-requests 32
    --sglang-mem-fraction-static 0.75
    --sglang-cuda-graph-backend-prefill disabled
    --sglang-cuda-graph-max-bs-decode 32
    --sglang-enable-metrics
)

METRICS_ARGS=(
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${EXP_NAME}-${now}"
)
if [[ "${USE_CLEARML:-1}" == 1 ]]; then
    METRICS_ARGS+=(--use-clearml)
fi

mkdir -p "${SCRIPT_DIR}/log"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_ADDRESS:-http://${HOST_IP:-127.0.0.1}:8265}" \
    --submission-id="${EXP_NAME}-${now}" \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    -- python3 -m relax.entrypoints.train \
    --resource '{"actor": [1, 4], "rollout": [1, 4], "advantages": [1, 0]}' \
    --custom-config-path "${run_dir}/training-config.yaml" \
    --fully-async \
    --seed 1234 \
    --rollout-seed 42 \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${ROLLOUT_ARGS[@]}" \
    "${TRAIN_ARGS[@]}" \
    "${SGLANG_ARGS[@]}" \
    "${METRICS_ARGS[@]}" "$@" 2>&1 | tee "${SCRIPT_DIR}/log/${EXP_NAME}-${now}.log"
