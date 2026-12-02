#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen3.5-9B on DAPO Math with 4 Actor GPUs and 4 permanent rollout GPUs.
# Set MODEL_DIR, DATA_DIR, and SAVE_DIR, then run:
#   bash examples/dyna_hybrid/scripts/run-qwen35-9B-dyna-hybrid.sh
# DRY_RUN=1 prints the training command without starting Ray.
set -eo pipefail

: "${MODEL_DIR:?Set MODEL_DIR to the model root}"
: "${DATA_DIR:?Set DATA_DIR to the dataset root}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
export RELAX="${RELAX_ROOT}"
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
if [[ "${DRY_RUN:-0}" != 1 && -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    source "${RELAX_ROOT}/scripts/entrypoint/local.sh"
fi
source "${RELAX_ROOT}/scripts/models/qwen35-9B.sh"

PROJECT_NAME="${PROJECT_NAME:-Relax/dev/dapo-math}"
EXP_NAME="${EXP_NAME:-qwen35-9b-dapo-8xgpu-dyna-hybrid}"
NUM_ROLLOUT="${NUM_ROLLOUT:-40}"
now=$(date -u +%Y%m%d-%H%M%S)
RUN_ID="${EXP_NAME}-${now}-$$"

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_DIR}/Qwen3.5-9B"
    --megatron-to-hf-mode bridge
    --warm-hf-checkpoint-page-cache
    --load "${SAVE_DIR}/${EXP_NAME}"
    --save "${SAVE_DIR}/${EXP_NAME}"
    --save-interval 5
    --max-actor-ckpt-to-keep 2
)

ROLLOUT_ARGS=(
    --prompt-data "${DATA_DIR}/dapo-math-17k/dapo-math-17k.jsonl"
    --input-key prompt
    --label-key label
    --apply-chat-template
    --apply-chat-template-kwargs '{"enable_thinking": false}'
    --rollout-seed 42
    --rollout-shuffle
    --rollout-batch-size 32
    --n-samples-per-prompt 8
    --global-batch-size 256
    --rollout-max-prompt-len 2048
    --rollout-max-response-len 8192
    --rollout-max-context-len 10240
    --rollout-temperature 0.8
    --num-rollout "${NUM_ROLLOUT}"
    --max-staleness 2
    --num-data-storage-units 1
)

GRPO_ARGS=(
    --rm-type dapo
    --reward-key score
    --advantage-estimator grpo
    --calculate-per-token-loss
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-6
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
)

PERF_ARGS=(
    --tensor-model-parallel-size 2
    --no-rope-fusion
    --sequence-parallel
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --attention-backend flash
    --use-dynamic-batch-size
    --balance-data
    --max-tokens-per-gpu 10240
    --num-iters-per-train-update 2
)

SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 1
    --sglang-server-concurrency 8
    --sglang-context-length 10240
    --sglang-max-running-requests 8
    --sglang-mem-fraction-static 0.8
    --sglang-cuda-graph-backend-prefill disabled
    --sglang-cuda-graph-max-bs-decode 32
    --sglang-enable-metrics
)

TRACKING_ARGS=(
    --use-clearml
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${RUN_ID}"
)

TRAIN_ARGS=(
    --hybrid
    --offload-train
    --resource '{"actor": [1, 4], "rollout": [1, 4]}'
    --custom-config-path "${DYNA_HYBRID_CONFIG:-examples/dyna_hybrid/configs/dyna-hybrid.yaml}"
    --seed 1234
    "${MODEL_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${ROLLOUT_ARGS[@]}"
    "${GRPO_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    "${PERF_ARGS[@]}"
    "${SGLANG_ARGS[@]}"
    "${TRACKING_ARGS[@]}"
    "$@"
)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
    printf '\n'
    exit 0
fi

RAY_JOB_ARGS=()
if [[ -n "${RAY_JOBS_ADDRESS:-}" ]]; then
    export RAY_API_SERVER_ADDRESS="${RAY_JOBS_ADDRESS}"
    RAY_JOB_ARGS+=(--address "${RAY_JOBS_ADDRESS}")
fi
if [[ -n "${WORKING_DIR:-}" ]]; then
    RAY_JOB_ARGS+=(--working-dir "${WORKING_DIR}")
fi

mkdir -p "${SCRIPT_DIR}/log"
ray job submit \
    ${RAY_NO_WAIT:+--no-wait} \
    "${RAY_JOB_ARGS[@]}" \
    --submission-id "${RUN_ID}" \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- \
    python3 -c '
import os
import sys
from pathlib import Path

checkout, uploaded_dir = sys.argv[1:3]
# The uploaded runtime directory may contain assets without the checkout.
if (
    not uploaded_dir
    or not Path("relax/entrypoints/train.py").is_file()
    or not Path("examples/dyna_hybrid/configs").is_dir()
):
    os.chdir(checkout)
os.execv(sys.executable, [sys.executable, "-m", "relax.entrypoints.train", *sys.argv[3:]])
' \
    "${RELAX_ROOT}" \
    "${WORKING_DIR:-}" \
    "${TRAIN_ARGS[@]}" \
    2>&1 | tee "${SCRIPT_DIR}/log/${RUN_ID}.log"
