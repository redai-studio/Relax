#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
set -eo pipefail

: "${MODEL_DIR:?Set MODEL_DIR}"
: "${DATA_DIR:?Set DATA_DIR}"
: "${SAVE_DIR:?Set SAVE_DIR}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RELAX="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
if [[ "${DRY_RUN:-0}" != 1 && -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    source "$RELAX/scripts/entrypoint/local.sh"
fi
source "$RELAX/scripts/models/qwen35-9B.sh"

RUN_ID="${EXP_NAME:-qwen35-9b-dyna-hybrid}-$(date -u +%Y%m%d-%H%M%S)-$$"
TRAIN_ARGS=(
    --hybrid --offload-train
    --resource '{"actor": [1, 4], "rollout": [1, 4]}'
    --custom-config-path "${DYNA_HYBRID_CONFIG:-$SCRIPT_DIR/../configs/dyna-hybrid.yaml}"
    "${MODEL_ARGS[@]}"
    --hf-checkpoint "$MODEL_DIR/Qwen3.5-9B"
    --megatron-to-hf-mode bridge --warm-hf-checkpoint-page-cache
    --prompt-data "$DATA_DIR/dapo-math-17k/dapo-math-17k.jsonl"
    --input-key prompt --label-key label --apply-chat-template
    --apply-chat-template-kwargs '{"enable_thinking": false}'
    --seed 1234 --rollout-seed 42 --rollout-shuffle
    --rollout-batch-size 32 --n-samples-per-prompt 8 --global-batch-size 256
    --rollout-max-prompt-len 2048 --rollout-max-response-len 8192 --rollout-max-context-len 10240
    --rollout-temperature 0.8 --num-rollout "${NUM_ROLLOUT:-40}"
    --num-iters-per-train-update 2 --max-staleness 2 --num-data-storage-units 1
    --rm-type dapo --reward-key score --advantage-estimator grpo
    --tensor-model-parallel-size 2 --no-rope-fusion --sequence-parallel
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1
    --adam-beta1 0.9 --adam-beta2 0.98 --attention-dropout 0.0 --hidden-dropout 0.0
    --attention-backend flash --use-dynamic-batch-size --balance-data
    --max-tokens-per-gpu 10240 --calculate-per-token-loss
    --rollout-num-gpus-per-engine 1 --sglang-server-concurrency 8
    --sglang-context-length 10240 --sglang-max-running-requests 8 --sglang-mem-fraction-static 0.8
    --sglang-cuda-graph-backend-prefill disabled --sglang-cuda-graph-max-bs-decode 32
    --sglang-enable-metrics --use-clearml --use-metrics-service
    --tb-project-name "${PROJECT_NAME:-Relax/dev/dapo-math}" --tb-experiment-name "$RUN_ID"
    "$@"
)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
    printf '\n'
    exit 0
fi

mkdir -p "$SAVE_DIR/dyna-hybrid"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_JOBS_ADDRESS:-${RAY_ADDRESS:-http://${HOST_IP:-127.0.0.1}:8265}}" \
    --submission-id="$RUN_ID" --runtime-env-json="$RUNTIME_ENV_JSON" \
    ${WORKING_DIR:+--working-dir "$WORKING_DIR"} \
    -- bash -c 'cd "$1"; shift; exec python3 -m relax.entrypoints.train "$@"' _ "$RELAX" "${TRAIN_ARGS[@]}" \
    2>&1 | tee "$SAVE_DIR/dyna-hybrid/$RUN_ID.log"
