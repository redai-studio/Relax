#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# Colocated HY4 GRPO on the verified OpenR1-MM parquet.
set -eo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${MODEL_DIR:?Set MODEL_DIR to the model root}"
: "${DATA_DIR:?Set DATA_DIR to the dataset root}"
: "${SAVE_DIR:?Set SAVE_DIR to the output root}"
HF_CHECKPOINT="$MODEL_DIR/${MODEL_NAME:-Hy4-flash-base}"
TRAIN_FILE="${TRAIN_FILE:-multimodal-open-r1-8k-verified/data/train-00000-of-00001_converted_noextract.parquet}"
EXP_NAME="${EXP_NAME:-hy4-flash-base-openr1mm}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
if [[ ! -s "$DATA_DIR/$TRAIN_FILE" || ! -s "$HF_CHECKPOINT/model.safetensors.index.json" ]]; then
    echo "Missing OpenR1-MM data or HY4 checkpoint" >&2
    exit 1
fi
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    source "$SCRIPT_DIR/../../entrypoint/local.sh"
fi
source "$SCRIPT_DIR/../../models/hy4-flash-base.sh"
hy4_training_args 1 "$@"
if [[ "$cp_size" != 1 ]] || (( GLOBAL_BATCH_SIZE < 16 || GLOBAL_BATCH_SIZE % 16 )); then
    echo "HY4 OpenR1-MM requires CP1 and GBS divisible by 16" >&2
    exit 2
fi

ROLLOUT_ARGS=(
    --prompt-data "$DATA_DIR/$TRAIN_FILE"
    --input-key prompt
    --label-key label
    --multimodal-keys '{"image":"image"}'
    --image-max-token-num "$image_budget"
    --image-min-token-num 1
    --system-prompt 'Think through the question inside <think>...</think> and put the final answer inside <answer>...</answer>.'
    --apply-chat-template
    --rollout-shuffle
    --rm-type openr1mm
    --num-rollout "${NUM_ROLLOUT:-2}"
    --global-batch-size "$GLOBAL_BATCH_SIZE"
    --rollout-batch-size "$((GLOBAL_BATCH_SIZE / 8))"
    --n-samples-per-prompt 8
    --rollout-max-prompt-len 2048
    --rollout-max-response-len 10240
    --rollout-max-context-len 12288
    --rollout-temperature 0.8
    --rollout-num-gpus-per-engine 8
    --sglang-mem-fraction-static 0.8
)

GRPO_ARGS=(
    --advantage-estimator grpo
    --kl-loss-coef 0
    --kl-coef 0
    --entropy-coef 0
    --eps-clip 0.2
    --eps-clip-high 0.28
    --use-tis
    --optimizer adam
    --lr "${LEARNING_RATE:-1e-6}"
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --clip-grad 1.0
    --seq-length 12288
    --max-tokens-per-gpu 12288
    --seed 42
)

SAVE_ARGS=()
if [[ -n "${SAVE_INTERVAL:-}" ]]; then
    SAVE_ARGS=(
        --load "$SAVE_DIR/$EXP_NAME"
        --save "$SAVE_DIR/$EXP_NAME"
        --save-interval "$SAVE_INTERVAL"
    )
fi

ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_JOBS_ADDRESS:-http://127.0.0.1:8265}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="$RUNTIME_ENV_JSON" \
    -- python3 -m relax.entrypoints.train \
    --resource '{"actor":[1,32],"rollout":[1,32]}' \
    --max-staleness 0 \
    --num-data-storage-units 1 \
    --hf-checkpoint "$HF_CHECKPOINT" \
    "${SAVE_ARGS[@]}" \
    "${MODEL_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${ROLLOUT_ARGS[@]}" \
    "${GRPO_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"
