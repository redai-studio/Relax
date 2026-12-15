#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# 48-layer BF16 GRPO with the built-in OpenR1MM reward on 16 x 8 GPUs.
# Usage: bash run-mimo-v2.6-flash-openr1mm-128xgpu.sh HF_CHECKPOINT TRAIN_PARQUET SAVE_DIR [train args...]
set -eo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SAVE_INTERVAL=${SAVE_INTERVAL:-50}
CONTEXT_LENGTH=4096
TOKENS_PER_GPU=4096
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-32}
N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-8}
TASK_ARGS=(
    --context-parallel-size 1
    --input-key prompt --label-key label
    --multimodal-keys '{"image":"image"}' --image-max-token-num 1024
    --apply-chat-template --apply-chat-template-kwargs '{"enable_thinking":true}'
    --system-prompt 'Solve the problem using the image. Put your reasoning in <think> tags, then put only the final answer in <answer> tags.'
    --rm-type openr1mm --skip-eval-before-train
    --num-rollout "${NUM_ROLLOUT:-200}"
    --rollout-batch-size "$ROLLOUT_BATCH_SIZE" --n-samples-per-prompt "$N_SAMPLES_PER_PROMPT"
    --global-batch-size "$((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT))"
    --rollout-max-prompt-len 2048 --rollout-max-response-len 2048 --rollout-max-context-len 4096
    --rollout-temperature 1.0
    --kl-coef 0 --kl-loss-coef 0 --entropy-coef 0
)
source "$SCRIPT_DIR/../../../../scripts/training/multimodal/mimo-v2.6-flash-grpo-common.sh"
