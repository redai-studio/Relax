#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# 128K image and text SFT on 20 x 8 GPUs. Supervise assistant turns after the last user message.
# Usage: bash run-mimo-v2.6-pro-vl-sft-128k-70layer-160xgpu.sh BF16_CHECKPOINT TRAIN_JSONL SAVE_DIR [train args...]
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXP_NAME=${EXP_NAME:-mimo-pro-70l-vl-128k-160gpu}
# Leave room for image processing on the first stage.
RECIPE_ARGS=(
    --resource '{"sft":[1,0],"actor":[1,160]}'
    --context-parallel-size 4
    --cp-comm-type a2a
    --pipeline-model-parallel-size 5
    --pipeline-model-parallel-layout 'Et*10|t*14|t*14|t*16|t*16L'
    --expert-model-parallel-size 32
    --seq-length 131072
    --max-position-embeddings 131072
    --sft-loss-last-turn-only
    --sft-max-in-flight-steps 4
    --num-data-storage-units 4
    --distributed-timeout-minutes 30
    --sft-tq-timeout-minutes 30
    --num-epoch 1
    --global-batch-size 64
    --seed 1234
    --lr-decay-style cosine
    --lr-warmup-fraction 0.05
    --min-lr 1e-6
    --weight-decay 0.1
    --adam-beta2 0.95
    --clip-grad 1.0
    --save-interval 50
    --max-actor-ckpt-to-keep 3
)

source "$SCRIPT_DIR/mimo-v2.6-pro-sft.sh"
