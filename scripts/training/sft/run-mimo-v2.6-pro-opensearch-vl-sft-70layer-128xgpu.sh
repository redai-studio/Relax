#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# OpenSearch-VL 32K on 16 x 8 GPUs. Pass the standard train.jsonl without rewriting tool calls.
# Usage: bash run-mimo-v2.6-pro-opensearch-vl-sft-70layer-128xgpu.sh BF16_CHECKPOINT TRAIN_JSONL SAVE_DIR [train args...]
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXP_NAME=${EXP_NAME:-mimo-pro-70l-opensearch-vl-32k-128gpu}
TRAIN_LENGTH=(--num-epoch 1)
if [[ -n "${STEPS:-}" ]]; then
    TRAIN_LENGTH=(--num-rollout "$STEPS")
fi
RECIPE_ARGS=(
    --resource '{"sft":[1,0],"actor":[1,128]}'
    --context-parallel-size 1
    --pipeline-model-parallel-size 4
    --pipeline-model-parallel-layout 'Et*17|t*18|t*18|t*17L'
    --expert-model-parallel-size 32
    --seq-length 32768
    --max-position-embeddings 32768
    --sft-ignore-empty-think
    --sft-max-in-flight-steps 1
    --num-data-storage-units 1
    "${TRAIN_LENGTH[@]}"
    --global-batch-size 128
    --seed 42
    --lr-decay-style constant
    --weight-decay 0.01
    --adam-beta2 0.999
    --save-interval "${STEPS:-50}"
    --max-actor-ckpt-to-keep 2
    --save-hf "${3:?provide the output directory}/$EXP_NAME/hf"
)

source "$SCRIPT_DIR/mimo-v2.6-pro-sft.sh"
