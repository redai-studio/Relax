#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# EAGLE-3 draft training dev recipe (2 GPUs: GPU 0 extracts target features,
# GPU 1 trains and evaluates the draft). Qwen3-4B is the validated reference
# target from the initial e2e run; override MODEL_DIR/DATA_DIR for other models.
#
# Expected DATA_DIR layout:
#   train.jsonl         {"prompt": "...", "response": "..."} per line
#   eval_prompts.jsonl  {"prompt": "..."} per line
#
# Usage:
#   MODEL_DIR=/path/to/Qwen3-4B DATA_DIR=/path/to/data SAVE_DIR=/path/to/out \
#     bash scripts/training/draft/run-eagle3-dev.sh
#
# Set PYTHON to an interpreter with torch/transformers/safetensors installed.
# Set REUSE_FEATURES=1 to reuse an existing FEATURE_DIR fixture; otherwise a
# pre-existing index.json is rejected rather than silently reused.

set -ex
set -o pipefail

: "${MODEL_DIR:?Set MODEL_DIR to the target HF checkpoint}"
: "${DATA_DIR:?Set DATA_DIR to the prompt/response dataset directory}"
: "${SAVE_DIR:?Set SAVE_DIR to the output directory}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RELAX_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." &>/dev/null && pwd)"
export PYTHONPATH="${RELAX_ROOT}:${PYTHONPATH:-}"

PYTHON="${PYTHON:-python3}"
GPU_EXTRACT="${GPU_EXTRACT:-0}"
GPU_TRAIN="${GPU_TRAIN:-1}"
TTT_LENGTH="${TTT_LENGTH:-3}"
STEPS="${STEPS:-800}"
BATCH_SIZE="${BATCH_SIZE:-4}"
LR="${LR:-3e-4}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-256}"
MODEL_DTYPE="${MODEL_DTYPE:-bfloat16}"
CONTRACT_DTYPE="${CONTRACT_DTYPE:-float16}"
FEATURE_DIR="${FEATURE_DIR:-${SAVE_DIR}/eagle3-features}"
REUSE_FEATURES="${REUSE_FEATURES:-0}"
DRAFT_DIR="${DRAFT_DIR:-${SAVE_DIR}/eagle3-draft}"
METRICS_PATH="${METRICS_PATH:-${SAVE_DIR}/eagle3-metrics.json}"
EXTRACT_AUX_ARGS=()
TRAIN_AUX_ARGS=()
if [ "${TTT_LENGTH}" = 3 ]; then
    PLOSS_WEIGHTS=(1.0 0.8 0.64)
else
    PLOSS_WEIGHTS=(1.0)
    for ((i = 1; i < TTT_LENGTH; i++)); do
        PLOSS_WEIGHTS+=("$(awk "BEGIN {print 0.8 ^ ${i}}")")
    done
fi
if [ -n "${AUX_LAYER_IDS:-}" ]; then
    # shellcheck disable=SC2206
    EXTRACT_AUX_ARGS+=(--aux-layer-ids ${AUX_LAYER_IDS})
    # shellcheck disable=SC2206
    TRAIN_AUX_ARGS+=(--eagle3-aux-layer-ids ${AUX_LAYER_IDS})
fi

if [ -f "${FEATURE_DIR}/index.json" ]; then
    if [ "${REUSE_FEATURES}" = "1" ]; then
        echo "Reusing existing feature fixture at ${FEATURE_DIR}"
    else
        echo "Feature fixture already exists at ${FEATURE_DIR}; set REUSE_FEATURES=1 to reuse it," >&2
        echo "or choose a new SAVE_DIR / remove the stale fixture before extracting again." >&2
        exit 1
    fi
else
    CUDA_VISIBLE_DEVICES="${GPU_EXTRACT}" "${PYTHON}" -m relax.entrypoints.extract_eagle3_features \
        --target-checkpoint "${MODEL_DIR}" \
        --data-path "${DATA_DIR}/train.jsonl" \
        --output-dir "${FEATURE_DIR}" \
        --max-seq-length "${MAX_SEQ_LENGTH}" \
        --contract-dtype "${CONTRACT_DTYPE}" \
        --model-dtype "${MODEL_DTYPE}" \
        --device cuda \
        "${EXTRACT_AUX_ARGS[@]}"
fi

CUDA_VISIBLE_DEVICES="${GPU_TRAIN}" "${PYTHON}" -m relax.entrypoints.train_draft \
    --draft-algorithm eagle3 \
    --draft-target-checkpoint "${MODEL_DIR}" \
    --eagle3-feature-source debug \
    --eagle3-debug-feature-dir "${FEATURE_DIR}" \
    --eagle3-ttt-length "${TTT_LENGTH}" \
    --eagle3-ploss-weights "${PLOSS_WEIGHTS[@]}" \
    --draft-freeze-lm-head \
    --num-steps "${STEPS}" \
    --batch-size "${BATCH_SIZE}" \
    --learning-rate "${LR}" \
    --output-dir "${DRAFT_DIR}" \
    --device cuda \
    "${TRAIN_AUX_ARGS[@]}"

CUDA_VISIBLE_DEVICES="${GPU_TRAIN}" "${PYTHON}" -m relax.entrypoints.eval_eagle3_draft \
    --target-checkpoint "${MODEL_DIR}" \
    --draft-asset "${DRAFT_DIR}" \
    --data-path "${DATA_DIR}/eval_prompts.jsonl" \
    --ttt-length "${TTT_LENGTH}" \
    --model-dtype "${MODEL_DTYPE}" \
    --device cuda \
    --metrics-out "${METRICS_PATH}"
