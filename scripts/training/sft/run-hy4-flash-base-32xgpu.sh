#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# Hy4-flash-base, text and image SFT. EP8 within a node and PP2 across nodes.
set -eo pipefail
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${MODEL_DIR:?Set MODEL_DIR to the parent of Hy4-flash-base}"
: "${DATA_DIR:?Set DATA_DIR to the dataset root}"
: "${TRAIN_FILE:?Set TRAIN_FILE to a messages JSONL relative to DATA_DIR}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
HF_CHECKPOINT="${MODEL_DIR}/${MODEL_NAME:-Hy4-flash-base}"
EXP_NAME="${EXP_NAME:-hy4-flash-base-sft-32gpu}"
SEQ_LENGTH="${SEQ_LENGTH:-4096}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
if [[ ! -s "${DATA_DIR}/${TRAIN_FILE}" || ! -s "${HF_CHECKPOINT}/model.safetensors.index.json" ]]; then
    echo "Missing Hy4 data or HF index" >&2
    exit 1
fi
if (( GLOBAL_BATCH_SIZE % 16 != 0 || GLOBAL_BATCH_SIZE < 16 )); then
    echo "Global batch size must be a positive multiple of 16" >&2
    exit 1
fi
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    source "${SCRIPT_DIR}/../../entrypoint/local.sh"
fi
source "${SCRIPT_DIR}/../../models/hy4-flash-base.sh"
LENGTH_ARGS=(--num-epoch "${NUM_EPOCH:-1}")
if [[ -n "${NUM_ROLLOUT:-}" ]]; then
    LENGTH_ARGS=(--num-rollout "${NUM_ROLLOUT}")
fi
CKPT_ARGS=(
    --hf-checkpoint "${HF_CHECKPOINT}"
    --megatron-to-hf-mode bridge
    --load "${SAVE_DIR}/${EXP_NAME}"
    --save "${SAVE_DIR}/${EXP_NAME}"
    --save-interval "${SAVE_INTERVAL:-50}"
    --max-actor-ckpt-to-keep "${KEEP_CHECKPOINTS:-2}"
)
SFT_ARGS=(
    --loss-type sft
    --prompt-data "${DATA_DIR}/${TRAIN_FILE}"
    --input-key messages
    --global-batch-size "${GLOBAL_BATCH_SIZE}"
    --rollout-batch-size "${GLOBAL_BATCH_SIZE}"
    --rollout-shuffle
    --seq-length "${SEQ_LENGTH}"
    --max-tokens-per-gpu "${SEQ_LENGTH}"
    --sft-oversize-strategy "${OVERSIZE_STRATEGY:-skip}"
    --use-dynamic-batch-size
    --calculate-per-token-loss
    --balance-data
    --per-rank-fetch
)
if [[ "${HY4_OPENSEARCH_VL:-0}" == 1 ]]; then
    if [[ "${HY4_WEIGHTS_ONLY:-0}" == 1 ]]; then
        CKPT_ARGS+=(--no-save-optim)
    fi
    test -s "${DATA_DIR}/val.jsonl" || { echo "Missing OpenSearch-VL validation split" >&2; exit 1; }
    RUNTIME_ENV_JSON="$(python3 - <<'PYENV'
import json, os
env = json.loads(os.environ["RUNTIME_ENV_JSON"])
env["env_vars"].setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
print(json.dumps(env))
PYENV
)"
    SFT_ARGS+=(
        --sft-chunked-logits
        --sft-logits-chunk-size 1024
        --recompute-loss-function
        --tool-key tools
        --apply-chat-template-kwargs '{"preserve_thinking":true,"hy4_opensearch_vl":true}'
        --seed 42
        --multimodal-keys '{"image":"images"}'
        --image-max-token-num 256
        --image-min-token-num 1
        --sft-prefetch-num-workers "${SFT_PREFETCH_WORKERS:-8}"
        --sft-prefetch-buffer-size 128
        --sft-max-in-flight-steps 4
        --sft-train-data-prefetch
        --eval-prompt-data opensearch_val "${DATA_DIR}/val.jsonl"
        --eval-interval "${EVAL_INTERVAL:-100}"
    )
fi
PERF_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 2
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --context-parallel-size 1
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --use-distributed-optimizer
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --attention-dropout 0
    --hidden-dropout 0
    --colocate
    --no-offload-train
)
OPTIMIZER_ARGS=(
    --optimizer adam
    --lr "${LEARNING_RATE:-1e-5}"
    --lr-decay-style cosine
    --min-lr 1e-6
    --lr-warmup-fraction 0.05
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.95
    --adam-eps 1e-8
    --clip-grad 1.0
)
if [[ "${HY4_OPENSEARCH_VL:-0}" == 1 ]]; then
    OPTIMIZER_ARGS=(
        --optimizer adam
        --lr "${LEARNING_RATE:-5e-6}"
        --min-lr 0
        --lr-decay-style cosine
        --lr-warmup-fraction 0.1
        --weight-decay 0
        --adam-beta1 0.9
        --adam-beta2 0.999
        --adam-eps 1e-8
        --clip-grad 1.0
    )
fi
METRICS_ARGS=(
    --use-clearml
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME:-Relax/sft/hy4}"
    --tb-experiment-name "${EXP_NAME}-$(date +%Y%m%d-%H%M%S)"
)
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_JOBS_ADDRESS:-http://127.0.0.1:8265}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train \
    --resource '{"actor":[1,32],"sft":[1,0]}' \
    --num-data-storage-units 1 \
    "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${LENGTH_ARGS[@]}" "${SFT_ARGS[@]}" \
    "${PERF_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${METRICS_ARGS[@]}"
