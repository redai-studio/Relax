#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# MiniMax-M3.1-Flash full language SFT, frozen vision tower and projector.
# From the repository root on a running 40-GPU Ray cluster, after data preparation:
# bash scripts/entrypoint/ray-job.sh examples/opensearch_vl/scripts/run-minimax-m3.1-flash-40xgpu.sh
set -eo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
: "${MODEL_DIR:?Set MODEL_DIR to the shared model root}"
: "${DATA_DIR:?Set DATA_DIR to the prepared data root}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
: "${RAY_ADDRESS:?Set RAY_ADDRESS to the Ray Jobs dashboard HTTP address}"
PROJECT_NAME="${PROJECT_NAME:-Relax/sft/opensearch-vl}"
EXP_NAME="${EXP_NAME:-minimax-m3.1-flash-opensearch-vl-32k-40xgpu}"
now="$(date +%Y%m%d-%H%M%S)"
SUBMISSION_ID="${SUBMISSION_ID:-${EXP_NAME}-${now}}"
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    source "${RELAX_ROOT}/scripts/entrypoint/ray-job.sh"
fi
source "${RELAX_ROOT}/scripts/models/minimax-m3.1-flash.sh"

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_DIR}/MiniMax-M3.1-Flash-BF16"
    --ref-load "${MODEL_DIR}/MiniMax-M3.1-Flash-BF16"
    --megatron-to-hf-mode bridge
    --load "${SAVE_DIR}/${EXP_NAME}"
    --save "${SAVE_DIR}/${EXP_NAME}"
    --save-interval 200
    --max-actor-ckpt-to-keep 1
)
SFT_ARGS=(
    --loss-type sft
    --freeze-vision-model
    --freeze-vision-projection
    --prompt-data "${DATA_DIR}/opensearch_vl/minimax/train.jsonl"
    --eval-prompt-data opensearch_val "${DATA_DIR}/opensearch_vl/minimax/val.jsonl"
    --eval-interval 100
    --input-key messages
    --tool-key tools
    --multimodal-keys '{"image":"images"}'
    --image-resize-scale-factor 0
    --num-epoch 1
    --global-batch-size 32
    --seq-length 32768
    --rollout-max-context-len 32768
    --use-dynamic-batch-size
    --max-tokens-per-gpu 16384
    --sft-oversize-strategy skip
    --sft-prefetch-num-workers 8
    --sft-prefetch-buffer-size 128
    --sft-max-in-flight-steps 4
    --sft-train-data-prefetch
    --calculate-per-token-loss
)
PARALLEL_ARGS=(
    --tensor-model-parallel-size 4
    --pipeline-model-parallel-size 5
    # Three dense layers on the first stage, output projection on the last.
    --decoder-first-pipeline-num-layers 13
    --decoder-last-pipeline-num-layers 11
    --context-parallel-size 2
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --sequence-parallel
    --moe-token-dispatcher-type alltoall
    --moe-grouped-gemm
    --moe-permute-fusion
    --qkv-format thd
)
OPTIMIZER_ARGS=(
    --optimizer adam
    --adam-beta1 0.9
    --adam-beta2 0.999
    --adam-eps 1e-8
    --lr 2e-5
    --min-lr 0
    --lr-decay-style cosine
    --lr-warmup-fraction 0.1
    --weight-decay 0
    --clip-grad 1.0
    --use-distributed-optimizer
    --optimizer-cpu-offload
    --optimizer-offload-fraction 1
    --no-pin-cpu-params
    --no-pin-cpu-grads
    --overlap-cpu-optimizer-d2h-h2d
    --use-precision-aware-optimizer
    --main-grads-dtype bf16
)
MISC_ARGS=(
    --seed 42
    --bf16
    --attention-backend flash
    --no-rope-fusion
    --attention-dropout 0
    --hidden-dropout 0
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --sft-chunked-logits
    --sft-logits-chunk-size 256
    --recompute-loss-function
    --empty-unused-memory-level 1
    --use-health-check
    --use-clearml
    --use-metrics-service
    --use-tensorboard
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${EXP_NAME}-${now}"
)

RUNTIME_ENV_JSON=$(jq -c '.env_vars.PYTORCH_ALLOC_CONF = "expandable_segments:True"' <<< "$RUNTIME_ENV_JSON")
if [[ "${ENABLE_SWANLAB:-0}" == 1 ]]; then
    # Authenticate on the workers. Keep credentials out of the Ray Jobs payload.
    RUNTIME_ENV_JSON=$(jq -c \
        --arg workspace "${SWANLAB_WORKSPACE:?Set SWANLAB_WORKSPACE}" \
        --arg project "${SWANLAB_PROJ_NAME:-Relax-opensearch-vl}" \
        --arg experiment "${EXP_NAME}-${now}" \
        --arg logdir "${SAVE_DIR}/${EXP_NAME}/swanlog" \
        '.worker_process_setup_hook = "examples.opensearch_vl.tools.swanlab_hook.install" |
         .env_vars += {SWANLAB_WORKSPACE: $workspace, SWANLAB_PROJ_NAME: $project,
                       SWANLAB_EXP_NAME: $experiment, SWANLAB_LOG_DIR: $logdir}' <<< "$RUNTIME_ENV_JSON")
fi
WORKING_DIR="${WORKING_DIR:-${RELAX_ROOT}}"
mkdir -p "${SCRIPT_DIR}/log"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_ADDRESS}" \
    --submission-id="${SUBMISSION_ID}" \
    --entrypoint-num-cpus=1 \
    --working-dir="${WORKING_DIR}" \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train \
    --resource '{"sft":[1,0],"actor":[1,40]}' \
    --num-data-storage-units 1 \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${SFT_ARGS[@]}" \
    "${PARALLEL_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${MISC_ARGS[@]}" 2>&1 | tee "${SCRIPT_DIR}/log/${SUBMISSION_ID}.log"
