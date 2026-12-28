#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# GLM-5.3-Flash multimodal LoRA SFT on 256 GPUs.
# Pass the HF checkpoint via MODEL_DIR, optionally with a relative MODEL_NAME.
# TRAIN_FILE under DATA_DIR must contain messages, tools, and image paths.
# From an existing Ray cluster:
#   MODEL_DIR=... DATA_DIR=... TRAIN_FILE=... SAVE_DIR=... RELAX_SKIP_CLUSTER_CLEANUP=1 RAY_JOBS_ADDRESS=http://ray-head:8265 \
#     bash scripts/entrypoint/ray-job.sh \
#       scripts/training/sft/run-glm5.3-flash-320B-A18B-lora-256xgpu.sh

set -eo pipefail
export RAY_NO_WAIT="${RAY_NO_WAIT-}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${MODEL_DIR:?Set MODEL_DIR to the HF checkpoint directory or its parent when using MODEL_NAME}"
: "${DATA_DIR:?Set DATA_DIR to the dataset root}"
: "${TRAIN_FILE:?Set TRAIN_FILE to the training JSONL relative to DATA_DIR}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"

DSA_KERNEL_BACKEND="${DSA_KERNEL_BACKEND:-tilelang}"
if [[ "${DSA_KERNEL_BACKEND}" == "tilelang" ]]; then
    DEFAULT_DSA_SELECTION_REUSE=1
else
    DEFAULT_DSA_SELECTION_REUSE=0
fi
HF_CHECKPOINT="${MODEL_DIR}${MODEL_NAME:+/${MODEL_NAME}}"
ACTOR_GPUS="${ACTOR_GPUS:-256}"
TP_SIZE="${TP_SIZE:-4}"
PP_SIZE="${PP_SIZE:-2}"
CP_SIZE="${CP_SIZE:-4}"
# TP4 / PP2 / CP4 gives DP8. Keep expert sharding at EP32.
EP_SIZE="${EP_SIZE:-32}"
RESOURCE="{\"actor\": [1, ${ACTOR_GPUS}], \"sft\": [1, 0]}"
PROJECT_NAME="${PROJECT_NAME:-Relax/sft/glm5.3-flash}"
EXP_NAME="${EXP_NAME:-glm5.3-flash-kimi-k3-think-lora-256xgpu-cp4-pp2-ep32-deepep-u2}"
# The packed-token budget is separate from Megatron's sequence length.
SEQ_LENGTH="${SEQ_LENGTH:-4096}"
# Keep a 128K packed-token budget when changing the CP size.
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-$((131072 / CP_SIZE))}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-128}"
now=$(date "+%Y%m%d-%H%M%S")

if [[ ! -f "${DATA_DIR}/${TRAIN_FILE}" ]]; then
    echo "Missing training data: ${DATA_DIR}/${TRAIN_FILE}" >&2
    exit 1
fi

if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    if [[ -n "${RAY_JOBS_ADDRESS:-}" ]]; then
        exec bash "${SCRIPT_DIR}/../../entrypoint/ray-job.sh" "${BASH_SOURCE[0]}" "$@"
    fi
    source "${SCRIPT_DIR}/../../entrypoint/local.sh"
fi
if [[ "${RELAX_ENTRYPOINT_MODE}" == "local" ]]; then
    RAY_JOBS_ADDRESS="${RAY_JOBS_ADDRESS:-http://${MASTER_ADDR}:8265}"
fi
: "${RAY_JOBS_ADDRESS:?Set RAY_JOBS_ADDRESS to the Ray Jobs HTTP URL}"
source "${SCRIPT_DIR}/../../models/glm5.3-flash-320B-A18B.sh"

PIPELINE_ARGS=()
if (( PP_SIZE > 1 )); then
    # The CLI needs the physical layer count for PP validation. Bridge chooses
    # the stage boundaries from the same pattern during provider finalization.
    PIPELINE_ARGS+=(--hybrid-layer-pattern "${flash_hybrid_pattern}")
fi

CKPT_ARGS=(
    --hf-checkpoint "${HF_CHECKPOINT}"
    --megatron-to-hf-mode bridge
    --load "${SAVE_DIR}/${EXP_NAME}"
    --save "${SAVE_DIR}/${EXP_NAME}"
    --save-interval "${SAVE_INTERVAL:-50}"
    --max-actor-ckpt-to-keep 3
    --save-lora-only
)

LORA_ARGS=(
    --lora-rank "${LORA_RANK:-16}"
    --lora-alpha "${LORA_ALPHA:-32}"
    --lora-dropout 0
    --lora-scope all
    --lora-merge-mode
    --lora-target-modules in_proj beta_proj f_a_proj f_b_proj g_a_proj g_b_proj out_proj linear_q_down_proj linear_q_up_proj linear_kv_down_proj linear_kv_up_proj linear_proj linear_fc1 linear_fc2
    --freeze-vision-model
)
if [[ "${VISION_DP_WHEN_TP:-1}" == 1 ]]; then
    LORA_ARGS+=(--vision-dp-when-tp)
fi

TRAIN_LENGTH_ARGS=(--num-epoch "${NUM_EPOCH:-2}")
if [[ -n "${NUM_ROLLOUT:-}" ]]; then
    TRAIN_LENGTH_ARGS=(--num-rollout "${NUM_ROLLOUT}")
fi

SFT_ARGS=(
    --loss-type sft
    --sft-loss-last-turn-only
    --prompt-data "${DATA_DIR}/${TRAIN_FILE}"
    --input-key messages
    --tool-key tools
    --apply-chat-template-kwargs '{"reasoning_effort":"high"}'
    --multimodal-keys '{"image":"images"}'
    --image-max-token-num 1024
    "${TRAIN_LENGTH_ARGS[@]}"
    --rollout-batch-size "${GLOBAL_BATCH_SIZE}"
    --rollout-shuffle
    --global-batch-size "${GLOBAL_BATCH_SIZE}"
    --seq-length "${SEQ_LENGTH}"
    --data-pad-size-multiplier 4096
    --sft-oversize-strategy skip
    --sft-invalid-multimodal-strategy skip
    --sft-max-in-flight-steps 4
    --sft-prefetch-num-workers 16
    --sft-prefetch-buffer-size 256
    --sft-tq-timeout-minutes 60
    --per-rank-fetch
    --sft-chunked-logits
    --sft-logits-chunk-size "${SFT_LOGITS_CHUNK_SIZE:-1024}"
    --cross-entropy-loss-fusion
    --balance-data
)
if [[ "${RECOMPUTE_LOSS_FUNCTION:-1}" == 1 ]]; then
    SFT_ARGS+=(--recompute-loss-function)
fi

CP_ARGS=(--context-parallel-size "${CP_SIZE}")
if (( CP_SIZE > 1 )); then
    # DSA gathers keys across CP while packed tokens keep per-document zigzag placement.
    CP_ARGS+=(--cp-comm-type allgather)
fi

MOE_TOKEN_DISPATCHER_TYPE="${MOE_TOKEN_DISPATCHER_TYPE:-flex}"
MOE_ARGS=(--moe-token-dispatcher-type "${MOE_TOKEN_DISPATCHER_TYPE}")
if [[ "${MOE_TOKEN_DISPATCHER_TYPE}" == flex ]]; then
    MOE_ARGS+=(
        --moe-flex-dispatcher-backend "${MOE_FLEX_DISPATCHER_BACKEND:-deepep}"
        --moe-flex-dispatcher-num-sms "${MOE_FLEX_DISPATCHER_NUM_SMS:-24}"
    )
    if [[ "${MOE_SHARED_EXPERT_OVERLAP:-1}" == 1 ]]; then
        MOE_ARGS+=(--moe-shared-expert-overlap)
    fi
fi

PERF_ARGS=(
    --tensor-model-parallel-size "${TP_SIZE}"
    --sequence-parallel
    --pipeline-model-parallel-size "${PP_SIZE}"
    "${PIPELINE_ARGS[@]}"
    "${CP_ARGS[@]}"
    --linear-cp-mode "${LINEAR_CP_MODE:-headwise}"
    --expert-model-parallel-size "${EP_SIZE}"
    --expert-tensor-parallel-size 1
    "${MOE_ARGS[@]}"
    --moe-router-load-balancing-type aux_loss
    --moe-aux-loss-coeff 1e-6
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers "${RECOMPUTE_NUM_LAYERS:-2}"
    --use-dynamic-batch-size
    --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
    --disable-weights-backuper
    # Disable the async Inductor process pool to avoid fork deadlocks during cold compilation.
    --train-env-vars "{\"PYTORCH_CUDA_ALLOC_CONF\":\"expandable_segments:True\",\"CUDA_MODULE_LOADING\":\"${CUDA_MODULE_LOADING:-EAGER}\",\"TORCHINDUCTOR_COMPILE_THREADS\":\"${TORCHINDUCTOR_COMPILE_THREADS:-1}\",\"RELAX_SFT_SELECTIVE_LOGITS\":\"${RELAX_SFT_SELECTIVE_LOGITS:-1}\",\"RELAX_GLM53_DSA_SELECTION_REUSE\":\"${RELAX_GLM53_DSA_SELECTION_REUSE:-${DEFAULT_DSA_SELECTION_REUSE}}\",\"RELAX_SFT_FUSED_LINEAR_CE\":\"${RELAX_SFT_FUSED_LINEAR_CE:-0}\",\"RELAX_QWEN38_FLA_CONV_CACHE_REUSE\":\"${RELAX_QWEN38_FLA_CONV_CACHE_REUSE:-1}\"}"
    --calculate-per-token-loss
    --empty-unused-memory-level "${EMPTY_UNUSED_MEMORY_LEVEL:-1}"
    --attention-backend flash
    --attention-softmax-in-fp32
    --dsa-kernel-backend "${DSA_KERNEL_BACKEND}"
    --attention-dropout 0
    --hidden-dropout 0
    --seed "${SEED:-1234}"
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr "${LEARNING_RATE:-2e-5}"
    --lr-decay-style cosine
    --lr-warmup-fraction 0.05
    --min-lr 1e-6
    --weight-decay "${WEIGHT_DECAY:-0.1}"
    --adam-beta1 0.9
    --adam-beta2 0.95
    --clip-grad 1.0
    --use-precision-aware-optimizer
    --main-grads-dtype bf16
)
if [[ "${OPTIMIZER_CPU_OFFLOAD:-1}" == 1 ]]; then
    OPTIMIZER_ARGS+=(
        --optimizer-cpu-offload
        --optimizer-offload-fraction "${OPTIMIZER_OFFLOAD_FRACTION:-1.0}"
        --overlap-cpu-optimizer-d2h-h2d
    )
else
    # CPU-offloaded Adam checkpoints store full FP32 master weights.
    OPTIMIZER_ARGS+=(--no-store-param-remainders)
fi

EVAL_ARGS=()
if [[ -n "${EVAL_FILE:-}" ]]; then
    EVAL_ARGS=(
        --eval-prompt-data heldout "${DATA_DIR}/${EVAL_FILE}"
        --eval-input-key messages
        --eval-tool-key tools
        --eval-interval "${EVAL_INTERVAL:-50}"
    )
fi

METRICS_ARGS=(
    --use-tensorboard
    --use-clearml
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${EXP_NAME}-${now}"
)

mkdir -p "${SCRIPT_DIR}/log"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_JOBS_ADDRESS}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train \
    --resource "${RESOURCE}" \
    --num-data-storage-units 4 \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${LORA_ARGS[@]}" \
    "${SFT_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${EVAL_ARGS[@]}" \
    "${METRICS_ARGS[@]}" 2>&1 | tee "${SCRIPT_DIR}/log/${EXP_NAME}-${now}.log"
