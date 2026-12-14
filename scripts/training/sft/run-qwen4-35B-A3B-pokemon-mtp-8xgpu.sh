#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Full-depth Qwen4-35B-A3B Pokémon SFT with one MTP layer on eight Hopper GPUs.
# MODEL_DIR contains Qwen4-35B-A3B. DATA_DIR contains sft/data. SAVE_DIR is persistent.
# Launch with the host-memory settings used for the 58-step run:
#   RELAX_PROCESSOR_POOL_SIZE=4 PYTORCH_ALLOC_CONF=pinned_max_cached_size_mb:256 \
#   RELAX_PROPAGATE_ENV_VARS=RELAX_PROCESSOR_POOL_SIZE,PYTORCH_ALLOC_CONF NCCL_NVLS_ENABLE=0 \
#     bash scripts/training/sft/run-qwen4-35B-A3B-pokemon-mtp-8xgpu.sh
set -eo pipefail

: "${MODEL_DIR:?Set MODEL_DIR to the model root}"
: "${DATA_DIR:?Set DATA_DIR to the dataset root}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    source "${SCRIPT_DIR}/../../entrypoint/local.sh"
fi
source "${SCRIPT_DIR}/../../models/qwen4-35B-A3B.sh"
source "${SCRIPT_DIR}/../../entrypoint/ray-status.sh"
export RAY_NO_WAIT="${RAY_NO_WAIT-}"

PROJECT_NAME="${PROJECT_NAME:-Relax/sft/pokemon}"
EXP_NAME="${EXP_NAME:-qwen4-35b-a3b-mtp-sft-pokemon-gpu8}"
now=$(date "+%Y%m%d-%H%M%S")
pokemon_dir="${DATA_DIR}/sft/data/pokemon-gpt4o-captions"
checkpoint="${SAVE_DIR}/sft/${EXP_NAME}"

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_DIR}/Qwen4-35B-A3B"
    --ref-load "${MODEL_DIR}/Qwen4-35B-A3B"
    --trust-remote-code
    --megatron-to-hf-mode bridge
    --save "${checkpoint}"
    --load "${checkpoint}"
    --save-interval 100
    --max-actor-ckpt-to-keep 2
)
SFT_ARGS=(
    --loss-type sft
    --prompt-data "['${pokemon_dir}/pokemon_gpt4o_en.parquet','${pokemon_dir}/pokemon_gpt4o_zh.parquet']"
    --input-key conversations
    --multimodal-keys '{"image":"images"}'
    --conversation-key-map '{"from":"role","value":"content","human":"user","gpt":"assistant"}'
    --num-epoch 10
    --global-batch-size "${GLOBAL_BATCH_SIZE:-256}"
    --eval-size 0.1
    --eval-interval 20
    --use-dynamic-batch-size
    --max-tokens-per-gpu 20480
    --per-rank-fetch
    --sft-prefetch-num-workers 16
    --sft-prefetch-buffer-size 512
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list 'self_attention\.indexer\.' 'per_layer_embedding\.'
    --mtp-num-layers 1
    --enable-mtp-training
    --mtp-loss-scaling-factor 0.2
    --mtp-detach-paths none
)
if [[ -n "${NUM_STEPS:-}" ]]; then
    SFT_ARGS+=(--num-rollout "${NUM_STEPS}")
fi

PERF_ARGS=(
    --tensor-model-parallel-size 2
    --sequence-parallel
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --optimizer-cpu-offload
    --overlap-cpu-optimizer-d2h-h2d
    --use-precision-aware-optimizer
    --moe-flex-dispatcher-backend deepep
    --moe-token-dispatcher-type flex
    --moe-grouped-gemm
    --train-env-vars '{"NVTE_USE_CUTLASS_GROUPED_GEMM":"0","MCORE_QSA_SPARSE_BACKEND":"flex","RELAX_QWEN38_QSA_FUSED_ATTENTION":"triton_v2","RELAX_QWEN38_QSA_COMMUNITY_BACKEND":"","RELAX_QWEN38_PLE_STREAMED":"0","QWEN38_PLE_CPU_OFFLOAD":"1","RELAX_QWEN38_RETAIN_QSA_ATTENTION":"0","RELAX_QWEN38_QSA_FUSED_SELECTOR":"1","RELAX_QWEN38_QSA_SPARSE_BLOCKMASK":"1","RELAX_QWEN38_QSA_RECOMPUTE_REPLAY":"1","RELAX_QWEN38_QSA_LOCAL_QUERY":"1","RELAX_QWEN38_FLA_CONV_CACHE_REUSE":"1","RELAX_QWEN38_QSA_ROUTED_QKV":"1"}'
    --no-rope-fusion
    --cross-entropy-loss-fusion
    --sft-chunked-logits
    --sft-logits-chunk-size "${SFT_LOGITS_CHUNK_SIZE:-2048}"
)
OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-5
    --lr-decay-style cosine
    --min-lr 1e-6
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --clip-grad 1.0
    --moe-aux-loss-coeff 0
)
if [[ -n "${LR_DECAY_ITERS:-}" ]]; then
    OPTIMIZER_ARGS+=(--lr-decay-iters "${LR_DECAY_ITERS}")
fi
TRACKING_ARGS=(
    --use-clearml
    --use-metrics-service
    --use-tensorboard
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${EXP_NAME}-${now}"
)
MISC_ARGS=(
    --seed "${SEED:-1234}"
    --bf16
    --attention-dropout 0
    --hidden-dropout 0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --attention-backend flash
    --use-health-check
)

mkdir -p "${SCRIPT_DIR}/log"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_JOBS_ADDRESS:-http://127.0.0.1:8265}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train \
    --resource '{"sft":[1,0],"actor":[1,8]}' \
    --sft-max-in-flight-steps 4 \
    --num-data-storage-units 8 \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${SFT_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${TRACKING_ARGS[@]}" \
    "${MISC_ARGS[@]}" \
    "$@" 2>&1 | tee "${SCRIPT_DIR}/log/${EXP_NAME}-${now}.log"
