#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen4-35B-A3B 256K GRPO RL recipe for 2 x 8 H800 GPUs (Hopper SM90).
#
# Combines Hopper DoSA + Mixed Attention (grouped_cp BF16 + recompute replay),
# atomic-free CSR QSA backward, fused online-softmax log-prob/entropy,
# pure-Triton HC mix, and async pinned RoutingReplay H2D.
#
# Required environment variables:
#   MODEL_DIR           Path to the Qwen4-35B-A3B HF checkpoint
#   SAVE_DIR            Persistent output root for logs (and checkpoints if ENABLE_SAVE=1)
#   DATA_DIR            Dataset directory (required unless DEBUG_TRAIN_ONLY=1)
#
# Optional environment variables:
#   DEBUG_TRAIN_ONLY=1  Run trainer-only benchmark with DEBUG_ROLLOUT_DATA pattern
#   DEBUG_ROLLOUT_DATA  Offline rollout batch pattern (e.g. /path/to/batch_{rollout_id}.pt)
#   ENABLE_SAVE=1       Enable periodic checkpoint saving (disabled by default for perf runs)
#   ENABLE_PROFILE=1    Enable PyTorch profiler on PROFILE_STEP / PROFILE_RANKS
#   DRY_RUN=1           Print resolved command without submitting to Ray

set -eo pipefail
set +x

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RELAX_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

: "${MODEL_DIR:?Set MODEL_DIR to the Qwen4-35B-A3B HF checkpoint directory}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent output directory}"

DEBUG_TRAIN_ONLY="${DEBUG_TRAIN_ONLY:-0}"
if [[ "${DEBUG_TRAIN_ONLY}" == "1" ]]; then
    : "${DEBUG_ROLLOUT_DATA:?Set DEBUG_ROLLOUT_DATA to the offline rollout batch pattern when DEBUG_TRAIN_ONLY=1}"
else
    : "${DATA_DIR:?Set DATA_DIR to the dataset directory containing PROMPT_FILE}"
fi

PROJECT_NAME="${PROJECT_NAME:-Relax/rl/qwen4-256k-hopper}"
EXP_NAME="${EXP_NAME:-qwen4-35b-a3b-grpo-256k-16xh800}"
NUM_ROLLOUT="${NUM_ROLLOUT:-20}"
PROMPT_FILE="${PROMPT_FILE:-dapo-math-17k.parquet}"
LINEAR_CP_MODE="${LINEAR_CP_MODE:-chunkwise}"
ENABLE_SAVE="${ENABLE_SAVE:-0}"
SAVE_INTERVAL="${SAVE_INTERVAL:-10}"
ENABLE_PROFILE="${ENABLE_PROFILE:-0}"
PROFILE_STEP="${PROFILE_STEP:-3}"
PROFILE_RANKS="${PROFILE_RANKS:-0 8}"
PROFILE_OUTPUT_DIR="${PROFILE_OUTPUT_DIR:-${SAVE_DIR}/traces}"
now=$(date +%Y%m%d-%H%M%S)

export RELAX="${RELAX_ROOT}"
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
export RELAX_SKIP_CLUSTER_CLEANUP="${RELAX_SKIP_CLUSTER_CLEANUP:-1}"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    MEGATRON="${MEGATRON:-/path/to/Megatron-LM}"
else
    MEGATRON="${MEGATRON:-$(python3 -c 'import importlib.util; from pathlib import Path; print(Path(importlib.util.find_spec("megatron.core").origin).resolve().parents[2])')}"
fi
export MEGATRON
export PYTHONPATH="${RELAX_ROOT}:${MEGATRON}${PYTHONPATH:+:${PYTHONPATH}}"

if [[ "${DRY_RUN:-0}" != "1" && -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    source "${RELAX_ROOT}/scripts/entrypoint/ray-job.sh"
fi
set +x
source "${RELAX_ROOT}/scripts/models/qwen4-35B-A3B.sh"

# Core Hopper (SM90) QSA DoSA + Mixed Attention (grouped_cp BF16) + CSR backward
export MCORE_QSA_SPARSE_BACKEND="${MCORE_QSA_SPARSE_BACKEND:-id_sparse}"
export RELAX_QWEN38_QSA_COMMUNITY_BACKEND="${RELAX_QWEN38_QSA_COMMUNITY_BACKEND:-mixed}"
export RELAX_QWEN38_QSA_CP="${RELAX_QWEN38_QSA_CP:-1}"
export RELAX_QWEN38_QSA_MIXED_LONG_BACKEND="${RELAX_QWEN38_QSA_MIXED_LONG_BACKEND:-grouped_cp}"
export RELAX_QWEN38_QSA_GROUPED_CP_BF16="${RELAX_QWEN38_QSA_GROUPED_CP_BF16:-1}"
export RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD="${RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD:-1}"
export RELAX_QWEN38_QSA_GROUPED_CSR_SPLIT_THRESHOLD="${RELAX_QWEN38_QSA_GROUPED_CSR_SPLIT_THRESHOLD:-1024}"
export RELAX_QWEN38_QSA_GROUPED_CSR_NUM_SPLITS="${RELAX_QWEN38_QSA_GROUPED_CSR_NUM_SPLITS:-8}"
export RELAX_QWEN38_QSA_GROUPED_BACKWARD_BLOCK_K="${RELAX_QWEN38_QSA_GROUPED_BACKWARD_BLOCK_K:-32}"
export RELAX_QWEN38_QSA_GROUPED_BACKWARD_WARPS="${RELAX_QWEN38_QSA_GROUPED_BACKWARD_WARPS:-4}"
export RELAX_QWEN38_QSA_GROUPED_BACKWARD_STAGES="${RELAX_QWEN38_QSA_GROUPED_BACKWARD_STAGES:-3}"
export RELAX_QWEN38_QSA_FUSED_ATTENTION="${RELAX_QWEN38_QSA_FUSED_ATTENTION:-0}"
export RELAX_QWEN38_QSA_FUSED_SELECTOR="${RELAX_QWEN38_QSA_FUSED_SELECTOR:-0}"
export RELAX_QWEN38_QSA_LOCAL_QUERY="${RELAX_QWEN38_QSA_LOCAL_QUERY:-1}"
export RELAX_QWEN38_QSA_RECOMPUTE_REPLAY="${RELAX_QWEN38_QSA_RECOMPUTE_REPLAY:-1}"
export RELAX_QWEN38_QSA_SPARSE_BLOCKMASK="${RELAX_QWEN38_QSA_SPARSE_BLOCKMASK:-1}"
export RELAX_QWEN38_QSA_CPU_LAYOUT="${RELAX_QWEN38_QSA_CPU_LAYOUT:-1}"
export RELAX_QWEN38_RETAIN_QSA_ATTENTION="${RELAX_QWEN38_RETAIN_QSA_ATTENTION:-0}"
export RELAX_QWEN38_QSA_SELECTOR_BACKEND="${RELAX_QWEN38_QSA_SELECTOR_BACKEND:-dosa}"
export QWEN38_DOSA_VARIANT="${QWEN38_DOSA_VARIANT:-boundary}"
dosa_interval_default='{"coarse_rows":128,"coarse_keys":128,"chunk_rows":1024,"compact_tile":1024,"refine_tile":64,"capacity":256,"half_scores":true,"boundary_reuse_topk":true}'
export QWEN38_DOSA_INTERVAL_CONFIG="${QWEN38_DOSA_INTERVAL_CONFIG:-${dosa_interval_default}}"
export RELAX_QWEN38_QSA_CP_TP_SELECTOR="${RELAX_QWEN38_QSA_CP_TP_SELECTOR:-0}"
export RELAX_QWEN38_QSA_TP_SELECTOR="${RELAX_QWEN38_QSA_TP_SELECTOR:-0}"

# Trainer kernel fusions (LogProb+Entropy, HC Triton Mix, GDN, PLE)
export RELAX_FUSED_LOGPROB_ENTROPY="${RELAX_FUSED_LOGPROB_ENTROPY:-1}"
export RELAX_QWEN38_HC_FUSED_MIX="${RELAX_QWEN38_HC_FUSED_MIX:-1}"
export RELAX_QWEN38_HC_TRITON_MIX="${RELAX_QWEN38_HC_TRITON_MIX:-1}"
export RELAX_QWEN38_HC_FUSED_COMBINE="${RELAX_QWEN38_HC_FUSED_COMBINE:-1}"
export RELAX_QWEN38_GDN_CP_PREBUILD_ROUTE="${RELAX_QWEN38_GDN_CP_PREBUILD_ROUTE:-1}"
export RELAX_QWEN38_FLA_CONV_CACHE_REUSE="${RELAX_QWEN38_FLA_CONV_CACHE_REUSE:-1}"
export RELAX_QWEN38_FP32_ROUTER="${RELAX_QWEN38_FP32_ROUTER:-1}"
export RELAX_QWEN38_PLE_FUSED_CONV="${RELAX_QWEN38_PLE_FUSED_CONV:-1}"
export RELAX_QWEN38_PLE_STREAMED="${RELAX_QWEN38_PLE_STREAMED:-0}"
export QWEN38_PLE_CPU_OFFLOAD="${QWEN38_PLE_CPU_OFFLOAD:-0}"
export RELAX_QWEN38_RECORD_FUNCTION_TAGS="${RELAX_QWEN38_RECORD_FUNCTION_TAGS:-0}"

# Activation offload disabled by default (H800 has ~20+ GB headroom with HC Triton Mix)
export RELAX_QWEN38_CHECKPOINT_CPU_OFFLOAD="${RELAX_QWEN38_CHECKPOINT_CPU_OFFLOAD:-0}"

# CUDA / TE / NCCL runtime settings
export INDEXER_ROPE_NEOX_STYLE="${INDEXER_ROPE_NEOX_STYLE:-0}"
export NVIDIA_TF32_OVERRIDE="${NVIDIA_TF32_OVERRIDE:-1}"
export NVTE_FLASH_ATTN_V2="${NVTE_FLASH_ATTN_V2:-1}"
export NVTE_FLASH_ATTN_V3="${NVTE_FLASH_ATTN_V3:-0}"
export NVTE_FLASH_ATTN_V4="${NVTE_FLASH_ATTN_V4:-0}"
export NVTE_USE_CUTLASS_GROUPED_GEMM="${NVTE_USE_CUTLASS_GROUPED_GEMM:-1}"
export NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK="${NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK:-0}"
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
export NCCL_P2P_PXN_LEVEL="${NCCL_P2P_PXN_LEVEL:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,garbage_collection_threshold:0.8}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_DIR}"
    --trust-remote-code
    --megatron-to-hf-mode bridge
)
if [[ "${ENABLE_SAVE}" == "1" ]]; then
    CKPT_ARGS+=(
        --load "${SAVE_DIR}/${EXP_NAME}"
        --save "${SAVE_DIR}/${EXP_NAME}"
        --save-interval "${SAVE_INTERVAL}"
        --max-actor-ckpt-to-keep 2
    )
fi

if [[ "${DEBUG_TRAIN_ONLY}" == "1" ]]; then
    RESOURCE_ARGS=(
        --resource '{"actor":[1,16]}'
        --actor-num-nodes 2
        --actor-num-gpus-per-node 8
    )
    DATA_ARGS=(
        --debug-train-only
        --load-debug-rollout-data "${DEBUG_ROLLOUT_DATA}"
        --start-rollout-id 0
        --num-rollout "${NUM_ROLLOUT}"
        --rollout-batch-size 16
        --n-samples-per-prompt 8
        --global-batch-size 128
        --num-steps-per-rollout 1
        --rollout-temperature 1.0
        --seed 1234
        --skip-eval-before-train
    )
    SGLANG_ARGS=()
else
    RESOURCE_ARGS=(
        --resource '{"actor":[1,16],"rollout":[1,16]}'
        --colocate
        --max-staleness 0
        --actor-num-nodes 2
        --actor-num-gpus-per-node 8
    )
    DATA_ARGS=(
        --prompt-data "${DATA_DIR}/${PROMPT_FILE}"
        --input-key prompt
        --label-key reward_model.ground_truth
        --metadata-key extra_info
        --apply-chat-template
        --apply-chat-template-kwargs '{"enable_thinking": true}'
        --use-streaming-dataset
        --rollout-shuffle
        --rm-type dapo
        --reward-key score
        --num-rollout "${NUM_ROLLOUT}"
        --rollout-batch-size 16
        --n-samples-per-prompt 8
        --global-batch-size 128
        --num-steps-per-rollout 1
        --rollout-max-prompt-len 8192
        --rollout-max-response-len 253952
        --rollout-max-context-len 262144
        --rollout-temperature 1.0
        --seed 1234
        --rollout-seed 42
        --balance-data
        --skip-eval-before-train
    )
    SGLANG_ARGS=(
        --rollout-num-gpus-per-engine 8
        --sglang-ep-size 8
        --sglang-load-format dummy
        --sglang-router-policy round_robin
        --sglang-mem-fraction-static 0.65
        --sglang-context-length 262144
        --sglang-kv-cache-dtype bfloat16
        --sglang-moe-runner-backend triton
        --sglang-disable-radix-cache
    )
fi

PERF_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 2
    --decoder-first-pipeline-num-layers 19
    --context-parallel-size 8
    --linear-cp-mode "${LINEAR_CP_MODE}"
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --qkv-format thd
    --seq-length 262144
    --micro-batch-size 1
    --use-dynamic-batch-size
    --max-tokens-per-gpu 32768
    --log-probs-max-tokens-per-gpu 32768
    --log-probs-chunk-size 512
    --moe-token-dispatcher-type flex
    --moe-flex-dispatcher-backend deepep
    --moe-grouped-gemm
    --moe-permute-fusion
    --moe-shared-expert-overlap
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list 'self_attention\.indexer\.' '(^|\.)per_layer_embedding\.ple_embedding\.ngram_embedding\.weight$'
    --qwen-ple-skip-frozen-sync
    --mtp-num-layers 0
    --no-rope-fusion
    --use-distributed-optimizer
    --overlap-grad-reduce
    --no-align-grad-reduce
    --empty-unused-memory-level 1
)

GRPO_ARGS=(
    --moe-router-load-balancing-type none
    --moe-aux-loss-coeff 0.0
    --moe-router-dtype fp32
    --advantage-estimator grpo
    --eps-clip 0.2
    --eps-clip-high 0.28
    --kl-coef 0.0
    --kl-loss-coef 0.0
    --entropy-coef 0.0
    --use-rollout-routing-replay
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-6
    --lr-decay-style constant
    --override-opt-param-scheduler
    --weight-decay 0.01
    --adam-beta1 0.9
    --adam-beta2 0.999
    --clip-grad 1.0
    --chunked-optimizer-state-offload
    --optimizer-state-offload-fraction 1.0
    --optimizer-state-offload-chunk-size-mb 512
    --use-precision-aware-optimizer
    --no-store-param-remainders
)

MISC_ARGS=(
    --bf16
    --attention-backend flash
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --num-data-storage-units 2
    --use-metrics-service
)
if [[ "${USE_TENSORBOARD:-0}" == "1" ]]; then
    MISC_ARGS+=(
        --use-tensorboard
        --tb-project-name "${PROJECT_NAME}"
        --tb-experiment-name "${EXP_NAME}-${now}"
    )
fi

PROFILE_ARGS=()
if [[ "${ENABLE_PROFILE}" == "1" ]]; then
    read -r -a PROFILE_RANKS_ARR <<< "${PROFILE_RANKS}"
    PROFILE_ARGS+=(
        --use-pytorch-profiler
        --profile-target train_overall
        --profile-with-stack
        --profile-ranks "${PROFILE_RANKS_ARR[@]}"
        --profile-step-start "${PROFILE_STEP}"
        --profile-step-end "${PROFILE_STEP}"
        --profile-output-dir "${PROFILE_OUTPUT_DIR}"
    )
fi

TRAIN_ARGS=(
    "${RESOURCE_ARGS[@]}"
    "${MODEL_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${DATA_ARGS[@]}"
    "${PERF_ARGS[@]}"
    "${GRPO_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    "${SGLANG_ARGS[@]}"
    "${MISC_ARGS[@]}"
    "${PROFILE_ARGS[@]}"
    "$@"
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
    printf '\n'
    exit 0
fi

mkdir -p "${SAVE_DIR}/logs"
export RUNTIME_ENV_JSON
RUNTIME_ENV_JSON=$(python3 - <<'PY'
import json
import os

runtime = json.loads(os.environ.get("RUNTIME_ENV_JSON") or "{}")
env = runtime.setdefault("env_vars", {})
prefixes = ("RELAX_QWEN38_", "QWEN38_", "NVTE_", "NCCL_", "NVSHMEM_", "SGLANG_")
exact = {
    "PYTHONPATH",
    "MEGATRON",
    "RELAX",
    "RELAX_FUSED_LOGPROB_ENTROPY",
    "MCORE_QSA_SPARSE_BACKEND",
    "NVIDIA_TF32_OVERRIDE",
    "INDEXER_ROPE_NEOX_STYLE",
    "PYTORCH_CUDA_ALLOC_CONF",
    "CUDA_DEVICE_MAX_CONNECTIONS",
}
for name, value in os.environ.items():
    if name in exact or name.startswith(prefixes):
        env[name] = value
propagated = [*env.get("RELAX_PROPAGATE_ENV_VARS", "").split(","), *env]
env["RELAX_PROPAGATE_ENV_VARS"] = ",".join(dict.fromkeys(name for name in propagated if name))
print(json.dumps(runtime))
PY
)

ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_JOBS_ADDRESS:-${RAY_DASHBOARD_ADDRESS:-http://127.0.0.1:8265}}" \
    --submission-id "${SUBMISSION_ID:-${EXP_NAME}-${now}}" \
    --entrypoint-num-cpus 1 \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}" \
    2>&1 | tee "${SAVE_DIR}/logs/${EXP_NAME}-${now}.log"
