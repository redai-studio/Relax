#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Qwen4-35B-A3B LoRA GRPO on multimodal-open-r1-8k (1 node x 8 H800 80GB, colocate, merge mode).
# Requires the repository's SGLang v0.5.21 patch for native Qwen4 support.
# Colocate layout on 8x80GB H800:
#   - Rollout: 2 x (TP4/EP4) SGLang engines, full decode CUDA Graph (max bs 64),
#              mem_fraction_static=0.65, max_mamba_cache_size=64, PLE CPU offload
#   - Actor:   TP1/PP1/EP8/ETP1 (DP8, zero TP comm), fused QSA/HC/PLE, CUTLASS grouped GEMM,
#              --recompute-loss-function, overlap enabled
#   - Sync:    2 GiB weight-update buffer
#
# Cluster usage (Ray Jobs):
#   MODEL_DIR=... PROMPT_SET=... SAVE_DIR=... RAY_JOBS_ADDRESS=... \
#     bash examples/models/qwen4/scripts/run-qwen4-35B-A3B-openr1mm-lora-grpo-8xh800.sh
#
# Standalone single-node usage (no external Ray cluster):
#   RELAX_ENTRYPOINT_MODE=direct MODEL_DIR=... PROMPT_SET=... SAVE_DIR=... \
#     bash examples/models/qwen4/scripts/run-qwen4-35B-A3B-openr1mm-lora-grpo-8xh800.sh
#
# DRY_RUN=1 prints runtime_env and argv JSON without contacting Ray or importing GPU modules.
# Set CPU_OFFLOAD=1 to enable optimizer CPU offload if memory gets tight on longer contexts.

set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
export RELAX="${RELAX_ROOT}"

# shellcheck source=../../../../scripts/models/qwen4-35B-A3B.sh
source "${RELAX_ROOT}/scripts/models/qwen4-35B-A3B.sh"

: "${MODEL_DIR:?Set MODEL_DIR to the Qwen4-35B-A3B HF checkpoint directory}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
PROMPT_SET="${PROMPT_SET:-${DATA_DIR:?Set PROMPT_SET or DATA_DIR}/multimodal-open-r1-8k-verified/data/train-00000-of-00001_converted_noextract.parquet}"
if [[ -z "${MEGATRON:-}" ]]; then
    MEGATRON=$(python3 -c 'import importlib.util; from pathlib import Path; print(Path(importlib.util.find_spec("megatron.core").origin).resolve().parents[2])')
fi

export RAY_NO_WAIT="${RAY_NO_WAIT-}"
export PROJECT_NAME="${PROJECT_NAME:-Relax/rl/qwen4-35B-A3B-lora-openr1mm}"
export EXP_NAME="${EXP_NAME:-qwen4-35B-A3B-openr1mm-lora-grpo-8xh800}"
now="$(date "+%Y%m%d-%H%M%S")"
export SUBMISSION_ID="${SUBMISSION_ID:-${EXP_NAME}-${now}-$$}"

if [[ "${DRY_RUN:-0}" != 1 && -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    : "${RAY_JOBS_ADDRESS:?Set RAY_JOBS_ADDRESS to the Ray Jobs HTTP endpoint (or set RELAX_ENTRYPOINT_MODE=direct)}"
    exec bash "${RELAX}/scripts/entrypoint/ray-job.sh" "${BASH_SOURCE[0]}" "$@"
fi

# QSA / GDN / HC / PLE speed & memory settings for 8xH800
export QWEN38_PLE_CPU_OFFLOAD="${QWEN38_PLE_CPU_OFFLOAD:-1}"
export RELAX_QWEN38_PLE_STREAMED="${RELAX_QWEN38_PLE_STREAMED:-0}"
export RELAX_QWEN38_FP32_ROUTER="${RELAX_QWEN38_FP32_ROUTER:-1}"
export RELAX_QWEN38_QSA_SPARSE_BLOCKMASK="${RELAX_QWEN38_QSA_SPARSE_BLOCKMASK:-1}"
export RELAX_QWEN38_QSA_LOCAL_QUERY="${RELAX_QWEN38_QSA_LOCAL_QUERY:-1}"
export RELAX_QWEN38_QSA_RECOMPUTE_REPLAY="${RELAX_QWEN38_QSA_RECOMPUTE_REPLAY:-1}"
export RELAX_QWEN38_QSA_FUSED_SELECTOR="${RELAX_QWEN38_QSA_FUSED_SELECTOR:-1}"
export RELAX_QWEN38_QSA_FUSED_ATTENTION="${RELAX_QWEN38_QSA_FUSED_ATTENTION:-triton_v2}"
export RELAX_QWEN38_QSA_SELECTOR_BACKEND="${RELAX_QWEN38_QSA_SELECTOR_BACKEND:-torch}"
export RELAX_QWEN38_QSA_CP="${RELAX_QWEN38_QSA_CP:-0}"
export MCORE_QSA_SPARSE_BACKEND="${MCORE_QSA_SPARSE_BACKEND:-flex}"
export RELAX_QWEN38_FLA_CONV_CACHE_REUSE="${RELAX_QWEN38_FLA_CONV_CACHE_REUSE:-1}"
export RELAX_QWEN38_HC_FUSED_COMBINE="${RELAX_QWEN38_HC_FUSED_COMBINE:-1}"
export RELAX_QWEN38_PLE_FUSED_CONV="${RELAX_QWEN38_PLE_FUSED_CONV:-1}"
export NVTE_FLASH_ATTN_V2="${NVTE_FLASH_ATTN_V2:-1}"
export NVTE_FLASH_ATTN_V3="${NVTE_FLASH_ATTN_V3:-0}"
export NVTE_FLASH_ATTN_V4="${NVTE_FLASH_ATTN_V4:-0}"
export NVTE_USE_CUTLASS_GROUPED_GEMM="${NVTE_USE_CUTLASS_GROUPED_GEMM:-1}"
# HTTP idle keep-alive in seconds; avoids stale-connection races with older routers.
export SGLANG_TIMEOUT_KEEP_ALIVE="${SGLANG_TIMEOUT_KEEP_ALIVE:-60}"
export INDEXER_ROPE_NEOX_STYLE="${INDEXER_ROPE_NEOX_STYLE:-0}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-8}"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${RELAX}:${MEGATRON}${PYTHONPATH:+:${PYTHONPATH}}"

CPU_OFFLOAD="${CPU_OFFLOAD:-0}"
USE_KL="${USE_KL:-0}"
NUM_ROLLOUT="${NUM_ROLLOUT:-50}"
SAVE_INTERVAL="${SAVE_INTERVAL:-50}"

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_DIR}"
    --trust-remote-code
    --megatron-to-hf-mode bridge
    --warm-hf-checkpoint-page-cache
    --load "${SAVE_DIR}/${EXP_NAME}"
    --save "${SAVE_DIR}/${EXP_NAME}"
    --save-interval "${SAVE_INTERVAL}"
    --max-actor-ckpt-to-keep 2
    --save-lora-only
    --update-weight-buffer-size "${UPDATE_WEIGHT_BUFFER_SIZE:-2147483648}"
)
if [[ "${USE_KL}" == 1 ]]; then
    CKPT_ARGS+=(--ref-load "${MODEL_DIR}")
fi

LORA_ARGS=(
    --lora-rank "${LORA_RANK:-32}"
    --lora-alpha "${LORA_ALPHA:-64}"
    --lora-dropout 0.0
    --lora-scope language
    --lora-target-modules linear_qkv linear_proj in_proj out_proj linear_fc1 linear_fc2
    "--lora-${LORA_MODE:-merge}-mode"
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list 'self_attention\.indexer\.' '(^|\.)per_layer_embedding\.'
)

SYSTEM_PROMPT="${SYSTEM_PROMPT:-Solve the problem using the image. Put the final answer in <answer>...</answer>.}"

ROLLOUT_ARGS=(
    --prompt-data "${PROMPT_SET}"
    --input-key prompt
    --label-key label
    --multimodal-keys '{"image":"image"}'
    --system-prompt "${SYSTEM_PROMPT}"
    --apply-chat-template
    --rollout-shuffle
    --rm-type openr1mm
    --num-rollout "${NUM_ROLLOUT}"
    --rollout-batch-size "${ROLLOUT_BATCH_SIZE:-8}"
    --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT:-8}"
    --global-batch-size "${GLOBAL_BATCH_SIZE:-64}"
    --num-steps-per-rollout 1
    --rollout-max-prompt-len "${ROLLOUT_MAX_PROMPT_LEN:-2048}"
    --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN:-2048}"
    --rollout-temperature "${ROLLOUT_TEMPERATURE:-0.8}"
    --rollout-top-p "${ROLLOUT_TOP_P:-0.95}"
    --seed "${SEED:-1234}"
    --balance-data
    --skip-eval-before-train
)

PERF_ARGS=(
    --tensor-model-parallel-size "${TP_SIZE:-1}"
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --expert-model-parallel-size "${EP_SIZE:-8}"
    --expert-tensor-parallel-size 1
    --moe-token-dispatcher-type flex
    --moe-flex-dispatcher-backend "${MOE_FLEX_DISPATCHER_BACKEND:-deepep}"
    --moe-grouped-gemm
    --moe-shared-expert-overlap
    --overlap-grad-reduce
    --overlap-param-gather
    --use-dynamic-batch-size
    --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-6144}"
    --log-probs-max-tokens-per-gpu "${LOG_PROBS_MAX_TOKENS_PER_GPU:-6144}"
    --recompute-loss-function
    --no-rope-fusion
)
if [[ "${TP_SIZE:-1}" -gt 1 ]]; then
    PERF_ARGS+=(--sequence-parallel)
fi
if [[ "${RECOMPUTE_FULL:-0}" == 1 ]]; then
    PERF_ARGS+=(
        --recompute-granularity full
        --recompute-method uniform
        --recompute-num-layers "${RECOMPUTE_NUM_LAYERS:-1}"
    )
else
    PERF_ARGS+=(--recompute-granularity selective)
fi

GRPO_ARGS=(
    --advantage-estimator grpo
    --calculate-per-token-loss
    --kl-coef 0.00
    --entropy-coef 0.00
    --eps-clip 0.2
    --eps-clip-high 0.28
    --use-tis
    --use-rollout-routing-replay
)
if [[ "${USE_KL}" == 1 ]]; then
    GRPO_ARGS+=(
        --use-kl-loss
        --kl-loss-coef "${KL_LOSS_COEF:-0.01}"
        --kl-loss-type low_var_kl
    )
fi

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr "${LR:-1e-5}"
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --clip-grad 1.0
    --use-precision-aware-optimizer
)
if [[ "${CPU_OFFLOAD}" == 1 ]]; then
    OPTIMIZER_ARGS+=(
        --optimizer-cpu-offload
        --overlap-cpu-optimizer-d2h-h2d
    )
fi

# Two TP4/EP4 engines share the eight GPUs with the actor.
ROLLOUT_GPUS_PER_ENGINE="${ROLLOUT_GPUS_PER_ENGINE:-4}"
SGLANG_ARGS=(
    --rollout-num-gpus-per-engine "${ROLLOUT_GPUS_PER_ENGINE}"
    --sglang-ep-size "${SGLANG_EP_SIZE:-${ROLLOUT_GPUS_PER_ENGINE}}"
    --sglang-load-format "${SGLANG_LOAD_FORMAT:-dummy}"
    --sglang-ple-offload-embedding
    --sglang-router-policy round_robin
    --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC:-0.65}"
    --sglang-context-length "${SGLANG_CONTEXT_LENGTH:-8192}"
    --sglang-cuda-graph-backend-decode full
    --sglang-cuda-graph-backend-prefill disabled
    --sglang-cuda-graph-max-bs-decode "${SGLANG_CUDA_GRAPH_MAX_BS_DECODE:-64}"
    --sglang-max-running-requests "${SGLANG_MAX_RUNNING_REQUESTS:-64}"
    --sglang-max-mamba-cache-size "${SGLANG_MAX_MAMBA_CACHE_SIZE:-64}"
)

MISC_ARGS=(
    --bf16
    --attention-backend flash
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --moe-router-load-balancing-type none
    --moe-aux-loss-coeff 0.0
)

TRACKING_ARGS=(--use-metrics-service)
if [[ "${USE_CLEARML:-0}" == 1 ]]; then
    TRACKING_ARGS+=(
        --use-clearml
        --tb-project-name "${PROJECT_NAME}"
        --tb-experiment-name "${EXP_NAME}-${now}"
    )
fi

export RUNTIME_ENV_JSON
RUNTIME_ENV_JSON="$(python3 - <<'PY'
import json
import os

runtime = json.loads(os.environ.get("RUNTIME_ENV_JSON") or "{}")
env = runtime.setdefault("env_vars", {})
for name, value in os.environ.items():
    if name.startswith(
        ("CLEARML_", "RELAX_QWEN38_", "RELAX_GDN_", "RELAX_HC_", "RELAX_MOE_", "RELAX_QSA_", "NVTE_", "SGLANG_")
    ) or name in (
        "PYTHONPATH",
        "MEGATRON",
        "RELAX",
        "PYTHONNOUSERSITE",
        "QWEN38_PLE_CPU_OFFLOAD",
        "MCORE_QSA_SPARSE_BACKEND",
        "INDEXER_ROPE_NEOX_STYLE",
        "CUDA_DEVICE_MAX_CONNECTIONS",
        "TOKENIZERS_PARALLELISM",
        "LD_LIBRARY_PATH",
    ):
        env[name] = value
propagated = [*env.get("RELAX_PROPAGATE_ENV_VARS", "").split(","), *env]
env["RELAX_PROPAGATE_ENV_VARS"] = ",".join(dict.fromkeys(name for name in propagated if name))
print(json.dumps(runtime))
PY
)"

TRAIN_ARGS=(
    --resource '{"actor":[1,8],"rollout":[1,8]}'
    --colocate
    --max-staleness 0
    --actor-num-nodes 1
    --actor-num-gpus-per-node 8
    --num-data-storage-units 1
    --use-health-check
    "${MODEL_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${LORA_ARGS[@]}"
    "${ROLLOUT_ARGS[@]}"
    "${PERF_ARGS[@]}"
    "${GRPO_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    "${SGLANG_ARGS[@]}"
    "${MISC_ARGS[@]}"
    "${TRACKING_ARGS[@]}"
    "$@"
)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    python3 - "${RUNTIME_ENV_JSON}" python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}" <<'PYDRY'
import json
import sys
print(json.dumps({"runtime_env": json.loads(sys.argv[1]), "argv": sys.argv[2:]}, indent=2))
PYDRY
    exit 0
fi

if [[ "${RELAX_ENTRYPOINT_MODE:-}" == "direct" ]]; then
    cd "${RELAX}"
    exec python3 -u -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
fi

RAY_SUBMIT_ADDR="${RAY_JOBS_ADDRESS:-${RAY_DASHBOARD_ADDRESS:-}}"
: "${RAY_SUBMIT_ADDR:?Set RAY_JOBS_ADDRESS or RAY_DASHBOARD_ADDRESS}"

mkdir -p "${SCRIPT_DIR}/log"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_SUBMIT_ADDR}" \
    --submission-id "${SUBMISSION_ID}" \
    --entrypoint-num-cpus 1 \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}" \
    2>&1 | tee "${SCRIPT_DIR}/log/${EXP_NAME}-${now}.log"
