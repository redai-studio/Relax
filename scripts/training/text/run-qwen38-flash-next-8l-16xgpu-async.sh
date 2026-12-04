#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Qwen3.8-Flash-Next-8L DAPO Math GRPO, fully async, two 8xH20 (140GB) nodes.
# Dedicated GPUs: actor 8 + rollout 4 + reference 2 + actor_fwd 2 = 16.
# MODEL_DIR is the actual eight-layer HF checkpoint, including the complete PLE
# tables, not a parent directory. All three roots must be visible on both nodes.
#
# Usage (export MODEL_DIR, DATA_DIR, SAVE_DIR and the existing RAY_ADDRESS):
#   bash scripts/entrypoint/ray-job.sh scripts/training/text/run-qwen38-flash-next-8l-16xgpu-async.sh
# Defaults: three rollout partitions, two optimizer updates each, no evaluation
# or dynamic reward filtering. Keep lengths and batches fixed for sync A/B.
# QWEN38_SKIP_FROZEN_PLE_SYNC=0 disables omission; 1 enables it after the first
# complete synchronization (rollout starts with dummy weights in both cases).
# Use distinct EXP_NAME/SAVE_DIR for independent A/B runs. Keep them unchanged
# to resume; each launch creates a separate ClearML task and local log.
# Ray submission blocks by default; RAY_NO_WAIT=1 explicitly opts out.

set -eo pipefail
export RAY_NO_WAIT="${RAY_NO_WAIT-}"

: "${MODEL_DIR:?Set MODEL_DIR to the complete Qwen3.8-Flash-Next-8L HF checkpoint}"
: "${DATA_DIR:?Set DATA_DIR to the DAPO Math dataset root}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
QWEN38_SKIP_FROZEN_PLE_SYNC="${QWEN38_SKIP_FROZEN_PLE_SYNC:-1}"
case "${QWEN38_SKIP_FROZEN_PLE_SYNC}" in
    0|1) ;;
    *)
        echo "QWEN38_SKIP_FROZEN_PLE_SYNC must be 0 or 1." >&2
        exit 1
        ;;
esac

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RELAX_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
export RELAX="${RELAX_ROOT}"
if [ -z "${RELAX_ENTRYPOINT_MODE:-}" ]; then
    source "${RELAX_ROOT}/scripts/entrypoint/ray-job.sh"
fi
source "${RELAX_ROOT}/scripts/models/qwen38-flash-next.sh"
MODEL_ARGS+=(--num-layers 8)

# Hopper kernels from the eight-layer H20 SFT recipe. The table remains frozen
# on the host in every Megatron role; streamed PLE is a different execution mode.
export NVTE_USE_CUTLASS_GROUPED_GEMM=0
export MCORE_QSA_SPARSE_BACKEND=flex
export RELAX_QWEN38_QSA_FUSED_ATTENTION=triton_v2
export RELAX_QWEN38_QSA_COMMUNITY_BACKEND=""
export RELAX_QWEN38_PLE_STREAMED=0
export QWEN38_PLE_CPU_OFFLOAD=1
export RELAX_QWEN38_RETAIN_QSA_ATTENTION=0
export RELAX_QWEN38_FP32_ROUTER=1
export SGLANG_VLM_CACHE_SIZE_MB=0
export SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0

PROJECT_NAME="${PROJECT_NAME:-Relax/rl/dapo-math}"
EXP_NAME="${EXP_NAME:-qwen38-flash-next-8l-dapo-grpo-16xgpu-h20-async-ple-skip${QWEN38_SKIP_FROZEN_PLE_SYNC}}"
NUM_ROLLOUT="${NUM_ROLLOUT:-3}"
SAVE_INTERVAL="${SAVE_INTERVAL:-3}"
now=$(date "+%Y%m%d-%H%M%S")

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_DIR}"
    --ref-load "${MODEL_DIR}"
    --megatron-to-hf-mode bridge
    --load "${SAVE_DIR}/${EXP_NAME}"
    --save "${SAVE_DIR}/${EXP_NAME}"
    --save-interval "${SAVE_INTERVAL}"
    --max-actor-ckpt-to-keep 2
)

ROLLOUT_ARGS=(
    --prompt-data "${DATA_DIR}/dapo-math-17k/dapo-math-17k.jsonl"
    --input-key prompt
    --label-key label
    --apply-chat-template
    --apply-chat-template-kwargs '{"enable_thinking":true}'
    --rollout-shuffle
    --rm-type dapo
    --reward-key score
    --num-rollout "${NUM_ROLLOUT}"
    # 16 trajectories / 8 per optimizer update = two updates per partition.
    # Equality would auto-enable true-on-policy mode and skip actor_fwd.
    --rollout-batch-size 4
    --n-samples-per-prompt 4
    --global-batch-size 8
    --rollout-max-prompt-len 1024
    --rollout-max-response-len 512
    --rollout-max-context-len 1536
    --rollout-temperature 1.0
    --skip-eval-before-train
)

PERF_ARGS=(
    # Raw-consumer bootstrap gathers the complete 102.4GB PLE table. TP8
    # limits local staging to 12.8GB; TP4 exceeded H20 capacity in bootstrap.
    --tensor-model-parallel-size 8
    --sequence-parallel
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --moe-flex-dispatcher-backend deepep
    --moe-token-dispatcher-type flex
    --moe-grouped-gemm
    --micro-batch-size 1
    --log-probs-max-tokens-per-gpu 2048
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list 'self_attention\.indexer\.' '(^|\.)per_layer_embedding\.'
    --no-rope-fusion
)
if [ "${QWEN38_SKIP_FROZEN_PLE_SYNC}" = 1 ]; then
    PERF_ARGS+=(--qwen38-skip-frozen-ple-sync)
fi

GRPO_ARGS=(
    --advantage-estimator grpo
    --calculate-per-token-loss
    --use-kl-loss
    --kl-loss-coef 0.0
    --kl-loss-type low_var_kl
    --eps-clip 0.2
    --eps-clip-high 0.28
    # Keep observable gradients when the cut model produces equal-reward groups.
    --entropy-coef 0.001
    --get-mismatch-metrics
    --custom-tis-function-path relax.backends.megatron.loss.vanilla_tis_function
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-6
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --clip-grad 1.0
    --optimizer-cpu-offload
    --overlap-cpu-optimizer-d2h-h2d
    --use-precision-aware-optimizer
)

SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 4
    --sglang-ep-size 4
    --sglang-load-format dummy
    --sglang-dtype bfloat16
    --sglang-moe-runner-backend triton
    --sglang-router-policy round_robin
    --sglang-mem-fraction-static 0.7
    --sglang-context-length 1536
    --sglang-max-total-tokens 16384
    --sglang-max-running-requests 8
    --sglang-max-mamba-cache-size 16
)

MISC_ARGS=(
    --seed 1234
    --bf16
    --attention-backend flash
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --moe-router-load-balancing-type none
    --moe-aux-loss-coeff 0.0
    --use-health-check
)

TRACKING_ARGS=(
    --use-clearml
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${EXP_NAME}-${now}"
)

# Explicit worker propagation includes the nested Megatron actors and rollout
# engines; exporting only in the Ray submission shell is insufficient.
export RUNTIME_ENV_JSON
RUNTIME_ENV_JSON=$(python3 - <<'PY'
import json
import os

runtime = json.loads(os.environ.get("RUNTIME_ENV_JSON") or "{}")
env = runtime.setdefault("env_vars", {})
for name, value in os.environ.items():
    if name.startswith("RELAX_QWEN38_") or name in (
        "CLEARML_LOG_ENVIRONMENT",
        "PYTHONPATH", "MEGATRON", "RELAX", "PYTHONNOUSERSITE",
        "QWEN38_PLE_CPU_OFFLOAD", "MCORE_QSA_SPARSE_BACKEND",
        "NVTE_USE_CUTLASS_GROUPED_GEMM", "SGLANG_VLM_CACHE_SIZE_MB",
        "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM",
    ):
        env[name] = value
propagated = [*env.get("RELAX_PROPAGATE_ENV_VARS", "").split(","), *env]
env["RELAX_PROPAGATE_ENV_VARS"] = ",".join(dict.fromkeys(name for name in propagated if name))
print(json.dumps(runtime))
PY
)

mkdir -p "${SCRIPT_DIR}/log"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_DASHBOARD_ADDRESS:-http://127.0.0.1:8265}" \
    --entrypoint-num-cpus 1 \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train \
    --resource '{"actor":[1,8],"rollout":[1,4],"reference":[1,2],"actor_fwd":[1,2],"advantages":[1,0]}' \
    --fully-async \
    --actor-num-nodes 1 \
    --actor-num-gpus-per-node 8 \
    --max-staleness 2 \
    --num-data-storage-units 1 \
    --num-iters-per-train-update 2 \
    --ref-actor-config '{"tensor_model_parallel_size":2,"pipeline_model_parallel_size":1,"context_parallel_size":1,"expert_model_parallel_size":2,"expert_tensor_parallel_size":1,"moe_token_dispatcher_type":"alltoall","sequence_parallel":false,"only_load_weight":true}' \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${ROLLOUT_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${GRPO_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${SGLANG_ARGS[@]}" \
    "${MISC_ARGS[@]}" \
    "${TRACKING_ARGS[@]}" \
    "$@" \
    2>&1 | tee "${SCRIPT_DIR}/log/${EXP_NAME}-${now}.log"
