#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Qwen3-30B-A3B Short OTel performance comparison on 16 GPUs.
# Checkpoint, evaluation and trajectory export are disabled for this benchmark.
# RELAX_OTEL_ENABLED, MEGATRON_OTEL_ENABLED and SGLANG_TRACE_ENDPOINT select collection.
#
# Usage:
#   bash scripts/training/text/run-qwen3-30B-A3B-16xgpu-otel-benchmark.sh

set -e
set -o pipefail

now=$(date "+%Y-%m-%d-%H:%M:%S")
echo "当前时间: $now"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
# Auto-source local environment when not launched via an external entrypoint
if [ -z "${RELAX_ENTRYPOINT_MODE:-}" ]; then
    source "${SCRIPT_DIR}/../../entrypoint/local.sh"
fi
source "${MODEL_CONFIG_DIR}/qwen3-30B-A3B.sh"

PROJECT_NAME="${PROJECT_NAME:-Relax/rl/dapo-math}"
EXP_NAME="${EXP_NAME:-qwen3-30b-a3b-dapo-16xgpu-otel-smoke}"
: "${MODEL_DIR:?Set MODEL_DIR to the model root}"
: "${DATA_DIR:?Set DATA_DIR to the dataset root}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
NUM_ROLLOUT="${NUM_ROLLOUT:-5}"
export RAY_NO_WAIT="${RAY_NO_WAIT-}"

# Preserve explicitly selected tracing settings and an isolated SDK interpreter.
RUNTIME_ENV_JSON=$(python3 - <<'INNER_PY'
import json, os
runtime = json.loads(os.environ.get("RUNTIME_ENV_JSON", "{}"))
env = runtime.setdefault("env_vars", {})
names = (
    "GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME", "NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME",
    "RELAX_OTEL_ENABLED", "RELAX_OTEL_DIR", "CLEARML_OFFLINE_MODE", "OTEL_SDK_DISABLED",
    "MEGATRON_OTEL_ENABLED", "MEGATRON_OTEL_EXPORTER", "MEGATRON_OTEL_SPAN_GROUPS",
    "MEGATRON_OTEL_EXPORT_STRATEGY", "MEGATRON_OTEL_METRICS_ENABLED", "MEGATRON_OTEL_LOGS_ENABLED",
    "NEMO_LENS_RUN_ID", "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_PROTOCOL", "OTEL_SERVICE_NAME", "SGLANG_TRACE_LEVEL",
    "OTEL_BSP_MAX_QUEUE_SIZE", "SGLANG_OTLP_EXPORTER_MAX_EXPORT_BATCH_SIZE",
)
for name in names:
    if name in os.environ:
        env[name] = os.environ[name]
if os.environ.get("RELAX_TEST_PYTHON"):
    runtime["py_executable"] = os.environ["RELAX_TEST_PYTHON"]
env.setdefault("MEGATRON_OTEL_ENABLED", "0")
env["NCCL_NVLS_ENABLE"] = "0"
env["RELAX_PROPAGATE_ENV_VARS"] = ",".join([*names, "MEGATRON_OTEL_ENABLED", "NCCL_NVLS_ENABLE"])
print(json.dumps(runtime))
INNER_PY
)
export RUNTIME_ENV_JSON
export RELAX_PROPAGATE_ENV_VARS="${RELAX_PROPAGATE_ENV_VARS:+${RELAX_PROPAGATE_ENV_VARS},}GLOO_SOCKET_IFNAME"

CKPT_ARGS=(
   --hf-checkpoint "${MODEL_DIR}/Qwen3-30B-A3B"
   --ref-load "${MODEL_DIR}/Qwen3-30B-A3B"
   --megatron-to-hf-mode bridge

   --load "${SAVE_DIR}/${EXP_NAME}"
)

PROMPT_SET="${DATA_DIR}/dapo-math-17k/dapo-math-17k.jsonl"

ROLLOUT_ARGS=(
   --prompt-data "${PROMPT_SET}"
   --input-key prompt
   --label-key label
   --apply-chat-template
   --rollout-shuffle
   --rollout-result-dir ""
   --rm-type dapo
   --reward-key score
   --num-rollout ${NUM_ROLLOUT}
   --rollout-batch-size "${ROLLOUT_BATCH_SIZE:-16}"
   --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT:-8}"
   --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN:-8192}"
   --rollout-temperature 1.0
   --global-batch-size "${GLOBAL_BATCH_SIZE:-128}"
   --balance-data
)

EVAL_ARGS=(
   --log-passrate
   --skip-eval-before-train
)

PERF_ARGS=(
   --tensor-model-parallel-size 2
   --sequence-parallel
   --pipeline-model-parallel-size 4
   --context-parallel-size 1
   --expert-model-parallel-size 4
   --expert-tensor-parallel-size 1

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   # --micro-batch-size 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu 20480

   # use deepep for megatron
   --moe-flex-dispatcher-backend deepep
   --moe-token-dispatcher-type flex
   --moe-router-dtype fp32
)

if [[ "${OTEL_SMOKE_SELECTIVE_OFFLOAD:-0}" == 1 ]]; then
   PERF_ARGS+=(--selective-offload)
fi

GRPO_ARGS=(
   --advantage-estimator grpo
   --use-kl-loss
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28
   --use-tis
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98

   --optimizer-cpu-offload
   --overlap-cpu-optimizer-d2h-h2d
   --use-precision-aware-optimizer

   # NOTE(wuhuan): to avoid algorithm performance degradation
   --moe-router-load-balancing-type "none"
   --moe-aux-loss-coeff 0.0
)

SGLANG_ARGS=(
   --sglang-config "${BENCHMARK_SGLANG_CONFIG:?Set BENCHMARK_SGLANG_CONFIG}"
   --rollout-engine-init-timeout 900
   --rollout-num-gpus-per-engine 8
   --sglang-mem-fraction-static 0.6
   --sglang-cuda-graph-bs 1 2 4 8 $(seq 16 8 256)
   --sglang-expert-parallel-size 8
   --sglang-random-seed 1234
)

if [[ "${OTEL_SMOKE_DISABLE_CUDA_GRAPH:-0}" == 1 ]]; then
   SGLANG_ARGS+=(
      --sglang-cuda-graph-backend-decode disabled
      --sglang-cuda-graph-backend-prefill disabled
   )
fi


if [[ -n "${SGLANG_TRACE_ENDPOINT:-}" ]]; then
   SGLANG_ARGS+=(--sglang-enable-trace --sglang-otlp-traces-endpoint "${SGLANG_TRACE_ENDPOINT}")
fi

NATIVE_TRACE_ARGS=()
if [[ "${MEGATRON_OTEL_ENABLED:-0}" == 1 ]]; then
   NATIVE_TRACE_ARGS+=(--custom-megatron-init-path relax.backends.megatron.telemetry.initialize)
fi

WANDB_ARGS=(
   --use-clearml
   --use-metrics-service
   --tb-project-name "${PROJECT_NAME}"
   --tb-experiment-name "${EXP_NAME}-${now}"
)

MISC_ARGS=(
   # default dropout in megatron is 0.1
   --seed 1234
   --attention-dropout 0.0
   --hidden-dropout 0.0
   # should be good for model performance
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   # need to comment this when using model with MLA
   --attention-backend flash
)

mkdir -p "${SCRIPT_DIR}/log"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
   --submission-id="${BENCHMARK_JOB_ID:?Set BENCHMARK_JOB_ID}" \
   --address="http://${HOST_IP}:8265" \
   ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 -m relax.entrypoints.train \
   --resource '{"actor": [1, 16], "rollout": [1, 16]}' \
   --colocate \
   --max-staleness 0 \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${ROLLOUT_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${GRPO_ARGS[@]}" \
   "${WANDB_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${EVAL_ARGS[@]}" \
   "${SGLANG_ARGS[@]}" \
   "${MISC_ARGS[@]}" \
   "${NATIVE_TRACE_ARGS[@]}"  2>&1 | tee "${SCRIPT_DIR}/log/${EXP_NAME}-${now}.log"
