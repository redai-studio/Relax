#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Qwen3-30B-A3B baseline Agentic observation A/B on 16 GPUs.
# Set OTEL_SMOKE_AGENTIC=1 for the local two-turn agent.
# Set SGLANG_TRACE_ENDPOINT to an OTLP/gRPC receiver to collect backend spans.
#
# Usage:
#   bash scripts/training/text/run-qwen3-30B-A3B-16xgpu-agentic-obs-ab.sh

set -e
set -o pipefail

now=$(date "+%Y-%m-%d-%H:%M:%S")
echo "当前时间: $now"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
# Auto-source local environment when not launched via an external entrypoint
: "${RELAX_ENTRYPOINT_MODE:?Launch through scripts/entrypoint/ray-job.sh}"
: "${AGENT_SCRIPTS_DIR:?Set the shared verification agent directory}"
source "${MODEL_CONFIG_DIR}/qwen3-30B-A3B.sh"

PROJECT_NAME="${PROJECT_NAME:-Relax/rl/dapo-math}"
EXP_NAME="${EXP_NAME:-qwen3-30b-a3b-dapo-16xgpu-agentic-obs-ab}"
: "${MODEL_DIR:?Set MODEL_DIR to the model root}"
: "${DATA_DIR:?Set DATA_DIR to the dataset root}"
: "${SAVE_DIR:?Set SAVE_DIR to the experiment output directory}"
NUM_ROLLOUT="${NUM_ROLLOUT:-8}"
export RAY_NO_WAIT="${RAY_NO_WAIT-}"

# Preserve the network interface selected by the experiment environment.
# Send framework, native Megatron, agent and inference telemetry to the run-specific outputs.
RUNTIME_ENV_JSON=$(python3 - <<'INNER_PY'
import json, os
runtime = json.loads(os.environ.get("RUNTIME_ENV_JSON", "{}"))
runtime.pop("py_executable", None)
runtime.setdefault("env_vars", {})["RELAX_OTEL_DIR"] = os.environ["RELAX_OTEL_DIR"]
runtime.setdefault("env_vars", {})["TENSORBOARD_DIR"] = os.path.join(os.environ["SAVE_DIR"], "tensorboard")
e = runtime["env_vars"]
e["PYTHONPATH"] = os.environ["AGENT_SCRIPTS_DIR"] + os.pathsep + e["PYTHONPATH"]
e["RELAX_OTEL_ENABLED"] = os.environ.get("RELAX_OTEL_ENABLED", "1")
native_keys = (
    "MEGATRON_OTEL_ENABLED", "MEGATRON_OTEL_SPAN_GROUPS", "MEGATRON_OTEL_EXPORTER",
    "MEGATRON_OTEL_EXPORT_STRATEGY", "MEGATRON_OTEL_METRICS_ENABLED", "MEGATRON_OTEL_LOGS_ENABLED",
    "NEMO_LENS_RUN_ID", "OTEL_SDK_DISABLED", "RELAX_OTEL_RUN_ID",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL",
    "OTEL_BSP_SCHEDULE_DELAY", "OTEL_BSP_MAX_QUEUE_SIZE", "OTEL_BSP_MAX_EXPORT_BATCH_SIZE", "NCCL_NVLS_ENABLE",
    "SGLANG_TRACE_LEVEL", "SGLANG_OTLP_EXPORTER_MAX_EXPORT_BATCH_SIZE",
    "SGLANG_OTLP_EXPORTER_SCHEDULE_DELAY_MILLIS", "RELAX_MATRIX_AGENT_OTEL_ENABLED",
)
for k in native_keys:
    if k in os.environ:
        e[k] = os.environ[k]
for k in ("GLOO_SOCKET_IFNAME","NCCL_SOCKET_IFNAME"):
    if os.environ.get(k):
        e[k] = os.environ[k]
e["RELAX_PROPAGATE_ENV_VARS"] = ",".join(filter(None,(e.get("RELAX_PROPAGATE_ENV_VARS",""),"GLOO_SOCKET_IFNAME,NCCL_SOCKET_IFNAME", *native_keys)))
print(json.dumps(runtime))
INNER_PY
)
export RUNTIME_ENV_JSON

CKPT_ARGS=(
   --hf-checkpoint "${MODEL_DIR}/Qwen3-30B-A3B"
   --ref-load "${MODEL_DIR}/Qwen3-30B-A3B"
   --megatron-to-hf-mode bridge

   # Start from HF model weights; training checkpoint save/resume is disabled.
)

PROMPT_SET="${DATA_DIR}/dapo-math-17k/dapo-math-17k.jsonl"

OBSERVATION_ARGS=()
if [[ -n "${AGENTIC_OBS_DIR:-}" ]]; then
   OBSERVATION_ARGS+=(--dump-agentic-obs "${AGENTIC_OBS_DIR}")
fi

ROLLOUT_ARGS=(
   --prompt-data "${PROMPT_SET}"
   --input-key prompt
   --label-key label
   --apply-chat-template
   --dynamic-sampling-filter-path coverage_filter.valid_training_group
   --rollout-shuffle
   --rollout-result-dir ""
   --rm-type dapo
   --reward-key score
   --num-rollout ${NUM_ROLLOUT}
   --rollout-batch-size "${ROLLOUT_BATCH_SIZE:-4}"
   --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT:-2}"
   --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN:-1024}"
   --rollout-temperature 1.0
   --global-batch-size "${GLOBAL_BATCH_SIZE:-8}"
   --balance-data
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

   # Match the reference recipe's all-to-all dispatcher.
   --moe-token-dispatcher-type alltoall
   --moe-router-dtype fp32
)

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
   --selective-offload
   --no-rope-fusion

   # NOTE(wuhuan): to avoid algorithm performance degradation
   --moe-router-load-balancing-type "none"
   --moe-aux-loss-coeff 0.0
)

SGLANG_ARGS=(
   --sglang-config "${OBS_AB_SGLANG_CONFIG:?Set the verification engine config}"
   --rollout-engine-init-timeout 900
   --sglang-enable-fp32-lm-head
   --rollout-num-gpus-per-engine 8
   --sglang-mem-fraction-static 0.6
   --sglang-disable-custom-all-reduce
   --sglang-cuda-graph-backend-decode disabled
   --sglang-cuda-graph-backend-prefill disabled
   --sglang-expert-parallel-size 8
   --sglang-random-seed 1234
)

if [[ -n "${SGLANG_TRACE_ENDPOINT:-}" ]]; then
   SGLANG_ARGS+=(
      --sglang-enable-trace
      --sglang-otlp-traces-endpoint "${SGLANG_TRACE_ENDPOINT}"
   )
   # Multi-turn decoding can outpace the SDK's small default export queue.
   RUNTIME_ENV_JSON=$(python3 - <<'INNER_PY'
import json, os
runtime = json.loads(os.environ.get("RUNTIME_ENV_JSON", "{}"))
env = runtime.setdefault("env_vars", {})
trace_defaults = {
    "SGLANG_TRACE_LEVEL": "2",
    "OTEL_BSP_MAX_QUEUE_SIZE": "65536",
    "SGLANG_OTLP_EXPORTER_MAX_EXPORT_BATCH_SIZE": "512",
    "SGLANG_OTLP_EXPORTER_SCHEDULE_DELAY_MILLIS": "500",
}
for name, default in trace_defaults.items():
    env.setdefault(name, os.environ.get(name, default))
propagate = env.get("RELAX_PROPAGATE_ENV_VARS", os.environ.get("RELAX_PROPAGATE_ENV_VARS", ""))
env["RELAX_PROPAGATE_ENV_VARS"] = ",".join(filter(None, [propagate, *trace_defaults]))
print(json.dumps(runtime))
INNER_PY
)
   export RUNTIME_ENV_JSON
fi

if [[ "${OTEL_SMOKE_AGENTIC:-1}" == 1 ]]; then
   OTEL_SMOKE_ROOT="${AGENT_SCRIPTS_DIR}"
   ROLLOUT_ARGS+=(
      --use-agentic-rollout
      --agent-command "python3 ${OTEL_SMOKE_ROOT}/coverage_agent.py"
      --agent-cwd "${OTEL_SMOKE_ROOT}"
      --agent-timeout 600
      --agentic-concurrency 4
      --agentic-reasoning-parser qwen3
   )
fi

WANDB_ARGS=(
   --use-metrics-service
   --tb-project-name "${PROJECT_NAME}"
   --tb-experiment-name "${EXP_NAME}-${now}"
)

MISC_ARGS=(
   --custom-megatron-init-path relax.backends.megatron.telemetry.initialize
   # default dropout in megatron is 0.1
   --seed 1234
   --attention-dropout 0.0
   --hidden-dropout 0.0
   # should be good for model performance
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   # need to comment this when using model with MLA
   --attention-backend flash
   --tq-rdma-mode off
)

mkdir -p "${SAVE_DIR}/log"
ray job submit --submission-id "${OBS_AB_JOB_ID}" ${RAY_NO_WAIT:+--no-wait} \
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
   "${OBSERVATION_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${GRPO_ARGS[@]}" \
   "${WANDB_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${SGLANG_ARGS[@]}" \
   "${MISC_ARGS[@]}"  2>&1 | tee "${SAVE_DIR}/log/${EXP_NAME}-${now}.log"
