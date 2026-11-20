#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Trial 2302518 training configuration, reconstructed from Relax commit 9cd70b8.
# Submit to an existing 16-GPU Ray cluster; adjust paths/interfaces for the target.
#
# Usage:
#   bash scripts/entrypoint/ray-job.sh scripts/training/text/run-qwen35-35B-A3B-16xgpu-trial2302518.sh

set -e
set -o pipefail

now=$(date "+%Y-%m-%d-%H:%M:%S")
echo "当前时间: $now"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
# This recipe requires the existing-cluster entrypoint.
if [ "${RELAX_ENTRYPOINT_MODE:-}" != "ray-job" ]; then
    echo "Run this script through scripts/entrypoint/ray-job.sh" >&2
    exit 1
fi
: "${RAY_DASHBOARD_ADDRESS:?Set the existing Ray Jobs HTTP URL}"
: "${DATA_DIR:?Set DATA_DIR to the dataset root}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
: "${GLOO_SOCKET_IFNAME:?Set the target cluster Gloo interface (original Trial: eth0)}"
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
source "${MODEL_CONFIG_DIR}/qwen35-35B-A3B.sh"

PROJECT_NAME="${PROJECT_NAME:-Relax/CE/run-qwen35-35B-A3B-16xgpu}"
EXP_NAME="${EXP_NAME:-run-qwen35-35B-A3B-16xgpu-trial2302518-replay}"
HF_CHECKPOINT="${HF_CHECKPOINT:-${MODEL_DIR:?Set MODEL_DIR or HF_CHECKPOINT}/Qwen3.5-35B-A3B/}"
NUM_ROLLOUT="${NUM_ROLLOUT:-100}"

CKPT_ARGS=(
   --hf-checkpoint "${HF_CHECKPOINT}"
   --ref-load "${HF_CHECKPOINT}"
   --megatron-to-hf-mode bridge
   --warm-hf-checkpoint-page-cache
   --load "${SAVE_DIR}/${EXP_NAME}"
   --save "${SAVE_DIR}/${EXP_NAME}"
   --save-interval 1000
   --max-actor-ckpt-to-keep 1
)

PROMPT_SET="${DATA_DIR}/dapo-math-17k/dapo-math-17k.jsonl"

ROLLOUT_ARGS=(
   --prompt-data "${PROMPT_SET}"
   --input-key prompt
   --label-key label
   --apply-chat-template
   --rollout-shuffle
   --rm-type dapo
   --reward-key score
   --num-rollout ${NUM_ROLLOUT}
   --rollout-batch-size 16
   --n-samples-per-prompt 8
   --rollout-max-response-len 8192
   --rollout-temperature 1
   --global-batch-size 128
   --use-fault-tolerance
   --balance-data
)

EVAL_ARGS=(
   --log-passrate
   --skip-eval-before-train
   --eval-interval 20
   --eval-prompt-data aime "${DATA_DIR}/aime-2024/aime-2024.jsonl"
   --n-samples-per-eval-prompt 8
   --eval-max-response-len 8192
   --eval-top-p 0.7
)

PERF_ARGS=(
   --tensor-model-parallel-size 4
   --sequence-parallel
   --pipeline-model-parallel-size 2
   --context-parallel-size 1
   --expert-model-parallel-size 8
   --expert-tensor-parallel-size 1

   # --recompute-granularity full
   # --recompute-method uniform
   # --recompute-num-layers 1

   --use-dynamic-batch-size
   --max-tokens-per-gpu 20480
   --log-probs-max-tokens-per-gpu 40960

   --moe-flex-dispatcher-backend deepep
   --moe-token-dispatcher-type flex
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

   # NOTE(wuhuan): to avoid algorithm performance degradation
   --no-rope-fusion
   --moe-router-load-balancing-type "none"
   --moe-aux-loss-coeff 0.0
)

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 8
   --sglang-mem-fraction-static 0.7
   # --sglang-cuda-graph-bs 1 2 4 8 $(seq 16 8 256)
)

WANDB_ARGS=(
   --use-clearml
   --use-metrics-service
   --tb-project-name "${PROJECT_NAME}"
   --tb-experiment-name "${EXP_NAME}-${now}"
)

MISC_ARGS=(
   # default dropout in megatron is 0.1
   --attention-dropout 0.0
   --hidden-dropout 0.0
   # should be good for model performance
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   # need to comment this when using model with MLA
   --attention-backend flash
)

# Preserve the Trial's NVLS setting and propagate Gloo to the driver and actors.
# ray-job.sh otherwise derives NCCL_NVLS_ENABLE from the submitter's NVLink topology.
RUNTIME_ENV_JSON="$(python3 - <<'PYENV'
import json
import os

env = json.loads(os.environ["RUNTIME_ENV_JSON"])
values = env.setdefault("env_vars", {})
values["NCCL_NVLS_ENABLE"] = "0"
values["GLOO_SOCKET_IFNAME"] = os.environ["GLOO_SOCKET_IFNAME"]
forward = os.environ.get("RELAX_PROPAGATE_ENV_VARS", "").split(",")
values["RELAX_PROPAGATE_ENV_VARS"] = ",".join(dict.fromkeys(
    [name.strip() for name in forward if name.strip()] + ["GLOO_SOCKET_IFNAME", "NCCL_NVLS_ENABLE"]
))
# Reuse explicitly configured credentials without embedding or logging their values.
for key in (
    "CLEARML_API_HOST", "CLEARML_WEB_HOST", "CLEARML_FILES_HOST",
    "CLEARML_API_ACCESS_KEY", "CLEARML_API_SECRET_KEY",
    "TIDAL_CACHE_RESOLVE_ENDPOINT", "TIDAL_CACHE_ACCESS_KEY", "TIDAL_CACHE_SECRET_KEY",
):
    if key in os.environ:
        values[key] = os.environ[key]
print(json.dumps(env))
PYENV
)"
export RUNTIME_ENV_JSON

mkdir -p "${SCRIPT_DIR}/log"
ray job submit ${RAY_NO_WAIT:+--no-wait} --address="${RAY_DASHBOARD_ADDRESS}" \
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
   "${MISC_ARGS[@]}"  2>&1 | tee "${SCRIPT_DIR}/log/${EXP_NAME}-${now}.log"
