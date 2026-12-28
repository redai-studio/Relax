#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Muse-Glimmer-1.5-30B 8xGPU colocate (sync) GRPO RL script on OpenR1-MM.
# Layout: actor & rollout time-share all 8 GPUs.
#   Actor:   TP=2, PP=2 (26 + 26 layers = 52), DP=2 (num_query_groups=2 => TP<=2).
#   Rollout: 4 x TP=2 SGLang engines across 8 GPUs.
# The Ray cluster is managed externally — do NOT kill ray or start a new cluster.
#
# Usage:
#   MODEL_DIR=/path/to/models DATA_DIR=/path/to/data \
#     bash scripts/training/multimodal/run-muse-glimmer-1.5-30B-8xgpu-openr1mm-colocate.sh

set -ex
set -o pipefail

now=$(date "+%Y-%m-%d-%H:%M:%S")
echo "Start time: $now"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RELAX_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." &>/dev/null && pwd)"
if [[ "${RELAX_ENTRYPOINT_MODE:-}" == local ]]; then
    echo "ERROR: This script assumes an externally managed Ray cluster and cannot run under RELAX_ENTRYPOINT_MODE=local (which kills running Ray/Python processes)." >&2
    exit 1
fi
if [ -z "${RELAX_ENTRYPOINT_MODE:-}" ]; then
    if ! timeout 5 ray status ${RAY_ADDRESS:+--address="${RAY_ADDRESS}"} >/dev/null 2>&1; then
        echo "ERROR: No running Ray cluster detected. Start or connect to an externally managed Ray cluster (optionally set RAY_ADDRESS) or launch via scripts/entrypoint/ray-job.sh." >&2
        exit 1
    fi
    export RELAX_SKIP_CLUSTER_CLEANUP="${RELAX_SKIP_CLUSTER_CLEANUP:-1}"
    exec bash "${RELAX_ROOT}/scripts/entrypoint/ray-job.sh" "${SCRIPT_DIR}/$(basename -- "${BASH_SOURCE[0]}")" "$@"
fi
MODEL_CONFIG_DIR="${MODEL_CONFIG_DIR:-${RELAX_ROOT}/scripts/models}"
source "${MODEL_CONFIG_DIR}/muse-glimmer-1.5-30B.sh"

PROJECT_NAME="${PROJECT_NAME:=Relax/dev/colocate_openr1mm}"
EXP_DIR="${EXP_DIR:-${SCRIPT_DIR}/../../../../exps}"
MODEL_DIR="${MODEL_DIR:?Please set MODEL_DIR to the directory containing Muse-Glimmer-1.5-30B}"
DATA_DIR="${DATA_DIR:-${EXP_DIR}}"
NUM_ROLLOUT="${NUM_ROLLOUT:=100}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:=16}"
N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:=8}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:=$((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT))}"
FREEZE_VISION_MODEL="${FREEZE_VISION_MODEL:=1}"

CKPT_ARGS=(
   --hf-checkpoint "${MODEL_DIR}/Muse-Glimmer-1.5-30B"
   --ref-load "${MODEL_DIR}/Muse-Glimmer-1.5-30B"
   --megatron-to-hf-mode bridge
   --warm-hf-checkpoint-page-cache
   --save "${EXP_DIR}/Muse-Glimmer-1.5-30B_openr1mm_8xgpu/"
   --save-interval "${SAVE_INTERVAL:-50}"
   --max-actor-ckpt-to-keep 1
)

PROMPT_SET="${PROMPT_SET:-${DATA_DIR}/multimodal-open-r1-8k-verified/data/train-00000-of-00001_converted_noextract.parquet}"

SYSTEM_PROMPT="Solve the multimodal reasoning problem carefully. Provide your final concise answer enclosed within <answer> </answer> tags, e.g., <answer>42</answer>."

ROLLOUT_ARGS=(
   --prompt-data "${PROMPT_SET}"
   --input-key prompt
   --label-key label
   --apply-chat-template
   --rollout-shuffle
   --custom-rm-path relax.utils.data.muse_glimmer.muse_openr1mm_reward_func
   --num-rollout "${NUM_ROLLOUT}"
   --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
   --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}"
   --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN:-4096}"
   --rollout-max-prompt-len 2048
   --rollout-max-context-len 8192
   --rollout-temperature 0.8
   --global-batch-size "${GLOBAL_BATCH_SIZE}"
   --multimodal-keys "{\"image\":\"image\"}"
   --system-prompt "${SYSTEM_PROMPT}"
)

PERF_ARGS=(
   --tensor-model-parallel-size 2
   --sequence-parallel
   --pipeline-model-parallel-size 2
   --decoder-first-pipeline-num-layers 26
   --decoder-last-pipeline-num-layers 26
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   --calculate-per-token-loss
   --use-dynamic-batch-size
   --max-tokens-per-gpu 8192
   --no-rope-fusion
)

if [ "${FREEZE_VISION_MODEL}" = "1" ]; then
   PERF_ARGS+=(--freeze-vision-model)
fi

GRPO_ARGS=(
   --advantage-estimator grpo
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --kl-coef 0.00
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28
   --use-tis
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr "${LR:-1e-6}"
   --lr-decay-style constant
   --weight-decay 0.0
   --adam-beta1 0.9
   --adam-beta2 0.98
   --clip-grad 1.0
   --use-distributed-optimizer
   --optimizer-cpu-offload
   --optimizer-offload-fraction 1.0
   --overlap-cpu-optimizer-d2h-h2d
   --use-precision-aware-optimizer
)

WANDB_ARGS=(
   --use-tensorboard
   --use-metrics-service
   --tb-project-name "${PROJECT_NAME}"
   --tb-experiment-name "muse-glimmer-1.5-30b-GRPO-gpu8-colocate-${now}"
)

# Rollout: 4 x TP=2 SGLang engines (30B weights ~30GB/GPU in BF16 at TP=2).
# Temporary SGLang v1.0.0 override; drop --sglang-external-model-package once upstream SGLang ships Muse-Glimmer 1.5.
SGLANG_EXTERNAL_MODEL_PACKAGE="${SGLANG_EXTERNAL_MODEL_PACKAGE:-relax.models.muse_glimmer.sglang}"
SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 2
   --sglang-mem-fraction-static 0.75
   --sglang-context-length 8192
   --sglang-external-model-package "${SGLANG_EXTERNAL_MODEL_PACKAGE}"
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
)

mkdir -p log
ray job submit ${RAY_NO_WAIT:+--no-wait} --address="${RAY_API_SERVER_ADDRESS:-http://127.0.0.1:8265}" \
     --runtime-env-json="${RUNTIME_ENV_JSON}" \
     -- python3 -m relax.entrypoints.train \
     --resource "{\"actor\": [1, 8], \"rollout\": [1, 8]}" \
     --max-staleness 0 \
     --num-data-storage-units 1 \
     --colocate \
     --use-shard-p2p-weight-sync \
     --use-health-check \
     --balance-data \
     "${MODEL_ARGS[@]}" \
     "${CKPT_ARGS[@]}" \
     "${ROLLOUT_ARGS[@]}" \
     "${OPTIMIZER_ARGS[@]}" \
     "${GRPO_ARGS[@]}" \
     "${WANDB_ARGS[@]}" \
     "${PERF_ARGS[@]}" \
     "${SGLANG_ARGS[@]}" \
     "${MISC_ARGS[@]}" "$@" 2>&1 | tee "log/muse-glimmer-1.5-30b-GRPO-gpu8-colocate-${now}.log"
