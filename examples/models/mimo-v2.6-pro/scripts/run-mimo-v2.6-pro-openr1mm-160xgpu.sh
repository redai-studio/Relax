#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# BF16 GRPO on 20 x 8 GPUs. Train the full language model with the vision tower and projection frozen.
# Usage: bash run-mimo-v2.6-pro-openr1mm-160xgpu.sh BF16_CHECKPOINT TRAIN_PARQUET OUTPUT_DIR [train args...]
# Optionally set ROLLOUT_MODEL_DIR to the same checkpoint on each SGLang host's local NVMe.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON=${PYTHON:-python3}
HF_CHECKPOINT=${1:?provide the BF16 checkpoint directory}
PROMPT_DATA=${2:?provide the OpenR1MM training parquet}
SAVE_DIR=${3:?provide the output directory}
shift 3
EXP_NAME=${EXP_NAME:-mimo-pro-openr1mm-160gpu}
SAVE_INTERVAL=${SAVE_INTERVAL:-50}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-32}
N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-8}
now=$(date +%Y%m%d-%H%M%S)

source "${MODEL_CONFIG_DIR:-$SCRIPT_DIR/../../../../scripts/models}/mimo-v2.6-pro.sh"
if [[ "$layers" != 70 ]]; then
    echo "Expected 70 decoder layers in $HF_CHECKPOINT/config.json, found $layers" >&2
    exit 1
fi

RESOURCE_ARGS=(
    --resource '{"actor":[1,160],"rollout":[1,160]}'
    --num-gpus-per-node 8
    --num-data-storage-units 4
    --colocate
    --max-staleness 0
    --use-health-check
    --update-weight-buffer-size 536870912
    --use-shard-p2p-weight-sync
)

CKPT_ARGS=(
    --disable-s3-model-download
    --hf-checkpoint "$HF_CHECKPOINT"
    --sglang-hf-checkpoint "${ROLLOUT_MODEL_DIR:-$HF_CHECKPOINT}"
    --megatron-to-hf-mode bridge
)
if [[ "$SAVE_INTERVAL" -gt 0 ]]; then
    CKPT_ARGS+=(
        --load "$SAVE_DIR/$EXP_NAME/checkpoints"
        --save "$SAVE_DIR/$EXP_NAME/checkpoints"
        --save-interval "$SAVE_INTERVAL"
        --max-actor-ckpt-to-keep 2
    )
fi

ACTOR_ARGS=(
    --bf16
    --lora-rank 0
    --freeze-vision-model
    --freeze-vision-projection
    --tensor-model-parallel-size 8
    --pipeline-model-parallel-size 5
    --pipeline-model-parallel-layout 'Et*14|t*14|t*14|t*14|t*14L'
    --expert-model-parallel-size 32
    --expert-tensor-parallel-size 1
    --context-parallel-size 1
    --sequence-parallel
    --attention-backend fused
    --attention-softmax-in-fp32
    --moe-token-dispatcher-type alltoall
    --moe-permute-fusion
    --use-dynamic-batch-size
    --qkv-format thd
    --seq-length 4096
    --max-tokens-per-gpu 4096
    --log-probs-max-tokens-per-gpu 4096
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-6
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --clip-grad 1.0
    --accumulate-allreduce-grads-in-fp32
    --optimizer-cpu-offload
    --optimizer-offload-fraction 1.0
    --use-precision-aware-optimizer
    --overlap-cpu-optimizer-d2h-h2d
)

# Four TP8 x PP5 engines share all 160 GPUs with the actor.
SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 40
    --sglang-pp-size 5
    --sglang-load-format auto
    --sglang-moe-runner-backend triton
    --sglang-moe-a2a-backend none
    --sglang-attention-backend triton
    --sglang-mm-attention-backend fa3
    --sglang-context-length 4096
    --sglang-max-running-requests 32
    --sglang-pp-max-micro-batch-size 16
    --sglang-server-concurrency 48
    --sglang-router-policy round_robin
    --sglang-page-size 128
    --sglang-mem-fraction-static 0.8
    --sglang-max-total-tokens 131072
    --sglang-chunked-prefill-size 4096
    --sglang-cuda-graph-backend-decode full
    --sglang-cuda-graph-backend-prefill disabled
    --sglang-cuda-graph-bs-decode 1 2 4 8 16
    --sglang-watchdog-timeout 3600
)

ROLLOUT_ARGS=(
    --prompt-data "$PROMPT_DATA"
    --input-key prompt
    --label-key label
    --multimodal-keys '{"image":"image"}'
    --image-max-token-num 1024
    --apply-chat-template
    --apply-chat-template-kwargs '{"enable_thinking":true}'
    --system-prompt 'Solve the problem using the image. Put your reasoning in <think> tags, then put only the final answer in <answer> tags.'
    --rm-type openr1mm
    --rollout-shuffle
    --balance-data
    --num-rollout "${NUM_ROLLOUT:-200}"
    --num-steps-per-rollout 1
    --rollout-batch-size "$ROLLOUT_BATCH_SIZE"
    --n-samples-per-prompt "$N_SAMPLES_PER_PROMPT"
    --global-batch-size "$((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT))"
    --rollout-max-prompt-len 2048
    --rollout-max-response-len 2048
    --rollout-max-context-len 4096
    --rollout-temperature 1.0
    --skip-eval-before-train
)

LOSS_ARGS=(
    --advantage-estimator grpo
    --kl-coef 0
    --kl-loss-coef 0
    --entropy-coef 0
    --eps-clip 0.2
    --eps-clip-high 0.28
    --calculate-per-token-loss
)

TRAIN_CMD=(
    "$PYTHON" -m relax.entrypoints.train
    "${RESOURCE_ARGS[@]}"
    "${MODEL_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${ACTOR_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    "${SGLANG_ARGS[@]}"
    "${ROLLOUT_ARGS[@]}"
    "${LOSS_ARGS[@]}"
    --use-clearml
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME:-Relax/rl/openr1mm}"
    --tb-experiment-name "$EXP_NAME-$now"
    "$@"
)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${TRAIN_CMD[@]}"
    printf '\n'
    exit 0
fi

if [[ -n "${RAY_DASHBOARD_ADDRESS:-}" && -z "${RAY_API_SERVER_ADDRESS:-}" ]]; then
    export RAY_API_SERVER_ADDRESS="$RAY_DASHBOARD_ADDRESS"
fi
if [[ -z "${RAY_JOB_CONFIG_JSON_ENV_VAR:-}" && -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    if [[ -z "${RAY_ADDRESS:-}" ]] || ! timeout 5 ray status --address="$RAY_ADDRESS" >/dev/null 2>&1; then
        echo "Multi-node MiMo RL requires a running Ray cluster. Set RAY_ADDRESS or use scripts/entrypoint/spmd-multinode.sh." >&2
        exit 1
    fi
    export RELAX_SKIP_CLUSTER_CLEANUP=${RELAX_SKIP_CLUSTER_CLEANUP:-1}
    exec bash "$SCRIPT_DIR/../../../../scripts/entrypoint/ray-job.sh" "${BASH_SOURCE[0]}" "$HF_CHECKPOINT" "$PROMPT_DATA" "$SAVE_DIR" "$@"
fi
if [[ "${RELAX_ENTRYPOINT_MODE:-}" == local ]]; then
    echo "Multi-node MiMo RL requires a multi-node entrypoint." >&2
    exit 1
fi

# Propagate the same partition and IPC-compatible allocator to every Ray worker.
export SGLANG_PP_LAYER_PARTITION=14,14,14,14,14
export RELAX_PROPAGATE_ENV_VARS="${RELAX_PROPAGATE_ENV_VARS:+$RELAX_PROPAGATE_ENV_VARS,}SGLANG_PP_LAYER_PARTITION"
for name in PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF; do
    [[ "$name" == PYTORCH_CUDA_ALLOC_CONF || -v "$name" ]] || continue
    # Preserve other allocator options, including lists with embedded commas.
    options=$(sed -E 's/,[[:space:]]*expandable_segments[[:space:]]*:[^,]*//g' <<< ",${!name:-}")
    options=${options#,}
    options=${options%,}
    export "$name=${options:+$options,}expandable_segments:False"
    RELAX_PROPAGATE_ENV_VARS+=",$name"
done
if [[ -n "${RAY_JOB_CONFIG_JSON_ENV_VAR:-}" ]]; then
    exec "${TRAIN_CMD[@]}"
fi

RUNTIME_ENV_JSON=$("$PYTHON" - <<'PY'
import json
import os

env = json.loads(os.environ["RUNTIME_ENV_JSON"])
for key in ("RELAX_PROPAGATE_ENV_VARS", *os.environ["RELAX_PROPAGATE_ENV_VARS"].split(",")):
    key = key.strip()
    if key and key in os.environ:
        env.setdefault("env_vars", {})[key] = os.environ[key]
print(json.dumps(env))
PY
)
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
mkdir -p "$SAVE_DIR/log"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_API_SERVER_ADDRESS:-http://127.0.0.1:8265}" \
    ${WORKING_DIR:+--working-dir "$WORKING_DIR"} \
    --runtime-env-json="$RUNTIME_ENV_JSON" \
    -- "${TRAIN_CMD[@]}" 2>&1 | tee "$SAVE_DIR/log/$EXP_NAME-$now.log"
