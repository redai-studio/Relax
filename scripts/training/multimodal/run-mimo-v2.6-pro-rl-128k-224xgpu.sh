#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# 128K multimodal Agentic RL on 28 x 8 GPUs. Use a BF16 split-QKV checkpoint
# and a MiMo-capable SGLang runtime with PP and colocated weight updates.
# Usage: bash run-mimo-v2.6-pro-rl-128k-224xgpu.sh BF16_CHECKPOINT PROMPTS_JSONL SAVE_DIR [train args...]
# Set ROLLOUT_MODEL_DIR if each SGLang host has a local copy of the same BF16 checkpoint.
# Supply AGENT_COMMAND, AGENT_CWD, CUSTOM_CONFIG_PATH (YAML) and the two dotted
# Python hook paths below. Install the hooks on every node. The agent supplies
# rewards. If the reward uses answer spans, set HARNESS_RESPONSE_SPANS to the
# MiMo extractor that excludes reasoning, tool calls and trailing EOS.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON=${PYTHON:-python3}
HF_CHECKPOINT=${1:?provide the BF16 checkpoint directory}
PROMPT_DATA=${2:?provide the prompt dataset}
SAVE_DIR=${3:?provide the native checkpoint directory}
shift 3
EXP_NAME=${EXP_NAME:-mimo-pro-rl-128k-224gpu}
now=$(date +%Y%m%d-%H%M%S)

source "${MODEL_CONFIG_DIR:-$SCRIPT_DIR/../../models}/mimo-v2.6-pro.sh"
if [[ "$layers" != 70 ]]; then
    echo "Expected 70 decoder layers in $HF_CHECKPOINT/config.json, found $layers" >&2
    exit 1
fi

RESOURCE_ARGS=(
    --resource '{"actor":[1,224],"rollout":[1,224]}'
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
    --ref-load "$HF_CHECKPOINT"
    --megatron-to-hf-mode bridge
    --load "$SAVE_DIR"
    --save "$SAVE_DIR"
    --save-interval 10
    --max-actor-ckpt-to-keep 2
    --ckpt-format torch_dist
    --use-checkpoint-opt-param-scheduler
)

ACTOR_ARGS=(
    --bf16
    --lora-rank 0
    --freeze-vision-model
    --freeze-vision-projection
    --tensor-model-parallel-size 8
    --context-parallel-size 4
    --cp-comm-type a2a
    --cp-partition-mode zigzag
    --pipeline-model-parallel-size 7
    --pipeline-model-parallel-layout 'Et*8|t*10|t*11|t*11|t*11|t*10|t*9L'
    --expert-model-parallel-size 32
    --expert-tensor-parallel-size 1
    --sequence-parallel
    --attention-backend fused
    --attention-softmax-in-fp32
    --moe-token-dispatcher-type alltoall
    --moe-permute-fusion
    --qkv-format thd
    --seq-length 131072
    --max-position-embeddings 131072
    --use-dynamic-batch-size
    --micro-batch-size 1
    --max-tokens-per-gpu 32768
    --log-probs-max-tokens-per-gpu 32768
    --log-probs-chunk-size 1024
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --recompute-loss-function
    --empty-unused-memory-level 1
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 2e-6
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --clip-grad 1
    --accumulate-allreduce-grads-in-fp32
    --optimizer-cpu-offload
    --optimizer-offload-fraction 1.0
    --use-precision-aware-optimizer
    --overlap-cpu-optimizer-d2h-h2d
)

# Each rollout engine uses TP8 x PP5. Five engines share the actor pool,
# with the remaining 24 GPUs reserved for the actor only.
SGLANG_CONFIG="$SAVE_DIR/.relax/sglang-224xgpu.yaml"
SGLANG_ARGS=(
    --rollout-num-gpus 224
    --rollout-num-gpus-per-engine 40
    --sglang-config "$SGLANG_CONFIG"
    --sglang-hf-checkpoint "${ROLLOUT_MODEL_DIR:-$HF_CHECKPOINT}"
    --sglang-pp-size 5
    --sglang-load-format auto
    --sglang-moe-runner-backend triton
    --sglang-moe-a2a-backend none
    --sglang-attention-backend triton
    --sglang-mm-attention-backend fa3
    --sglang-context-length 131200
    --sglang-max-running-requests 64
    --sglang-pp-max-micro-batch-size 16
    --sglang-server-concurrency 160
    --sglang-router-policy round_robin
    --sglang-enable-metrics
    --sglang-page-size 128
    --sglang-mem-fraction-static 0.8
    --sglang-max-total-tokens 2097152
    --sglang-chunked-prefill-size 4096
    --sglang-cuda-graph-backend-decode full
    --sglang-cuda-graph-backend-prefill disabled
    --sglang-cuda-graph-bs-decode 1 2 4 8 16
    --sglang-watchdog-timeout 3600
)

AGENT_ARGS=(
    --prompt-data "$PROMPT_DATA"
    --input-key messages
    --label-key label
    --metadata-key metadata
    --multimodal-keys '{"image":"images"}'
    --image-max-token-num 1024
    --apply-chat-template-kwargs '{"thinking_mode":"thinking","enable_thinking":true}'
    --use-agentic-rollout
    --agent-command "${AGENT_COMMAND:?provide the agent command}"
    --agent-cwd "${AGENT_CWD:?provide the agent working directory}"
    --agent-timeout 1800
    --agentic-concurrency 32
    --agentic-reasoning-parser mimo
    --agentic-tool-call-parser mimo
)

ROLLOUT_ARGS=(
    --num-rollout "${NUM_ROLLOUT:-332}"
    --num-steps-per-rollout 1
    --rollout-batch-size 64
    --n-samples-per-prompt 4
    --global-batch-size 256
    --balance-data
    --rollout-max-prompt-len 122880
    --rollout-max-response-len 8192
    --rollout-max-context-len 131072
    --rollout-temperature 0.8
    --rollout-top-p 1
    --rollout-top-k -1
    --seed 1234
    --rollout-shuffle
    --rollout-seed 42
    --skip-eval-before-train
)

LOSS_ARGS=(
    --advantage-estimator grpo
    --loss-type custom_loss
    --custom-loss-function-path "${CUSTOM_LOSS_FUNCTION_PATH:?provide the loss hook}"
    --custom-convert-samples-to-train-data-path "${CUSTOM_CONVERT_SAMPLES_TO_TRAIN_DATA_PATH:?provide the sample conversion hook}"
    --custom-config-path "${CUSTOM_CONFIG_PATH:?provide the hook configuration YAML}"
    --disable-rewards-normalization
    --calculate-per-token-loss
    --eps-clip 0.2
    --eps-clip-high 0.28
    --kl-coef 0
    --use-kl-loss
    --kl-loss-coef 0.003
    --kl-loss-type low_var_kl
    --entropy-coef 0
    --use-tis
    --tis-clip 2
    --tis-clip-low 0
)

TRAIN_CMD=(
    "$PYTHON" -m relax.entrypoints.train
    "${RESOURCE_ARGS[@]}"
    "${MODEL_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${ACTOR_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    "${SGLANG_ARGS[@]}"
    "${AGENT_ARGS[@]}"
    "${ROLLOUT_ARGS[@]}"
    "${LOSS_ARGS[@]}"
    --use-clearml
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME:-Relax/rl/mimo-pro}"
    --tb-experiment-name "$EXP_NAME-$now"
    "$@"
)

if [[ -n "${RAY_DASHBOARD_ADDRESS:-}" && -z "${RAY_API_SERVER_ADDRESS:-}" ]]; then
    export RAY_API_SERVER_ADDRESS="$RAY_DASHBOARD_ADDRESS"
fi
if [[ "${DRY_RUN:-0}" != 1 && -z "${RAY_JOB_CONFIG_JSON_ENV_VAR:-}" && -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    if [[ -z "${RAY_ADDRESS:-}" ]] || ! timeout 5 ray status --address="$RAY_ADDRESS" >/dev/null 2>&1; then
        echo "Multi-node MiMo RL requires a running Ray cluster. Set RAY_ADDRESS or use scripts/entrypoint/spmd-multinode.sh." >&2
        exit 1
    fi
    export RELAX_SKIP_CLUSTER_CLEANUP=${RELAX_SKIP_CLUSTER_CLEANUP:-1}
    exec bash "$SCRIPT_DIR/../../entrypoint/ray-job.sh" "${BASH_SOURCE[0]}" "$HF_CHECKPOINT" "$PROMPT_DATA" "$SAVE_DIR" "$@"
fi
if [[ "${DRY_RUN:-0}" != 1 && "${RELAX_ENTRYPOINT_MODE:-}" == local ]]; then
    echo "Multi-node MiMo RL requires a multi-node entrypoint." >&2
    exit 1
fi

# Ray workers need the layout on shared storage even after a no-wait submission.
mkdir -p "$SAVE_DIR/.relax"
layout_tmp=$(mktemp "$SGLANG_CONFIG.XXXXXX")
cat > "$layout_tmp" <<'YAML'
sglang:
  - name: actor
    num_gpus_per_engine: 40
    engine_groups:
      - worker_type: regular
        num_gpus: 200
      - worker_type: placeholder
        num_gpus: 24
YAML
mv -f "$layout_tmp" "$SGLANG_CONFIG"

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${TRAIN_CMD[@]}"
    printf '\n'
    exit 0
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
if [[ -n "${HARNESS_RESPONSE_SPANS:-}" ]]; then
    export RELAX_PROPAGATE_ENV_VARS="$RELAX_PROPAGATE_ENV_VARS,HARNESS_RESPONSE_SPANS"
fi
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
