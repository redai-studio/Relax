# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# Sourced by the OpenR1MM and agentic entrypoints. Both use 64 actor GPUs
# and four separate TP16 rollout engines with synchronous weight updates.
SCRIPTS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
HF_CHECKPOINT=${1:?provide the converted split-QKV checkpoint}
PROMPT_DATA=${2:?provide the prompt dataset}
SAVE_DIR=${3:?provide the checkpoint output directory}
shift 3
source "${MODEL_CONFIG_DIR:-$SCRIPTS_DIR/models}/mimo-v2.6-flash.sh"
if [[ "$layers" != 48 ]]; then
    echo "The pipeline layout requires a 48-layer MiMo Flash checkpoint." >&2
    exit 1
fi

RESOURCE_ARGS=(
    --resource '{"actor":[1,64],"rollout":[1,64]}'
    --num-gpus-per-node 8
    --num-data-storage-units 16
    --max-staleness 0
)

CKPT_ARGS=(
    --hf-checkpoint "$HF_CHECKPOINT"
    --ref-load "$HF_CHECKPOINT"
    --trust-remote-code
    --sglang-hf-checkpoint "${ROLLOUT_MODEL_DIR:-$HF_CHECKPOINT}"
    --megatron-to-hf-mode bridge
)
if (( SAVE_INTERVAL > 0 )); then
    CKPT_ARGS+=(
        --load "$SAVE_DIR"
        --save "$SAVE_DIR"
        --save-interval "$SAVE_INTERVAL"
        --max-actor-ckpt-to-keep 2
    )
fi

ACTOR_ARGS=(
    --tensor-model-parallel-size 2
    --pipeline-model-parallel-size 4
    --pipeline-model-parallel-layout 'Et*11|t*13|t*14|t*10L'
    --expert-model-parallel-size 16
    --expert-tensor-parallel-size 1
    --sequence-parallel
    --qkv-format thd
    --freeze-vision-model
    --freeze-vision-projection
    --bf16
)

PERF_ARGS=(
    --seq-length "$CONTEXT_LENGTH"
    --use-dynamic-batch-size
    --max-tokens-per-gpu "$TOKENS_PER_GPU"
    --log-probs-max-tokens-per-gpu "$TOKENS_PER_GPU"
    --log-probs-chunk-size 4096
    --attention-backend fused
    --attention-softmax-in-fp32
    --moe-permute-fusion
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --recompute-loss-function
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr "${LEARNING_RATE:-1e-6}"
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --clip-grad 1
    --accumulate-allreduce-grads-in-fp32
    --optimizer-cpu-offload
    --optimizer-offload-fraction 1.0
    --overlap-cpu-optimizer-d2h-h2d
    --use-precision-aware-optimizer
    --calculate-per-token-loss
)

ROLLOUT_ARGS=(
    --prompt-data "$PROMPT_DATA"
    --num-steps-per-rollout 1
    --rollout-shuffle
    --balance-data
)

GRPO_ARGS=(
    --advantage-estimator grpo
    --eps-clip 0.2
    --eps-clip-high 0.28
)

SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 16
    --sglang-pp-size 1
    --sglang-router-policy consistent_hashing
    --sglang-router-request-timeout-secs 1800
    --sglang-watchdog-timeout 3600
    --sglang-context-length "$CONTEXT_LENGTH"
    --sglang-chunked-prefill-size 2048
    --sglang-json-model-override-args '{"moe_router_dtype":"float32"}'
    --sglang-dtype bfloat16
    --sglang-mem-fraction-static 0.85
    --sglang-disable-decode-cuda-graph
    --sglang-disable-prefill-cuda-graph
)

TRAIN_CMD=(
    "${PYTHON:-python3}" -m relax.entrypoints.train
    "${RESOURCE_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${MODEL_ARGS[@]}"
    "${ACTOR_ARGS[@]}"
    "${PERF_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    "${ROLLOUT_ARGS[@]}"
    "${GRPO_ARGS[@]}"
    "${SGLANG_ARGS[@]}"
    "${TASK_ARGS[@]}"
    "$@"
)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${TRAIN_CMD[@]}"
    printf '\n'
    exit 0
fi
if [[ -n "${RAY_JOB_CONFIG_JSON_ENV_VAR:-}" ]]; then
    exec "${TRAIN_CMD[@]}"
fi
if [[ "${RELAX_ENTRYPOINT_MODE:-}" == local ]]; then
    echo "MiMo Flash requires a multi-node Ray cluster." >&2
    exit 1
fi
export RAY_API_SERVER_ADDRESS=${RAY_API_SERVER_ADDRESS:-${RAY_DASHBOARD_ADDRESS:-}}
if [[ "${RELAX_ENTRYPOINT_MODE:-}" == spmd-multinode ]]; then
    # The SPMD entrypoint submits from the head it just started.
    export RAY_API_SERVER_ADDRESS=${RAY_API_SERVER_ADDRESS:-http://127.0.0.1:8265}
elif [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    # Set up the worker runtime even for dashboard-only submissions.
    if [[ -z "${RAY_API_SERVER_ADDRESS:-}${RAY_JOBS_ADDRESS:-}" ]]; then
        echo "Set RAY_DASHBOARD_ADDRESS or use scripts/entrypoint/spmd-multinode.sh." >&2
        exit 1
    fi
    export RELAX_SKIP_CLUSTER_CLEANUP=${RELAX_SKIP_CLUSTER_CLEANUP:-1}
    exec bash "$SCRIPTS_DIR/entrypoint/ray-job.sh" "${BASH_SOURCE[1]}" "$HF_CHECKPOINT" "$PROMPT_DATA" "$SAVE_DIR" "$@"
fi
ray job submit \
    ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_API_SERVER_ADDRESS:?set RAY_DASHBOARD_ADDRESS}" \
    ${WORKING_DIR:+--working-dir "$WORKING_DIR"} \
    --runtime-env-json="${RUNTIME_ENV_JSON:?missing Ray entrypoint runtime environment}" \
    -- "${TRAIN_CMD[@]}"
