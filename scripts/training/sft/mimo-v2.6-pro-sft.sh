# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# Sourced by the two 70-layer Pro recipes. Keep model, loss and launch options in sync.
PYTHON=${PYTHON:-python3}
HF_CHECKPOINT=${1:?provide the BF16 checkpoint directory}
PROMPT_DATA=${2:?provide a messages JSONL}
SAVE_DIR=${3:?provide the checkpoint output directory}
shift 3
PROJECT_NAME=${PROJECT_NAME:-Relax/sft/mimo-pro}
now=$(date +%Y%m%d-%H%M%S)
checkpoint_dir="$SAVE_DIR/$EXP_NAME/native"

source "${MODEL_CONFIG_DIR:-$SCRIPT_DIR/../../models}/mimo-v2.6-pro.sh"
if [[ "$layers" != 70 ]]; then
    echo "Expected 70 decoder layers in $HF_CHECKPOINT/config.json, found $layers" >&2
    exit 1
fi

CKPT_ARGS=(
    --hf-checkpoint "$HF_CHECKPOINT"
    --ref-load "$HF_CHECKPOINT"
    --megatron-to-hf-mode bridge
    --load "$checkpoint_dir"
    --save "$checkpoint_dir"
    --ckpt-format torch_dist
)

SFT_ARGS=(
    --bf16
    --loss-type sft
    --calculate-per-token-loss
    --prompt-data "$PROMPT_DATA"
    --input-key messages
    --tool-key tools
    --multimodal-keys '{"image":"images"}'
    --image-max-token-num 1024
    --freeze-vision-model
    --freeze-vision-projection
    --sft-oversize-strategy skip
    --sft-invalid-multimodal-strategy skip
    --sft-chunked-logits
    --train-env-vars '{"RELAX_LOGPROB_CE_IMPL":"te","RELAX_SFT_SELECTIVE_LOGITS":"0","RELAX_SFT_SELECTIVE_MULTIMODAL_LOGITS":"0"}'
    --sft-prefetch-num-workers 16
    --qkv-format thd
    --use-dynamic-batch-size
    --max-tokens-per-gpu 32768
    --data-pad-size-multiplier 4096
)

PERF_ARGS=(
    --tensor-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --moe-token-dispatcher-type flex
    --moe-flex-dispatcher-backend deepep
    --moe-router-fusion
    --moe-permute-fusion
    --sequence-parallel
    --attention-backend fused
    --attention-softmax-in-fp32
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-5
    --adam-beta1 0.9
    --accumulate-allreduce-grads-in-fp32
    --optimizer-cpu-offload
    --optimizer-offload-fraction 1.0
    --use-precision-aware-optimizer
    --overlap-cpu-optimizer-d2h-h2d
)

TRAIN_CMD=(
    "$PYTHON" -m relax.entrypoints.train
    "${RECIPE_ARGS[@]}"
    --num-gpus-per-node 8
    "${MODEL_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${SFT_ARGS[@]}"
    "${PERF_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    --use-clearml
    --use-metrics-service
    --tb-project-name "$PROJECT_NAME"
    --tb-experiment-name "$EXP_NAME-$now"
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
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    if [[ -z "${RAY_ADDRESS:-}" ]] || ! timeout 5 ray status --address="$RAY_ADDRESS" >/dev/null 2>&1; then
        echo "Multi-node MiMo SFT requires a running Ray cluster. Set RAY_ADDRESS or use scripts/entrypoint/spmd-multinode.sh." >&2
        exit 1
    fi
    export RELAX_SKIP_CLUSTER_CLEANUP=${RELAX_SKIP_CLUSTER_CLEANUP:-1}
    exec bash "$SCRIPT_DIR/../../entrypoint/ray-job.sh" "${BASH_SOURCE[1]}" "$HF_CHECKPOINT" "$PROMPT_DATA" "$SAVE_DIR" "$@"
fi
if [[ "$RELAX_ENTRYPOINT_MODE" == local ]]; then
    echo "Multi-node MiMo SFT requires a multi-node entrypoint." >&2
    exit 1
fi

export RAY_NO_WAIT="${RAY_NO_WAIT-}"
# Ray Jobs otherwise lets the GCS address in RAY_ADDRESS override --address.
if [[ -n "${RAY_DASHBOARD_ADDRESS:-}" && -z "${RAY_API_SERVER_ADDRESS:-}" ]]; then
    export RAY_API_SERVER_ADDRESS="$RAY_DASHBOARD_ADDRESS"
fi
mkdir -p "$SCRIPT_DIR/log"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_API_SERVER_ADDRESS:-http://127.0.0.1:8265}" \
    ${WORKING_DIR:+--working-dir "$WORKING_DIR"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- "${TRAIN_CMD[@]}" 2>&1 | tee "$SCRIPT_DIR/log/$EXP_NAME-$now.log"
