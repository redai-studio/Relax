#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# Recipes: text (default), opensearch, peak (short documents + LPT), 256k and 1m (long trajectories).
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${MODEL_DIR:?Set MODEL_DIR to the parent of Hy4-flash-base}"
: "${DATA_DIR:?Set DATA_DIR to the dataset root}"
: "${TRAIN_FILE:?Set TRAIN_FILE to a messages JSONL or mixture YAML relative to DATA_DIR}"
: "${SAVE_DIR:?Set SAVE_DIR to the output root}"
HF_CHECKPOINT="${MODEL_DIR}/${MODEL_NAME:-Hy4-flash-base}"

if [[ ! -s "${DATA_DIR}/${TRAIN_FILE}" || ! -s "${HF_CHECKPOINT}/model.safetensors.index.json" ]]; then
    echo "Missing Hy4 data or HF index" >&2
    exit 1
fi
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    source "${SCRIPT_DIR}/../../entrypoint/local.sh"
fi
source "${SCRIPT_DIR}/../../models/hy4-flash-base.sh"

# Recipe defaults
recipe="${1:-text}"
if (( $# )); then
    shift
fi
if [[ "$recipe" == peak ]]; then
    : "${EXP_NAME:?Set a unique EXP_NAME for calibration}"
fi
EXP_NAME="${EXP_NAME:-hy4-flash-base-sft-32gpu}"
oversize=skip
cp_size=1
chunk=1024
workers=8
prefetch=128
in_flight=4
keep=2
EVAL_ARGS=()
PACKED_ARGS=()
template_kwargs='{"preserve_thinking":true}'

case "$recipe" in
    text)
        SEQ_LENGTH="${SEQ_LENGTH:-4096}"
        GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
        ;;
    opensearch)
        template_kwargs='{"preserve_thinking":true,"hy4_opensearch_vl":true}'
        if [[ ! -s "$DATA_DIR/val.jsonl" ]]; then
            echo "Missing OpenSearch-VL validation split" >&2
            exit 1
        fi
        SEQ_LENGTH="${SEQ_LENGTH:-32768}"
        GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
        keep=1
        EVAL_ARGS=(
            --tool-key tools
            --eval-prompt-data opensearch_val "$DATA_DIR/val.jsonl"
            --eval-interval "${EVAL_INTERVAL:-100}"
        )
        ;;
    peak|256k|1m|packed)
        cp_size=16
        # Keep the original packed entry point for custom lengths.
        case "$recipe" in
            peak|256k) SEQ_LENGTH=262144 ;;
            1m) SEQ_LENGTH=1048576 ;;
            packed) SEQ_LENGTH="${SEQ_LENGTH:-262144}" ;;
        esac
        if [[ "$recipe" == peak ]]; then
            GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-800}"
            NUM_ROLLOUT="${NUM_ROLLOUT:-7}"
            chunk=4096
            workers=12
        else
            NUM_ROLLOUT="${NUM_ROLLOUT:-12}"
            chunk=2048
            workers=6
            prefetch=32
            if [[ "$SEQ_LENGTH" == 1048576 ]]; then
                GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-8}"
                oversize=keep
            else
                GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
            fi
        fi
        in_flight=3
        PACKED_ARGS=(
            --actor-num-nodes 4
            --actor-num-gpus-per-node 8
            --bf16
            --vision-dp-when-tp
            --micro-batch-size 1
            --sft-packing-strategy balanced
            --sft-invalid-multimodal-strategy error
            --moe-token-dispatcher-type flex
            --moe-flex-dispatcher-backend deepepv2
            --moe-flex-dispatcher-num-sms 96
            --manual-gc
            --manual-gc-interval 10
            --train-env-vars '{"NCCL_CUMEM_ENABLE":"1"}'
        )
        ;;
    *)
        echo "Expected text, opensearch, peak, 256k, 1m or packed" >&2
        exit 2
        ;;
esac

hy4_training_args "$cp_size" "$@"
set -- "${EXTRA_ARGS[@]}"
if [[ "$recipe" == 256k ]]; then
    [[ "$cp_size" == 16 || "$cp_size" == 8 ]] || { echo "256k requires CP8 or CP16" >&2; exit 2; }
elif [[ "$cp_size" != "$default_cp" ]]; then
    echo "$recipe requires CP$default_cp" >&2
    exit 2
fi
if (( GLOBAL_BATCH_SIZE < 1 || GLOBAL_BATCH_SIZE % (16 / cp_size) != 0 )); then
    echo "GBS must be positive and divisible by the data parallel size" >&2
    exit 1
fi

RESOURCE_ARGS=(
    --resource '{"actor":[1,32],"sft":[1,0]}'
    --num-data-storage-units 1
)

CKPT_ARGS=(
    --hf-checkpoint "$HF_CHECKPOINT"
)

SFT_ARGS=(
    --loss-type sft
    --prompt-data "$DATA_DIR/$TRAIN_FILE"
    --input-key messages
    --global-batch-size "$GLOBAL_BATCH_SIZE"
    --rollout-batch-size "$GLOBAL_BATCH_SIZE"
    --seq-length "$SEQ_LENGTH"
    --max-tokens-per-gpu "$((SEQ_LENGTH / cp_size))"
    --sft-oversize-strategy "$oversize"
    --per-rank-fetch
)

PERF_ARGS+=(--no-offload-train)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr-decay-style cosine
    --adam-beta1 0.9
    --adam-eps 1e-8
    --clip-grad 1.0
)
if [[ "$recipe" == text ]]; then
    OPTIMIZER_ARGS+=(
        --lr "${LEARNING_RATE:-1e-5}"
        --min-lr 1e-6
        --lr-warmup-fraction 0.05
        --weight-decay 0.1
        --adam-beta2 0.95
    )
else
    OPTIMIZER_ARGS+=(
        --lr "${LEARNING_RATE:-5e-6}"
        --min-lr 0
        --lr-warmup-fraction 0.1
        --weight-decay 0
        --adam-beta2 0.999
    )
fi

SAVE_ARGS=()
if (( cp_size == 1 )) || [[ "$recipe" != peak && -n "${SAVE_INTERVAL:-}" ]]; then
    SAVE_ARGS=(
        --load "$SAVE_DIR/$EXP_NAME"
        --save "$SAVE_DIR/$EXP_NAME"
        --save-interval "${SAVE_INTERVAL:-50}"
        --max-actor-ckpt-to-keep "$keep"
    )
fi
if (( cp_size == 1 )); then
    SAVE_ARGS+=(--rollout-shuffle)
fi

MULTIMODAL_ARGS=()
if [[ "$recipe" != text ]]; then
    RUNTIME_ENV_JSON="$(python3 - "$cp_size" <<'PY'
import json, os, sys
env = json.loads(os.environ["RUNTIME_ENV_JSON"])
settings = env["env_vars"]
settings.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
if int(sys.argv[1]) > 1:
    settings.update(RELAX_FUSED_LOGPROB_ENTROPY="1", EP_DISABLE_GIN="1")
print(json.dumps(env))
PY
)"
    MULTIMODAL_ARGS=(
        --sft-chunked-logits
        --sft-logits-chunk-size "$chunk"
        --recompute-loss-function
        --apply-chat-template-kwargs "$template_kwargs"
        --seed 42
        --multimodal-keys '{"image":"images"}'
        --image-max-token-num "$image_budget"
        --image-min-token-num 1
        --sft-prefetch-num-workers "$workers"
        --sft-prefetch-buffer-size "$prefetch"
        --sft-max-in-flight-steps "$in_flight"
        --sft-train-data-prefetch
    )
fi

submit() {
    # Calibration overrides both the run length and the experiment name.
    local -a TRAIN_LENGTH_ARGS=(--num-epoch "${NUM_EPOCH:-1}")
    if [[ -n "${NUM_ROLLOUT:-}" ]]; then
        TRAIN_LENGTH_ARGS=(--num-rollout "$NUM_ROLLOUT")
    fi
    local -a METRICS_ARGS=(
        --use-clearml
        --use-metrics-service
        --tb-project-name "${PROJECT_NAME:-Relax/sft/hy4}"
        --tb-experiment-name "$EXP_NAME-$(date +%Y%m%d-%H%M%S)"
    )

    ray job submit ${RAY_NO_WAIT:+--no-wait} \
        --address="${RAY_JOBS_ADDRESS:-http://127.0.0.1:8265}" \
        ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
        --runtime-env-json="$RUNTIME_ENV_JSON" \
        -- python3 -m relax.entrypoints.train \
        "${RESOURCE_ARGS[@]}" \
        "${MODEL_ARGS[@]}" \
        "${TRAIN_LENGTH_ARGS[@]}" \
        "${CKPT_ARGS[@]}" \
        "${SFT_ARGS[@]}" \
        "${PERF_ARGS[@]}" \
        "${OPTIMIZER_ARGS[@]}" \
        "${METRICS_ARGS[@]}" \
        "${EVAL_ARGS[@]}" \
        "${PACKED_ARGS[@]}" \
        "${SAVE_ARGS[@]}" \
        "${MULTIMODAL_ARGS[@]}" \
        "$@"
}

if [[ "$recipe" != peak ]]; then
    submit "$@"
    exit 0
fi

# Calibration and training are separate synchronous jobs, both from the HF base.
loads=""
overlap=(--overlap-grad-reduce)
while (( $# )); do
    case "$1" in
        --expert-loads)
            loads="${2:?Expected a routing profile}"
            shift 2
            ;;
        --no-overlap-grad-reduce)
            overlap=()
            shift
            ;;
        *)
            echo "Unexpected peak option $1" >&2
            exit 2
            ;;
    esac
done

if [[ -z "$loads" && "$hy4_granularity" != full ]]; then
    echo "Peak calibration requires full recomputation. Supply --expert-loads for selective recomputation." >&2
    exit 2
fi
if [[ -n "$loads" && ! -s "$loads" ]]; then
    echo "Missing routing profile: $loads" >&2
    exit 1
fi
mkdir -p "$SAVE_DIR"
profile="$(cd "$SAVE_DIR" && pwd)/$EXP_NAME-calibration"
if [[ -e "$SAVE_DIR/$EXP_NAME" || -e "$SAVE_DIR/$EXP_NAME-fit" || -e "$profile" ]]; then
    echo "Use a new experiment name" >&2
    exit 1
fi
mkdir "$profile"

write_config() {
    python3 -c 'import json, sys; print(json.dumps({sys.argv[1]: sys.argv[2]}))' "$1" "$2" > "$3"
}

RAY_NO_WAIT=""
if [[ -z "$loads" ]]; then
    write_config hy4_record_routes "$profile" "$profile/fit.json"
    EXP_NAME="$EXP_NAME-fit" NUM_ROLLOUT=1 submit "${overlap[@]}" --custom-config-path "$profile/fit.json"
    python3 "$SCRIPT_DIR/../../../relax/models/hy_v4_flash/route_profile.py" "$profile"
    loads="$profile/loads.json"
fi
write_config hy4_expert_loads "$(realpath "$loads")" "$profile/train.json"
submit "${overlap[@]}" --custom-config-path "$profile/train.json"
