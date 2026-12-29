#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# DeepSeek V4.1 Flash 1214 SFT on 16 hosts x 8 physical 910Cs (256 logical devices).
# Run once on the Ray head. See configs/turbo_config/deepseek_v41_flash.md.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
TURBO_CONFIG="${TURBO_CONFIG:-$RELAX_ROOT/configs/turbo_config/deepseek_v41_flash.yaml}"
HF_CHECKPOINT="${HF_CHECKPOINT:-${MODEL_DIR:?Set MODEL_DIR to the composite BF16 checkpoint directory}}"
DATA_PATH="${DATA_PATH:-${DATA_DIR:?Set DATA_DIR to the directory containing train.jsonl}/train.jsonl}"
EXP_NAME="${EXP_NAME:-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu}"
now=$(date +%Y%m%d-%H%M%S)

read -r KV_CP MBS < <(python3 "$SCRIPT_DIR/turbo_sft.py" batch "$TURBO_CONFIG")

RESOURCE_ARGS=(
    --resource '{"sft":[1,0],"actor":[1,256]}'
    --nnodes 16
    --num-gpus-per-node 16
    --colocate
    --train-backend fsdp_turbo
    --turbo-config "$TURBO_CONFIG"
)

CKPT_ARGS=(--hf-checkpoint "$HF_CHECKPOINT")
if [[ -n "${LOAD_PATH:-}" ]]; then
    CKPT_ARGS+=(--load "$LOAD_PATH")
fi
if [[ -n "${SAVE_DIR:-}" ]]; then
    CKPT_ARGS+=(
        --save "$SAVE_DIR/$EXP_NAME"
        --save-interval "${SAVE_INTERVAL:-25}"
        --max-actor-ckpt-to-keep 2
    )
fi

# The per-rank budget covers a 36K microbatch. Each sample is capped at 32K in the YAML.
SFT_ARGS=(
    --loss-type sft
    --num-rollout "${NUM_STEPS:-50}"
    --global-batch-size 512
    --micro-batch-size "${MICRO_BATCH_SIZE:-$MBS}"
    --max-tokens-per-gpu "$((36864 / KV_CP))"
    --context-parallel-size "$KV_CP"
    --seq-length 32768
    --rollout-max-context-len 32768
    --calculate-per-token-loss
    --manual-gc
    --manual-gc-interval 4
    --use-dynamic-batch-size
    --balance-data
    --sft-max-in-flight-steps 2
    --num-data-storage-units 16
)

DATA_ARGS=(
    --prompt-data "$DATA_PATH"
    --input-key messages
    --apply-chat-template-kwargs '{"thinking_mode":"thinking","preserve_thinking":true}'
    --multimodal-keys '{"image":"images"}'
    --sft-oversize-strategy skip
    --seed 1234
    --rollout-shuffle
    --image-min-token-num 1
    --image-max-token-num 256
    --sft-prefetch-num-workers 16
    --sft-prefetch-buffer-size 512
    --sft-tq-timeout-minutes 60
    --distributed-timeout-minutes 90
)

FREEZE_ARGS=(
    --freeze-params-name-list
    '^model[.]vision[.]'
    '^model[.]aligner[.]'
    '^model[.]image_'
    '[.]ffn[.]gate[.]'
    '[.]attn[.]indexer[.]'
    '[.]engram[.]embed[.]'
)

TRAIN_ARGS=(
    "${RESOURCE_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${SFT_ARGS[@]}"
    "${DATA_ARGS[@]}"
    "${FREEZE_ARGS[@]}"
)
if [[ "${USE_CLEARML:-0}" == 1 ]]; then
    TRAIN_ARGS+=(
        --use-clearml
        --use-metrics-service
        --tb-project-name "${PROJECT_NAME:-Relax/sft/deepseek-v4.1}"
        --tb-experiment-name "$EXP_NAME-$now"
    )
fi
TRAIN_ARGS+=("$@")

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    exec jq -cn --args '{model_type:"deepseek_v41", argv:$ARGS.positional}' -- \
        python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
fi

: "${GLOO_SOCKET_IFNAME:?Set the inter-host network interface}"
export RAY_JOBS_ADDRESS="${RAY_JOBS_ADDRESS:-${RAY_JOB_ADDRESS:?Set the Ray dashboard URL}}"
export RELAX="$RELAX_ROOT"
export FSDP_TURBO_ROOT="${FSDP_TURBO_ROOT:-/root/FSDPTurbo}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-128}"

if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    export RELAX_SKIP_CLUSTER_CLEANUP=1
    export _SFT_RUNTIME_ENV="${RUNTIME_ENV_JSON:-}"
    source "$RELAX_ROOT/scripts/entrypoint/ray-job.sh"
    set +x
fi

RUNTIME_ENV_JSON=$(python3 "$SCRIPT_DIR/turbo_sft.py" runtime "${TRAIN_ARGS[@]}")
mkdir -p "$SCRIPT_DIR/log"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="$RAY_JOBS_ADDRESS" \
    --submission-id "${SUBMISSION_ID:-$EXP_NAME-$now}" \
    --runtime-env-json="$RUNTIME_ENV_JSON" \
    ${WORKING_DIR:+--working-dir "$WORKING_DIR"} \
    -- python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}" 2>&1 | tee "$SCRIPT_DIR/log/$EXP_NAME-$now.log"
