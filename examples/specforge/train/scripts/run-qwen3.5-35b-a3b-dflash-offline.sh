#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Submit Qwen3.5-35B-A3B DFlash offline training as Relax's standalone draft role.
# Set MODEL_DIR, DATA_DIR, SAVE_DIR and RAY_JOB_ADDRESS (Ray Jobs HTTP URL), then:
# bash scripts/entrypoint/ray-job.sh examples/specforge/train/scripts/run-qwen3.5-35b-a3b-dflash-offline.sh
# Edit the grouped *_ARGS below; append extra Relax arguments after the script path.
# Target: MODEL_DIR/Qwen3.5-35B-A3B; features: DATA_DIR/qwen3.5-35b-a3b/data.
# Checkpoints: SAVE_DIR/EXP_NAME. All nodes must share these paths.
# Ray resolves the trainer rendezvous after GPU placement.

set -eo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RELAX_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
if [ -z "${RELAX_ENTRYPOINT_MODE:-}" ]; then
    source "${RELAX_ROOT}/scripts/entrypoint/ray-job.sh"
fi

: "${MODEL_DIR:?Set MODEL_DIR to the shared model root}"
: "${DATA_DIR:?Set DATA_DIR to the shared feature root}"
: "${SAVE_DIR:?Set SAVE_DIR to the persistent checkpoint root}"
: "${RAY_JOB_ADDRESS:?Set RAY_JOB_ADDRESS to the Ray Jobs HTTP URL}"
case "${RAY_JOB_ADDRESS}" in
    http://*|https://*) ;;
    *) echo "RAY_JOB_ADDRESS must be a Ray Jobs HTTP URL, not a GCS address" >&2; exit 1 ;;
esac

DRAFT_GPUS="${DRAFT_GPUS:-8}"
DFLASH_GPUS_PER_NODE="${DFLASH_GPUS_PER_NODE:-8}"
PROJECT_NAME="${PROJECT_NAME:-Relax/specforge/dflash-offline}"
EXP_NAME="${EXP_NAME:-qwen3.5-35b-a3b-dflash-${DRAFT_GPUS}xgpu-offline}"
now=$(date "+%Y%m%d-%H%M%S")
DRAFT_CONFIG="${DRAFT_CONFIG:-${RELAX_ROOT}/examples/specforge/configs/qwen3.5-35b-a3b-dflash.json}"
export RAY_NO_WAIT="${RAY_NO_WAIT-}"

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_DIR}/Qwen3.5-35B-A3B"
    --run-id "${EXP_NAME}"
    --output-dir "${SAVE_DIR}/${EXP_NAME}"
    --stages train export
    --export-format hf
    --save-interval 100
    --max-checkpoints 2
)
# Auto-resume only this experiment's stable pointer. Set RESUME_FROM explicitly
# to select another complete checkpoint; a new experiment needs a new EXP_NAME.
if [ -z "${RESUME_FROM+x}" ] && [ -e "${SAVE_DIR}/${EXP_NAME}/${EXP_NAME}-latest" ]; then
    RESUME_FROM="${SAVE_DIR}/${EXP_NAME}/${EXP_NAME}-latest"
fi
if [ -n "${RESUME_FROM:-}" ]; then
    CKPT_ARGS+=(--resume-from "${RESUME_FROM}")
fi

MODEL_ARGS=(
    --target-dtype bfloat16
    --embedding-key model.language_model.embed_tokens.weight
    --lm-head-key lm_head.weight
    --trust-remote-code
    --draft-config "${DRAFT_CONFIG}"
    --draft-init random
    --seed 42
    # The JSON defines 8 draft layers, block size 16 and mask token 248070.
    # Optional architecture changes require a new experiment:
    # --draft-num-hidden-layers 8
    # --draft-block-size 16
    # --draft-intermediate-size 6144
)

DATA_ARGS=(
    --hidden-states-path "${DATA_DIR}/qwen3.5-35b-a3b/data"
    --is-preformatted
    # DFlash keeps the full context; cover the complete captured record length.
    --max-length 4096
    --chat-template qwen
    --dataloader-num-workers 2
)

PERF_ARGS=(
    --nproc-per-node "${DFLASH_GPUS_PER_NODE}"
    --fsdp-sharding FULL_SHARD
    --no-fsdp-no-sync-grad-accum
    --attention-backend flex_attention
)

# Omit --max-steps to derive it from feature count, actual DP topology and
# the batch/epoch/accumulation settings on the training nodes.
TRAIN_ARGS=(
    --num-epochs 1
    --batch-size 1
    --num-anchors 512
    --accumulation-steps 4
)

OPTIMIZER_ARGS=(
    --lr 1.0e-4
    --max-grad-norm 1.0
    --lr-warmup-ratio 0.03
    --no-optimizer-cpu-offload
)

MISC_ARGS=(
    --log-interval 1
)

DRAFT_ARGS=(
    --aux-layer-ids 1 10 19 28 37
    --context-length 4104
)

MONITOR_ARGS=(
    --use-clearml
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${EXP_NAME}-${now}"
)

mkdir -p "${SCRIPT_DIR}/log"
stdbuf -oL -eL ray job submit ${RAY_NO_WAIT:+--no-wait} --address="${RAY_JOB_ADDRESS}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train \
    --resource "{\"draft\": [1, ${DRAFT_GPUS}]}" \
    --draft-backend-factory-path examples.specforge.train.offline_backend.create_backend \
    --custom-config-factory examples.specforge.train.build_dflash_config.build_config \
    --path-base-dir "${PWD}" \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${DATA_ARGS[@]}" \
    "${TRAIN_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${MISC_ARGS[@]}" \
    "${DRAFT_ARGS[@]}" \
    "${MONITOR_ARGS[@]}" \
    "$@" \
    2>&1 | tee "${SCRIPT_DIR}/log/${EXP_NAME}-${now}.log"
