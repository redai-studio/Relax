#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Submit finite SpecForge DSpark offline training as Relax's standalone draft role.
# Usage:
#   bash scripts/entrypoint/ray-job.sh scripts/training/dspark/run-deepseek-v4-dspark-offline.sh
# Edit the grouped *_ARGS below for the default run. Set DSPARK_CONFIG explicitly
# to use an existing YAML instead (the grouped arguments are then ignored).
# Extra Relax arguments can be appended after the script path.
# The submit host, Ray driver and workers must share model/features/output paths.
# Grouped arguments travel with the Ray job; no intermediate workflow YAML is written.
# DRAFT_GPUS defaults to 32; nodes follow the RL/SFT convention of 8 GPUs per node.
# Ray selects the rendezvous address and port and validates the actual GPU placement.

set -ex
set -o pipefail

now=$(date "+%Y-%m-%d-%H:%M:%S")
echo "当前时间: $now"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
if [ -z "${RELAX_ENTRYPOINT_MODE:-}" ]; then
    source "${SCRIPT_DIR}/../../entrypoint/local.sh"
fi

EXP_DIR="${EXP_DIR:-${SCRIPT_DIR}/../../../../exps}"
MODEL_DIR="${MODEL_DIR:-${EXP_DIR}/pc_agent/models/090315_iter0299}"
DATA_DIR="${DATA_DIR:-${EXP_DIR}/pc_agent}"
HIDDEN_STATES_PATH="${HIDDEN_STATES_PATH:-${DATA_DIR}/features}"
DRAFT_CONFIG="${DRAFT_CONFIG:-${SCRIPT_DIR}/../../../examples/specforge/configs/deepseek-v4-flash-dspark-official.json}"
# Preserve exact resume by default. Set RESUME_FROM="" to start a fresh run.
RESUME_FROM="${RESUME_FROM-${EXP_DIR}/${RUN_ID}-latest}"

CKPT_ARGS=(
    --hf-checkpoint ${MODEL_DIR}/DeepSeek-V4-Flash-0731
    --run-id "${RUN_ID}"
    --export-format official_bundle
    --stages init train export
    #--resume-from "${RESUME_FROM}"
    --output-dir "${EXP_DIR}"
    --max-checkpoints 2
    --save-interval 200
)

MODEL_ARGS=(
    --target-dtype bfloat16
    --embedding-key embed.weight
    --lm-head-key head.weight
    --mask-token-id 128799
    --trust-remote-code
    --draft-config "${DRAFT_CONFIG}"
    # random supports custom depth/FFN width; from_target/from_official require matching weights.
    --draft-init from_official
    --main-proj-init identity-last
    --seed 42
    --draft-num-hidden-layers 3
    #--draft-block-size
    #--draft-moe-intermediate-size
)

DATA_ARGS=(
    --hidden-states-path ${HIDDEN_STATES_PATH}/data
    --is-preformatted
    # Compact feature record limit, not capture query length. Must cover the
    # maximum compact record length reported by capture (225008 for this corpus).
    --max-length 225008
    --chat-template deepseek-v4
    --dataloader-num-workers 2
)

PERF_ARGS=(
    --nproc-per-node "${DSPARK_GPUS_PER_NODE:-8}"
    --fsdp-sharding FULL_SHARD
    --no-fsdp-no-sync-grad-accum #能不能改为true false
    --attention-backend native
)

# Omit --max-steps to calculate it on the training nodes from the feature count,
# actual DP topology and the batch/epoch/accumulation settings below.
TRAIN_ARGS=(
    --num-epochs 6
    --batch-size 1
    --num-anchors 2048
    --loss-decay-gamma 4.0
    --accumulation-steps 1
    --dspark-ce-loss-alpha 0.1
    --dspark-l1-loss-alpha 0.9
    --dspark-confidence-head-alpha 1.0
)

OPTIMIZER_ARGS=(
    --lr 3.0e-5
    --max-grad-norm 0.5
    --lr-warmup-ratio 0.03
    --optimizer-cpu-offload
)

MISC_ARGS=(
    --log-interval 1
)

DRAFT_GPUS="${DRAFT_GPUS:-32}"

DRAFT_ARGS=(
    --aux-layer-ids 40 41 42
    --context-length 4096
)

mkdir -p log
stdbuf -oL -eL ray job submit ${RAY_NO_WAIT:+--no-wait} --address="http://127.0.0.1:8265" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train \
    --resource '{"draft": [1, 8]}' \
    --draft-backend-factory-path examples.specforge.train.offline_backend.create_backend \
    --custom-config-factory examples.specforge.train.build_offline_config.build_config \
    --path-base-dir "${PWD}" \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${DATA_ARGS[@]}" \
    "${TRAIN_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${MISC_ARGS[@]}" \
    "${DRAFT_ARGS[@]}" \
    "$@" \
    2>&1 | tee "log/deepseek-v4-dspark-offline-${now}.log"
