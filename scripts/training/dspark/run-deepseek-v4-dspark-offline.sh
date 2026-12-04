#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
if [[ -n "${DSPARK_CONFIG:-}" ]]; then
    args=(--config "$DSPARK_CONFIG" --path-base-dir "$PWD")
    [[ -z "${DRAFT_GPUS:-}" ]] || args+=(--total-gpus "$DRAFT_GPUS")
else
    exp="${EXP_DIR:-$root/../exps}"
    data="${DATA_DIR:-$exp/pc_agent}"
    id="${RUN_ID:-deepseek-v4-dspark-offline}"
    args=(--config examples/specforge/configs/recipes/deepseek-v4-dspark-offline.yaml
          --path-base-dir "$PWD" --total-gpus "${DRAFT_GPUS:-8}" --nproc-per-node "${DSPARK_GPUS_PER_NODE:-8}"
          --hf-checkpoint "${MODEL_DIR:-$exp/pc_agent/models/090315_iter0299}/DeepSeek-V4-Flash-0731"
          --hidden-states-path "${HIDDEN_STATES_PATH:-$data/features}/data"
          --draft-init "${DRAFT_INIT:-from_official}" --draft-num-hidden-layers 3
          --num-anchors 2048 --loss-decay-gamma 4 --run-id "$id" --output-dir "$exp")
    [[ -z "${DRAFT_CONFIG:-}" ]] || args+=(--draft-config "$DRAFT_CONFIG")
    resume="${RESUME_FROM-$exp/$id-latest}"
    if [[ -n "${RESUME_FROM:-}" || ( -n "$resume" && -e "$resume" ) ]]; then args+=(--resume-from "$resume"); fi
fi
exec bash "$root/examples/specforge/submit.sh" "${args[@]}" "$@"
