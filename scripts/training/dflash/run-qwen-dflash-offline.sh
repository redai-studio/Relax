#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
model="${DFLASH_MODEL:-qwen3.5-4b}"
case "$model" in
    qwen3.5-4b) target=Qwen3.5-4B ;;
    qwen3.5-9b) target=Qwen3.5-9B ;;
    qwen3.5-35b-a3b) target=Qwen3.5-35B-A3B ;;
    *) echo "Unknown DFlash preset: $model" >&2; exit 2 ;;
esac
gpus="${DRAFT_GPUS:-8}"
id="${EXP_NAME:-$model-dflash-${gpus}xgpu-offline}"
out="${SAVE_DIR:?Set SAVE_DIR to the shared checkpoint root}/$id"
args=(--config "examples/specforge/configs/recipes/$model-dflash-offline.yaml"
      --path-base-dir "$PWD" --total-gpus "$gpus" --nproc-per-node "${DFLASH_GPUS_PER_NODE:-8}"
      --hf-checkpoint "${MODEL_DIR:?Set MODEL_DIR to the shared model root}/$target"
      --hidden-states-path "${DATA_DIR:?Set DATA_DIR to the shared feature root}/$model/data"
      --run-id "$id" --output-dir "$out")
[[ -z "${DRAFT_CONFIG:-}" ]] || args+=(--draft-config "$DRAFT_CONFIG")
resume="${RESUME_FROM-$out/$id-latest}"
if [[ -n "${RESUME_FROM:-}" || ( -n "$resume" && -e "$resume" ) ]]; then args+=(--resume-from "$resume"); fi
exec bash "$root/examples/specforge/submit.sh" "${args[@]}" "$@"
