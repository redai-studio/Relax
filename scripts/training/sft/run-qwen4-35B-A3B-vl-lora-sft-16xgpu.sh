#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen4 language LoRA on 2 x 8 GPUs. Set MODEL_DIR, DATA_DIR (containing train.jsonl) and optionally SAVE_DIR.
# Resume training from SAVE_DIR/native and use the merged SAVE_DIR/hf-{rollout_id} for inference.
set -euo pipefail

export RELAX_LORA_SHARE_EXPERT_ADAPTERS=false
export RELAX_LORA_EXCLUDE_FROZEN_MODULES=true
export SUBMISSION_ID="${SUBMISSION_ID:-qwen4-vl-lora-sft-$(date +%Y%m%d-%H%M%S)}"
save_args=()
if [[ -n "${SAVE_DIR:-}" ]]; then
    save_args=(--save-lora-only)
else
    for arg in "$@"; do
        case "$arg" in
            --save|--save=*) save_args=(--save-lora-only); break ;;
        esac
    done
fi
exec bash "$(dirname "${BASH_SOURCE[0]}")/run-qwen4-35B-A3B-vl-sft-16xgpu.sh" \
    --lora-scope language --lora-rank 16 --lora-alpha 64 --lora-dropout 0 \
    --lora-target-modules linear_qkv linear_proj in_proj out_proj linear_fc1 linear_fc2 output_layer \
    --lora-merge-mode "${save_args[@]}" --no-gradient-accumulation-fusion "$@"
