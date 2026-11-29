#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Run on 32 SM103 GPUs. Set MODEL_DIR, DATA_DIR, SAVE_DIR and RAY_JOBS_ADDRESS.
# Set SAVE_INTERVAL=none for a benchmark without checkpoint writes.
# Usage: NUM_STEPS=30 bash run-qwen38-sft-ordinal.sh {128k-text|128k-mm|256k|512k|1m} [training args...]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MEGATRON="${MEGATRON:-/root/Megatron-LM}"
export QWEN38_SFT_ORDINAL_RECIPE="${1:-}"
case "${QWEN38_SFT_ORDINAL_RECIPE}" in
    128k-text|128k-mm)
        export QWEN38_SFT_MODALITY=multimodal
        # The 0820 text corpus uses the standard messages reader.
        if [[ "$1" == 128k-text ]]; then export QWEN38_SFT_MODALITY=text; fi
        export GBS="${GBS:-512}" NUM_STEPS="${NUM_STEPS:-200}"
        export LR_DECAY_ITERS="${LR_DECAY_ITERS:-2023}" SEED="${SEED:-1234}"
        ;;
    256k|512k|1m)
        export QWEN38_SFT_MODALITY=multimodal
        steps=50
        if [[ "$1" == 512k ]]; then steps=200; fi
        export GBS="${GBS:-32}" NUM_STEPS="${NUM_STEPS:-${steps}}"
        export LR_DECAY_ITERS="${LR_DECAY_ITERS:-200}" SEED="${SEED:-9714}"
        ;;
    *) echo "Choose a Qwen3.8 ordinal SFT recipe: 128k-text, 128k-mm, 256k, 512k or 1m" >&2; exit 2 ;;
esac
export EXP_NAME="${EXP_NAME:-qwen38-sft-${1}-pp1-ordinal}"
shift
exec bash "${SCRIPT_DIR}/run-qwen38-sft-32xgpu-muon.sh" "$@"
