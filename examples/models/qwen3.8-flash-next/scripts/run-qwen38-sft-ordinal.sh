#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Run on 32 SM103 GPUs. Set MODEL_DIR, DATA_DIR, SAVE_DIR and RAY_JOBS_ADDRESS.
# Set SAVE_INTERVAL=none for a benchmark without checkpoint writes.
# Usage: NUM_STEPS=30 bash run-qwen38-sft-ordinal.sh {128k-text|128k-mm|256k|512k|1m} [training args...]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RELAX_QSA_EXACT_FRESH_MODE=ordinal-full
export MEGATRON="${MEGATRON:-/root/Megatron-LM}"

case "${1:-}" in
    128k-text) # Standard messages reader, including the 0820 text corpus.
        export QWEN38_SFT_TEXT_READER=messages
        export GBS="${GBS:-512}" NUM_STEPS="${NUM_STEPS:-200}"
        recipe=128k-text-pp1
        ;;
    128k-mm) recipe=128k-mm-pp1 ;;
    256k) recipe=256k-mm-pp1 ;;
    512k) recipe=512k-pp1 ;;
    1m)
        export QWEN38_SFT_SEQ_LENGTH=1048576 QWEN38_SFT_MODALITY=multimodal QWEN38_SFT_1M_PP_SIZE=1
        recipe=32xgpu-muon
        ;;
    *) echo "Choose a Qwen3.8 ordinal SFT recipe: 128k-text, 128k-mm, 256k, 512k or 1m" >&2; exit 2 ;;
esac
export EXP_NAME="${EXP_NAME:-qwen38-sft-${1}-pp1-ordinal}"
shift
exec bash "${SCRIPT_DIR}/run-qwen38-sft-${recipe}.sh" "$@"
