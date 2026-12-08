#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen4 SFT on 2 x 8 H800 with fused QSA attention, selector and HC combine.
# Set MODEL_DIR, DATA_DIR (train.jsonl) and optionally SAVE_DIR as in the standard 16-GPU launcher.
set -euo pipefail

export RELAX_QWEN38_QSA_FUSED_ATTENTION=triton_v2
export RELAX_QWEN38_HC_FUSED_COMBINE=1
export RELAX_QWEN38_QSA_FUSED_SELECTOR=1
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-256}"
export NUM_STEPS="${NUM_STEPS:-25}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/run-qwen4-35B-A3B-vl-sft-16xgpu.sh" \
    --tensor-model-parallel-size 2 --pipeline-model-parallel-size 4 --expert-model-parallel-size 4 \
    --overlap-grad-reduce --overlap-param-gather --overlap-cpu-optimizer-d2h-h2d "$@"
