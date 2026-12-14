#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Reuse Qwen4 VL training with full-text CPT supervision.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
export SUBMISSION_ID=${SUBMISSION_ID:-qwen4-vl-cpt-$(date +%Y%m%d-%H%M%S)}
exec bash "$ROOT/scripts/training/sft/run-qwen4-35B-A3B-vl-sft-16xgpu.sh" \
    --sft-training-mode cpt --sft-cpt-template multimodal \
    --sft-oversize-strategy skip "$@"
