#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Preserve the DeepEPv2 projection-only recipe and its checkpoint namespace.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
export EXPERT_BACKEND=deepepv2
export Q38_MTP="${Q38_MTP:-0}"
export PROFILE="${PROFILE:-0}"
export TRAIN_STEPS="${TRAIN_STEPS:-30}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-$TRAIN_STEPS}"
export EXP_NAME="${EXP_NAME:-q38-128k-proj-${PRECISION:-fp8}-mtp${Q38_MTP}}"
exec bash "${RELAX}/examples/models/qwen3.8-flash-next/scripts/run-qwen38-flash-next-fp8-32xgpu-blackwell.sh" "$@"
