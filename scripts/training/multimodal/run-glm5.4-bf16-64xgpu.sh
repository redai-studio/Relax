#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# GLM-5.4 BF16 multimodal GRPO with a frozen vision tower and projection.
# The 64-GPU layout targets the reduced, two-pass model. Run on an existing
# Ray cluster with the GLM-5 Hybrid Megatron Bridge, TileLang, DeepEP and SGLang 0.5.21.
# MODEL_DIR=... DATA_DIR=... SAVE_DIR=... RAY_JOBS_ADDRESS=... NUM_ROLLOUT=3 SAVE_INTERVAL=3 \
#   bash scripts/training/multimodal/run-glm5.4-bf16-64xgpu.sh
# Keep EXP_NAME and SAVE_DIR to resume a native checkpoint.

set -eo pipefail
export GLM54_REDUCED=1
export NUM_ROLLOUT="${NUM_ROLLOUT:-3}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-3}"
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run-glm5.4-bf16-128xgpu.sh" "$@"
