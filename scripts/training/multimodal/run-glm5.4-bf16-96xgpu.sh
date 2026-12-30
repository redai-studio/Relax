#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# GLM-5.4 BF16 GRPO on 12 eight-GPU nodes. TP8/PP3/EP32 shares 96 GPUs
# with three TP32/EP32 rollout engines. Each engine needs four complete nodes.
# MODEL_DIR=... DATA_DIR=... SAVE_DIR=... RAY_JOBS_ADDRESS=... NUM_ROLLOUT=2 SAVE_INTERVAL=0 \
#   bash scripts/training/multimodal/run-glm5.4-bf16-96xgpu.sh

set -eo pipefail
# Leave room for NCCL buffers on the first gradient-norm reduction.
export ACTOR_GPUS=96
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run-glm5.4-bf16-128xgpu.sh" --empty-unused-memory-level 1 "$@"
