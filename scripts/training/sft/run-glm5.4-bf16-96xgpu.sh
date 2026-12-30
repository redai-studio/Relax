#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Full-depth GLM-5.4 on 12 eight-GPU RDMA nodes. TP8 stays within a node.
# PP3 splits the prelude, recurrent region and coda across 26 / 28 / 24 layers.
# Export NCCL_IB_GID_INDEX and NVSHMEM_IB_GID_INDEX if the fabric requires a specific GID.
# The long-pack recipe uses the GLM Flash Megatron patch, FlashMLA and cuDNN DSA when available.
# MODEL_DIR=... DATA_DIR=... SAVE_DIR=... RAY_JOBS_ADDRESS=... SAVE_INTERVAL=0 \
#   bash scripts/training/sft/run-glm5.4-bf16-96xgpu.sh

set -eo pipefail
export GLM54_PP3=1
# Leave room for NCCL buffers allocated on the first gradient-norm reduction.
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run-glm5.4-bf16-128xgpu.sh" --empty-unused-memory-level 1 "$@"
