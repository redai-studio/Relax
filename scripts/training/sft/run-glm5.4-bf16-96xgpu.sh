#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Full-depth GLM-5.4 on 12 eight-GPU RDMA nodes. TP8 stays within a node.
# PP3 splits the prelude, recurrent region and coda across 26 / 28 / 24 layers.
# Export NCCL_IB_GID_INDEX and NVSHMEM_IB_GID_INDEX if the fabric requires a specific GID.
# FlashMLA accelerates the 64-head query shards on supported GPUs.
# Set RELAX_GLM54_SHARED_EXPERT_WEIGHT_GATHER=1 with the GLM Flash Megatron patch from PR #1120.
# RELAX_GLM54_MOE_REPLAY=1 skips the checkpoint tail with the GLM Flash DeepEP replay patch.
# RELAX_GLM54_LOCAL_MLA=1 gathers projection weights for long packs and requires shared expert weight gather.
# RELAX_GLM54_DSA_CUDNN_BWD=1 uses cuDNN DSA for sparse attention backward with FlashMLA forward.
# MODEL_DIR=... DATA_DIR=... SAVE_DIR=... RAY_JOBS_ADDRESS=... SAVE_INTERVAL=0 \
#   bash scripts/training/sft/run-glm5.4-bf16-96xgpu.sh

set -eo pipefail
export GLM54_PP3=1
# Leave room for NCCL buffers allocated on the first gradient-norm reduction.
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run-glm5.4-bf16-128xgpu.sh" --empty-unused-memory-level 1 "$@"
