#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Opt-in Qwen4 LoRA activation offload. See the SFT guide for host memory requirements.
# Optional fixed-shape pooling for packed QSA inputs:
# export RELAX_QWEN38_QSA_CPU_LAYOUT=1
# Optional parallel host registration. Merge with any existing PyTorch allocator settings.
# export PYTORCH_ALLOC_CONF=pinned_use_cuda_host_register:True,pinned_num_register_threads:8
set -euo pipefail

export SEQ_LENGTH=${SEQ_LENGTH:-8192}
export GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-8}
export NUM_STEPS=${NUM_STEPS:-12}
export SUBMISSION_ID=${SUBMISSION_ID:-qwen4-lora-activation-offload-$(date +%Y%m%d-%H%M%S)}

exec bash "$(dirname "${BASH_SOURCE[0]}")/run-qwen4-35B-A3B-vl-lora-sft-16xgpu.sh" \
    --resource '{"sft":[1,0],"actor":[1,8]}' \
    --actor-num-nodes 1 \
    --tensor-model-parallel-size 2 \
    --pipeline-model-parallel-size 1 \
    --freeze-params-name-list 'per_layer_embedding\.ple_embedding\.ngram_embedding\.weight$' \
    --qsa-indexer-loss-coeff 0 \
    --enable-mtp-training \
    --mtp-num-layers 1 \
    --mtp-detach-paths none \
    --manual-gc \
    --manual-gc-interval 5 \
    --checkpoint-offload-mib 65536 \
    "$@"
