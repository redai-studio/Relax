#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Experimental single-node LoRA benchmark. Set MODEL_DIR, DATA_DIR (contains train.jsonl)
# and optionally SAVE_DIR. The default reserves 64 GiB of pinned host memory per GPU.
# Use for short comparisons: optimizer update parity is still under investigation.
set -euo pipefail

export RELAX_CHECKPOINT_OFFLOAD_MAX_MIB=${RELAX_CHECKPOINT_OFFLOAD_MAX_MIB:-65536}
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
    --custom-megatron-before-train-step-hook-path relax.models.qwen4.checkpoint_offload.install \
    "$@"
