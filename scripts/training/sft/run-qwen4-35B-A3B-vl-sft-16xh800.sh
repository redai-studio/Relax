#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen4 SFT on 2 x 8 H800 with fused QSA attention, selector and HC combine.
# Set MODEL_DIR, DATA_DIR (train.jsonl) and optionally SAVE_DIR as in the standard 16-GPU launcher.
set -euo pipefail

# --train-env-vars replaces the base launcher's map, so include its actor settings.
train_env=$(python3 - <<'PYENV'
import json
import os

env = {
    "QWEN38_PLE_CPU_OFFLOAD": "1",
    "MCORE_QSA_SPARSE_BACKEND": "flex",
    "NVTE_USE_CUTLASS_GROUPED_GEMM": "1",
    "INDEXER_ROPE_NEOX_STYLE": "0",
    "RELAX_QWEN38_QSA_FUSED_ATTENTION": "triton_v2",
    "RELAX_QWEN38_HC_FUSED_COMBINE": "1",
    "RELAX_QWEN38_QSA_FUSED_SELECTOR": "1",
}
for name in (
    "NCCL_IB_DISABLE",
    "NCCL_SOCKET_IFNAME",
    "GLOO_SOCKET_IFNAME",
    "RELAX_LORA_SHARE_EXPERT_ADAPTERS",
    "RELAX_LORA_EXCLUDE_FROZEN_MODULES",
):
    if name in os.environ:
        env[name] = os.environ[name]
print(json.dumps(env))
PYENV
)

export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-256}"
export NUM_STEPS="${NUM_STEPS:-25}"

train_args=(
    --tensor-model-parallel-size 2
    --pipeline-model-parallel-size 4
    --expert-model-parallel-size 4

    --overlap-grad-reduce
    --overlap-param-gather
    --overlap-cpu-optimizer-d2h-h2d
    --train-env-vars "$train_env"
)

exec bash "$(dirname "${BASH_SOURCE[0]}")/run-qwen4-35B-A3B-vl-sft-16xgpu.sh" "${train_args[@]}" "$@"
