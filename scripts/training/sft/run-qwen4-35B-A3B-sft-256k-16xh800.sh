#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen4 text SFT on 2 x 8 H800. Set MODEL_DIR and DATA_PATH (JSONL with messages).
# Both workers need DeepEP and the Megatron patch with TP1 sharded PLE support.
set -euo pipefail

export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-256}"
export NUM_STEPS="${NUM_STEPS:-30}"
export SEQ_LENGTH="${SEQ_LENGTH:-262144}"
export RELAX_SKIP_CLUSTER_CLEANUP="${RELAX_SKIP_CLUSTER_CLEANUP:-1}"
export SUBMISSION_ID="${SUBMISSION_ID:-qwen4-sft-256k-$(date +%Y%m%d-%H%M%S)}"
CP_SIZE=8

SFT_ARGS=(
    --multimodal-keys null
    --max-tokens-per-gpu "$((SEQ_LENGTH / CP_SIZE))"
    --sft-oversize-strategy skip
    --sft-max-in-flight-steps 2
    --sft-prefetch-num-workers 1
    --sft-prefetch-buffer-size 2
    --sft-prefetch-chunk-size 1
    --sft-logits-chunk-size 2048
)

PARALLEL_ARGS=(
    --tensor-model-parallel-size 1
    --context-parallel-size "$CP_SIZE"
    --linear-cp-mode headwise
    --overlap-grad-reduce
    --overlap-param-gather
    --overlap-cpu-optimizer-d2h-h2d
)

MOE_ARGS=(
    --moe-token-dispatcher-type flex
    --moe-flex-dispatcher-backend deepep
    --moe-flex-dispatcher-num-sms 48
    --moe-shared-expert-overlap
)

# The base launcher passes one environment map to all Megatron actors.
train_env=$(python3 - <<'PY'
import json
import os

env = {
    "QWEN38_PLE_CPU_OFFLOAD": "1",
    "RELAX_QWEN38_PLE_SHARDED": "1",
    "MCORE_QSA_SPARSE_BACKEND": "flex",
    "INDEXER_ROPE_NEOX_STYLE": "0",
    "RELAX_QWEN38_QSA_FUSED_SELECTOR": "1",
    "RELAX_QWEN38_QSA_FUSED_ATTENTION": "triton_v2",
    "RELAX_QWEN38_QSA_LOCAL_QUERY": "1",
    "RELAX_QWEN38_HC_FUSED_COMBINE": "1",
    "RELAX_QWEN38_HC_TRITON_MIX": "1",
    "RELAX_QWEN38_FLA_CONV_CACHE_REUSE": "1",
    "RELAX_QWEN38_GDN_OUTPUT_SAFE_CONFIG": "1",
    "NVTE_USE_CUTLASS_GROUPED_GEMM": "1",
    "CUBLASLT_HEURISTICS_CACHE_CAPACITY": "32768",
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
}
for name in ("NCCL_IB_DISABLE", "NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME"):
    if name in os.environ:
        env[name] = os.environ[name]
print(json.dumps(env))
PY
)

exec bash "$(dirname "${BASH_SOURCE[0]}")/run-qwen4-35B-A3B-vl-sft-16xgpu.sh" \
    "${SFT_ARGS[@]}" \
    "${PARALLEL_ARGS[@]}" \
    "${MOE_ARGS[@]}" \
    --train-env-vars "$train_env" \
    "$@"
