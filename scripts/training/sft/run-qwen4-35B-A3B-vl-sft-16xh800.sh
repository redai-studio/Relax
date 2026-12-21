#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen4 VL SFT on 2 x 8 H800 by default. Set ACTOR_GPUS=32 to use 4 x 8 H800.
# Set MODEL_DIR, DATA_DIR (train.jsonl) and optionally SAVE_DIR.
# Each node needs DeepEP, UltraEP and Megatron with sharded PLE.
set -euo pipefail

export RELAX_SKIP_CLUSTER_CLEANUP="${RELAX_SKIP_CLUSTER_CLEANUP:-1}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-256}"
export NUM_STEPS="${NUM_STEPS:-25}"
export SEQ_LENGTH="${SEQ_LENGTH:-40960}"
ACTOR_GPUS="${ACTOR_GPUS:-16}"
if [[ "$ACTOR_GPUS" != 16 && "$ACTOR_GPUS" != 32 ]]; then
    echo "ACTOR_GPUS must be 16 or 32" >&2
    exit 1
fi

CP_SIZE=2
if [[ ! $SEQ_LENGTH =~ ^[1-9][0-9]*$ ]] || (( SEQ_LENGTH % CP_SIZE != 0 )); then
    echo "SEQ_LENGTH must be positive and divisible by CP_SIZE=$CP_SIZE" >&2
    exit 1
fi

RESOURCE_ARGS=(
    --resource "{\"sft\":[1,0],\"actor\":[1,$ACTOR_GPUS]}"
    --actor-num-nodes "$((ACTOR_GPUS / 8))"
    --actor-num-gpus-per-node 8
)

SFT_ARGS=(
    --sft-prefetch-num-workers 8
    --sft-max-in-flight-steps 2
    --max-tokens-per-gpu "$((SEQ_LENGTH / CP_SIZE))"
)

PARALLEL_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 2
    --context-parallel-size "$CP_SIZE"
    --linear-cp-mode headwise
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --overlap-grad-reduce
    --overlap-param-gather
)

MOE_ARGS=(
    --moe-token-dispatcher-type flex
    --moe-flex-dispatcher-backend deepep
    --moe-flex-dispatcher-num-sms 48
    --moe-shared-expert-overlap
    --moe-enable-ultraep
    --moe-num-redundant-experts-per-rank 2
)

OPTIMIZER_ARGS=(
    --overlap-cpu-optimizer-d2h-h2d
)

# Keep the base VL template and learning rate schedule for existing 16-GPU runs.
if [[ "$ACTOR_GPUS" == 32 ]]; then
    export LR="${LR:-5e-6}"
    SFT_ARGS+=(--apply-chat-template-kwargs '{"enable_thinking":false}')
    OPTIMIZER_ARGS+=(
        --lr-decay-style cosine
        --lr-warmup-fraction 0.03
        --min-lr "${MIN_LR:-5e-7}"
    )
fi

# --train-env-vars replaces the base launcher's map, so include its actor settings.
train_env=$(python3 - <<'PYENV'
import json
import os

env = {
    "QWEN38_PLE_CPU_OFFLOAD": "1",
    "RELAX_QWEN38_PLE_SHARDED": "1",
    "INDEXER_ROPE_NEOX_STYLE": "0",
    # Hopper QSA: DoSA selection, grouped CP attention and CSR backward.
    "MCORE_QSA_SPARSE_BACKEND": "id_sparse",
    "RELAX_QWEN38_QSA_COMMUNITY_BACKEND": "mixed",
    "RELAX_QWEN38_QSA_CP": "1",
    "RELAX_QWEN38_QSA_MIXED_LONG_BACKEND": "grouped_cp",
    "RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD": "1",
    "RELAX_QWEN38_QSA_GROUPED_BACKWARD_BLOCK_K": "32",
    "RELAX_QWEN38_QSA_GROUPED_BACKWARD_STAGES": "3",
    "RELAX_QWEN38_QSA_FUSED_SELECTOR": "0",
    "RELAX_QWEN38_QSA_FUSED_ATTENTION": "0",
    "RELAX_QWEN38_QSA_LOCAL_QUERY": "1",
    "RELAX_QWEN38_QSA_CPU_LAYOUT": "1",
    "RELAX_QWEN38_QSA_SPARSE_BLOCKMASK": "1",
    "RELAX_QWEN38_QSA_RECOMPUTE_REPLAY": "1",
    "RELAX_QWEN38_QSA_SELECTOR_BACKEND": "dosa",
    "QWEN38_DOSA_VARIANT": "boundary",
    "QWEN38_DOSA_INTERVAL_CONFIG": json.dumps({
        "coarse_rows": 128,
        "coarse_keys": 128,
        "chunk_rows": 1024,
        "compact_tile": 1024,
        "refine_tile": 64,
        "capacity": 256,
        "half_scores": True,
        "boundary_reuse_topk": True,
    }),
    "RELAX_QWEN38_HC_FUSED_COMBINE": "1",
    "RELAX_QWEN38_HC_TRITON_MIX": "1",
    "RELAX_QWEN38_FLA_CONV_CACHE_REUSE": "1",
    "RELAX_QWEN38_GDN_OUTPUT_SAFE_CONFIG": "1",
    "NVTE_USE_CUTLASS_GROUPED_GEMM": "1",
    "CUBLASLT_HEURISTICS_CACHE_CAPACITY": "32768",
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    "RELAX_SFT_SELECTIVE_LOGITS": "1",
    # Zigzag CP2 supports selective logits for text only. Image microbatches require #1061.
    "RELAX_SFT_SELECTIVE_MULTIMODAL_LOGITS": "1",
}
for name in (
    "NCCL_IB_DISABLE",
    "NCCL_SOCKET_IFNAME",
    "GLOO_SOCKET_IFNAME",
    "RELAX_LORA_SHARE_EXPERT_ADAPTERS",
    "RELAX_LORA_EXCLUDE_FROZEN_MODULES",
    "NCCL_NVLS_ENABLE",
):
    if name in os.environ:
        env[name] = os.environ[name]
print(json.dumps(env))
PYENV
)

if [[ -n "${SAVE_DIR:-}" && -n "${SAVE_INTERVAL:-}" ]]; then
    set -- --save-interval "$SAVE_INTERVAL" "$@"
fi

exec bash "$(dirname "${BASH_SOURCE[0]}")/run-qwen4-35B-A3B-vl-sft-16xgpu.sh" \
    "${RESOURCE_ARGS[@]}" \
    "${SFT_ARGS[@]}" \
    "${PARALLEL_ARGS[@]}" \
    "${MOE_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    --train-env-vars "$train_env" \
    "$@"
