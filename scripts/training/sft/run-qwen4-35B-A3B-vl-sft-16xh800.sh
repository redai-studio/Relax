#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen4 VL SFT on H800. Set MODEL_DIR, DATA_DIR (train.jsonl) and optionally SAVE_DIR.
# The default 16xh800 profile uses 2 x 8 GPUs with fused QSA attention and selector.
# The 32xh800 profile uses 4 x 8 GPUs, disables thinking and uses cosine LR decay.
# All four nodes need DeepEP, UltraEP and Megatron with sharded PLE.
# For two passes over 34,616 rows at GBS 256, run
# QWEN4_VL_PROFILE=32xh800 NUM_STEPS=271 SAVE_INTERVAL=136 bash scripts/training/sft/run-qwen4-35B-A3B-vl-sft-16xh800.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-256}"
export NUM_STEPS="${NUM_STEPS:-25}"

profile="${QWEN4_VL_PROFILE:-16xh800}"
case "$profile" in
    16xh800)
        train_args=(
            --tensor-model-parallel-size 2
            --pipeline-model-parallel-size 4
            --expert-model-parallel-size 4
        )
        ;;
    32xh800)
        export SEQ_LENGTH="${SEQ_LENGTH:-40960}"
        export LR="${LR:-5e-6}"
        export RELAX_SKIP_CLUSTER_CLEANUP="${RELAX_SKIP_CLUSTER_CLEANUP:-1}"

        CP_SIZE=2
        if [[ ! $SEQ_LENGTH =~ ^[1-9][0-9]*$ ]] || (( SEQ_LENGTH % CP_SIZE != 0 )); then
            echo "SEQ_LENGTH must be positive and divisible by CP_SIZE=$CP_SIZE" >&2
            exit 1
        fi

        train_args=(
            --actor-num-nodes 4
            --resource '{"sft":[1,0],"actor":[1,32]}'
            --apply-chat-template-kwargs '{"enable_thinking":false}'
            --sft-prefetch-num-workers 8
            --sft-max-in-flight-steps 2

            --tensor-model-parallel-size 1
            --pipeline-model-parallel-size 2
            --context-parallel-size "$CP_SIZE"
            --linear-cp-mode headwise
            --max-tokens-per-gpu "$((SEQ_LENGTH / CP_SIZE))"
            --expert-model-parallel-size 8
            --expert-tensor-parallel-size 1

            --moe-token-dispatcher-type flex
            --moe-flex-dispatcher-backend deepep
            --moe-flex-dispatcher-num-sms 48
            --moe-shared-expert-overlap
            --moe-enable-ultraep
            --moe-num-redundant-experts-per-rank 2

            --lr-decay-style cosine
            --lr-warmup-fraction 0.03
            --min-lr "${MIN_LR:-5e-7}"
        )
        if [[ -n "${SAVE_DIR:-}" && -n "${SAVE_INTERVAL:-}" ]]; then
            train_args+=(--save-interval "$SAVE_INTERVAL")
        fi
        ;;
    *)
        echo "QWEN4_VL_PROFILE must be 16xh800 or 32xh800" >&2
        exit 2
        ;;
esac

# --train-env-vars replaces the base launcher's map, so include its actor settings.
train_env=$(python3 - "$profile" <<'PYENV'
import json
import os
import sys

profile = sys.argv[1]
if profile == "16xh800":
    env = {
        "QWEN38_PLE_CPU_OFFLOAD": "1",
        "MCORE_QSA_SPARSE_BACKEND": "flex",
        "NVTE_USE_CUTLASS_GROUPED_GEMM": "1",
        "INDEXER_ROPE_NEOX_STYLE": "0",
        "RELAX_QWEN38_QSA_FUSED_ATTENTION": "triton_v2",
        "RELAX_QWEN38_HC_FUSED_COMBINE": "1",
        "RELAX_QWEN38_QSA_FUSED_SELECTOR": "1",
    }
else:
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
        "QWEN38_DOSA_INTERVAL_CONFIG": json.dumps(
            {
                "coarse_rows": 128,
                "coarse_keys": 128,
                "chunk_rows": 1024,
                "compact_tile": 1024,
                "refine_tile": 64,
                "capacity": 256,
                "half_scores": True,
                "boundary_reuse_topk": True,
            }
        ),
        "RELAX_QWEN38_HC_FUSED_COMBINE": "1",
        "RELAX_QWEN38_HC_TRITON_MIX": "1",
        "RELAX_QWEN38_FLA_CONV_CACHE_REUSE": "1",
        "RELAX_QWEN38_GDN_OUTPUT_SAFE_CONFIG": "1",
        "NVTE_USE_CUTLASS_GROUPED_GEMM": "1",
        "CUBLASLT_HEURISTICS_CACHE_CAPACITY": "32768",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "RELAX_SFT_SELECTIVE_LOGITS": "1",
        "RELAX_SFT_SELECTIVE_MULTIMODAL_LOGITS": "1",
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
if profile == "32xh800" and "NCCL_NVLS_ENABLE" in os.environ:
    env["NCCL_NVLS_ENABLE"] = os.environ["NCCL_NVLS_ENABLE"]
print(json.dumps(env))
PYENV
)

train_args+=(
    --overlap-grad-reduce
    --overlap-param-gather
    --overlap-cpu-optimizer-d2h-h2d
    --train-env-vars "$train_env"
)

exec bash "$SCRIPT_DIR/run-qwen4-35B-A3B-vl-sft-16xgpu.sh" "${train_args[@]}" "$@"
