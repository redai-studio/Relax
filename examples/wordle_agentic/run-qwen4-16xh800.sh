#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen4-35B-A3B Agentic GRPO on an existing two-node Ray cluster.
# See README.md for the TextArena environment and offline NLTK data.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$SCRIPT_DIR/../.."
: "${MODEL_DIR:?Set MODEL_DIR to the Qwen4-35B-A3B checkpoint}"
: "${SAVE_DIR:?Set SAVE_DIR to a fresh shared output directory}"
export RAY_ADDRESS="${RAY_ADDRESS:-auto}"
source scripts/models/qwen4-35B-A3B.sh

# Follow the native Qwen4 DAPO recipe for colocated PLE, QSA and BF16 training.
export QWEN38_PLE_CPU_OFFLOAD=0
export RELAX_QWEN38_PLE_STREAMED=0
export RELAX_QWEN38_FP32_ROUTER=1
export RELAX_QWEN38_QSA_SPARSE_BLOCKMASK=1
export RELAX_QWEN38_QSA_LOCAL_QUERY=1
export RELAX_QWEN38_QSA_RECOMPUTE_REPLAY=1
export RELAX_QWEN38_FLA_CONV_CACHE_REUSE=1
export RELAX_QWEN38_QSA_FUSED_SELECTOR=1
export RELAX_QWEN38_QSA_FUSED_ATTENTION=triton_v2
export RELAX_QWEN38_QSA_SELECTOR_BACKEND=torch
export RELAX_QWEN38_QSA_CP=0
export MCORE_QSA_SPARSE_BACKEND=flex

export NVTE_FLASH_ATTN_V2=1
export NVTE_FLASH_ATTN_V3=0
export NVTE_FLASH_ATTN_V4=0
export NVTE_USE_CUTLASS_GROUPED_GEMM=1
export SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0
export NCCL_P2P_PXN_LEVEL=0
export SGLANG_TIMEOUT_KEEP_ALIVE="${SGLANG_TIMEOUT_KEEP_ALIVE:-60}"

propagate=(
    QWEN38_PLE_CPU_OFFLOAD
    MCORE_QSA_SPARSE_BACKEND
    NCCL_P2P_PXN_LEVEL
    SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM
    SGLANG_TIMEOUT_KEEP_ALIVE
    "${!RELAX_QWEN38_@}"
    "${!NVTE_@}"
)
export RELAX_PROPAGATE_ENV_VARS="$(IFS=,; echo "${propagate[*]}")"

BUDGET=4096
WORDLE_PYTHON=${WORDLE_PYTHON:-python3}
printf -v AGENT_COMMAND '%q agent.py' "$WORDLE_PYTHON"
AGENT_ENV=("WORDLE_TOKEN_BUDGET=$BUDGET")
if [[ -n "${NLTK_DATA:-}" ]]; then
    AGENT_ENV+=("NLTK_DATA=$NLTK_DATA")
fi

ROLLOUT_ARGS=(
    --prompt-data "$SAVE_DIR/wordle.jsonl"
    --input-key prompt
    --metadata-key metadata
    --rollout-shuffle
    --balance-data
    --num-rollout "${NUM_ROLLOUT:-3}"
    --rollout-batch-size 16
    --n-samples-per-prompt 8
    --global-batch-size 128
    --rollout-max-prompt-len 2048
    --rollout-max-context-len 6144
    --rollout-max-response-len "$BUDGET"
    --rollout-temperature 0.8
    --rollout-top-p 1.0
    --rollout-top-k -1
    --rollout-seed 42
)

AGENTIC_ARGS=(
    --use-agentic-rollout
    --agent-command "$AGENT_COMMAND"
    --agent-cwd "$SCRIPT_DIR"
    --agent-env "${AGENT_ENV[@]}"
    --agentic-reasoning-parser qwen3
    --agentic-tool-call-parser qwen3_coder
    --agentic-session-shard-count 2
    --agentic-concurrency 16
    --agent-timeout 3600
    --dump-agentic-obs "$SAVE_DIR/agentic-obs"
)

CKPT_ARGS=(
    --hf-checkpoint "$MODEL_DIR"
    --trust-remote-code
    --megatron-to-hf-mode bridge
)

RESOURCE_ARGS=(
    --resource '{"actor":[1,16],"rollout":[1,16]}'
    --colocate
    --max-staleness 0
    --actor-num-nodes 2
    --actor-num-gpus-per-node 8
    --num-data-storage-units 2
)

PARALLEL_ARGS=(
    --tensor-model-parallel-size 2
    --pipeline-model-parallel-size 2
    --context-parallel-size 1
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --sequence-parallel
    --moe-token-dispatcher-type alltoall
    --moe-grouped-gemm
)

PERF_ARGS=(
    --micro-batch-size 1
    --use-dynamic-batch-size
    --max-tokens-per-gpu 6144
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
)

TRAIN_ARGS=(
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list 'self_attention\.indexer\.' '(^|\.)per_layer_embedding\.ple_embedding\.ngram_embedding\.weight$'
    --mtp-num-layers 0
    --no-rope-fusion
    --bf16
    --attention-backend flash
    --attention-dropout 0
    --hidden-dropout 0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
)

MOE_LOSS_ARGS=(
    # Override the auxiliary loss defaults from the shared Qwen4 model script.
    --moe-router-load-balancing-type none
    --moe-aux-loss-coeff 0
)

GRPO_ARGS=(
    --advantage-estimator grpo
    --calculate-per-token-loss
    --eps-clip 0.2
    --eps-clip-high 0.28
    --entropy-coef 0
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-6
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --clip-grad 1.0
    --use-precision-aware-optimizer
    --optimizer-cpu-offload
    --overlap-cpu-optimizer-d2h-h2d
)

SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 4
    --sglang-ep-size 4
    --sglang-load-format dummy
    --sglang-router-policy round_robin
    --sglang-mem-fraction-static 0.65
    --sglang-context-length 6144
    --sglang-kv-cache-dtype bfloat16
    --sglang-moe-runner-backend triton
    --sglang-cuda-graph-backend-decode full
    --sglang-cuda-graph-backend-prefill disabled
    --sglang-cuda-graph-max-bs-decode 64
    --sglang-max-running-requests 64
)

args=(
    "${MODEL_ARGS[@]}"
    "${ROLLOUT_ARGS[@]}"
    "${AGENTIC_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${RESOURCE_ARGS[@]}"
    "${PARALLEL_ARGS[@]}"
    "${PERF_ARGS[@]}"
    "${TRAIN_ARGS[@]}"
    "${MOE_LOSS_ARGS[@]}"
    "${GRPO_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    "${SGLANG_ARGS[@]}"
    "$@"
)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' python3 -m relax.entrypoints.train "${args[@]}"
    printf '\n'
    exit 0
fi

mkdir -p "$SAVE_DIR"
"$WORDLE_PYTHON" "$SCRIPT_DIR/agent.py" --prepare > "$SAVE_DIR/wordle.jsonl"
exec python3 -m relax.entrypoints.train "${args[@]}"
