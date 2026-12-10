#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen4 DAPO text RL: 8 GPUs, frozen PLE/indexer, BF16 KV, optional QSA rollout replay.
# Requires the native Qwen4 runtime patches; not Miles' FP4 KV reproduction.
# Evaluation and checkpoint saving are disabled for this comparison.
# Usage: NUM_ROLLOUT=3 bash examples/models/qwen4/scripts/run-qwen4-qsa-replay-dapo-8xgpu.sh baseline|replay
set -eo pipefail
set +x
MODE="${1:-replay}"
if [ "$#" -gt 0 ]; then shift; fi
INDEXER_ARGS=()
case "$MODE" in
    baseline) ;;
    replay) INDEXER_ARGS+=(--use-rollout-indexer-replay) ;;
    *) echo "Usage: $0 baseline|replay [Relax arguments...]" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RELAX_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
: "${MODEL_DIR:?Set MODEL_DIR to the model root containing Qwen4-35B-A3B}"
: "${DATA_DIR:?Set DATA_DIR to the dataset root containing dapo-math-17k/dapo-math-17k.jsonl}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent output root}"
PROJECT_NAME="${PROJECT_NAME:-Relax/rl/qwen4-dapo}"
EXP_NAME="${EXP_NAME:-qwen4-dapo-qsa-${MODE}-8gpu}"
now=$(date +%Y%m%d-%H%M%S)
STEP_ARGS=(--num-rollout "${NUM_ROLLOUT:-3}")

export RELAX="${RELAX_ROOT}"
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
# Submit to an already allocated Ray cluster without cleaning up unrelated jobs.
export RELAX_SKIP_CLUSTER_CLEANUP=1
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    : "${MEGATRON:?Set MEGATRON to the image checkout path for DRY_RUN}"
else
    MEGATRON=$(python3 -c 'import importlib.util; from pathlib import Path; print(Path(importlib.util.find_spec("megatron.core").origin).resolve().parents[2])')
fi
export MEGATRON
export PYTHONPATH="${RELAX_ROOT}:${MEGATRON}${PYTHONPATH:+:${PYTHONPATH}}"
if [[ "${DRY_RUN:-0}" != 1 && -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    source "${RELAX_ROOT}/scripts/entrypoint/ray-job.sh"
fi
# Entrypoints enable xtrace; runtime env may contain ClearML credentials.
set +x
source "${RELAX_ROOT}/scripts/models/qwen4-35B-A3B.sh"

# Colocated weight export requires GPU PLE parameters even when frozen.
export RELAX_QWEN38_PLE_STREAMED=0
export QWEN38_PLE_CPU_OFFLOAD=0
export RELAX_QWEN38_FP32_ROUTER=1
export RELAX_QWEN38_QSA_SPARSE_BLOCKMASK=1
export RELAX_QWEN38_QSA_LOCAL_QUERY=1
export RELAX_QWEN38_QSA_RECOMPUTE_REPLAY=1
export RELAX_QWEN38_QSA_FUSED_SELECTOR=0
export RELAX_QWEN38_QSA_TP_SELECTOR=1
export RELAX_QWEN38_QSA_COMMUNITY_BACKEND=mixed
export RELAX_QWEN38_QSA_FUSED_ATTENTION=0
export RELAX_QWEN38_QSA_SELECTOR_BACKEND=torch
export RELAX_QWEN38_QSA_CP=0
export RELAX_QWEN38_FLA_CONV_CACHE_REUSE=1
export MCORE_QSA_SPARSE_BACKEND=id_sparse
export RELAX_REPLAY_REFERENCES=1
export RELAX_REPLAY_CAPACITY_MB=65536
export NVTE_FLASH_ATTN_V2=1
export NVTE_FLASH_ATTN_V3=0
export NVTE_FLASH_ATTN_V4=0
export NVTE_USE_CUTLASS_GROUPED_GEMM=1
export SGLANG_VLM_CACHE_SIZE_MB=0
export SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0
# HTTP idle keep-alive in seconds; this does not extend generation timeouts.
export SGLANG_TIMEOUT_KEEP_ALIVE="${SGLANG_TIMEOUT_KEEP_ALIVE:-60}"
export NCCL_P2P_PXN_LEVEL=0

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_DIR}/Qwen4-35B-A3B"
    # The published checkpoint ships the Qwen4 tokenizer as local custom code.
    --trust-remote-code
    --megatron-to-hf-mode bridge
)
ROLLOUT_ARGS=(
    --prompt-data "${DATA_DIR}/dapo-math-17k/dapo-math-17k.jsonl"
    --input-key prompt
    --label-key label
    --apply-chat-template
    --apply-chat-template-kwargs '{"enable_thinking": true}'
    --use-streaming-dataset
    --rollout-shuffle
    --rm-type dapo
    --reward-key score
    "${STEP_ARGS[@]}"
    --rollout-batch-size 16
    --n-samples-per-prompt 8
    --global-batch-size 128
    --num-steps-per-rollout 1
    --rollout-max-prompt-len 4096
    --rollout-max-response-len 8192
    --rollout-max-context-len 12288
    --rollout-temperature 0.8
    --rollout-top-p 1.0
    --rollout-top-k -1
    --seed 1234
    --rollout-seed 42
    --balance-data
    --skip-eval-before-train
)
PERF_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --moe-token-dispatcher-type alltoall
    --moe-grouped-gemm
    --micro-batch-size 1
    --use-dynamic-batch-size
    --max-tokens-per-gpu 12288
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list 'self_attention\.indexer\.' '(^|\.)per_layer_embedding\.ple_embedding\.ngram_embedding\.weight$'
    --mtp-num-layers 0
    --no-rope-fusion
)
GRPO_ARGS=(
    # Override the shared model's SFT auxiliary loss for this RL recipe.
    --moe-router-load-balancing-type none
    --moe-aux-loss-coeff 0.0
    --advantage-estimator grpo
    --calculate-per-token-loss
    --eps-clip 0.2
    --eps-clip-high 0.28
    --entropy-coef 0.0
    --get-mismatch-metrics
    --custom-tis-function-path relax.backends.megatron.loss.vanilla_tis_function
    # The metrics hook multiplies PG loss; unit bounds keep the update unchanged.
    --tis-clip 1.0
    --tis-clip-low 1.0
    --use-rollout-routing-replay
    --custom-megatron-init-path relax.models.qwen4.replay.initialize
)
OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-6
    --lr-decay-style constant
    # Preserve schedule progress when extending the constant LR/WD horizon.
    --override-opt-param-scheduler
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --clip-grad 1.0
    --use-precision-aware-optimizer
    --optimizer-cpu-offload
    --overlap-cpu-optimizer-d2h-h2d
)
SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 2
    --sglang-ep-size 2
    # Initial actor-to-rollout sync must complete before dummy weights generate.
    --sglang-load-format dummy
    --sglang-router-policy round_robin
    --sglang-mem-fraction-static 0.65
    --sglang-context-length 12288
    --sglang-kv-cache-dtype bfloat16
    # Size KV from the memory budget instead of limiting 64 requests to 64K tokens.
    --sglang-moe-runner-backend triton
    # Qwen4 supports full decode graphs; prefill remains eager with colocate offload.
    --sglang-cuda-graph-backend-decode full
    --sglang-cuda-graph-backend-prefill disabled
    --sglang-cuda-graph-max-bs-decode 64
    --sglang-disable-radix-cache
    --sglang-max-running-requests 64
    --sglang-max-mamba-cache-size 64
)
MISC_ARGS=(
    --bf16
    --attention-backend flash
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
)
TRACKING_ARGS=(--use-metrics-service)
if [[ "${USE_CLEARML:-1}" == 1 ]]; then
    TRACKING_ARGS+=(
        --use-clearml
        --tb-project-name "${PROJECT_NAME}"
        --tb-experiment-name "${EXP_NAME}-${now}"
    )
fi
TRAIN_ARGS=(
    --resource '{"actor":[1,8],"rollout":[1,8]}'
    --colocate
    --max-staleness 0
    --actor-num-nodes 1
    --actor-num-gpus-per-node 8
    --num-data-storage-units 2
    "${MODEL_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${ROLLOUT_ARGS[@]}"
    "${PERF_ARGS[@]}"
    "${GRPO_ARGS[@]}"
    "${INDEXER_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    "${SGLANG_ARGS[@]}"
    "${MISC_ARGS[@]}"
    "${TRACKING_ARGS[@]}"
    "$@"
)
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
    printf '\n'
    exit 0
fi

mkdir -p "${SAVE_DIR}/logs"
export RUNTIME_ENV_JSON
RUNTIME_ENV_JSON=$(python3 - <<'PY'
import json
import os
runtime = json.loads(os.environ.get("RUNTIME_ENV_JSON") or "{}")
env = runtime.setdefault("env_vars", {})
for name, value in os.environ.items():
    if name.startswith(("RELAX_QWEN38_", "RELAX_REPLAY_", "NVTE_", "NCCL_", "SGLANG_")) or name in (
        "PYTHONPATH", "MEGATRON", "RELAX", "QWEN38_PLE_CPU_OFFLOAD", "MCORE_QSA_SPARSE_BACKEND", "RUST_LOG",
    ):
        env[name] = value
propagated = [*env.get("RELAX_PROPAGATE_ENV_VARS", "").split(","), *env]
env["RELAX_PROPAGATE_ENV_VARS"] = ",".join(dict.fromkeys(name for name in propagated if name))
print(json.dumps(runtime))
PY
)
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    ${SUBMISSION_ID:+--submission-id "${SUBMISSION_ID}"} \
    --address="${RAY_DASHBOARD_ADDRESS:-http://127.0.0.1:8265}" \
    --entrypoint-num-cpus 1 \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}" \
    2>&1 | tee "${SAVE_DIR}/logs/${EXP_NAME}-${now}.log"
