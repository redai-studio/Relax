#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# Performance run only. No model or optimizer checkpoint is saved.
set -eo pipefail
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${MODEL_DIR:?Set MODEL_DIR to the parent of Hy4-flash-base}"
: "${DATA_DIR:?Set DATA_DIR to the dataset root}"
: "${TRAIN_FILE:?Set TRAIN_FILE to a messages JSONL relative to DATA_DIR}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
HF_CHECKPOINT="${MODEL_DIR}/${MODEL_NAME:-Hy4-flash-base}"
export EXP_NAME="${EXP_NAME:-hy4-multimodal-256k}"
export HY4_PACK_AUDIT="${HY4_AUDIT_ROOT:-${SAVE_DIR}}/${EXP_NAME}-trace"
mkdir -p "${SAVE_DIR}"
mkdir "${HY4_PACK_AUDIT}"
export HY4_OPENSEARCH_VL=1
export RELAX_HY4_PACKED_HEAD="${RELAX_HY4_PACKED_HEAD:-1}"
export NUM_ROLLOUT="${NUM_ROLLOUT:-7}"
SEQ_LENGTH=262144
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-800}"
if [[ ! -s "${DATA_DIR}/${TRAIN_FILE}" || ! -s "${HF_CHECKPOINT}/model.safetensors.index.json" ]]; then
    echo "Missing Hy4 data or HF index" >&2
    exit 1
fi
if (( GLOBAL_BATCH_SIZE < 16 )); then
    echo "Global batch size must be at least 16" >&2
    exit 1
fi
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    source "${SCRIPT_DIR}/../../entrypoint/local.sh"
fi
source "${SCRIPT_DIR}/../../models/hy4-flash-base.sh"
LENGTH_ARGS=(--num-epoch "${NUM_EPOCH:-1}")
if [[ -n "${NUM_ROLLOUT:-}" ]]; then
    LENGTH_ARGS=(--num-rollout "${NUM_ROLLOUT}")
fi
CKPT_ARGS=(
    --hf-checkpoint "${HF_CHECKPOINT}"
    --megatron-to-hf-mode bridge
    --load "${SAVE_DIR}/${EXP_NAME}"
    --max-actor-ckpt-to-keep "${KEEP_CHECKPOINTS:-2}"
)
SFT_ARGS=(
    --loss-type sft
    --prompt-data "${DATA_DIR}/${TRAIN_FILE}"
    --input-key messages
    --global-batch-size "${GLOBAL_BATCH_SIZE}"
    --rollout-batch-size "${GLOBAL_BATCH_SIZE}"
    --seq-length "${SEQ_LENGTH}"
    --max-tokens-per-gpu 16384
    --sft-oversize-strategy "${OVERSIZE_STRATEGY:-skip}"
    --use-dynamic-batch-size
    --calculate-per-token-loss
    --balance-data
    --per-rank-fetch
)
if [[ "${HY4_OPENSEARCH_VL:-0}" == 1 ]]; then
    if [[ "${HY4_WEIGHTS_ONLY:-0}" == 1 ]]; then
        CKPT_ARGS+=(--no-save-optim)
    fi
    RUNTIME_ENV_JSON="$(python3 - <<'PYENV'
import json, os
env = json.loads(os.environ["RUNTIME_ENV_JSON"])
env["env_vars"].setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
env["env_vars"].update(RELAX_HY4_FLASH="1",RELAX_HY4_PACKED_HEAD=os.environ["RELAX_HY4_PACKED_HEAD"],RELAX_HY4_FUSED_MOE="1",RELAX_HY4_REPLAY="1",HY4_PACK_AUDIT=os.environ["HY4_PACK_AUDIT"])
for key in ("RELAX_HY4_FAST_HEAD", "RELAX_HY4_CACHE_ATTN", "RELAX_HY4_FUSED_STREAMS"):
    env["env_vars"][key] = os.environ.get(key, "1")
env["env_vars"]["RELAX_HY4_FA4"] = os.environ.get("RELAX_HY4_FA4", "0")
for key in ("RELAX_HY4_FAST_ROUTER", "RELAX_FUSED_LOGPROB_ENTROPY", "RELAX_HY4_CACHE_GATE",
            "RELAX_HY4_CACHE_DISPATCH", "RELAX_HY4_LOCAL_ENGRAM", "RELAX_HY4_DEEPEP_SMS"):
    env["env_vars"][key] = os.environ.get(key, "0")
if os.environ.get("RELAX_HY4_RECORD_ROUTES"):
    env["env_vars"]["RELAX_HY4_RECORD_ROUTES"] = os.environ["RELAX_HY4_RECORD_ROUTES"]
if os.environ.get("RELAX_HY4_EXPERT_LOADS"):
    env["env_vars"]["RELAX_HY4_EXPERT_LOADS"] = os.environ["RELAX_HY4_EXPERT_LOADS"]
if os.environ.get("RELAX_HY4_DEEPEP") == "1":
    env["env_vars"].update(RELAX_HY4_DEEPEP="1", EP_DISABLE_GIN="1")
print(json.dumps(env))
PYENV
)"
    if [[ "${RELAX_HY4_DEEPEP:-0}" == 1 ]]; then
        # Only training actors allocate symmetric memory for DeepEP v2.
        SFT_ARGS+=(--train-env-vars '{"NCCL_CUMEM_ENABLE":"1"}')
    fi
    if [[ -n "${HY4_MANUAL_GC_INTERVAL:-}" ]]; then
        SFT_ARGS+=(--manual-gc --manual-gc-interval "${HY4_MANUAL_GC_INTERVAL}")
    fi
    SFT_ARGS+=(
        --sft-chunked-logits
        --sft-logits-chunk-size "${HY4_HEAD_CHUNK:-4096}"
        --recompute-loss-function
        --apply-chat-template-kwargs '{"preserve_thinking":true,"hy4_opensearch_vl":true}'
        --seed 42
        --multimodal-keys '{"image":"images"}'
        --image-max-token-num 256
        --image-min-token-num 1
        --sft-prefetch-num-workers "${SFT_PREFETCH_WORKERS:-8}"
        --sft-prefetch-buffer-size 128
        --sft-max-in-flight-steps "${SFT_IN_FLIGHT:-2}"
        --sft-train-data-prefetch
    )
fi
PERF_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 2
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --context-parallel-size 16
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --use-distributed-optimizer
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --attention-dropout 0
    --hidden-dropout 0
    --colocate
    --no-offload-train
)
if [[ "${HY4_OVERLAP_GRAD_REDUCE:-1}" == 1 ]]; then
    PERF_ARGS+=(--overlap-grad-reduce)
fi
OPTIMIZER_ARGS=(
        --optimizer adam
        --lr 5e-6
        --min-lr 0
        --lr-decay-style cosine
        --lr-warmup-fraction 0.1
        --weight-decay 0
        --adam-beta1 0.9
        --adam-beta2 0.999
        --adam-eps 1e-8
        --clip-grad 1.0
)
METRICS_ARGS=(
    --use-clearml
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME:-Relax/sft/hy4}"
    --tb-experiment-name "${EXP_NAME}-$(date +%Y%m%d-%H%M%S)"
)
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_JOBS_ADDRESS:-http://127.0.0.1:8265}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train \
    --resource '{"actor":[1,32],"sft":[1,0]}' \
    --num-data-storage-units 1 \
    "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${LENGTH_ARGS[@]}" "${SFT_ARGS[@]}" \
    "${PERF_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${METRICS_ARGS[@]}"
