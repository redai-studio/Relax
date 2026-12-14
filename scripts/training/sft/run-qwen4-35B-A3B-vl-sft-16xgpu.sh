#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# BF16 Qwen4 language SFT with frozen vision tower, projection, QSA indexer and PLE table.
# Set MODEL_DIR, DATA_DIR (containing train.jsonl) and optionally SAVE_DIR on storage visible to both nodes.
# HF_CHECKPOINT and DATA_PATH can override the input paths. The default run consumes 6,400 samples at GBS 128.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    exec bash "$ROOT/scripts/entrypoint/ray-job.sh" "${BASH_SOURCE[0]}" "$@"
fi
source "$ROOT/scripts/models/qwen4-35B-A3B.sh"
HF_CHECKPOINT=${HF_CHECKPOINT:-${MODEL_DIR:?Set MODEL_DIR or HF_CHECKPOINT}}
DATA_PATH=${DATA_PATH:-${DATA_DIR:?Set DATA_DIR or DATA_PATH}/train.jsonl}
if [[ -n "${SAVE_DIR:-}" ]]; then
    native_save="$SAVE_DIR/native"
    overrides=("$@")
    for ((i = 0; i < ${#overrides[@]}; i++)); do
        case "${overrides[i]}" in
            --save) native_save=${overrides[i+1]:?Missing directory after --save} ;;
            --save=*) native_save=${overrides[i]#--save=} ;;
        esac
    done
    set -- --load "$native_save" --save "$native_save" \
        --save-hf "$SAVE_DIR/hf-{rollout_id}" --save-interval "${NUM_STEPS:-50}" "$@"
fi
seq_length=${SEQ_LENGTH:-40960}

# These settings must also reach the Megatron Ray actors, including the worker node.
train_env=$(python3 - <<'PY'
import json
import os

env = {"QWEN38_PLE_CPU_OFFLOAD": "1", "MCORE_QSA_SPARSE_BACKEND": "flex", "INDEXER_ROPE_NEOX_STYLE": "0"}
for name in ("NCCL_IB_DISABLE", "NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME",
             "RELAX_LORA_SHARE_EXPERT_ADAPTERS", "RELAX_LORA_EXCLUDE_FROZEN_MODULES",
             "RELAX_CHECKPOINT_OFFLOAD_MAX_MIB", "RELAX_QWEN38_HC_RECOMPUTE", "RELAX_MANUAL_GC_FULL_EVERY"):
    if name in os.environ:
        env[name] = os.environ[name]
print(json.dumps(env))
PY
)
CKPT_ARGS=(
    --hf-checkpoint "$HF_CHECKPOINT"
    --trust-remote-code
    --megatron-to-hf-mode bridge
)

RESOURCE_ARGS=(
    --resource '{"sft":[1,0],"actor":[1,16]}'
    --actor-num-nodes 2
    --actor-num-gpus-per-node 8
    --sft-max-in-flight-steps 1
    --num-data-storage-units 2
    --colocate
)

SFT_ARGS=(
    --loss-type sft
    --prompt-data "$DATA_PATH"
    --input-key messages
    --tool-key tools
    --apply-chat-template
    --apply-chat-template-kwargs '{"preserve_thinking":true}'
    --multimodal-keys '{"image":"images"}'
    --sft-invalid-multimodal-strategy error
    --image-max-token-num "${IMAGE_MAX_TOKEN_NUM:-1024}"
    --seq-length "$seq_length"
    --rollout-max-context-len "$seq_length"
    --num-rollout "${NUM_STEPS:-50}"
    --global-batch-size "${GLOBAL_BATCH_SIZE:-128}"
    --calculate-per-token-loss
    --per-rank-fetch
    --sft-prefetch-num-workers 2
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list
        'self_attention\.indexer\.'
        'per_layer_embedding\.ple_embedding\.ngram_embedding\.weight$'
)

PERF_ARGS=(
    --max-tokens-per-gpu "$seq_length"
    --micro-batch-size 1
    --use-dynamic-batch-size
    --no-offload-train
    --tensor-model-parallel-size 4
    --sequence-parallel
    --pipeline-model-parallel-size 2
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --context-parallel-size 1
    --moe-token-dispatcher-type alltoall
    --moe-grouped-gemm
    --no-rope-fusion
    --attention-backend flash
    --qkv-format thd
    --bf16
    --attention-dropout 0
    --hidden-dropout 0
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --recompute-loss-function
    --sft-chunked-logits
    --sft-logits-chunk-size 1024
)

OPTIMIZER_ARGS=(
    --weight-decay 0.01
    --adam-beta1 0.9
    --adam-beta2 0.999
    --optimizer-cpu-offload
    --optimizer-offload-fraction 1.0
    --use-precision-aware-optimizer
    --use-distributed-optimizer
    --optimizer adam
    --lr "${LR:-1e-5}"
    --lr-decay-style constant
    --clip-grad 1
)

MISC_ARGS=(
    --sft-tq-timeout-minutes 90
    --seed 1234
    --train-env-vars "$train_env"
)

ray job submit ${RAY_NO_WAIT:+--no-wait} --address="${RAY_JOBS_ADDRESS:-http://127.0.0.1:8265}" \
    --submission-id "${SUBMISSION_ID:-qwen4-vl-sft-$(date +%Y%m%d-%H%M%S)}" \
    --runtime-env-json="$RUNTIME_ENV_JSON" -- python3 -m relax.entrypoints.train \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${RESOURCE_ARGS[@]}" \
    "${SFT_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${MISC_ARGS[@]}" \
    "$@"
