#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Ray Jobs entrypoint for the eight-GPU OpenSearch-VL SFT benchmark.
set -euo pipefail

: "${MODEL_DIR:?Set MODEL_DIR to the directory containing Qwen3.5-35B-A3B}"
: "${DATA_DIR:?Set DATA_DIR to the OpenSearch-VL directory containing 32k/train.jsonl}"
: "${SAVE_DIR:?Set SAVE_DIR to an absolute run directory}"
: "${SFT_MEGATRON_VENDOR:?Set SFT_MEGATRON_VENDOR to the validated Megatron tree}"

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
model_path="$MODEL_DIR/Qwen3.5-35B-A3B"
data_path="$DATA_DIR/32k/train.jsonl"
[[ -d "$model_path" && -s "$data_path" && -d "$SFT_MEGATRON_VENDOR" ]]
[[ "$SAVE_DIR" == /* && -s "$SAVE_DIR/training-config.yaml" ]]
source scripts/models/qwen35-35B-A3B.sh
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export no_proxy="$NO_PROXY"
export PYTHONPATH="$PWD:$SFT_MEGATRON_VENDOR"
worker_env=$(python3 -c 'import json, os; print(json.dumps({"PYTHONPATH": os.environ["PYTHONPATH"]}))')

args=(
    --resource '{"sft":[1,0],"actor":[1,8]}'
    --num-data-storage-units 1
    --megatron-to-hf-mode bridge
    --loss-type sft
    --input-key messages
    --tool-key tools
    --multimodal-keys '{"image":"images"}'
    --apply-chat-template-kwargs '{"preserve_thinking":true}'
    --image-max-token-num 256
    --image-min-token-num 1
    --global-batch-size 32
    --seq-length 32768
    --max-tokens-per-gpu 32768
    --use-dynamic-batch-size
    --sft-packing-strategy balanced
    --sft-oversize-strategy skip
    --balance-data
    --per-rank-fetch
    --sft-prefetch-num-workers 8
    --sft-prefetch-buffer-size 128
    --sft-max-in-flight-steps 4
    --sft-train-data-prefetch
    --tensor-model-parallel-size 2
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --sequence-parallel
    --calculate-per-token-loss
    --no-rope-fusion
    --colocate
    --no-offload-train
    --cross-entropy-loss-fusion
    --sft-chunked-logits
    --sft-logits-chunk-size 1024
    --recompute-loss-function
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --optimizer adam
    --lr 2e-5
    --min-lr 0
    --lr-decay-style cosine
    --lr-warmup-fraction 0.1
    --weight-decay 0
    --adam-beta1 0.9
    --adam-beta2 0.999
    --adam-eps 1e-8
    --clip-grad 1.0
    --use-distributed-optimizer
    --seed 42
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --attention-backend flash
    --use-health-check
    --max-global-restart 0
    --use-precision-aware-optimizer
)

case "${SFT_OPTIMIZER_DEVICE:-cpu-offload}" in
    cpu-offload)
        args+=(
            --optimizer-cpu-offload
            --overlap-cpu-optimizer-d2h-h2d
        )
        ;;
    gpu)
        ;;
    *)
        printf 'SFT_OPTIMIZER_DEVICE must be cpu-offload or gpu\n' >&2
        exit 2
        ;;
esac

checkpoint_args=()
case "${SFT_CHECKPOINTS:-1}" in
    1)
        checkpoint_args=(
            --save "$SAVE_DIR/checkpoints"
            --save-interval "${SFT_SAVE_INTERVAL:-${SFT_STEPS:-80}}"
            --max-actor-ckpt-to-keep 2
        )
        if [[ -n "${SFT_LOAD_DIR:-}" ]]; then
            if [[ ! -s "$SFT_LOAD_DIR/latest_checkpointed_iteration.txt" ]]; then
                printf 'SFT_LOAD_DIR must contain a committed training checkpoint\n' >&2
                exit 2
            fi
            checkpoint_args+=(
                --load "$SFT_LOAD_DIR"
            )
        fi
        ;;
    0)
        if [[ -n "${SFT_LOAD_DIR:-}" ]]; then
            printf 'SFT_LOAD_DIR requires SFT_CHECKPOINTS=1\n' >&2
            exit 2
        fi
        ;;
    *)
        printf 'SFT_CHECKPOINTS must be 0 or 1\n' >&2
        exit 2
        ;;
esac

exec python3 -m relax.entrypoints.train \
    "${MODEL_ARGS[@]}" \
    "${args[@]}" \
    "${checkpoint_args[@]}" \
    --hf-checkpoint "$model_path" \
    --ref-load "$model_path" \
    --prompt-data "$data_path" \
    --num-rollout "${SFT_STEPS:-80}" \
    --train-env-vars "$worker_env" \
    --custom-config-path "$SAVE_DIR/training-config.yaml" \
    "$@"
