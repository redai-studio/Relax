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

train_env=$(python3 "$SCRIPT_DIR/qwen4_hopper_env.py" --profile "$profile")
train_args+=(
    --overlap-grad-reduce
    --overlap-param-gather
    --overlap-cpu-optimizer-d2h-h2d
    --train-env-vars "$train_env"
)

exec bash "$SCRIPT_DIR/run-qwen4-35B-A3B-vl-sft-16xgpu.sh" "${train_args[@]}" "$@"
