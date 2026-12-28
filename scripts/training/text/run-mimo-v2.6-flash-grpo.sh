#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# Colocated BF16 GRPO. Use a converted split-QKV checkpoint, as for MiMo SFT.
# Usage: bash run-mimo-v2.6-flash-grpo.sh BF16_CHECKPOINT PROMPT_JSONL SAVE_DIR [train args...]
# JSONL rows contain "prompt" (chat messages) and "label" (the reference math answer).
# Defaults target a four-layer checkpoint on eight GPUs. Size the cluster and
# host Adam offload memory for the full model before selecting a larger layout.
set -eo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
HF_CHECKPOINT=${1:?provide the converted BF16 checkpoint}
PROMPT_DATA=${2:?provide the prompt dataset}
SAVE_DIR=${3:?provide the checkpoint output directory}
shift 3
source "${MODEL_CONFIG_DIR:-${SCRIPT_DIR}/../../models}/mimo-v2.6-flash.sh"

NUM_GPUS=${GPUS_PER_NODE:-${NUM_GPUS:-8}}
NODES=${NODES:-1}
world_size=$((NODES * NUM_GPUS))
TP=${TP:-4}
CONTEXT_LENGTH=${CONTEXT_LENGTH:-4096}
# Reduced checkpoints rarely earn different math rewards in a sampling group.
# An entropy bonus exercises the optimizer and the subsequent weight push.
default_entropy=0
if [[ "$layers" == 4 ]]; then default_entropy=0.01; fi

TRAIN_CMD=(
    "${PYTHON:-python3}" -m relax.entrypoints.train
    --resource "{\"actor\":[1,$world_size],\"rollout\":[1,$world_size]}"
    --num-gpus-per-node "$NUM_GPUS" --colocate --max-staleness 0
    --num-data-storage-units 1
    --hf-checkpoint "$HF_CHECKPOINT" --ref-load "$HF_CHECKPOINT" --trust-remote-code
    --megatron-to-hf-mode bridge --load "$SAVE_DIR" --save "$SAVE_DIR" --save-interval "${SAVE_INTERVAL:-1}"
    "${MODEL_ARGS[@]}"
    --tensor-model-parallel-size "$TP" --pipeline-model-parallel-size "${PP:-1}"
    --expert-model-parallel-size "${EP:-4}" --expert-tensor-parallel-size 1 --context-parallel-size 1
    --attention-backend fused --attention-softmax-in-fp32 --qkv-format thd
    --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
    --use-dynamic-batch-size --seq-length "$CONTEXT_LENGTH" --max-tokens-per-gpu "$CONTEXT_LENGTH"
    --calculate-per-token-loss --accumulate-allreduce-grads-in-fp32
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98
    --optimizer-cpu-offload --optimizer-offload-fraction 1.0 --use-precision-aware-optimizer
    --prompt-data "$PROMPT_DATA" --input-key prompt --label-key label --apply-chat-template --rollout-shuffle
    --rm-type math --advantage-estimator grpo --eps-clip 0.2 --eps-clip-high 0.28
    --entropy-coef "${ENTROPY_COEF:-$default_entropy}" --num-rollout "${NUM_ROLLOUT:-2}"
    --rollout-batch-size "${ROLLOUT_BATCH_SIZE:-4}" --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT:-2}"
    --num-steps-per-rollout 1 --rollout-temperature 1 --rollout-top-p 1
    --rollout-max-prompt-len "${MAX_PROMPT_LEN:-2048}" --rollout-max-response-len "${MAX_RESPONSE_LEN:-2048}"
    --rollout-max-context-len "$CONTEXT_LENGTH" --sglang-context-length "$CONTEXT_LENGTH"
    --rollout-num-gpus-per-engine "${ROLLOUT_TP:-4}" --sglang-dtype bfloat16
    # Use the text decoder without constructing the optional audio/vision towers.
    # Match the Megatron router even when the HF config requests BF16 router logits.
    --sglang-json-model-override-args '{"moe_router_dtype":"float32","audio_config":null}'
    --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION:-0.6}"
    --use-rollout-routing-replay
)
if (( TP > 1 )); then TRAIN_CMD+=(--sequence-parallel); fi
TRAIN_CMD+=("$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${TRAIN_CMD[@]}"
    printf '\n'
    exit 0
fi
if [[ -n "${RAY_JOB_CONFIG_JSON_ENV_VAR:-}" ]]; then
    exec "${TRAIN_CMD[@]}"
fi
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    source "${SCRIPT_DIR}/../../entrypoint/local.sh"
fi
# Let Ray resolve RAY_ADDRESS when no Jobs endpoint was supplied.
if [[ -n "${RAY_DASHBOARD_ADDRESS:-}" && -z "${RAY_API_SERVER_ADDRESS:-}" ]]; then
    export RAY_API_SERVER_ADDRESS="$RAY_DASHBOARD_ADDRESS"
fi
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_API_SERVER_ADDRESS:-http://127.0.0.1:8265}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" -- "${TRAIN_CMD[@]}"
