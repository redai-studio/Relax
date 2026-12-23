#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Set HF_CHECKPOINT and PROMPT_DATA. Set MTP_NUM_LAYERS=1 to enable MTP.
set -eo pipefail

export ASCEND_COREDUMP_SIGNAL=none
export ASCEND_RT_VISIBLE_DEVICES="${NPU_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-63000-63150}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-64000-64150}"
export TMS_HOOK_MODE=preload
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF-expandable_segments:True}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
HF_CHECKPOINT="$(realpath -e -- "${HF_CHECKPOINT:-${MODEL_DIR:?Set HF_CHECKPOINT or MODEL_DIR}}")"
if [[ -z ${PROMPT_DATA:-} && -z ${DATA_PATH:-} && -n ${TRAIN_JSONL:-} && -n ${TRAIN_PARQUET:-} ]]; then
    echo "Set PROMPT_DATA or only one of TRAIN_JSONL and TRAIN_PARQUET" >&2
    exit 1
fi
PROMPT_DATA="${PROMPT_DATA:-${DATA_PATH:-${TRAIN_JSONL:-${TRAIN_PARQUET:-}}}}"
: "${PROMPT_DATA:?Set PROMPT_DATA to a JSONL/Parquet file, directory or file list}"
[[ -r "$HF_CHECKPOINT/config.json" ]] || { echo "Missing model config in $HF_CHECKPOINT" >&2; exit 1; }
if [[ "$PROMPT_DATA" != \[*\] ]]; then
    PROMPT_DATA="$(realpath -e -- "$PROMPT_DATA")"
    [[ -r "$PROMPT_DATA" ]] || { echo "Cannot read $PROMPT_DATA" >&2; exit 1; }
fi

INPUT_KEY="${INPUT_KEY:-messages}"
MULTIMODAL_KEYS=${MULTIMODAL_KEYS:-'{"image":"images"}'}
NUM_ROLLOUT="${NUM_ROLLOUT:-${NUM_STEPS:-50}}"
SEQ_LENGTH="${SEQ_LENGTH:-40960}"
MTP_NUM_LAYERS="${MTP_NUM_LAYERS:-0}"
[[ "$MTP_NUM_LAYERS" =~ ^[01]$ ]] || { echo "MTP_NUM_LAYERS must be 0 or 1" >&2; exit 1; }

cd "${SCRIPT_DIR}/../../.."
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    source "${SCRIPT_DIR}/../../entrypoint/local-npu.sh"
fi
source "${MODEL_CONFIG_DIR:-$SCRIPT_DIR/../../models}/qwen4-35B-A3B.sh"
MODEL_ARGS+=(--attention-output-gate --moe-shared-expert-gate)

RUN_NAME="qwen4-35B-A3B-sft-16xnpu-$(date +%Y-%m-%d-%H:%M:%S)-$$"
OUT="${OUT:-${SAVE_DIR:-${EXP_DIR:-$PWD/exps}/checkpoints/$RUN_NAME}}"

CKPT_ARGS=(
   --hf-checkpoint "${HF_CHECKPOINT}"
   --trust-remote-code
   --megatron-to-hf-mode bridge
   --save "${OUT}/native"
   --save-interval "${SAVE_INTERVAL:-${NUM_ROLLOUT}}"
   --save-hf "${OUT}/hf-{rollout_id}"
)

SFT_ARGS=(
   --loss-type sft
   --num-rollout "${NUM_ROLLOUT}"
   --prompt-data "${PROMPT_DATA}"
   --input-key "${INPUT_KEY}"
   ${LABEL_KEY:+--label-key "${LABEL_KEY}"}
   --multimodal-keys "${MULTIMODAL_KEYS}"
   --image-max-token-num "${IMAGE_MAX_TOKEN_NUM:-1024}"
   --rollout-max-context-len "${SEQ_LENGTH}"
   --seq-length "${SEQ_LENGTH}"
   --global-batch-size "${GLOBAL_BATCH_SIZE:-128}"
   --use-dynamic-batch-size
   --max-tokens-per-gpu "${SEQ_LENGTH}"
   --calculate-per-token-loss
   --per-rank-fetch
   --sft-prefetch-num-workers 2
   --sft-tq-timeout-minutes 90
)
if [[ "$INPUT_KEY" == conversations ]]; then
   SFT_ARGS+=(--conversation-key-map '{"from":"role","value":"content","human":"user","gpt":"assistant"}')
else
   SFT_ARGS+=(--apply-chat-template --apply-chat-template-kwargs '{"preserve_thinking":true}')
fi

MTP_ARGS=(--mtp-num-layers "${MTP_NUM_LAYERS}")
if [[ "$MTP_NUM_LAYERS" == 1 ]]; then
   # Ray passes the layout through a shell. Place MTP on the last PP stage.
   MTP_ARGS+=(
      --enable-mtp-training
      --mtp-loss-scaling-factor 0.1
      --mtp-detach-paths none
      --pipeline-model-parallel-layout 'Et\*20\|t\*20mL'
   )
fi

PERF_ARGS=(
   --tensor-model-parallel-size 4
   --pipeline-model-parallel-size 2
   --context-parallel-size 1
   --expert-model-parallel-size 8
   --expert-tensor-parallel-size 1
   --moe-grouped-gemm
   --moe-router-score-function softmax
   --moe-token-dispatcher-type alltoall
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --recompute-loss-function
   --no-gradient-accumulation-fusion
   --sft-chunked-logits
   --no-rope-fusion
   --colocate
   --no-offload-train
   --sequence-parallel
   --bf16
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr "${LR:-1e-5}"
   --lr-decay-style constant
   --weight-decay 0.01
   --adam-beta1 0.9
   --adam-beta2 0.999
   --use-distributed-optimizer
   --optimizer-cpu-offload
   --optimizer-offload-fraction 1.0
   --use-precision-aware-optimizer
)

MISC_ARGS=(
   --freeze-vision-model
   --freeze-vision-projection
   --freeze-params-name-list "'(^|\.)vision_model\.'" "'self_attention\.indexer\.'" "'\.ple\.ple_embedding\.weight$'"
   --attention-dropout 0
   --hidden-dropout 0
   --attention-backend flash
   --use-flash-attn
   --train-env-vars "{
      \"QWEN38_MEGA_MOE\": \"${QWEN38_MEGA_MOE:-1}\",
      \"QWEN38_HC_IMPL\": \"${QWEN38_HC_IMPL:-npu}\",
      \"QWEN38_QSA_GROUP\": \"${QWEN38_QSA_GROUP:-1}\",
      \"QWEN38_QSA_INDEXER_IMPL\": \"${QWEN38_QSA_INDEXER_IMPL:-auto}\",
      \"QWEN4_EXP_PLE_TABLE_IN_DCP\": \"1\"
   }"
)

echo "Checkpoint output: ${OUT}"
ray job submit ${RAY_NO_WAIT:+--no-wait} --address="${RAY_JOBS_ADDRESS:-http://${MASTER_ADDR:-127.0.0.1}:8265}" \
   --submission-id "${RUN_NAME}" \
   ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
   --runtime-env-json="${RUNTIME_ENV_JSON:-"{}"}" \
   -- python3 -m relax.entrypoints.train \
   --resource '{"sft":[1,0],"actor":[1,16]}' \
   --actor-num-gpus-per-node 16 \
   --sft-max-in-flight-steps 1 \
   --num-data-storage-units 2 \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${SFT_ARGS[@]}" \
   "${MTP_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${MISC_ARGS[@]}" \
   "$@"
