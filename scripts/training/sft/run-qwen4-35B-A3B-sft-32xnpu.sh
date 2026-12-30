#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# MODEL_DIR=/models/Qwen4-35B-A3B DATA_DIR=/data/train.jsonl SAVE_DIR=/checkpoints \
#   bash scripts/training/sft/run-qwen4-35B-A3B-sft-32xnpu.sh
# DATA_DIR accepts a file, directory or file list with an optional @[start:stop] slice.
# Set MTP_NUM_LAYERS=1 to enable MTP. Change EXP_NAME to start a new experiment.
set -eo pipefail

export RAY_NO_WAIT="${RAY_NO_WAIT-}"
export ASCEND_COREDUMP_SIGNAL=none
export ASCEND_RT_VISIBLE_DEVICES="${NPU_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-63000-63150}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-64000-64150}"
export TMS_HOOK_MODE=preload
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF-expandable_segments:True}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="$(realpath -e -- "${MODEL_DIR:?Set MODEL_DIR to the HF checkpoint directory}")"
SAVE_DIR="$(realpath -m -- "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}")"
: "${DATA_DIR:?Set DATA_DIR to the training data}"
[[ -r "$MODEL_DIR/config.json" ]] || { echo "Missing model config in $MODEL_DIR" >&2; exit 1; }

# Resolve relative paths before changing directories. Keep the slice on the combined dataset.
PROMPT_DATA="$(PYTHONPATH="$SCRIPT_DIR/../../..:${PYTHONPATH:-}" python3 - "$DATA_DIR" <<'PY'
import json
import sys
from pathlib import Path

from relax.utils.data.data_utils import parse_generalized_path, resolve_path_plan

spec = sys.argv[1].strip()
path, _ = parse_generalized_path(spec)
if path.startswith(("[", "(")):
    paths, _ = resolve_path_plan(path)
    if not paths:
        raise SystemExit("DATA_DIR contains no training files")
    data = json.dumps([str(Path(p).resolve(strict=True)) for p in paths], ensure_ascii=False)
else:
    data = str(Path(path).resolve(strict=True))
print(data + spec[len(path):])
PY
)"

PROJECT_NAME="${PROJECT_NAME:-Relax/sft/qwen4}"
EXP_NAME="${EXP_NAME:-qwen4-35B-A3B-sft-32xnpu}"
now="$(date +%Y%m%d-%H%M%S)"
RUN_NAME="${EXP_NAME}-${now}-$$"
INPUT_KEY="${INPUT_KEY:-messages}"
MULTIMODAL_KEYS=${MULTIMODAL_KEYS:-'{"image":"images"}'}
NUM_ROLLOUT="${NUM_ROLLOUT:-${NUM_STEPS:-50}}"
SEQ_LENGTH="${SEQ_LENGTH:-40960}"
MTP_NUM_LAYERS="${MTP_NUM_LAYERS:-0}"
[[ "$MTP_NUM_LAYERS" =~ ^[01]$ ]] || { echo "MTP_NUM_LAYERS must be 0 or 1" >&2; exit 1; }

cd "${SCRIPT_DIR}/../../.."
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    source "${SCRIPT_DIR}/../../entrypoint/local-npu-multinode.sh"
fi
source "${MODEL_CONFIG_DIR:-$SCRIPT_DIR/../../models}/qwen4-35B-A3B.sh"
NUM_NPUS="${NUM_NPUS:-16}"
NNODES="${NNODES:-${WORLD_SIZE:-2}}"
ACTOR_NUM_NPUS=$((NNODES * NUM_NPUS))
MODEL_ARGS+=(
   --attention-output-gate
   --moe-shared-expert-gate
)

CKPT_ARGS=(
   --hf-checkpoint "${MODEL_DIR}"
   --trust-remote-code
   --megatron-to-hf-mode bridge
   --load "${SAVE_DIR}/${EXP_NAME}/native"
   --save "${SAVE_DIR}/${EXP_NAME}/native"
   --save-interval "${SAVE_INTERVAL:-${NUM_ROLLOUT}}"
   --max-actor-ckpt-to-keep 2
   --save-hf "${SAVE_DIR}/${EXP_NAME}/hf-{rollout_id}"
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
   SFT_ARGS+=(
      --apply-chat-template
      --apply-chat-template-kwargs '{"preserve_thinking":true}'
   )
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
)

TRACKING_ARGS=(
   --use-clearml
   --use-metrics-service
   --tb-project-name "${PROJECT_NAME}"
   --tb-experiment-name "${RUN_NAME}"
)

# Job runtime settings may contain credentials. Keep them out of shell traces.
{ set +x; } 2>/dev/null
TRAIN_ENV_JSON="$(python3 - "${RUNTIME_ENV_JSON:-}" <<'PY'
import json
import os
import sys

job_env = json.loads(sys.argv[1] or "{}").get("env_vars") or {}
defaults = {
    "QWEN38_MEGA_MOE": "1",
    "QWEN38_HC_IMPL": "npu",
    "QWEN38_QSA_GROUP": "1",
    "QWEN38_QSA_INDEXER_IMPL": "auto",
}
train_env = {key: os.environ.get(key) or job_env.get(key) or value for key, value in defaults.items()}
train_env["QWEN4_EXP_PLE_TABLE_IN_DCP"] = "1"
print(json.dumps(train_env))
PY
)"

mkdir -p "${SCRIPT_DIR}/log"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
   --address="${RAY_JOBS_ADDRESS:-http://${MASTER_ADDR:-127.0.0.1}:8265}" \
   --submission-id "${RUN_NAME}" \
   ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
   --runtime-env-json="${RUNTIME_ENV_JSON:-"{}"}" \
   -- python3 -m relax.entrypoints.train \
   --resource "{\"sft\":[1,0],\"actor\":[1,${ACTOR_NUM_NPUS}]}" \
   --actor-num-gpus-per-node "${NUM_NPUS}" \
   --num-gpus-per-node "${NUM_NPUS}" \
   --actor-num-nodes "$NNODES" \
   --sft-max-in-flight-steps 1 \
   --num-data-storage-units 2 \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${SFT_ARGS[@]}" \
   "${MTP_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${MISC_ARGS[@]}" \
   "${TRACKING_ARGS[@]}" \
   --train-env-vars "${TRAIN_ENV_JSON}" \
   "$@" 2>&1 | tee "${SCRIPT_DIR}/log/${RUN_NAME}.log"
