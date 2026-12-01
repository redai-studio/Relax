#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# SFT with the 40-layer 1017 model and a frozen vision tower on 16 x 8 H800.
# Set MODEL_DIR, DATA_DIR (train.jsonl and optional val.jsonl) and SAVE_DIR on the head node.
set -eo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
export RELAX_SKIP_CLUSTER_CLEANUP=1
if [[ "${DRY_RUN:-0}" != 1 && -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    exec bash "${RELAX_ROOT}/scripts/entrypoint/ray-job.sh" "${BASH_SOURCE[0]}" "$@"
fi

: "${MODEL_DIR:?Set MODEL_DIR to the model root}"
: "${DATA_DIR:?Set DATA_DIR to the prepared data root}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
HF_CKPT="${HF_CKPT:-${MODEL_DIR}/DeepSeek-V4.1-Flash-1017-bf16-vision}"
PROMPT_DATA="${PROMPT_DATA:-${DATA_DIR}/train.jsonl}"
VAL_DATA="${VAL_DATA-$(dirname -- "${PROMPT_DATA}")/val.jsonl}"
python3 - "${HF_CKPT}/config.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as config:
    model = json.load(config)
if model.get("model_type") != "deepseek_v41" or not model.get("vision_config") or model.get("quantization_config"):
    raise SystemExit("Expected a composite DeepSeek V4.1 BF16 checkpoint with its original vision tower")
if model.get("text_config", {}).get("num_hidden_layers") != 40:
    raise SystemExit("The 128-H800 SFT recipe requires 40 decoder layers")
PY
source "${RELAX_ROOT}/scripts/models/deepseek-v4.1-flash.sh"
EXP_NAME="${EXP_NAME:-deepseek-v4.1-flash-1017-vision-sft-128xh800}"
EVAL_ARGS=()
if [[ -f "${VAL_DATA}" ]]; then
    EVAL_ARGS=(
        --eval-prompt-data validation "${VAL_DATA}"
        --eval-interval 10
    )
fi

TRAIN_ARGS=(
    "${MODEL_ARGS[@]}"
    --hf-checkpoint "${HF_CKPT}"
    --megatron-to-hf-mode bridge
    --load "${SAVE_DIR}/${EXP_NAME}"
    --save "${SAVE_DIR}/${EXP_NAME}"
    --save-interval 50
    --max-actor-ckpt-to-keep 4
    --resource '{"actor": [1, 128], "sft": [1, 0]}'
    --num-gpus-per-node 8
    --num-data-storage-units 16
    --train-env-vars '{"PYTORCH_ALLOC_CONF":"expandable_segments:True"}'
    --max-staleness 0
    --loss-type sft
    --prompt-data "${PROMPT_DATA}"
    --input-key messages
    --tool-key tools
    --multimodal-keys '{"image":"images"}'
    --apply-chat-template-kwargs '{"thinking_mode":"thinking","preserve_thinking":true}'
    --num-rollout 200
    --global-batch-size 128
    --max-tokens-per-gpu 8192
    --data-pad-size-multiplier "${DATA_PAD_SIZE_MULTIPLIER:-128}"
    --sft-oversize-strategy skip
    --sft-max-in-flight-steps 2
    "${EVAL_ARGS[@]}"
    --balance-data
    --qkv-format thd
    --use-dynamic-batch-size
    --tensor-model-parallel-size 2
    --pipeline-model-parallel-size 2
    --context-parallel-size 4
    --expert-model-parallel-size 64
    --expert-tensor-parallel-size 1
    --sequence-parallel
    --allgather-cp
    --cp-partition-mode contiguous
    --calculate-per-token-loss
    --empty-unused-memory-level 1
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --recompute-loss-function
    --log-probs-chunk-size 4096
    --moe-token-dispatcher-type alltoall
    --optimizer adam
    --lr 1e-6
    --lr-decay-style "${LR_DECAY_STYLE:-constant}"
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 "${ADAM_BETA2:-0.98}"
    --adam-eps 1e-8
    --clip-grad 1.0
    --optimizer-cpu-offload
    --overlap-cpu-optimizer-d2h-h2d
    --use-precision-aware-optimizer
    --bf16
    --transformer-impl transformer_engine
    --attention-backend flash
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --attention-softmax-in-fp32
    --accumulate-allreduce-grads-in-fp32
    --seed 1234
    --trust-remote-code
    --log-interval 1
    --use-clearml
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME:-Relax/sft/vision}"
    --tb-experiment-name "${EXP_NAME}-$(date +%Y%m%d-%H%M%S)"
    --use-tensorboard
    --sft-tq-timeout-minutes 90
    --moe-permute-fusion
    "$@"
)
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
    printf '\n'
    exit 0
fi
# The metrics runtime environment can contain credentials.
set +x
RUNTIME_ENV_JSON=$(python3 - <<'PY'
import json
import os

runtime = json.loads(os.environ.get("RUNTIME_ENV_JSON", "{}"))
env = runtime.setdefault("env_vars", {})
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    env[key] = os.environ[key]
for key, default in (("CUDA_DEVICE_MAX_CONNECTIONS", "1"), ("NCCL_NVLS_ENABLE", "0"),
                     ("RELAX_PROCESSOR_POOL_SIZE", "8"),
                     ("MEGATRON_SYNC_SAVE_BOUNDED_STAGING", "1"), ("MEGATRON_SYNC_SAVE_STAGE_BYTES", "0")):
    env[key] = os.environ.get(key, env.get(key, default))
print(json.dumps(runtime))
PY
)
mkdir -p "${SAVE_DIR}/${EXP_NAME}/logs"
ray job submit \
    ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_JOB_ADDRESS:-${RAY_DASHBOARD_ADDRESS:-http://127.0.0.1:8265}}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train \
    "${TRAIN_ARGS[@]}" \
    2>&1 | tee "${SAVE_DIR}/${EXP_NAME}/logs/submit-$(date +%Y%m%d-%H%M%S).log"
