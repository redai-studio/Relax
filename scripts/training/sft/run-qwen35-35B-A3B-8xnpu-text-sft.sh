#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Qwen3.5-35B-A3B text SFT on messages JSONL, one existing Ray node with 8 logical Ascend 910C devices.
# From the head node, set MODEL_DIR, DATA_DIR and SAVE_DIR to absolute shared roots.
# DRY_RUN=1 bash scripts/training/sft/run-qwen35-35B-A3B-8xnpu-text-sft.sh
# Set DATA_DIR/sft.jsonl to user/assistant messages. NPU_SMOKE_TEST=1 uses a separate checkpoint.
# SFT_MTP=1 enables the checkpoint's single MTP layer and uses a separate experiment name.
# To extend a smoke run with the saved schedule, keep EXP_NAME and set NPU_SMOKE_RESUME=1.
# Omit DRY_RUN to submit. No Ray startup, job cancellation or process cleanup.
set -eo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RELAX="$(cd "$SCRIPT_DIR/../../.." && pwd)"
source "$RELAX/scripts/models/qwen35-35B-A3B.sh"

: "${MODEL_DIR:?Set MODEL_DIR to the model root}"
: "${DATA_DIR:?Set DATA_DIR to the dataset root}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
PROJECT_NAME="${PROJECT_NAME:-Relax/sft/text}"
EXP_NAME="${EXP_NAME:-qwen35-35b-a3b-text-sft-8xnpu}"
NPU_SMOKE_TEST="${NPU_SMOKE_TEST:-0}"
[[ $NPU_SMOKE_TEST =~ ^[01]$ ]] || { echo "NPU_SMOKE_TEST must be 0 or 1" >&2; exit 2; }
SFT_MTP="${SFT_MTP:-0}"
[[ $SFT_MTP =~ ^[01]$ ]] || { echo "SFT_MTP must be 0 or 1" >&2; exit 2; }
MTP_ARGS=()
if [[ $SFT_MTP == 1 ]]; then
   EXP_NAME="$EXP_NAME-mtp"
   MTP_ARGS=(--enable-mtp-training --mtp-num-layers 1 --mtp-loss-scaling-factor 0.2)
fi
if [[ $NPU_SMOKE_TEST == 1 ]]; then
   EXP_NAME="$EXP_NAME-smoke"
   NUM_ROLLOUT="${NUM_ROLLOUT:-1}"
   SAVE_INTERVAL="${SAVE_INTERVAL:-1}"
   BATCH_SIZE=8
else
   NUM_ROLLOUT="${NUM_ROLLOUT:-100}"
   SAVE_INTERVAL="${SAVE_INTERVAL:-100}"
   BATCH_SIZE=64
fi
now=$(date +%Y%m%d-%H%M%S)
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
[[ ${DRY_RUN:-0} =~ ^[01]$ ]] || { echo "DRY_RUN must be 0 or 1" >&2; exit 2; }
[[ $EXP_NAME =~ ^[a-zA-Z0-9_-][a-zA-Z0-9._-]*$ ]] || { echo "Invalid EXP_NAME" >&2; exit 2; }
[[ $NUM_ROLLOUT =~ ^[1-9][0-9]*$ && $SAVE_INTERVAL =~ ^[1-9][0-9]*$ ]] || {
   echo "NUM_ROLLOUT and SAVE_INTERVAL must be positive integers" >&2
   exit 2
}
for root in "$MODEL_DIR" "$DATA_DIR" "$SAVE_DIR"; do
   [[ $root == /* ]] || { echo "Expected an absolute path: $root" >&2; exit 2; }
done

CHECKPOINT="$MODEL_DIR/Qwen3.5-35B-A3B"
CKPT_ARGS=(
   --hf-checkpoint "$CHECKPOINT"
   --megatron-to-hf-mode bridge
   --warm-hf-checkpoint-page-cache
   --load "$SAVE_DIR/$EXP_NAME"
   --save "$SAVE_DIR/$EXP_NAME"
   --save-interval "$SAVE_INTERVAL"
   --max-actor-ckpt-to-keep 1
)
NPU_SMOKE_RESUME="${NPU_SMOKE_RESUME:-0}"
[[ $NPU_SMOKE_RESUME =~ ^[01]$ ]] || { echo "NPU_SMOKE_RESUME must be 0 or 1" >&2; exit 2; }
if [[ $NPU_SMOKE_RESUME == 1 ]]; then
   [[ $NPU_SMOKE_TEST == 1 ]] || { echo "NPU_SMOKE_RESUME requires NPU_SMOKE_TEST=1" >&2; exit 2; }
   CKPT_ARGS+=(--use-checkpoint-opt-param-scheduler)
fi

PROMPT_SET="$DATA_DIR/sft.jsonl"
INPUTS=("$CHECKPOINT/config.json" "$PROMPT_SET")
SFT_ARGS=(
   --loss-type sft
   --prompt-data "$PROMPT_SET"
   --input-key messages
   --num-rollout "$NUM_ROLLOUT"
   --global-batch-size "$BATCH_SIZE"
   --balance-data
   --sft-max-in-flight-steps 1
   --sft-chunked-logits
   --sft-logits-chunk-size 2048
)

PERF_ARGS=(
   --tensor-model-parallel-size 4
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 8
   --expert-tensor-parallel-size 1
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --qkv-format thd
   --use-dynamic-batch-size
   --max-tokens-per-gpu 10240
   --no-rope-fusion
   --no-gradient-accumulation-fusion
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-5
   --lr-decay-style cosine
   --min-lr 1e-6
   --clip-grad 1.0
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
   --optimizer-cpu-offload
   --overlap-cpu-optimizer-d2h-h2d
   --use-precision-aware-optimizer
   --use-distributed-optimizer
   --moe-router-load-balancing-type "none"
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
   --use-flash-attn
)

METRICS_ARGS=(
   --use-clearml
   --use-metrics-service
   --tb-project-name "$PROJECT_NAME"
   --tb-experiment-name "$EXP_NAME-$now"
)

TRAIN_ARGS=(
   --train-backend megatron
   --resource '{"sft": [1, 0], "actor": [1, 8]}'
   --actor-num-nodes 1
   --actor-num-gpus-per-node 8
   --num-gpus-per-node 8
   --colocate
   --num-data-storage-units 1
   --use-health-check
   "${MODEL_ARGS[@]}"
   "${CKPT_ARGS[@]}"
   "${SFT_ARGS[@]}"
   "${MTP_ARGS[@]}"
   "${OPTIMIZER_ARGS[@]}"
   "${METRICS_ARGS[@]}"
   "${PERF_ARGS[@]}"
   "${MISC_ARGS[@]}"
)

if [[ ${DRY_RUN:-0} == 1 ]]; then
   python3 -c 'import json,sys; print(json.dumps({"argv": sys.argv[1:]}))' python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
   exit 0
fi

if [[ $NPU_SMOKE_RESUME == 1 ]]; then
   INPUTS+=("$SAVE_DIR/$EXP_NAME/latest_checkpointed_iteration.txt")
fi
for input in "${INPUTS[@]}"; do
   if [[ ! -f $input || ! -r $input || ! -s $input ]]; then
      echo "Missing, unreadable or empty input: $input" >&2
      exit 1
   fi
done
[[ -d $SAVE_DIR && -w $SAVE_DIR ]] || { echo "Need writable SAVE_DIR: $SAVE_DIR" >&2; exit 1; }
if [[ -e $SAVE_DIR/$EXP_NAME ]]; then
   [[ -d $SAVE_DIR/$EXP_NAME && -w $SAVE_DIR/$EXP_NAME && ! $SAVE_DIR/$EXP_NAME -ef $CHECKPOINT ]] || {
      echo "Invalid or unsafe checkpoint directory: $SAVE_DIR/$EXP_NAME" >&2
      exit 1
   }
fi
{ set +x; } 2>/dev/null
source "$RELAX/scripts/entrypoint/runtime-env-npu.sh"
if [[ -z ${RELAX_ENTRYPOINT_MODE:-} ]]; then
   setup_910c_env
fi
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-63000-63150}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-64000-64150}"
export TMS_HOOK_MODE="${TMS_HOOK_MODE:-preload}"
export ASCEND_COREDUMP_SIGNAL="${ASCEND_COREDUMP_SIGNAL:-none}"
export HYDRA_FULL_ERROR=1
export MINDSPEED_BRIDGE_GDN_BACKEND="${MINDSPEED_BRIDGE_GDN_BACKEND:-ascendc}"
export MINDSPEED_BRIDGE_GDN_USE_TORCH_CONV="${MINDSPEED_BRIDGE_GDN_USE_TORCH_CONV:-1}"
export GDN_ATTN_BACKEND_TRITON="${GDN_ATTN_BACKEND_TRITON:-0}"
fla_vendor=/usr/local/python3.12.15/lib/python3.12/site-packages/fla_npu/opp/vendors/fla_npu_transformer
if [[ -d $fla_vendor ]]; then
   export ASCEND_CUSTOM_OPP_PATH="$fla_vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
fi
# Ray owns the allocation. Do not replace the scheduler's visible device list with fixed IDs.
base_runtime=${RUNTIME_ENV_JSON:-'{}'}
RUNTIME_ENV_JSON=$(build_910c_runtime_env HYDRA_FULL_ERROR GDN_ATTN_BACKEND_TRITON CLEARML_OFFLINE_MODE <<< "$base_runtime")
source "$RELAX/scripts/entrypoint/ray-status.sh"
dashboard="${RAY_DASHBOARD_ADDRESS:-http://127.0.0.1:8265}"
ray job list --address="$dashboard" >/dev/null
mkdir -p "$SCRIPT_DIR/log"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
   --address="$dashboard" \
   ${WORKING_DIR:+--working-dir "$WORKING_DIR"} \
   --runtime-env-json="$RUNTIME_ENV_JSON" \
   -- python3 -m relax.entrypoints.train \
   "${TRAIN_ARGS[@]}" 2>&1 | tee "$SCRIPT_DIR/log/$EXP_NAME-$now.log"
