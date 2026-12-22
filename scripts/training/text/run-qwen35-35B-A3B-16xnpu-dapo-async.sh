#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Qwen3.5-35B-A3B GRPO on DAPO math, 16 logical Ascend 910C devices, 8 for training and 8 for rollout.
# From the head node, set MODEL_DIR, DATA_DIR and SAVE_DIR to absolute shared roots.
# DRY_RUN=1 bash scripts/training/text/run-qwen35-35B-A3B-16xnpu-dapo-async.sh
# Port of run-qwen35-35B-A3B-16xgpu-async.sh using the same-model 910C async template.
# NPU_SMOKE_TEST=1 still reads real DAPO prompts, with a shorter context, separate checkpoint and no AIME.
# To extend a smoke run with the saved schedule, keep EXP_NAME and set NPU_SMOKE_RESUME=1.
# Omit DRY_RUN to submit. No Ray startup, job cancellation or process cleanup.
set -eo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RELAX="$(cd "$SCRIPT_DIR/../../.." && pwd)"
source "$RELAX/scripts/models/qwen35-35B-A3B.sh"

: "${MODEL_DIR:?Set MODEL_DIR to the model root}"
: "${DATA_DIR:?Set DATA_DIR to the dataset root}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
PROJECT_NAME="${PROJECT_NAME:-Relax/dev/dapo-math}"
EXP_NAME="${EXP_NAME:-qwen35-35b-a3b-dapo-grpo-16xnpu-async}"
NPU_SMOKE_TEST="${NPU_SMOKE_TEST:-0}"
[[ $NPU_SMOKE_TEST =~ ^[01]$ ]] || { echo "NPU_SMOKE_TEST must be 0 or 1" >&2; exit 2; }
PROMPT_SET="$DATA_DIR/dapo-math-17k/dapo-math-17k.jsonl"
EVAL_SET="$DATA_DIR/aime-2024/aime-2024.jsonl"
CHAT_ARGS=()
if [[ $NPU_SMOKE_TEST == 1 ]]; then
   EXP_NAME="$EXP_NAME-smoke"
   NUM_ROLLOUT="${NUM_ROLLOUT:-4}"
   SAVE_INTERVAL="${SAVE_INTERVAL:-4}"
   PROMPTS=8
   SAMPLES=4
   # Real DAPO solutions need room for reasoning before the final Answer line.
   RESPONSE_LEN=6144
   CONTEXT_LEN=8192
   # Exercise a different slice of real prompts and sample more broadly for this smoke test.
   TEMPERATURE=1.15
   CHAT_ARGS=(--apply-chat-template-kwargs '{"enable_thinking":false}' --rollout-seed 43)
else
   NUM_ROLLOUT="${NUM_ROLLOUT:-1000}"
   SAVE_INTERVAL="${SAVE_INTERVAL:-50}"
   PROMPTS=16
   SAMPLES=8
   RESPONSE_LEN=8192
   CONTEXT_LEN=20480
   TEMPERATURE=1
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

ROLLOUT_ARGS=(
   --prompt-data "$PROMPT_SET"
   --input-key prompt
   --label-key label
   --apply-chat-template
   "${CHAT_ARGS[@]}"
   --rollout-shuffle
   --rm-type dapo
   --reward-key score
   --num-rollout "$NUM_ROLLOUT"
   --rollout-batch-size "$PROMPTS"
   --n-samples-per-prompt "$SAMPLES"
   --rollout-max-response-len "$RESPONSE_LEN"
   --rollout-max-context-len "$CONTEXT_LEN"
   --rollout-temperature "$TEMPERATURE"
   --global-batch-size "$((PROMPTS * SAMPLES))"
   --use-fault-tolerance
   --partial-rollout
   --over-sampling-batch-size "$((PROMPTS * 3 / 2))"
   --partial-rollout-max-aborted-count 3
)

EVAL_ARGS=(
   --log-passrate
   --skip-eval-before-train
   --eval-interval 20
   --eval-prompt-data aime "$EVAL_SET"
   --n-samples-per-eval-prompt 8
   --eval-max-response-len 8192
   --eval-top-p 0.7
)
INPUTS=("$CHECKPOINT/config.json" "$PROMPT_SET")
if [[ $NPU_SMOKE_TEST == 1 ]]; then
   EVAL_ARGS=()
else
   INPUTS+=("$EVAL_SET")
fi

# Keep the source GPU recipe's packed batches and recomputation. The NPU model config selects alltoall.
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
   --max-tokens-per-gpu "$CONTEXT_LEN"
   --log-probs-chunk-size 2048
   --data-pad-size-multiplier 1024
   --recompute-loss-function
   --no-rope-fusion
   --no-gradient-accumulation-fusion
)

GRPO_ARGS=(
   --advantage-estimator grpo
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28
   --use-tis
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
   --optimizer-cpu-offload
   --overlap-cpu-optimizer-d2h-h2d
   --use-precision-aware-optimizer
   --use-distributed-optimizer
   --moe-router-load-balancing-type "none"
)

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 4
   --sglang-max-running-requests 256
   --sglang-mem-fraction-static 0.7
   # SGLang uses these decode batch sizes for torch.npu.NPUGraph on Ascend.
   --sglang-cuda-graph-bs-decode 4 8 16 32 64 128 192 256
   --sglang-device npu
   # Match Ascend GDN prefill's BF16 chunk state. Training A_log stays in FP32.
   --sglang-mamba-ssm-dtype bfloat16
   --sglang-disable-radix-cache
   --sglang-chunked-prefill-size 8192
   --sglang-max-prefill-tokens 8192
   --sglang-attention-backend ascend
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
   --resource '{"actor": [1, 8], "rollout": [1, 8], "advantages": [1, 0]}'
   --actor-num-nodes 1
   --actor-num-gpus-per-node 8
   --num-gpus-per-node 16
   --fully-async
   --max-staleness 2
   --num-iters-per-train-update 8
   --num-data-storage-units 1
   --use-health-check
   "${MODEL_ARGS[@]}"
   "${CKPT_ARGS[@]}"
   "${ROLLOUT_ARGS[@]}"
   "${OPTIMIZER_ARGS[@]}"
   "${GRPO_ARGS[@]}"
   "${METRICS_ARGS[@]}"
   "${PERF_ARGS[@]}"
   "${EVAL_ARGS[@]}"
   "${SGLANG_ARGS[@]}"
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
