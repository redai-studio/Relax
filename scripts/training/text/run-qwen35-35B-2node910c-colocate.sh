#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# qwen35-dapo, Megatron + SGLang colocate on 16 Ascend 910C NPUs per node.
# Set MODEL_DIR (HF checkpoint), SAVE_DIR (shared checkpoint root), and EVAL_DATA (AIME JSONL).
# Set DATA_DIR to the training dataset directory or PROMPT_DATA to the training file.
# On the head of an existing Ray cluster: NNODES=2 bash run-qwen35-35B-2node910c-colocate.sh submit
# On every pod of a new TorchJob: NNODES=2 bash run-qwen35-35B-2node910c-colocate.sh multinode
# DRY_RUN=1 prints the training arguments without starting Ray. RAY_NO_WAIT=1 submits asynchronously.
# SAVE_DIR is a shared checkpoint root. Reuse EXP_NAME to resume, change it for a new run.
set -eo pipefail
mode=${1:-submit}
case "$mode" in submit|multinode) ;; *) echo "Usage: $0 [submit|multinode]" >&2; exit 2 ;; esac
[[ $# -le 1 ]] || exit 2
RELAX=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)
export RELAX
NNODES=${NNODES:-${WORLD_SIZE:-2}}
NUM_NPUS=${NUM_NPUS:-16}
[[ $NNODES =~ ^[1-9][0-9]*$ && $NUM_NPUS == 16 ]] || { echo "Expected positive NNODES and NUM_NPUS=16" >&2; exit 2; }
TOTAL_NPUS=$((NNODES * NUM_NPUS))
DP_SIZE=$NNODES
EP_SIZE=16
(( NNODES % 2 == 0 )) || EP_SIZE=8
N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-8}
NUM_ROLLOUT=${NUM_ROLLOUT:-3000}
[[ $N_SAMPLES_PER_PROMPT =~ ^[1-9][0-9]*$ && $NUM_ROLLOUT =~ ^[1-9][0-9]*$ ]] || exit 2
if [[ -n ${GLOBAL_BATCH_SIZE:-} ]]; then
    [[ $GLOBAL_BATCH_SIZE =~ ^[1-9][0-9]*$ ]] || exit 2
    ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-$((GLOBAL_BATCH_SIZE / N_SAMPLES_PER_PROMPT))}
fi
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-16}
[[ $ROLLOUT_BATCH_SIZE =~ ^[1-9][0-9]*$ ]] || exit 2
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-$((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT))}
if (( GLOBAL_BATCH_SIZE != ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT || GLOBAL_BATCH_SIZE % DP_SIZE )); then
    echo "GBS must equal prompts x samples and be divisible by training DP=$DP_SIZE" >&2
    exit 2
fi
: "${MODEL_DIR:?Set MODEL_DIR to the HF checkpoint}"
PROMPT_DATA=${PROMPT_DATA:-${DATA_DIR:?Set DATA_DIR or PROMPT_DATA}/dapo-math-17k.jsonl}
: "${EVAL_DATA:?Set EVAL_DATA to the AIME eval JSONL}"
: "${SAVE_DIR:?Set SAVE_DIR to the shared checkpoint root}"
EXP_NAME=${EXP_NAME:-qwen35-dapo-${NNODES}n-gbs$GLOBAL_BATCH_SIZE}
SAVE_INTERVAL=${SAVE_INTERVAL:-100}

source "$RELAX/scripts/entrypoint/runtime-env-npu.sh"
setup_910c_env

export MINDSPEED_BRIDGE_GDN_BACKEND=ascendc
export RELAX_ROLLOUT_EXTRA_ENV_VARS=SGLANG_MEMORY_SAVER_CUDA_GRAPH=false
export ASCEND_CUSTOM_OPP_PATH="/usr/local/python3.12.15/lib/python3.12/site-packages/fla_npu/opp/vendors/fla_npu_transformer${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export HCCL_HOST_SOCKET_PORT_RANGE=63000-63050
export HCCL_NPU_SOCKET_PORT_RANGE=64000-64050
export HYDRA_FULL_ERROR=1
export CPU_AFFINITY_CONF=1
export TORCH_HCCL_ZERO_COPY=1
export MULTI_STREAM_MEMORY_REUSE=1
export HCCL_OP_EXPANSION_MODE="AIV"
export SGLANG_NPU_USE_MULTI_STREAM=1
export SGLANG_NPU_ASYNC_EXPONENTIAL=1
export SGLANG_GMM2_TRITON=1
export SGLANG_MOE_FRONT_FUSION=1
export SGLANG_NPU_FULL_ATTN_FUSION=1
export ASCEND_USE_FIA=1
export GDN_ATTN_BACKEND_TRITON=0
export STREAMS_PER_DEVICE=32
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_PREFILL_DELAYER_MAX_DELAY_PASSES=30
export TASK_QUEUE_ENABLE=1
export SGLANG_NPU_GDN_UPDATE_FUSED=1
export SGLANG_NPU_TP_ASCENDC_FUSION=1
export SGLANG_NPU_GDN_RECURRENT_ASCENDC=1
export SGLANG_NPU_EXP_RACE_TRITON=1

source "$RELAX/scripts/models/qwen35-35B-A3B.sh"

CKPT_ARGS=(
    --hf-checkpoint "$MODEL_DIR"
    --megatron-to-hf-mode bridge
    --ref-load "$MODEL_DIR"
    --load "$SAVE_DIR/$EXP_NAME"
    --save "$SAVE_DIR/$EXP_NAME"
    --save-interval "$SAVE_INTERVAL"
    --max-actor-ckpt-to-keep 2
)

ROLLOUT_ARGS=(
  --prompt-data "$PROMPT_DATA"
  --input-key prompt
  --label-key label
  --apply-chat-template
  --rollout-shuffle
  --rm-type dapo
  --reward-key score
  --num-rollout ${NUM_ROLLOUT}
  --rollout-batch-size "$ROLLOUT_BATCH_SIZE"
  --n-samples-per-prompt "$N_SAMPLES_PER_PROMPT"
  --rollout-max-response-len 8192
  --rollout-temperature 1
  --global-batch-size "$GLOBAL_BATCH_SIZE"
  --use-fault-tolerance
)

PERF_ARGS=(
  --tensor-model-parallel-size 8
  --sequence-parallel
  --pipeline-model-parallel-size 2
  --context-parallel-size 1
  --expert-model-parallel-size "$EP_SIZE"
  --expert-tensor-parallel-size 1
  --use-dynamic-batch-size
  --qkv-format thd
  --max-tokens-per-gpu 20480
  --no-rope-fusion
  --no-gradient-accumulation-fusion
  --balance-data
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
  --overlap-grad-reduce
  --overlap-param-gather
)

GRPO_ARGS=(
  --advantage-estimator grpo
  --use-kl-loss
  --kl-loss-coef 0.00
  --kl-loss-type low_var_kl
  --entropy-coef 0.00
  --eps-clip 0.2
  --eps-clip-high 0.28
  --use-tis
)

SGLANG_ARGS=(
  --rollout-num-gpus-per-engine 8
  --sglang-mem-fraction-static 0.7
  --sglang-max-running-requests 128
  # --sglang-cuda-graph-bs 4 8 16 24 32 40 48 64 128
  --sglang-device npu
  --sglang-disable-radix-cache
  --sglang-chunked-prefill-size 8192
  --sglang-max-prefill-tokens 8192
  --sglang-enable-dp-attention
  --sglang-enable-dp-lm-head
  --sglang-attention-backend ascend
  --sglang-pp-size 1
  --sglang-dp-size 1
  --sglang-ep-size 1
  --sglang-max-mamba-cache-size 192
  --sglang-router-policy round_robin
  --sglang-mamba-ssm-dtype bfloat16
  --sglang-tokenizer-backend fastokens
)

MISC_ARGS=(
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
  --use-flash-attn
)

EVAL_ARGS=(
  --log-passrate
  --eval-interval 20000
  --skip-eval-before-train
  --eval-prompt-data aime "$EVAL_DATA"
  --n-samples-per-eval-prompt 8
  --eval-max-response-len 8192
)

TRAIN_ARGS=(
    --train-backend megatron --colocate --selective-offload --max-staleness 0 --use-health-check
    --actor-num-nodes "$NNODES" --actor-num-gpus-per-node 16 --num-gpus-per-node 16
    --resource "{\"actor\":[1,$TOTAL_NPUS],\"rollout\":[1,$TOTAL_NPUS]}"
    --num-data-storage-units "$NNODES"
    "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${ROLLOUT_ARGS[@]}"
    "${PERF_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${GRPO_ARGS[@]}"
    "${SGLANG_ARGS[@]}" "${MISC_ARGS[@]}" "${EVAL_ARGS[@]}"
)

extra_env=(
    ASCEND_USE_FIA CPU_AFFINITY_CONF GDN_ATTN_BACKEND_TRITON HCCL_OP_EXPANSION_MODE HYDRA_FULL_ERROR
    MULTI_STREAM_MEMORY_REUSE RELAX_ROLLOUT_EXTRA_ENV_VARS SGLANG_ENABLE_OVERLAP_PLAN_STREAM
    SGLANG_GMM2_TRITON SGLANG_MOE_FRONT_FUSION SGLANG_NPU_ASYNC_EXPONENTIAL SGLANG_NPU_EXP_RACE_TRITON
    SGLANG_NPU_FULL_ATTN_FUSION SGLANG_NPU_GDN_RECURRENT_ASCENDC SGLANG_NPU_GDN_UPDATE_FUSED
    SGLANG_NPU_TP_ASCENDC_FUSION SGLANG_NPU_USE_MULTI_STREAM SGLANG_PREFILL_DELAYER_MAX_DELAY_PASSES
    STREAMS_PER_DEVICE TASK_QUEUE_ENABLE TORCH_HCCL_ZERO_COPY
)
submit_910c_job "$mode" "http://${HOST_IP:-127.0.0.1}:8265" extra_env "${TRAIN_ARGS[@]}"
