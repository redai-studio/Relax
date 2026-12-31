#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Muse-Glimmer-1.5-30B 16x Ascend 910C colocate (sync) GRPO RL on OpenR1-MM.
# Layout: actor & rollout time-share all 16 Ascend 910C dies.
#   Actor:   TP=2, PP=4 (10|15|15|12 frozen ViT; 8|16|16|12 unfrozen ViT), DP=2
#            (num_query_groups=2 => TP<=2).
#   Rollout: 8 x TP=2 SGLang NPU engines (ASCEND_USE_FIA=1 for hybrid SWA).
#
# Usage on the head of an existing Ray cluster:
#   MODEL_DIR=/path/to/models DATA_DIR=/path/to/data \
#     bash scripts/training/multimodal/run-muse-glimmer-1.5-30B-16xnpu-openr1mm-colocate.sh submit
#
# Set FREEZE_VISION_MODEL=0 to train the vision tower, or DRY_RUN=1 to print
# the resolved launch command without submitting.

set -eo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

mode=submit
if [[ ${1:-} == submit || ${1:-} == multinode ]]; then
    mode=$1
    shift
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RELAX="$(cd "${SCRIPT_DIR}/../../.." && pwd -P)"
export RELAX

NNODES="${NNODES:-1}"
NPUS_PER_NODE="${NPUS_PER_NODE:-16}"
TOTAL_NPUS="${TOTAL_NPUS:-$((NNODES * NPUS_PER_NODE))}"
TP="${TP:-2}"
PP="${PP:-4}"
CP="${CP:-1}"
EP="${EP:-1}"
ROLLOUT_TP="${ROLLOUT_TP:-2}"

if [[ ! $NNODES =~ ^[1-9][0-9]*$ || ! $NPUS_PER_NODE =~ ^[1-9][0-9]*$ || ! $TOTAL_NPUS =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: NNODES, NPUS_PER_NODE, and TOTAL_NPUS must be positive integers." >&2
    exit 2
fi
if [[ ! $TP =~ ^[1-9][0-9]*$ || ! $PP =~ ^[1-9][0-9]*$ || ! $CP =~ ^[1-9][0-9]*$ || ! $EP =~ ^[1-9][0-9]*$ || ! $ROLLOUT_TP =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: TP, PP, CP, EP, and ROLLOUT_TP must be positive integers." >&2
    exit 2
fi
if (( TOTAL_NPUS != NNODES * NPUS_PER_NODE )); then
    echo "ERROR: TOTAL_NPUS=${TOTAL_NPUS} must equal NNODES*NPUS_PER_NODE=$((NNODES * NPUS_PER_NODE)) (for single-node 8-NPU, set NPUS_PER_NODE=8)." >&2
    exit 2
fi
if (( TP > 2 || 2 % TP != 0 )); then
    echo "ERROR: TP=${TP} must divide Muse-Glimmer's num_query_groups=2 (1 or 2)." >&2
    exit 2
fi
if (( TOTAL_NPUS % (TP * PP * CP) != 0 )); then
    echo "ERROR: TOTAL_NPUS=${TOTAL_NPUS} must be divisible by TP*PP*CP=$((TP * PP * CP))." >&2
    exit 2
fi
if (( TOTAL_NPUS % ROLLOUT_TP != 0 )); then
    echo "ERROR: TOTAL_NPUS=${TOTAL_NPUS} must be divisible by ROLLOUT_TP=${ROLLOUT_TP}." >&2
    exit 2
fi

PROJECT_NAME="${PROJECT_NAME:-Relax/dev/colocate_openr1mm_npu}"
EXP_NAME="${EXP_NAME:-muse-glimmer-1.5-30b-grpo-${TOTAL_NPUS}xnpu-colocate}"
HF_CHECKPOINT="${HF_CHECKPOINT:-${MODEL_DIR:?Set MODEL_DIR or HF_CHECKPOINT}/Muse-Glimmer-1.5-30B}"
DATA_DIR="${DATA_DIR:-${RELAX}/exps}"
SAVE_DIR="${SAVE_DIR:-${RELAX}/exps}"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/log}"
export LOG_DIR
now=$(date "+%Y%m%d-%H%M%S")

USER_PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-}"
source "${RELAX}/scripts/entrypoint/runtime-env-npu.sh"
if [[ ${DRY_RUN:-0} != 1 ]]; then
    setup_910c_env
fi
DEFAULT_NPU_IDS=$(seq -s, 0 $((NPUS_PER_NODE - 1)))
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-${DEFAULT_NPU_IDS}}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-63000-63150}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-64000-64150}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
export PYTORCH_NPU_ALLOC_CONF="${USER_PYTORCH_NPU_ALLOC_CONF:-expandable_segments:False}"
export TMS_HOOK_MODE="${TMS_HOOK_MODE:-preload}"
export ASCEND_USE_FIA="${ASCEND_USE_FIA:-1}"
export FREEZE_VISION_MODEL="${FREEZE_VISION_MODEL:-1}"

source "${RELAX}/scripts/models/${MODEL_CONFIG:-muse-glimmer-1.5-30B}.sh"

NUM_ROLLOUT="${NUM_ROLLOUT:-100}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-16}"
N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-8}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-$((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT))}"
SAVE_CHECKPOINT="${SAVE_CHECKPOINT:-1}"

if [[ ${PP} -eq 4 ]]; then
    if [[ ${FREEZE_VISION_MODEL} == 0 ]]; then
        PP_FIRST_LAYERS="${PP_FIRST_LAYERS-8}"
    else
        PP_FIRST_LAYERS="${PP_FIRST_LAYERS-10}"
    fi
    PP_LAST_LAYERS="${PP_LAST_LAYERS-12}"
else
    PP_FIRST_LAYERS="${PP_FIRST_LAYERS-}"
    PP_LAST_LAYERS="${PP_LAST_LAYERS-}"
fi

CKPT_ARGS=(
    --hf-checkpoint "${HF_CHECKPOINT}"
    --ref-load "${HF_CHECKPOINT}"
    --megatron-to-hf-mode bridge
    --warm-hf-checkpoint-page-cache
)
if [[ ${SAVE_CHECKPOINT} == 1 ]]; then
    CKPT_ARGS+=(
        --save "${SAVE_DIR}/${EXP_NAME}/"
        --save-interval "${SAVE_INTERVAL:-50}"
        --max-actor-ckpt-to-keep "${MAX_ACTOR_CKPT_TO_KEEP:-1}"
    )
fi

PROMPT_SET="${PROMPT_SET:-${DATA_DIR}/multimodal-open-r1-8k-verified/data/train-00000-of-00001_converted_noextract.parquet}"
SYSTEM_PROMPT="Solve the multimodal reasoning problem carefully. Provide your final concise answer enclosed within <answer> </answer> tags, e.g., <answer>42</answer>."

ROLLOUT_ARGS=(
    --prompt-data "${PROMPT_SET}"
    --input-key prompt
    --label-key label
    --apply-chat-template
    --rollout-shuffle
    --custom-rm-path relax.utils.data.muse_glimmer.muse_openr1mm_reward_func
    --num-rollout "${NUM_ROLLOUT}"
    --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
    --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}"
    --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN:-4096}"
    --rollout-max-prompt-len "${ROLLOUT_MAX_PROMPT_LEN:-2048}"
    --rollout-max-context-len "${ROLLOUT_MAX_CONTEXT_LEN:-8192}"
    --rollout-temperature "${ROLLOUT_TEMPERATURE:-0.8}"
    --global-batch-size "${GLOBAL_BATCH_SIZE}"
    --multimodal-keys '{"image":"image"}'
    --system-prompt "${SYSTEM_PROMPT}"
)

PERF_ARGS=(
    --tensor-model-parallel-size "${TP}"
    --pipeline-model-parallel-size "${PP}"
    --context-parallel-size "${CP}"
    --expert-model-parallel-size "${EP}"
    --expert-tensor-parallel-size 1
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --calculate-per-token-loss
    --use-dynamic-batch-size
    --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-8192}"
    --no-rope-fusion
    --no-gradient-accumulation-fusion
)
if [[ ${TP} -gt 1 ]]; then
    PERF_ARGS+=(--sequence-parallel)
fi
if [[ ${PP} -gt 1 && -n ${PP_FIRST_LAYERS:-} ]]; then
    PERF_ARGS+=(--decoder-first-pipeline-num-layers "${PP_FIRST_LAYERS}")
fi
if [[ ${PP} -gt 1 && -n ${PP_LAST_LAYERS:-} ]]; then
    PERF_ARGS+=(--decoder-last-pipeline-num-layers "${PP_LAST_LAYERS}")
fi
if [[ ${FREEZE_VISION_MODEL} == 1 ]]; then
    PERF_ARGS+=(--freeze-vision-model)
fi

GRPO_ARGS=(
    --advantage-estimator grpo
    --kl-loss-coef 0.00
    --kl-loss-type low_var_kl
    --kl-coef 0.00
    --entropy-coef 0.00
    --eps-clip 0.2
    --eps-clip-high 0.28
    --use-tis
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr "${LR:-1e-6}"
    --lr-decay-style constant
    --weight-decay 0.0
    --adam-beta1 0.9
    --adam-beta2 0.98
    --clip-grad 1.0
    --use-distributed-optimizer
    --optimizer-cpu-offload
    --optimizer-offload-fraction 1.0
    --overlap-cpu-optimizer-d2h-h2d
    --use-precision-aware-optimizer
)

WANDB_ARGS=(
    --use-tensorboard
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${EXP_NAME}-${now}"
)

# Rollout: 8 x TP=2 SGLang NPU engines (~28.5 GiB BF16 weights per die).
SGLANG_ARGS=(
    --rollout-num-gpus-per-engine "${ROLLOUT_TP}"
    --sglang-device npu
    --sglang-attention-backend ascend
    --sglang-external-model-package "${SGLANG_EXTERNAL_MODEL_PACKAGE:-relax.models.muse_glimmer.sglang}"
    --sglang-mm-feature-transport cpu
    --sglang-weight-loader-disable-mmap
    --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC:-0.56}"
    --sglang-context-length "${SGLANG_CONTEXT_LENGTH:-8192}"
    --sglang-cuda-graph-backend-prefill disabled
    --sglang-cuda-graph-backend-decode "${SGLANG_CUDA_GRAPH_BACKEND_DECODE:-full}"
)

MISC_ARGS=(
    --seed "${SEED:-42}"
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --attention-backend flash
)

# Actor uses --selective-offload (no TMS preload), so expandable_segments:True
# eliminates PyTorch NPU caching-allocator fragmentation on PP3 (202K lm_head)
# while SGLang engines keep expandable_segments:False for TMS VMM sleep/wake.
if [[ -z ${TRAIN_ENV_JSON:-} ]]; then
    TRAIN_ENV_JSON='{"PYTORCH_NPU_ALLOC_CONF":"expandable_segments:True"}'
fi

extra_env=(HCCL_OP_EXPANSION_MODE TMS_HOOK_MODE ASCEND_USE_FIA)
TRAIN_ARGS=(
    --train-backend megatron
    --train-env-vars "${TRAIN_ENV_JSON}"
    --resource "{\"actor\": [1, ${TOTAL_NPUS}], \"rollout\": [1, ${TOTAL_NPUS}]}"
    --actor-num-nodes "${NNODES}"
    --actor-num-gpus-per-node "${NPUS_PER_NODE}"
    --num-gpus-per-node "${NPUS_PER_NODE}"
    --max-staleness 0
    --num-data-storage-units "${NUM_DATA_STORAGE_UNITS:-${NNODES}}"
    --colocate
    --selective-offload
    --use-health-check
    --balance-data
    "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${ROLLOUT_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}" "${GRPO_ARGS[@]}" "${WANDB_ARGS[@]}"
    "${PERF_ARGS[@]}" "${SGLANG_ARGS[@]}" "${MISC_ARGS[@]}" "$@"
)

export NUM_NPUS="${NPUS_PER_NODE}"
submit_910c_job "${mode}" "http://${HOST_IP:-127.0.0.1}:8265" extra_env "${TRAIN_ARGS[@]}"
