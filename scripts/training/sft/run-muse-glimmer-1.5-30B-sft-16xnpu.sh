#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Muse-Glimmer-1.5-30B multimodal SFT on 16 Ascend 910C NPUs per node.
# Defaults: TP=2, PP=4, VPP=2 (frozen ViT), CP=1, DP=2 on one node; 16K packing with 32K admission.
#
# Usage on the head of an existing Ray cluster:
#   MODEL_DIR=/models PROMPT_DATA=/data/train.jsonl SAVE_DIR=/outputs \
#     bash scripts/training/sft/run-muse-glimmer-1.5-30B-sft-16xnpu.sh submit
#
# Usage on every pod of a new TorchJob (MASTER_ADDR, POD_NAME, and HOST_IP required):
#   MODEL_DIR=/models PROMPT_DATA=/data/train.jsonl SAVE_DIR=/outputs \
#     bash scripts/training/sft/run-muse-glimmer-1.5-30B-sft-16xnpu.sh multinode
#
# Set MULTIMODAL_KEYS='{"video":"videos"}' for video SFT, FREEZE_VISION_MODEL=0
# to train the vision tower, or DRY_RUN=1 to print the resolved training command.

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
ACTOR_NPUS="${ACTOR_NPUS:-$((NNODES * NPUS_PER_NODE))}"
TP="${TP:-2}"
PP="${PP:-4}"
CP="${CP:-1}"
EP="${EP:-1}"

if [[ ! $NNODES =~ ^[1-9][0-9]*$ || ! $NPUS_PER_NODE =~ ^[1-9][0-9]*$ || ! $ACTOR_NPUS =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: NNODES, NPUS_PER_NODE, and ACTOR_NPUS must be positive integers." >&2
    exit 2
fi
if [[ ! $TP =~ ^[1-9][0-9]*$ || ! $PP =~ ^[1-9][0-9]*$ || ! $CP =~ ^[1-9][0-9]*$ || ! $EP =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: TP, PP, CP, and EP must be positive integers." >&2
    exit 2
fi
if (( ACTOR_NPUS != NNODES * NPUS_PER_NODE )); then
    echo "ERROR: ACTOR_NPUS=${ACTOR_NPUS} must equal NNODES*NPUS_PER_NODE=$((NNODES * NPUS_PER_NODE))." >&2
    exit 2
fi
if (( TP > 2 || 2 % TP != 0 )); then
    echo "ERROR: TP=${TP} must divide Muse-Glimmer's num_query_groups=2 (1 or 2)." >&2
    exit 2
fi
if (( CP > 1 )); then
    echo "ERROR: CP=${CP} > 1 is not yet supported with Muse-Glimmer sliding-window attention on TransformerEngineNPU." >&2
    exit 2
fi
if (( ACTOR_NPUS % (TP * PP * CP) != 0 )); then
    echo "ERROR: ACTOR_NPUS=${ACTOR_NPUS} must be divisible by TP*PP*CP=$((TP * PP * CP))." >&2
    exit 2
fi

PROJECT_NAME="${PROJECT_NAME:-Relax/sft/muse-glimmer}"
EXP_NAME="${EXP_NAME:-muse-glimmer-1.5-30b-sft-${ACTOR_NPUS}xnpu}"
HF_CHECKPOINT="${HF_CHECKPOINT:-${MODEL_DIR:?Set MODEL_DIR or HF_CHECKPOINT}/Muse-Glimmer-1.5-30B}"
: "${PROMPT_DATA:?Set PROMPT_DATA to an SFT JSONL file}"
SAVE_DIR="${SAVE_DIR:-/tmp/muse-glimmer-1.5-30b-sft}"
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
export FREEZE_VISION_MODEL="${FREEZE_VISION_MODEL:-1}"

# Default 52-layer PP=4 layout:
# - Frozen ViT: 8-segment VPP=2 split (4|7|8|7|5|7|7|7) to balance PP stages and cut pipeline bubble.
#   Set HYBRID_PP_PATTERN="" to fall back to VPP=1 (10|15|15|12).
# - Unfrozen ViT: VPP=1 split (8|16|16|12) leaving headroom on PP0 for trainable 50-layer ViT.
if [[ ${PP} -eq 4 && ${FREEZE_VISION_MODEL} == 1 ]]; then
    HYBRID_PP_PATTERN="${HYBRID_PP_PATTERN-****|*******|********|*******|*****|*******|*******|*******}"
else
    HYBRID_PP_PATTERN="${HYBRID_PP_PATTERN-}"
fi

if [[ -n ${HYBRID_PP_PATTERN} ]]; then
    DEFAULT_NPU_ALLOC_CONF="expandable_segments:True"
    DEFAULT_OVERLAP_P2P_COMM=0
    if [[ ${FREEZE_VISION_MODEL} == 1 ]]; then
        DEFAULT_OPTIMIZER_OFFLOAD_FRACTION=0.3
    else
        DEFAULT_OPTIMIZER_OFFLOAD_FRACTION=1.0
    fi
else
    DEFAULT_NPU_ALLOC_CONF="expandable_segments:False"
    DEFAULT_OVERLAP_P2P_COMM=1
    DEFAULT_OPTIMIZER_OFFLOAD_FRACTION=1.0
fi
export PYTORCH_NPU_ALLOC_CONF="${USER_PYTORCH_NPU_ALLOC_CONF:-${DEFAULT_NPU_ALLOC_CONF}}"

source "${RELAX}/scripts/models/${MODEL_CONFIG:-muse-glimmer-1.5-30B}.sh"

NUM_EPOCHS="${NUM_EPOCHS:-1}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-16384}"
DEFAULT_SFT_SEQ_LENGTH=$(( MAX_TOKENS_PER_GPU > 32768 ? MAX_TOKENS_PER_GPU : 32768 ))
SFT_SEQ_LENGTH="${SFT_SEQ_LENGTH:-${DEFAULT_SFT_SEQ_LENGTH}}"
if [[ -z ${SFT_OVERSIZE_STRATEGY:-} ]]; then
    if (( MAX_TOKENS_PER_GPU < SFT_SEQ_LENGTH )); then
        SFT_OVERSIZE_STRATEGY=custom
    else
        SFT_OVERSIZE_STRATEGY=skip
    fi
fi
if [[ ${SFT_OVERSIZE_STRATEGY} == custom ]]; then
    SFT_OVERSIZE_CUSTOM_FUNCTION_PATH="${SFT_OVERSIZE_CUSTOM_FUNCTION_PATH:-relax.engine.sft.dataset.oversize.keep_within_sequence_limit}"
fi
RECOMPUTE="${RECOMPUTE:-full}"
RECOMPUTE_MODULES="${RECOMPUTE_MODULES:-core_attn mlp layernorm}"
OPTIMIZER_OFFLOAD_FRACTION="${OPTIMIZER_OFFLOAD_FRACTION:-${DEFAULT_OPTIMIZER_OFFLOAD_FRACTION}}"
OVERLAP_P2P_COMM="${OVERLAP_P2P_COMM:-${DEFAULT_OVERLAP_P2P_COMM}}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-flash}"
LR="${LR:-5e-6}"
RECOMPUTE_LOSS_FUNCTION="${RECOMPUTE_LOSS_FUNCTION:-1}"
OVERLAP_DISTRIBUTED_OPTIMIZER="${OVERLAP_DISTRIBUTED_OPTIMIZER:-0}"
SAVE_CHECKPOINT="${SAVE_CHECKPOINT:-1}"

if [[ -n ${HYBRID_PP_PATTERN} ]]; then
    PP_FIRST_LAYERS=""
    PP_LAST_LAYERS=""
elif [[ ${PP} -eq 4 ]]; then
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
    --num-epoch "${NUM_EPOCHS}"
)
if [[ -n ${TRAIN_STEPS:-} ]]; then CKPT_ARGS+=(--num-rollout "${TRAIN_STEPS}"); fi
if [[ ${SAVE_CHECKPOINT} == 1 ]]; then
    CHECKPOINT_LOAD_DIR="${CHECKPOINT_LOAD_DIR:-${RESUME_CHECKPOINT:-${SAVE_DIR}/${EXP_NAME}/relax}}"
    CHECKPOINT_SAVE_DIR="${CHECKPOINT_SAVE_DIR:-${SAVE_DIR}/${EXP_NAME}/relax}"
    CKPT_ARGS+=(
        --load "${CHECKPOINT_LOAD_DIR}"
        --save "${CHECKPOINT_SAVE_DIR}"
        --save-interval "${SAVE_INTERVAL:-200}"
        --max-actor-ckpt-to-keep "${MAX_ACTOR_CKPT_TO_KEEP:-1}"
    )
    if [[ -n ${SAVE_HF_DIR:-} ]]; then CKPT_ARGS+=(--save-hf "${SAVE_HF_DIR}"); fi
    if [[ -n ${SAVE_HF_POST_HOOK:-} ]]; then CKPT_ARGS+=(--save-hf-post-hook-path "${SAVE_HF_POST_HOOK}"); fi
fi

INPUT_KEY="${INPUT_KEY:-messages}"
TOOL_KEY="${TOOL_KEY-}"
if [[ -z ${MULTIMODAL_KEYS+x} ]]; then MULTIMODAL_KEYS='{"image": "images"}'; fi
if [[ -z ${APPLY_CHAT_TEMPLATE_KWARGS+x} ]]; then APPLY_CHAT_TEMPLATE_KWARGS='{"preserve_thinking": true}'; fi

SFT_ARGS=(
    --loss-type sft
    --prompt-data "${PROMPT_DATA}"
    --input-key "${INPUT_KEY}"
    --image-max-token-num "${IMAGE_MAX_TOKEN_NUM:-256}"
    --image-min-token-num "${IMAGE_MIN_TOKEN_NUM:-1}"
    --global-batch-size "${GLOBAL_BATCH_SIZE}"
    --use-dynamic-batch-size
    --seq-length "${SFT_SEQ_LENGTH}"
    --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
    --sft-oversize-strategy "${SFT_OVERSIZE_STRATEGY}"
    --balance-data
    --per-rank-fetch
    --sft-prefetch-num-workers "${SFT_PREFETCH_WORKERS:-8}"
    --sft-prefetch-buffer-size "${SFT_PREFETCH_BUFFER_SIZE:-128}"
    --sft-max-in-flight-steps "${SFT_MAX_IN_FLIGHT_STEPS:-4}"
    --sft-train-data-prefetch
)
if [[ -n ${SFT_OVERSIZE_CUSTOM_FUNCTION_PATH:-} ]]; then
    SFT_ARGS+=(--sft-oversize-custom-function-path "${SFT_OVERSIZE_CUSTOM_FUNCTION_PATH}")
fi
if [[ -n ${TOOL_KEY} ]]; then SFT_ARGS+=(--tool-key "${TOOL_KEY}"); fi
if [[ -n ${MULTIMODAL_KEYS} ]]; then SFT_ARGS+=(--multimodal-keys "${MULTIMODAL_KEYS}"); fi
if [[ -n ${APPLY_CHAT_TEMPLATE_KWARGS} ]]; then
    SFT_ARGS+=(--apply-chat-template-kwargs "${APPLY_CHAT_TEMPLATE_KWARGS}")
fi

EVAL_ARGS=()
if [[ -n ${EVAL_PROMPT_DATA:-} ]]; then
    EVAL_ARGS=(
        --eval-prompt-data "${EVAL_NAME:-val}" "${EVAL_PROMPT_DATA}"
        --eval-interval "${EVAL_INTERVAL:-100}"
    )
fi

PERF_ARGS=(
    --tensor-model-parallel-size "${TP}"
    --pipeline-model-parallel-size "${PP}"
    --context-parallel-size "${CP}"
    --expert-model-parallel-size "${EP}"
    --expert-tensor-parallel-size 1
    --calculate-per-token-loss
    --qkv-format "${QKV_FORMAT:-thd}"
    --no-rope-fusion
    --no-gradient-accumulation-fusion
    --colocate
    --cross-entropy-loss-fusion
    --sft-chunked-logits
    --log-probs-chunk-size "${LOG_PROBS_CHUNK_SIZE:-2048}"
    --no-offload-train
)
if [[ ${RECOMPUTE_LOSS_FUNCTION} == 1 ]]; then PERF_ARGS+=(--recompute-loss-function); fi
if [[ ${OVERLAP_DISTRIBUTED_OPTIMIZER} == 1 ]]; then PERF_ARGS+=(--overlap-grad-reduce --overlap-param-gather); fi
if [[ ${TP} -gt 1 ]]; then PERF_ARGS+=(--sequence-parallel); fi
if [[ ${PP} -gt 1 && -n ${PP_FIRST_LAYERS:-} ]]; then
    PERF_ARGS+=(--decoder-first-pipeline-num-layers "${PP_FIRST_LAYERS}")
fi
if [[ ${PP} -gt 1 && -n ${PP_LAST_LAYERS:-} ]]; then
    PERF_ARGS+=(--decoder-last-pipeline-num-layers "${PP_LAST_LAYERS}")
fi
if [[ -n ${HYBRID_PP_PATTERN} ]]; then
    PERF_ARGS+=(--hybrid-layer-pattern "${HYBRID_PP_PATTERN}")
fi
if [[ ${OVERLAP_P2P_COMM} == 0 ]]; then
    PERF_ARGS+=(--no-overlap-p2p-communication)
fi
if [[ ${RECOMPUTE} == full ]]; then
    PERF_ARGS+=(
        --recompute-granularity full
        --recompute-method "${RECOMPUTE_METHOD:-uniform}"
        --recompute-num-layers "${RECOMPUTE_NUM_LAYERS:-1}"
    )
elif [[ ${RECOMPUTE} == selective ]]; then
    # shellcheck disable=SC2206
    RECOMPUTE_MOD_ARR=(${RECOMPUTE_MODULES})
    PERF_ARGS+=(
        --recompute-granularity selective
        --recompute-modules "${RECOMPUTE_MOD_ARR[@]}"
    )
fi

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr "${LR}"
    --min-lr "${MIN_LR:-0}"
    --lr-decay-style "${LR_DECAY_STYLE:-cosine}"
    --lr-warmup-fraction "${LR_WARMUP_FRACTION:-0.1}"
    --weight-decay "${WEIGHT_DECAY:-0}"
    --adam-beta1 0.9
    --adam-beta2 "${ADAM_BETA2:-0.999}"
    --adam-eps 1e-8
    --clip-grad 1.0
    --use-distributed-optimizer
)
if [[ ${OPTIMIZER_OFFLOAD_FRACTION} != 0 ]]; then
    OPTIMIZER_ARGS+=(
        --optimizer-cpu-offload
        --optimizer-offload-fraction "${OPTIMIZER_OFFLOAD_FRACTION}"
        --overlap-cpu-optimizer-d2h-h2d
        --use-precision-aware-optimizer
    )
fi

WANDB_ARGS=(
    --use-clearml
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${EXP_NAME}-relax-${now}"
)

MISC_ARGS=(
    --seed "${SEED:-42}"
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --attention-backend "${ATTENTION_BACKEND}"
)

# Relax uses store_true (default false). Consume the negative alias here.
extra_args=()
for arg in "$@"; do
    if [[ $arg == --no-use-health-check ]]; then
        USE_HEALTH_CHECK=0
    else
        extra_args+=("$arg")
    fi
done
set -- "${extra_args[@]}"
case ${USE_HEALTH_CHECK:-1} in
    1) MISC_ARGS+=(--use-health-check) ;;
    0) ;;
    *) echo "USE_HEALTH_CHECK must be 0 or 1" >&2; exit 2 ;;
esac
if [[ ${FREEZE_VISION_MODEL} == 1 ]]; then MISC_ARGS+=(--freeze-vision-model); fi

# The shared submit helper overlays explicit shell values on the runtime environment.
RUNTIME_ENV_JSON=$(jq -ce '.env_vars.RELAX_SELECTIVE_LOGITS //= "1" | .env_vars.RELAX_SFT_SELECTIVE_MULTIMODAL_LOGITS //= "1"' <<< "${RUNTIME_ENV_JSON:-"{}"}")
extra_env=(HCCL_OP_EXPANSION_MODE RELAX_SELECTIVE_LOGITS RELAX_SFT_SELECTIVE_MULTIMODAL_LOGITS)
TRAIN_ARGS=(
    --resource "{\"sft\": [1, 0], \"actor\": [1, ${ACTOR_NPUS}]}"
    --actor-num-nodes "${NNODES}"
    --actor-num-gpus-per-node "${NPUS_PER_NODE}"
    --num-gpus-per-node "${NPUS_PER_NODE}"
    --num-data-storage-units "${NUM_DATA_STORAGE_UNITS:-${NNODES}}"
    "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${SFT_ARGS[@]}" "${EVAL_ARGS[@]}"
    "${PERF_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${WANDB_ARGS[@]}" "${MISC_ARGS[@]}" "$@"
)

export NUM_NPUS="${NPUS_PER_NODE}"
submit_910c_job "${mode}" "http://${HOST_IP:-127.0.0.1}:8265" extra_env "${TRAIN_ARGS[@]}"
