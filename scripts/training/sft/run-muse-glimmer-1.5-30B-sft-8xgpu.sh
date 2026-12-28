#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Muse-Glimmer-1.5-30B multimodal / video / text SFT (8xH800/H20 default, multi-node ready).
#
# Usage:
#   # Image / multimodal SFT (8 GPUs, TP=2 PP=2 DP=2, 32K)
#   MODEL_DIR=/models PROMPT_DATA=/data/train.jsonl SAVE_DIR=/outputs \
#     bash scripts/training/sft/run-muse-glimmer-1.5-30B-sft-8xgpu.sh
#
#   # Video SFT (e.g. LLaVA-Video-178K)
#   MODEL_DIR=/models PROMPT_DATA=/data/video_train.jsonl SAVE_DIR=/outputs \
#     MULTIMODAL_KEYS='{"video":"videos"}' \
#     bash scripts/training/sft/run-muse-glimmer-1.5-30B-sft-8xgpu.sh
#
#   # Unfrozen ViT (single node, 8 GPUs)
#   FREEZE_VISION_MODEL=0 MODEL_DIR=/models PROMPT_DATA=/data/train.jsonl SAVE_DIR=/outputs \
#     bash scripts/training/sft/run-muse-glimmer-1.5-30B-sft-8xgpu.sh
#
#   # Multi-node (e.g. 2 nodes = 16 GPUs) via spmd-multinode.sh or an existing Ray cluster:
#   NUM_NODES=2 MODEL_DIR=/models PROMPT_DATA=/data/train.jsonl SAVE_DIR=/outputs \
#     bash scripts/entrypoint/spmd-multinode.sh \
#     scripts/training/sft/run-muse-glimmer-1.5-30B-sft-8xgpu.sh
#   NUM_NODES=2 RAY_ADDRESS=127.0.0.1:6379 RAY_JOBS_ADDRESS=http://127.0.0.1:8265 \
#     MODEL_DIR=/models PROMPT_DATA=/data/train.jsonl SAVE_DIR=/outputs \
#     bash scripts/entrypoint/ray-job.sh \
#     scripts/training/sft/run-muse-glimmer-1.5-30B-sft-8xgpu.sh

set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RELAX_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

PROJECT_NAME="${PROJECT_NAME:-Relax/sft/muse-glimmer}"
EXP_NAME="${EXP_NAME:-muse-glimmer-1.5-30b-sft-8xgpu}"
now=$(date "+%Y%m%d-%H%M%S")

HF_CHECKPOINT="${HF_CHECKPOINT:-${MODEL_DIR:?Set MODEL_DIR or HF_CHECKPOINT}/Muse-Glimmer-1.5-30B}"
: "${PROMPT_DATA:?Set PROMPT_DATA to an SFT JSONL file}"
SAVE_DIR="${SAVE_DIR:-/tmp/muse-glimmer-1.5-30b-sft}"
export RAY_NO_WAIT="${RAY_NO_WAIT-}"

NUM_EPOCHS="${NUM_EPOCHS:-1}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-32768}"
# Muse Glimmer has num_query_groups=2, so TP must be <= 2.
TP_SIZE="${TP_SIZE:-2}"
PP_SIZE="${PP_SIZE:-2}"
CP_SIZE="${CP_SIZE:-1}"
EP_SIZE="${EP_SIZE:-1}"
NUM_NODES="${NUM_NODES:-1}"
ACTOR_GPUS="${ACTOR_GPUS:-$((NUM_NODES * 8))}"

if [[ "${TP_SIZE}" -gt 2 || "$((2 % TP_SIZE))" -ne 0 ]]; then
    echo "ERROR: TP_SIZE=${TP_SIZE} must divide Muse-Glimmer's num_query_groups=2 (1 or 2)." >&2
    exit 1
fi
if [[ "$((ACTOR_GPUS % (TP_SIZE * PP_SIZE * CP_SIZE)))" -ne 0 ]]; then
    echo "ERROR: ACTOR_GPUS=${ACTOR_GPUS} must be divisible by TP*PP*CP=$((TP_SIZE * PP_SIZE * CP_SIZE))." >&2
    exit 1
fi

# Offset 1.8B 50L ViT on PP0 (e.g. 23|29 for TP=2 PP=2 DP=2 on 8x80GB).
if [[ "${PP_SIZE}" -eq 2 ]]; then
    PP_FIRST_LAYERS="${PP_FIRST_LAYERS-23}"
    PP_LAST_LAYERS="${PP_LAST_LAYERS-29}"
else
    PP_FIRST_LAYERS="${PP_FIRST_LAYERS-}"
    PP_LAST_LAYERS="${PP_LAST_LAYERS-}"
fi

RECOMPUTE="${RECOMPUTE:-full}"
RECOMPUTE_MODULES="${RECOMPUTE_MODULES:-core_attn mlp layernorm}"
OPTIMIZER_OFFLOAD_FRACTION="${OPTIMIZER_OFFLOAD_FRACTION:-1.0}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-flash}"
SELECTIVE_LOGITS="${SELECTIVE_LOGITS:-1}"
LOGITS_CHUNK_SIZE="${LOGITS_CHUNK_SIZE:-2048}"
LR="${LR:-5e-6}"
RECOMPUTE_LOSS_FUNCTION="${RECOMPUTE_LOSS_FUNCTION:-1}"
OVERLAP_DISTRIBUTED_OPTIMIZER="${OVERLAP_DISTRIBUTED_OPTIMIZER:-0}"
SAVE_CHECKPOINT="${SAVE_CHECKPOINT:-1}"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/log}"

mkdir -p "${LOG_DIR}" "${SAVE_DIR}/${EXP_NAME}"
cd "${RELAX_ROOT}"

if (( NUM_NODES > 1 || ACTOR_GPUS > 8 )) && [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    if [[ -z "${RAY_ADDRESS:-}" ]] || ! timeout 5 ray status --address="${RAY_ADDRESS}" >/dev/null 2>&1; then
        echo "ERROR: Multi-node Muse-Glimmer SFT (NUM_NODES=${NUM_NODES}, ACTOR_GPUS=${ACTOR_GPUS}) requires a running Ray cluster. Set RAY_ADDRESS to its GCS address or launch via scripts/entrypoint/spmd-multinode.sh / scripts/entrypoint/ray-job.sh." >&2
        exit 1
    fi
    export RELAX_SKIP_CLUSTER_CLEANUP="${RELAX_SKIP_CLUSTER_CLEANUP:-1}"
    exec bash "${RELAX_ROOT}/scripts/entrypoint/ray-job.sh" "${SCRIPT_DIR}/$(basename -- "${BASH_SOURCE[0]}")" "$@"
fi
if (( NUM_NODES > 1 || ACTOR_GPUS > 8 )) && [[ "${RELAX_ENTRYPOINT_MODE:-}" == local ]]; then
    echo "ERROR: Multi-node Muse-Glimmer SFT (NUM_NODES=${NUM_NODES}, ACTOR_GPUS=${ACTOR_GPUS}) cannot run under RELAX_ENTRYPOINT_MODE=local." >&2
    exit 1
fi
if [ -z "${RELAX_ENTRYPOINT_MODE:-}" ]; then
    source "${RELAX_ROOT}/scripts/entrypoint/local.sh"
fi
source "${RELAX_ROOT}/scripts/models/${MODEL_CONFIG:-muse-glimmer-1.5-30B}.sh"

CKPT_ARGS=(
    --hf-checkpoint "${HF_CHECKPOINT}"
    --ref-load "${HF_CHECKPOINT}"
    --megatron-to-hf-mode bridge
    --num-epoch "${NUM_EPOCHS}"
)
if [[ -n "${TRAIN_STEPS:-}" ]]; then CKPT_ARGS+=(--num-rollout "${TRAIN_STEPS}"); fi
if [[ "${SAVE_CHECKPOINT}" == 1 ]]; then
    CHECKPOINT_LOAD_DIR="${CHECKPOINT_LOAD_DIR:-${RESUME_CHECKPOINT:-${SAVE_DIR}/${EXP_NAME}/relax}}"
    CHECKPOINT_SAVE_DIR="${CHECKPOINT_SAVE_DIR:-${SAVE_DIR}/${EXP_NAME}/relax}"
    CKPT_ARGS+=(
        --load "${CHECKPOINT_LOAD_DIR}"
        --save "${CHECKPOINT_SAVE_DIR}"
        --save-interval "${SAVE_INTERVAL:-200}"
        --max-actor-ckpt-to-keep "${MAX_ACTOR_CKPT_TO_KEEP:-1}"
    )
    if [[ -n "${SAVE_HF_DIR:-}" ]]; then
        CKPT_ARGS+=(--save-hf "${SAVE_HF_DIR}")
    fi
    if [[ -n "${SAVE_HF_POST_HOOK:-}" ]]; then
        CKPT_ARGS+=(--save-hf-post-hook-path "${SAVE_HF_POST_HOOK}")
    fi
fi

INPUT_KEY="${INPUT_KEY:-messages}"
TOOL_KEY="${TOOL_KEY-}"
if [[ -z "${MULTIMODAL_KEYS+x}" ]]; then
    MULTIMODAL_KEYS='{"image":"images"}'
fi
if [[ -z "${APPLY_CHAT_TEMPLATE_KWARGS+x}" ]]; then
    APPLY_CHAT_TEMPLATE_KWARGS='{"preserve_thinking":true}'
fi

SFT_ARGS=(
    --loss-type sft
    --prompt-data "${PROMPT_DATA}"
    --input-key "${INPUT_KEY}"
    --image-max-token-num "${IMAGE_MAX_TOKEN_NUM:-256}"
    --image-min-token-num "${IMAGE_MIN_TOKEN_NUM:-1}"
    --global-batch-size "${GLOBAL_BATCH_SIZE}"
    --use-dynamic-batch-size
    --seq-length "${MAX_TOKENS_PER_GPU}"
    --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
    --sft-oversize-strategy "${SFT_OVERSIZE_STRATEGY:-skip}"
    --balance-data
    --per-rank-fetch
    --sft-prefetch-num-workers "${SFT_PREFETCH_WORKERS:-8}"
    --sft-prefetch-buffer-size "${SFT_PREFETCH_BUFFER_SIZE:-128}"
    --sft-max-in-flight-steps "${SFT_MAX_IN_FLIGHT_STEPS:-4}"
    --sft-train-data-prefetch
)
if [[ -n "${TOOL_KEY}" ]]; then
    SFT_ARGS+=(--tool-key "${TOOL_KEY}")
fi
if [[ -n "${MULTIMODAL_KEYS}" ]]; then
    SFT_ARGS+=(--multimodal-keys "${MULTIMODAL_KEYS}")
fi
if [[ -n "${APPLY_CHAT_TEMPLATE_KWARGS}" ]]; then
    SFT_ARGS+=(--apply-chat-template-kwargs "${APPLY_CHAT_TEMPLATE_KWARGS}")
fi

EVAL_ARGS=()
if [[ -n "${EVAL_PROMPT_DATA:-}" ]]; then
    EVAL_ARGS=(
        --eval-prompt-data "${EVAL_NAME:-val}" "${EVAL_PROMPT_DATA}"
        --eval-interval "${EVAL_INTERVAL:-100}"
    )
fi

PERF_ARGS=(
    --tensor-model-parallel-size "${TP_SIZE}"
    --pipeline-model-parallel-size "${PP_SIZE}"
    --context-parallel-size "${CP_SIZE}"
    --expert-model-parallel-size "${EP_SIZE}"
    --expert-tensor-parallel-size 1
    --calculate-per-token-loss
    --no-rope-fusion
    --colocate
    --cross-entropy-loss-fusion
    --sft-chunked-logits
    --sft-logits-chunk-size "${LOGITS_CHUNK_SIZE}"
    --no-offload-train
)
if [[ "${RECOMPUTE_LOSS_FUNCTION}" == 1 ]]; then PERF_ARGS+=(--recompute-loss-function); fi
if [[ "${OVERLAP_DISTRIBUTED_OPTIMIZER}" == 1 ]]; then PERF_ARGS+=(--overlap-grad-reduce --overlap-param-gather); fi
if [[ "${TP_SIZE}" -gt 1 ]]; then PERF_ARGS+=(--sequence-parallel); fi
if [[ "${CP_SIZE}" -gt 1 ]]; then PERF_ARGS+=(--cp-comm-type "${CP_COMM_TYPE:-all_gather}"); fi
if [[ "${PP_SIZE}" -gt 1 && -n "${PP_FIRST_LAYERS:-}" ]]; then
    PERF_ARGS+=(--decoder-first-pipeline-num-layers "${PP_FIRST_LAYERS}")
fi
if [[ "${PP_SIZE}" -gt 1 && -n "${PP_LAST_LAYERS:-}" ]]; then
    PERF_ARGS+=(--decoder-last-pipeline-num-layers "${PP_LAST_LAYERS}")
fi
if [[ "${RECOMPUTE}" == full ]]; then
    PERF_ARGS+=(
        --recompute-granularity full
        --recompute-method "${RECOMPUTE_METHOD:-uniform}"
        --recompute-num-layers "${RECOMPUTE_NUM_LAYERS:-1}"
    )
elif [[ "${RECOMPUTE}" == selective ]]; then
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
if [[ "${OPTIMIZER_OFFLOAD_FRACTION}" != 0 ]]; then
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

# Always forward allocator & multi-node NIC env vars to Ray workers; gate only RELAX_SFT_SELECTIVE_LOGITS.
set +x
export SELECTIVE_LOGITS
export RUNTIME_ENV_JSON="$(python3 - <<'PY'
import json, os
runtime = json.loads(os.environ["RUNTIME_ENV_JSON"])
env_vars = runtime.setdefault("env_vars", {})
if os.environ.get("SELECTIVE_LOGITS") == "1":
    env_vars["RELAX_SFT_SELECTIVE_LOGITS"] = "1"
env_vars.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
for k in ("GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME", "NCCL_IB_HCA", "NCCL_IB_GID_INDEX", "NCCL_IB_TC"):
    if os.environ.get(k):
        env_vars[k] = os.environ[k]
print(json.dumps(runtime))
PY
)"

MISC_ARGS=(
    --seed "${SEED:-42}"
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --attention-backend "${ATTENTION_BACKEND}"
    --use-health-check
)
if [[ "${FREEZE_VISION_MODEL:-1}" == 1 ]]; then
    MISC_ARGS+=(--freeze-vision-model)
fi

if [[ -n "${RAY_JOBS_ADDRESS:-}" ]]; then
    export RAY_API_SERVER_ADDRESS="${RAY_JOBS_ADDRESS}"
elif [[ -z "${RAY_API_SERVER_ADDRESS:-}" && -n "${RAY_DASHBOARD_ADDRESS:-}" ]]; then
    export RAY_API_SERVER_ADDRESS="${RAY_DASHBOARD_ADDRESS}"
fi
ray job submit ${RAY_NO_WAIT:+--no-wait} --address="${RAY_API_SERVER_ADDRESS:-http://127.0.0.1:8265}" \
    --submission-id "${SUBMISSION_ID:-${EXP_NAME}-relax-${now}}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train \
    --resource "{\"sft\":[1,0],\"actor\":[1,${ACTOR_GPUS}]}" \
    --num-data-storage-units 1 \
    "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${SFT_ARGS[@]}" "${EVAL_ARGS[@]}" \
    "${PERF_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${WANDB_ARGS[@]}" "${MISC_ARGS[@]}" "$@" \
    2>&1 | tee "${LOG_DIR}/${EXP_NAME}-relax-${now}.log"
