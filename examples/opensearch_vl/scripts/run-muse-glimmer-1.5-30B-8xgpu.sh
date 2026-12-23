#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Muse-Glimmer-1.5-30B multimodal SFT on OpenSearch-VL (8xH800/H20) + V*Bench eval.
# Usage:
#   MODEL_DIR=/models DATA_DIR=/data SAVE_DIR=/outputs bash "$0" relax
#   bash "$0" benchmark vstar <base|relax>
#   bash "$0" compare

set -eo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RELAX_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
MODE="${1:-relax}"
PROJECT_NAME="${PROJECT_NAME:-Relax/sft/opensearch-vl}"
EXP_NAME="${EXP_NAME:-muse-glimmer-1.5-30b-opensearch-vl-32k-8xgpu}"
now=$(date "+%Y%m%d-%H%M%S")
: "${MODEL_DIR:?Set MODEL_DIR to the initial model root}"
: "${DATA_DIR:?Set DATA_DIR to the prepared dataset root}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
HF_CHECKPOINT="${HF_CHECKPOINT:-${MODEL_DIR}/Muse-Glimmer-1.5-30B}"
NUM_EPOCHS="${NUM_EPOCHS:-1}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-32768}"
# Muse Glimmer has num_query_groups=2, so TP must be <= 2.
TP_SIZE="${TP_SIZE:-2}"
PP_SIZE="${PP_SIZE:-2}"
CP_SIZE="${CP_SIZE:-1}"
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
NUM_NODES="${NUM_NODES:-1}"
LR="${LR:-5e-6}"
RECOMPUTE_LOSS_FUNCTION="${RECOMPUTE_LOSS_FUNCTION:-1}"
OVERLAP_DISTRIBUTED_OPTIMIZER="${OVERLAP_DISTRIBUTED_OPTIMIZER:-0}"

mkdir -p "${SCRIPT_DIR}/log" "${SAVE_DIR}/${EXP_NAME}"
cd "${RELAX_ROOT}"

case "${MODE}" in
    benchmark)
        [[ "${2:-}" == vstar ]] || { echo "Benchmark must be vstar" >&2; exit 2; }
        case "${3:-}" in base|relax) ;; *) echo "Supply base or relax" >&2; exit 2 ;; esac
        : "${BENCHMARK_DATA_ROOT:?Set the benchmark dataset root}"
        : "${BENCHMARK_OVERLAP_INDEX:?Set the SFT train overlap index}"
        python3 "${SCRIPT_DIR}/../tools/vstar_benchmark.py" \
            --data "${BENCHMARK_DATA_ROOT}/vstar" --processor "${HF_CHECKPOINT}" \
            --provenance "${AGENT_PROVENANCE_FILE:?Set verified model provenance}" --label "$3" \
            --overlap-index "${BENCHMARK_OVERLAP_INDEX}" \
            --output "${SAVE_DIR}/${EXP_NAME}/benchmark/$3/vstar" \
            --workers "${BENCHMARK_WORKERS:-16}" --max-cases "${BENCHMARK_MAX_CASES:-0}"
        exit
        ;;
    compare)
        python3 "${SCRIPT_DIR}/../tools/compare_benchmark.py" \
            --root "${SAVE_DIR}/${EXP_NAME}/benchmark" \
            --output "${SAVE_DIR}/${EXP_NAME}/benchmark-comparison.json"
        exit
        ;;
    relax) ;;
    *) echo "Unknown mode: ${MODE}" >&2; exit 2 ;;
esac

if [ -z "${RELAX_ENTRYPOINT_MODE:-}" ]; then
    source "${RELAX_ROOT}/scripts/entrypoint/local.sh"
fi
source "${RELAX_ROOT}/scripts/models/${MODEL_CONFIG:-muse-glimmer-1.5-30B}.sh"

if [[ "${SKIP_AUDIT:-0}" != 1 ]]; then
    python3 "${SCRIPT_DIR}/../tools/audit_data.py" \
        --model "${HF_CHECKPOINT}" --data-dir "${DATA_DIR}/opensearch_vl/32k" \
        --max-samples-per-split 8 \
        --output "${SAVE_DIR}/${EXP_NAME}/relax-audit.json"
fi

CKPT_ARGS=(
    --hf-checkpoint "${HF_CHECKPOINT}"
    --ref-load "${HF_CHECKPOINT}"
    --megatron-to-hf-mode bridge
    --num-epoch "${NUM_EPOCHS}"
)
if [[ -n "${TRAIN_STEPS:-}" ]]; then CKPT_ARGS+=(--num-rollout "${TRAIN_STEPS}"); fi
if [[ "${BENCHMARK_ONLY:-0}" != 1 ]]; then
    checkpoint_load="${RESUME_CHECKPOINT:-${SAVE_DIR}/${EXP_NAME}/relax}"
    CKPT_ARGS+=(
        --load "${checkpoint_load}"
        --save "${SAVE_DIR}/${EXP_NAME}/relax"
        --save-hf "${SAVE_DIR}/${EXP_NAME}/final-hf-{rollout_id}"
        --save-hf-post-hook-path examples.opensearch_vl.tools.checkpoint_retention.keep_latest_hf
        --save-interval "${SAVE_INTERVAL:-200}"
        --max-actor-ckpt-to-keep 1
    )
    if [[ -n "${RESUME_CHECKPOINT:-}" || -f "${checkpoint_load}/latest_checkpointed_iteration.txt" ]]; then
        resume_step=$(python3 - "${checkpoint_load}" <<'PY'
import sys
from relax.utils.utils import checkpoint_resume_step
print(checkpoint_resume_step(sys.argv[1]))
PY
)
        CKPT_ARGS+=(--start-rollout-id "${resume_step}")
    fi
else
    CKPT_ARGS+=(--num-rollout "${BENCHMARK_STEPS:-6}")
fi

SFT_ARGS=(
    --loss-type sft
    --prompt-data "${DATA_DIR}/opensearch_vl/32k/train.jsonl"
    --input-key messages
    --tool-key tools
    --multimodal-keys '{"image":"images"}'
    --apply-chat-template-kwargs '{"preserve_thinking":true}'
    --image-max-token-num 256
    --image-min-token-num 1
    --global-batch-size "${GLOBAL_BATCH_SIZE}"
    --use-dynamic-batch-size
    --seq-length "${MAX_TOKENS_PER_GPU}"
    --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
    --sft-oversize-strategy skip
    --balance-data
    --per-rank-fetch
    --sft-prefetch-num-workers "${SFT_PREFETCH_WORKERS:-8}"
    --sft-prefetch-buffer-size 128
    --sft-max-in-flight-steps 4
    --sft-train-data-prefetch
)

EVAL_ARGS=(
    --eval-prompt-data opensearch_val "${DATA_DIR}/opensearch_vl/32k/val.jsonl"
    --eval-interval "${EVAL_INTERVAL:-100}"
)
if [[ "${BENCHMARK_ONLY:-0}" == 1 ]]; then EVAL_ARGS=(); fi

PERF_ARGS=(
    --tensor-model-parallel-size "${TP_SIZE}"
    --pipeline-model-parallel-size "${PP_SIZE}"
    --context-parallel-size "${CP_SIZE}"
    --expert-model-parallel-size "${EP_SIZE:-1}"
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
    --min-lr 0
    --lr-decay-style cosine
    --lr-warmup-fraction 0.1
    --weight-decay 0
    --adam-beta1 0.9
    --adam-beta2 0.999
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

# Inject RELAX_SFT_SELECTIVE_LOGITS into Ray runtime_env_json so workers skip LM head on loss_mask=0 tokens.
set +x
if [[ "${SELECTIVE_LOGITS}" == 1 ]]; then
    export RUNTIME_ENV_JSON="$(python3 - <<'PY'
import json, os
runtime = json.loads(os.environ["RUNTIME_ENV_JSON"])
env_vars = runtime.setdefault("env_vars", {})
env_vars["RELAX_SFT_SELECTIVE_LOGITS"] = "1"
env_vars.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
for k in ("GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME", "NCCL_IB_HCA", "NCCL_IB_GID_INDEX", "NCCL_IB_TC"):
    if os.environ.get(k):
        env_vars[k] = os.environ[k]
print(json.dumps(runtime))
PY
)"
fi

MISC_ARGS=(
    --seed 42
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

ray job submit ${RAY_NO_WAIT:+--no-wait} --address="${RAY_JOBS_ADDRESS:-http://127.0.0.1:8265}" \
    --submission-id "${SUBMISSION_ID:-${EXP_NAME}-relax-${now}}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train \
    --resource "{\"sft\":[1,0],\"actor\":[1,$((NUM_NODES * 8))]}" \
    --num-data-storage-units 1 \
    "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${SFT_ARGS[@]}" "${EVAL_ARGS[@]}" \
    "${PERF_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${WANDB_ARGS[@]}" "${MISC_ARGS[@]}" \
    2>&1 | tee "${SCRIPT_DIR}/log/${EXP_NAME}-relax-${now}.log"
