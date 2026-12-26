#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Muse-Glimmer-1.5-30B OpenSearch-VL SFT + V*Bench eval wrapper.
# Delegates training to scripts/training/sft/run-muse-glimmer-1.5-30B-sft-8xgpu.sh.
# Usage:
#   MODEL_DIR=/models DATA_DIR=/data SAVE_DIR=/outputs bash "$0" relax
#   bash "$0" benchmark vstar <base|relax>
#   bash "$0" compare

set -eo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RELAX_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
MODE="${1:-relax}"
if [[ $# -gt 0 ]]; then shift; fi

export PROJECT_NAME="${PROJECT_NAME:-Relax/sft/opensearch-vl}"
export EXP_NAME="${EXP_NAME:-muse-glimmer-1.5-30b-opensearch-vl-32k-8xgpu}"
: "${MODEL_DIR:?Set MODEL_DIR to the initial model root}"
: "${DATA_DIR:?Set DATA_DIR to the prepared dataset root}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
export MODEL_DIR DATA_DIR SAVE_DIR
export HF_CHECKPOINT="${HF_CHECKPOINT:-${MODEL_DIR}/Muse-Glimmer-1.5-30B}"

mkdir -p "${SCRIPT_DIR}/log" "${SAVE_DIR}/${EXP_NAME}"
cd "${RELAX_ROOT}"

case "${MODE}" in
    benchmark)
        [[ "${1:-}" == vstar ]] || { echo "Benchmark must be vstar" >&2; exit 2; }
        case "${2:-}" in base|relax) ;; *) echo "Supply base or relax" >&2; exit 2 ;; esac
        : "${BENCHMARK_DATA_ROOT:?Set the benchmark dataset root}"
        : "${BENCHMARK_OVERLAP_INDEX:?Set the SFT train overlap index}"
        python3 "${SCRIPT_DIR}/../tools/vstar_benchmark.py" \
            --data "${BENCHMARK_DATA_ROOT}/vstar" --processor "${HF_CHECKPOINT}" \
            --provenance "${AGENT_PROVENANCE_FILE:?Set verified model provenance}" --label "$2" \
            --overlap-index "${BENCHMARK_OVERLAP_INDEX}" \
            --output "${SAVE_DIR}/${EXP_NAME}/benchmark/$2/vstar" \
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

if [[ "${SKIP_AUDIT:-0}" != 1 ]]; then
    PYTHONPATH="${RELAX_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" python3 "${SCRIPT_DIR}/../tools/audit_data.py" \
        --model "${HF_CHECKPOINT}" --data-dir "${DATA_DIR}/opensearch_vl/32k" \
        --max-samples-per-split 8 \
        --output "${SAVE_DIR}/${EXP_NAME}/relax-audit.json"
fi

export PROMPT_DATA="${PROMPT_DATA:-${DATA_DIR}/opensearch_vl/32k/train.jsonl}"
export TOOL_KEY="${TOOL_KEY:-tools}"
if [[ -z "${MULTIMODAL_KEYS+x}" ]]; then
    MULTIMODAL_KEYS='{"image":"images"}'
fi
export MULTIMODAL_KEYS
if [[ -z "${APPLY_CHAT_TEMPLATE_KWARGS+x}" ]]; then
    APPLY_CHAT_TEMPLATE_KWARGS='{"preserve_thinking":true}'
fi
export APPLY_CHAT_TEMPLATE_KWARGS
export LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/log}"

EXTRA_ARGS=()
if [[ "${BENCHMARK_ONLY:-0}" != 1 ]]; then
    export EVAL_NAME="${EVAL_NAME:-opensearch_val}"
    export EVAL_PROMPT_DATA="${EVAL_PROMPT_DATA:-${DATA_DIR}/opensearch_vl/32k/val.jsonl}"
    export SAVE_CHECKPOINT=1
    if [[ -z "${SAVE_HF_DIR:-}" ]]; then
        SAVE_HF_DIR="${SAVE_DIR}/${EXP_NAME}/final-hf-{rollout_id}"
    fi
    export SAVE_HF_DIR
    export SAVE_HF_POST_HOOK="${SAVE_HF_POST_HOOK:-examples.opensearch_vl.tools.checkpoint_retention.keep_latest_hf}"
    checkpoint_load="${CHECKPOINT_LOAD_DIR:-${RESUME_CHECKPOINT:-${SAVE_DIR}/${EXP_NAME}/relax}}"
    if [[ -n "${RESUME_CHECKPOINT:-}" || -f "${checkpoint_load}/latest_checkpointed_iteration.txt" ]]; then
        resume_step=$(PYTHONPATH="${RELAX_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" python3 - "${checkpoint_load}" <<'PY'
import sys
from relax.utils.utils import checkpoint_resume_step
print(checkpoint_resume_step(sys.argv[1]))
PY
)
        EXTRA_ARGS+=(--start-rollout-id "${resume_step}")
    fi
else
    export SAVE_CHECKPOINT=0
    export EVAL_PROMPT_DATA=""
    export TRAIN_STEPS="${BENCHMARK_STEPS:-6}"
fi

exec bash "${RELAX_ROOT}/scripts/training/sft/run-muse-glimmer-1.5-30B-sft-8xgpu.sh" "${EXTRA_ARGS[@]}" "$@"
