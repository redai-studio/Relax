#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
export EXP_NAME="${EXP_NAME:-hy4-flash-base-opensearch-vl-32k}"
TOOLS="${ROOT}/examples/opensearch_vl/tools"
case "${1:-relax}" in
    benchmark)
        [[ "${2:-}" == vstar && "${3:-}" =~ ^(base|relax)$ ]] || { echo "Expected benchmark vstar base|relax" >&2; exit 2; }
        export VSTAR_REQUEST_TIMEOUT="${VSTAR_REQUEST_TIMEOUT:-14400}" VSTAR_MAX_RETRIES="${VSTAR_MAX_RETRIES:-0}"
        exec python3 "${TOOLS}/vstar_benchmark.py" \
            --data "${BENCHMARK_DATA_ROOT:?Set the benchmark root}/vstar" --processor "${HF_CHECKPOINT:?Set HY4 checkpoint}" \
            --provenance "${AGENT_PROVENANCE_FILE:?Set verified model provenance}" --label "$3" \
            --overlap-index "${BENCHMARK_OVERLAP_INDEX:?Set the train overlap index}" \
            --output "${SAVE_DIR}/${EXP_NAME}/benchmark/$3/vstar" \
            --workers "${BENCHMARK_WORKERS:-16}" --max-cases "${BENCHMARK_MAX_CASES:-0}"
        ;;
    compare)
        exec python3 "${TOOLS}/compare_benchmark.py" --root "${SAVE_DIR}/${EXP_NAME}/benchmark" \
            --output "${SAVE_DIR}/${EXP_NAME}/benchmark-comparison.json"
        ;;
    relax) ;;
    *) echo "Expected relax, benchmark or compare" >&2; exit 2 ;;
esac
export DATA_DIR="${DATA_DIR:?Set DATA_DIR}/opensearch_vl/32k"
export TRAIN_FILE=train.jsonl HY4_OPENSEARCH_VL=1
export SEQ_LENGTH="${SEQ_LENGTH:-32768}" GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
export NUM_EPOCH="${NUM_EPOCH:-${NUM_EPOCHS:-1}}"
if [[ -n "${TRAIN_STEPS:-}" ]]; then
    export NUM_ROLLOUT="${TRAIN_STEPS}"
fi
mkdir -p "${SAVE_DIR:?Set output root}/${EXP_NAME}"
python3 "${TOOLS}/audit_data.py" --hy4-opensearch-vl \
    --model "${MODEL_DIR:?Set model root}/${MODEL_NAME:-Hy4-flash-base}" --data-dir "${DATA_DIR}" \
    --max-samples-per-split 8 --output "${SAVE_DIR}/${EXP_NAME}/relax-audit.json"
export KEEP_CHECKPOINTS="${KEEP_CHECKPOINTS:-1}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-200}"
exec bash "${ROOT}/scripts/training/sft/run-hy4-flash-base-32xgpu.sh"
