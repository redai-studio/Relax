#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
set -eo pipefail
set +x

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
: "${MODEL_DIR:?Set MODEL_DIR to the directory containing the Qwen3.5 checkpoints}"
: "${DATA_DIR:?Set DATA_DIR to the prepared OpenSearch-VL data root}"
: "${SAVE_DIR:?Set SAVE_DIR to a directory for run artifacts}"
MODEL_NAME="${SFT_TRIAL_MODEL:-Qwen3.5-9B}"
OPTIMIZER_ARGS=()
case "${MODEL_NAME}" in
    Qwen3.5-9B)
        MODEL_SCRIPT=qwen35-9B.sh
        DEFAULT_EP=1
        ;;
    Qwen3.5-35B-A3B)
        MODEL_SCRIPT=qwen35-35B-A3B.sh
        DEFAULT_EP=8
        OPTIMIZER_ARGS=(--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer)
        ;;
    *)
        printf 'Unsupported topology trial model %s\n' "${MODEL_NAME}" >&2
        exit 2
        ;;
esac
MODEL_PATH="$(realpath -- "${MODEL_DIR}/${MODEL_NAME}")"
DATA_PATH="$(realpath -- "${DATA_DIR}/opensearch_vl/32k")"
HOT_TUNE_CONFIG="$(realpath -- "${1:?Supply the experiment YAML}")"
EXPERIMENT="$(basename "${HOT_TUNE_CONFIG}" .yaml)"
RUN_ID="${EXPERIMENT}-$(date -u +%Y%m%d-%H%M%S)-$$"
ARTIFACT_DIR="$(realpath -m -- "${SAVE_DIR}/hot_tune/${RUN_ID}")"
mkdir -p "${ARTIFACT_DIR}"
cp -- "${HOT_TUNE_CONFIG}" "${ARTIFACT_DIR}/training-config.yaml"
if [[ "${EXPERIMENT}" == qwen3.5-9b-opensearch-vl-runtime-* ]]; then
    mkdir -m 700 "${ARTIFACT_DIR}/artifacts"
fi
printf "Run %s. HTTP job directory: %s/update-control\n" "${RUN_ID}" "${ARTIFACT_DIR}"

export PYTHONPATH="${RELAX_ROOT}:${SCRIPT_DIR}${MEGATRON:+:${MEGATRON}}${PYTHONPATH:+:${PYTHONPATH}}"
source "${RELAX_ROOT}/scripts/models/${MODEL_SCRIPT}"
cd "${RELAX_ROOT}"
python3 examples/opensearch_vl/tools/audit_data.py \
    --model "${MODEL_PATH}" --data-dir "${DATA_PATH}" --max-samples-per-split 8 \
    --output "${ARTIFACT_DIR}/data-audit.json"

if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]] && ! ray status >/dev/null 2>&1; then
    source "${RELAX_ROOT}/scripts/entrypoint/local.sh"
fi
set +x
if [[ -z "${RUNTIME_ENV_JSON:-}" ]]; then
    RUNTIME_ENV_JSON="$(python3 - "${RELAX_ROOT}" <<'PY'
import json
import os
import sys

root = sys.argv[1]
paths = [root, os.environ.get("MEGATRON"), os.environ.get("PYTHONPATH")]
print(json.dumps({"env_vars": {
    "PYTHONPATH": os.pathsep.join(path for path in paths if path),
    "RAY_OVERRIDE_JOB_RUNTIME_ENV": "1",
}}))
PY
)"
fi

ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_JOBS_ADDRESS:-http://127.0.0.1:8265}" \
    --submission-id="${RUN_ID}" --runtime-env-json="${RUNTIME_ENV_JSON}" \
    --working-dir "${WORKING_DIR:-${RELAX_ROOT}}" \
    -- python3 -m relax.entrypoints.train \
    --resource '{"sft":[1,0],"actor":[1,8]}' --num-data-storage-units 1 \
    --train-env-vars "$(python3 -c 'import json, os; print(json.dumps({"PYTHONPATH": os.environ["PYTHONPATH"]}))')" \
    --custom-config-path "${ARTIFACT_DIR}/training-config.yaml" \
    "${MODEL_ARGS[@]}" \
    --hf-checkpoint "${MODEL_PATH}" --ref-load "${MODEL_PATH}" --megatron-to-hf-mode bridge \
    --loss-type sft --num-rollout "${TRAIN_STEPS:-32}" --prompt-data "${DATA_PATH}/train.jsonl" \
    --input-key messages --tool-key tools --multimodal-keys '{"image":"images"}' \
    --apply-chat-template-kwargs '{"preserve_thinking":true}' --image-max-token-num 256 --image-min-token-num 1 \
    --global-batch-size 32 --seq-length 32768 --max-tokens-per-gpu 32768 \
    --use-dynamic-batch-size --sft-oversize-strategy skip --balance-data --per-rank-fetch \
    --sft-prefetch-num-workers 8 --sft-prefetch-buffer-size 128 --sft-max-in-flight-steps 4 --sft-train-data-prefetch \
    --tensor-model-parallel-size "${SFT_TRIAL_TP:-2}" --pipeline-model-parallel-size 1 --context-parallel-size "${SFT_TRIAL_CP:-1}" \
    --expert-model-parallel-size "${SFT_TRIAL_EP:-${DEFAULT_EP}}" --expert-tensor-parallel-size "${SFT_TRIAL_ETP:-1}" \
    --sequence-parallel --calculate-per-token-loss --no-rope-fusion \
    --colocate --no-offload-train --cross-entropy-loss-fusion --sft-chunked-logits --sft-logits-chunk-size 1024 \
    --recompute-loss-function --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
    --optimizer adam --lr 2e-5 --min-lr 0 --lr-decay-style cosine --lr-warmup-fraction 0.1 \
    --weight-decay 0 --adam-beta1 0.9 --adam-beta2 0.999 --adam-eps 1e-8 --clip-grad 1.0 \
    "${OPTIMIZER_ARGS[@]}" \
    --use-distributed-optimizer --seed 42 --attention-dropout 0.0 --hidden-dropout 0.0 \
    --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --attention-backend flash \
    --use-health-check --max-global-restart 0 2>&1 | tee "${ARTIFACT_DIR}/train.log"
