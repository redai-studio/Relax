#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Run on 32 SM103 GPUs with MoK MXFP8, layer-wise Muon and full-topk.
# Set MODEL_DIR, DATA_DIR, SAVE_DIR and RAY_JOBS_ADDRESS.
# Set SAVE_INTERVAL=none for a benchmark without checkpoint writes.
# Usage: bash run-qwen38-sft-indexer-optimized.sh {128k-text|128k-mm|256k|512k|1m} [training args...]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MEGATRON="${MEGATRON:-/root/Megatron-LM}"

recipe="${1:-}"
case "${recipe}" in
    128k-text) # Standard messages reader, including the 0820 text corpus.
        export QWEN38_SFT_TEXT_READER=messages
        export GBS="${GBS:-512}" NUM_STEPS="${NUM_STEPS:-200}"
        downstream=128k-text-pp1
        ;;
    128k-mm) downstream=128k-mm-pp1 ;;
    256k) downstream=256k-mm-pp1 ;;
    512k) downstream=512k-pp1 ;;
    1m)
        export QWEN38_SFT_1M_PP_SIZE=1
        downstream=1m-pp2
        ;;
    *)
        echo "Choose a Qwen3.8 SFT recipe: 128k-text, 128k-mm, 256k, 512k or 1m" >&2
        exit 2
        ;;
esac
shift

indexer="${RELAX_QWEN38_QSA_SELECTOR_BACKEND:-full-topk}"
case "${indexer}" in
    full-topk) export RELAX_QSA_EXACT_FRESH_MODE=ordinal-full ;;
    boundary-topk|torch) export RELAX_QSA_EXACT_FRESH_MODE="${indexer}" ;;
    *)
        echo "RELAX_QWEN38_QSA_SELECTOR_BACKEND must be torch, full-topk or boundary-topk" >&2
        exit 2
        ;;
esac

recipe_script="${SCRIPT_DIR}/run-qwen38-sft-${downstream}.sh"
training_args=(--moe-megakernel-backend mok --optimizer muon --qwen38-sft-mok-packing "$@")

if [[ "${indexer}" == torch && "${DRY_RUN:-0}" != 1 && -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    : "${RAY_JOBS_ADDRESS:?Set RAY_JOBS_ADDRESS to the Ray Jobs HTTP endpoint}"
    export RELAX_SKIP_CLUSTER_CLEANUP="${RELAX_SKIP_CLUSTER_CLEANUP:-1}"
    # Resolve the worker environment after Ray has set its library paths.
    exec bash "${SCRIPT_DIR}/../../../../scripts/entrypoint/ray-job.sh" \
        "${SCRIPT_DIR}/${BASH_SOURCE[0]##*/}" "${recipe}" "$@"
fi

if [[ "${recipe}" == 1m && -z "${EXP_NAME:-}" ]]; then
    # Keep the implicit PP1 checkpoint path separate from the PP2 recipe.
    : "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
    export SAVE_DIR="${SAVE_DIR%/}/pp1-cp32"
fi

if [[ "${indexer}" == torch ]]; then
    # The shared launcher sets DoSA in the job environment. The explicit
    # worker environment takes precedence and keeps the rest of the recipe.
    worker_env=$(
        DRY_RUN=1 bash "${recipe_script}" "${training_args[@]}" | python3 -c '
import argparse
import json
import sys

parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
parser.add_argument("--train-env-vars", type=json.loads, required=True)
args, _ = parser.parse_known_args(json.load(sys.stdin)["argv"][3:])
args.train_env_vars["RELAX_QWEN38_QSA_SELECTOR_BACKEND"] = "torch"
print(json.dumps(args.train_env_vars))
'
    )
    training_args+=(--train-env-vars "${worker_env}")
fi

exec bash "${recipe_script}" "${training_args[@]}"
