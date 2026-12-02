#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Compare fixed and dynamic TP4 rollout on 8 GPUs. Set MODEL_DIR, DATA_DIR, and SAVE_DIR:
#   bash examples/dyna_hybrid/scripts/run-qwen35-9B-dyna-hybrid-tp4.sh dynamic
set -euo pipefail

mode="${1:?Use fixed or dynamic}"
shift
case "${mode}" in
    fixed) offload_arg=--no-offload-train ;;
    dynamic) offload_arg=--offload-train ;;
    *) printf 'Unknown TP4 mode %s\n' "${mode}" >&2; exit 2 ;;
esac
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export EXP_NAME="${EXP_NAME:-qwen35-9b-dapo-8xgpu-dyna-hybrid-tp4-${mode}}"
export NUM_ROLLOUT="${NUM_ROLLOUT:-10}"
export DYNA_HYBRID_CONFIG="examples/dyna_hybrid/configs/dyna-hybrid-tp4-${mode}.yaml"
exec bash "${SCRIPT_DIR}/run-qwen35-9B-dyna-hybrid.sh" \
    "${offload_arg}" \
    --rollout-num-gpus-per-engine 4 \
    --sglang-server-concurrency 32 \
    --sglang-max-running-requests 32 \
    "$@"
