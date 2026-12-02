#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
set -euo pipefail

mode="${1:?Use fixed or dynamic}"
shift
case "$mode" in
    fixed) offload_arg=--no-offload-train ;;
    dynamic) offload_arg=--offload-train ;;
    *) printf 'Unknown TP4 mode %s\n' "$mode" >&2; exit 2 ;;
esac
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export EXP_NAME="${EXP_NAME:-qwen35-9b-dyna-hybrid-tp4-$mode-10}"
export NUM_ROLLOUT="${NUM_ROLLOUT:-10}"
export DYNA_HYBRID_CONFIG="$script_dir/../configs/dyna-hybrid-tp4-$mode.yaml"
exec bash "$script_dir/run-qwen35-9B-dyna-hybrid.sh" "$offload_arg" \
    --rollout-num-gpus-per-engine 4 --sglang-server-concurrency 32 \
    --sglang-max-running-requests 32 "$@"
