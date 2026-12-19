#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# One unsaved calibration step followed by a fresh run from the HF base.
set -euo pipefail
dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
run="$dir/run-hy4-flash-base-32xgpu.sh"
: "${SAVE_DIR:?Set SAVE_DIR to a shared directory}"
: "${EXP_NAME:?Set a unique EXP_NAME}"
loads=""
overlap=(--overlap-grad-reduce)
while (( $# )); do
    case "$1" in
        --expert-loads) loads="${2:?Expected a routing profile}"; shift 2 ;;
        --no-overlap-grad-reduce) overlap=(); shift ;;
        *) echo "Unexpected option $1" >&2; exit 2 ;;
    esac
done
mkdir -p "$SAVE_DIR"
profile="$(cd "$SAVE_DIR" && pwd)/$EXP_NAME-calibration"
if [[ -e "$SAVE_DIR/$EXP_NAME" || -e "$SAVE_DIR/$EXP_NAME-fit" || -e "$profile" ]]; then
    echo "Use a new experiment name" >&2
    exit 1
fi
mkdir "$profile"
# Use the existing Relax config loader for the two shared paths. Model
# execution uses the Megatron dispatcher arguments in the common launcher.
write_config() {
    python3 -c 'import json, sys; print(json.dumps({sys.argv[1]: sys.argv[2]}))' "$1" "$2" > "$3"
}
export RAY_NO_WAIT=""
if [[ -z "$loads" ]]; then
    write_config hy4_record_routes "$profile" "$profile/fit.json"
    EXP_NAME="$EXP_NAME-fit" NUM_ROLLOUT=1 bash "$run" packed "${overlap[@]}" --custom-config-path "$profile/fit.json"
    python3 "$dir/../../../relax/models/hy_v4_flash/route_profile.py" "$profile"
    loads="$profile/loads.json"
fi
test -s "$loads" || { echo "Missing routing profile" >&2; exit 1; }
write_config hy4_expert_loads "$(realpath "$loads")" "$profile/train.json"
NUM_ROLLOUT="${NUM_ROLLOUT:-7}" exec bash "$run" packed "${overlap[@]}" --custom-config-path "$profile/train.json"
