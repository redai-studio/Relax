#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# High-memory BF16 profile for 4 x 8 SM10x, one NVLink domain per EP group.
# Run through scripts/entrypoint/ray-job.sh with a fresh EXP_NAME.
set -eo pipefail
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUN="$DIR/run-hy4-multimodal-256k.sh"
: "${SAVE_DIR:?Set SAVE_DIR to a shared directory}"
: "${EXP_NAME:?Set a unique EXP_NAME}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-800}" NUM_ROLLOUT="${NUM_ROLLOUT:-7}"
export RELAX_HY4_FA4=1 RELAX_HY4_DEEPEP=1 RELAX_HY4_FAST_ROUTER=1
export RELAX_FUSED_LOGPROB_ENTROPY=1 RELAX_HY4_CACHE_GATE=1
export RELAX_HY4_DEEPEP_SMS=96 RELAX_HY4_LOCAL_ENGRAM=1
export SFT_IN_FLIGHT=3 SFT_PREFETCH_WORKERS=12 HY4_MANUAL_GC_INTERVAL=10
export HY4_AUDIT_ROOT="${HY4_AUDIT_ROOT:-/tmp}"
export RAY_NO_WAIT=""
unset RELAX_HY4_RECORD_ROUTES
if [[ -e "$SAVE_DIR/$EXP_NAME" || -e "$HY4_AUDIT_ROOT/$EXP_NAME-trace" ]]; then
    echo "Use a new experiment name" >&2
    exit 1
fi

if [[ -z "${RELAX_HY4_EXPERT_LOADS:-}" ]]; then
    # Estimate load once on a separate, unsaved step. The timed run starts
    # from the original HF weights and uses its own data cursor and schedule.
    PROFILE="${SAVE_DIR}/${EXP_NAME}-calibration"
    mkdir -p "$SAVE_DIR"
    if [[ -e "$PROFILE" ]]; then
        echo "Use a new calibration directory or supply RELAX_HY4_EXPERT_LOADS" >&2
        exit 1
    fi
    mkdir "$PROFILE"
    EXP_NAME="${EXP_NAME}-fit" NUM_ROLLOUT=1 RELAX_HY4_RECORD_ROUTES="$PROFILE" \
        RELAX_HY4_CACHE_DISPATCH=0 bash "$RUN"
    python3 "$DIR/../../../relax/models/hy_v4_flash/route_profile.py" "$PROFILE"
    export RELAX_HY4_EXPERT_LOADS="$PROFILE/loads.json"
fi
test -s "$RELAX_HY4_EXPERT_LOADS" || { echo "Missing HY4 routing profile" >&2; exit 1; }
export RELAX_HY4_CACHE_DISPATCH=1
exec bash "$RUN"
