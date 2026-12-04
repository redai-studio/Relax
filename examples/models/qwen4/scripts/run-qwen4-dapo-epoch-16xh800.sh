#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Train the colocated BF16 recipe through the prepared DAPO dataset.
set -eo pipefail
set +x

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
# 17,391 prepared prompts / 16 prompts per rollout, rounded up. The last
# fixed-size batch includes one prompt from the next shuffled epoch.
export NUM_ROLLOUT="${NUM_ROLLOUT:-1087}"
export USE_CLEARML="${USE_CLEARML:-1}"

# Choose a new EXP_NAME for a fresh run; retain it only when resuming.
# The constant LR/WD schedule keeps its progress but needs the extended horizon.
bash "${SCRIPT_DIR}/run-qwen4-dapo-smoke-16xh800.sh" \
    --save-interval 2 \
    --max-actor-ckpt-to-keep 2 \
    --override-opt-param-scheduler \
    "$@"
