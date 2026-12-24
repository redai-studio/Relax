#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
export DFLASH_MODEL=qwen3.5-35b-a3b
gpus="${DRAFT_GPUS:-8}"
run_id="${EXP_NAME:-${DFLASH_MODEL}-dflash-${gpus}xgpu-offline}"
output_dir="${SAVE_DIR:?Set SAVE_DIR to the shared checkpoint root}/${run_id}"

: "${MODEL_DIR:?Set MODEL_DIR to the shared model root}"
: "${DATA_DIR:?Set DATA_DIR to the shared feature root}"

TRAIN_ARGS=(
    --config examples/specforge/configs/recipes/qwen3.5-35b-a3b-dflash-offline.yaml
    --path-base-dir "${PWD}"
    --total-gpus "${gpus}"
    --nproc-per-node "${DFLASH_GPUS_PER_NODE:-8}"
    --hf-checkpoint "${MODEL_DIR}/Qwen3.5-35B-A3B"
    --hidden-states-path "${DATA_DIR}/${DFLASH_MODEL}/data"
    --run-id "${run_id}"
    --output-dir "${output_dir}"
)
if [[ -n "${DRAFT_CONFIG:-}" ]]; then
    TRAIN_ARGS+=(--draft-config "${DRAFT_CONFIG}")
fi
resume="${RESUME_FROM-${output_dir}/${run_id}-latest}"
if [[ -n "${RESUME_FROM:-}" || -e "${resume}" ]]; then
    TRAIN_ARGS+=(--resume-from "${resume}")
fi

runtime_env="$(python3 - <<'PY'
import json
import os

runtime = json.loads(os.environ.get("RUNTIME_ENV_JSON") or "{}")
env = runtime.setdefault("env_vars", {})
grace = env.get("RAY_JOB_STOP_WAIT_TIME_S", os.environ.get("RAY_JOB_STOP_WAIT_TIME_S", "65"))
env["RAY_JOB_STOP_WAIT_TIME_S"] = str(max(65, int(grace)))
if group := os.environ.get("RELAX_INITIAL_NODE_GROUP"):
    env.setdefault("RELAX_INITIAL_NODE_GROUP", group)
print(json.dumps(runtime))
PY
)"

exec ray job submit \
    --address "${RAY_JOB_ADDRESS:-${RAY_DASHBOARD_ADDRESS:-http://127.0.0.1:8265}}" \
    --working-dir "${WORKING_DIR:-$root}" \
    --runtime-env-json "${runtime_env}" \
    ${RAY_NO_WAIT:+--no-wait} \
    -- python3 -m examples.specforge.train "${TRAIN_ARGS[@]}" "$@"
