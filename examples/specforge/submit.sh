#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Submit an offline recipe to an existing Ray Jobs server.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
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
opts=(--address "${RAY_JOB_ADDRESS:-${RAY_DASHBOARD_ADDRESS:-http://127.0.0.1:8265}}"
      --working-dir "${WORKING_DIR:-$root}" --runtime-env-json "$runtime_env")
[[ -z "${RAY_NO_WAIT:-}" ]] || opts+=(--no-wait)
exec ray job submit "${opts[@]}" -- python3 -m examples.specforge.train "$@"
