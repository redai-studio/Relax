#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# The rollout driver generates the job key. Only forward a caller override.
# Keep tracing off when returning a credential-bearing environment to the caller.
if [[ -v SGLANG_ADMIN_API_KEY ]]; then
    { set +x; } 2>/dev/null
    if [[ -n $SGLANG_ADMIN_API_KEY ]]; then
        export SGLANG_ADMIN_API_KEY
        RUNTIME_ENV_JSON=$(python3 - <<'PY'
import json
import os

runtime = json.loads(os.environ["RUNTIME_ENV_JSON"])
runtime["env_vars"]["SGLANG_ADMIN_API_KEY"] = os.environ["SGLANG_ADMIN_API_KEY"]
print(json.dumps(runtime))
PY
        )
    fi
fi
