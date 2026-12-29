#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# DeepEP needs RDMA across nodes. Use the native NCCL dispatcher for TCP runs.
if [[ "${NCCL_IB_DISABLE:-0}" == 1 ]]; then
    DISPATCH_ARGS=(--moe-token-dispatcher-type alltoall)
else
    DISPATCH_ARGS=(--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend deepep --moe-flex-dispatcher-num-sms 24)
fi

# Forward the submitter's network selection to both training and rollout workers.
RUNTIME_ENV_JSON=$(python3 - <<'PYENV'
import json
import os

runtime = json.loads(os.environ["RUNTIME_ENV_JSON"])
for name in (
    "GLOO_SOCKET_IFNAME",
    "NCCL_SOCKET_IFNAME",
    "NCCL_SOCKET_FAMILY",
    "NCCL_IB_DISABLE",
    "NCCL_IB_GID_INDEX",
    "NVSHMEM_IB_GID_INDEX",
    "NCCL_NET",
    "NCCL_SOCKET_NTHREADS",
    "NCCL_NSOCKS_PERTHREAD",
):
    if os.environ.get(name):
        runtime["env_vars"][name] = os.environ[name]
print(json.dumps(runtime))
PYENV
)
