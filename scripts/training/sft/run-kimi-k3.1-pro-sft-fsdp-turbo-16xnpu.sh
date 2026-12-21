#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Kimi K3.1 Pro 4-layer SFT, one 910C host with 16 logical devices.
# Prepare the isolated FSDPTurbo checkout as described in configs/turbo_config/kimi_k31_pro.md.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TURBO_CONFIG="${TURBO_CONFIG:-$RELAX_ROOT/configs/turbo_config/kimi_k31_pro.yaml}"
: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to the four-layer Kimi checkpoint}"
: "${DATA_PATH:?Set DATA_PATH to an OpenSearch-VL JSONL or Parquet file}"

args=(
    --resource '{"sft":[1,0],"actor":[1,16]}'
    --nnodes 1 --num-gpus-per-node 16 --colocate
    --train-backend fsdp_turbo --turbo-config "$TURBO_CONFIG"
    --hf-checkpoint "$HF_CHECKPOINT"
    --loss-type sft --num-rollout "${NUM_STEPS:-100}" --num-epoch 1
    --global-batch-size "${GLOBAL_BATCH_SIZE:-16}" --micro-batch-size 1
    --max-tokens-per-gpu 32768 --seq-length 32768 --rollout-max-context-len 32768
    --calculate-per-token-loss --use-dynamic-batch-size
    --sft-max-in-flight-steps 1 --num-data-storage-units 4
    --prompt-data "$DATA_PATH" --input-key messages --tool-key tools
    --apply-chat-template --apply-chat-template-kwargs '{"preserve_thinking":true}'
    --multimodal-keys '{"image":"images"}' --image-min-token-num 1 --image-max-token-num 256
    --sft-invalid-multimodal-strategy error --sft-oversize-strategy skip
    --rollout-shuffle --seed 1234 --balance-data
    --sft-prefetch-num-workers 4 --sft-prefetch-buffer-size 32 --sft-tq-timeout-minutes 60
    --freeze-params-name-list '^vision_tower[.]' '[.]self_attn[.]indexer[.]'
)
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' python3 -m relax.entrypoints.train "${args[@]}"
    printf '\n'
    exit 0
fi

KIMI_TURBO_ROOT="${KIMI_TURBO_ROOT:-${FSDPTURBO_ROOT:-}}"
: "${KIMI_TURBO_ROOT:?Use the Kimi image or set KIMI_TURBO_ROOT to a patched FSDPTurbo checkout}"
KIMI_TURBO_ROOT="$(cd "$KIMI_TURBO_ROOT" && pwd)"
if [[ ! -r "$KIMI_TURBO_ROOT/fsdp_turbo/models/kimi/kimi_k31_pro/adapter.py" ]]; then
    echo "Missing Kimi adapter in $KIMI_TURBO_ROOT" >&2
    exit 1
fi
export KIMI_TURBO_ROOT
test -r "$HF_CHECKPOINT/model.safetensors.index.json" || { echo "Missing Kimi safetensors index" >&2; exit 1; }
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-600}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-900}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export PYTHONPATH="$KIMI_TURBO_ROOT:$RELAX_ROOT:${PYTHONPATH:-}"
python3 - "$TURBO_CONFIG" <<'PY'
import os
import sys
from pathlib import Path

import torch_npu
import fsdp_turbo
from relax.backends.fsdp_turbo.turbo_config_utils import load_turbo_config

if Path(fsdp_turbo.__file__).resolve().parents[1] != Path(os.environ["KIMI_TURBO_ROOT"]).resolve():
    raise RuntimeError("KIMI_TURBO_ROOT must point to the Kimi FSDPTurbo checkout")
config = load_turbo_config(sys.argv[1])
if getattr(config.ops, "chunk_kda", None) != "ascendc":
    raise RuntimeError("Apply docker/npu_patch/fsdp_turbo/kimi_k31_pro.patch before launching")
PY

if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    source "$SCRIPT_DIR/../../entrypoint/local-npu.sh"
fi
RUNTIME_ENV_JSON=$(python3 - <<'PY'
import json
import os

runtime = json.loads(os.environ.get("RUNTIME_ENV_JSON", "{}"))
env = runtime.setdefault("env_vars", {})
env["PYTHONPATH"] = os.environ["KIMI_TURBO_ROOT"] + ":" + env.get("PYTHONPATH", os.environ["PYTHONPATH"])
env["RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"] = "1"
for key in ("HCCL_NPU_SOCKET_PORT_RANGE", "HCCL_CONNECT_TIMEOUT", "HCCL_EXEC_TIMEOUT",
            "PYTORCH_NPU_ALLOC_CONF", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    env[key] = os.environ[key]
print(json.dumps(runtime))
PY
)
ray job submit ${RAY_NO_WAIT:+--no-wait} --address="http://${MASTER_ADDR}:8265" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="$RUNTIME_ENV_JSON" \
    -- python3 -m relax.entrypoints.train "${args[@]}"
