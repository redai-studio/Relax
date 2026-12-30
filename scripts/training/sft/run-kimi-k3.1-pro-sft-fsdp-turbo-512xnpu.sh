#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Kimi K3.1 Pro full SFT on an existing Ray head or dedicated hosts.
# 64 hosts x 8 physical 910C cards = 512 cards. Two dies per card give 1024 ranks.
# See the image and Ray requirements in configs/turbo_config/kimi_k31_pro.md.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TURBO_CONFIG="${TURBO_CONFIG:-$RELAX_ROOT/configs/turbo_config/kimi_k31_pro.yaml}"
: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to the full Kimi checkpoint}"
: "${DATA_PATH:?Set DATA_PATH to an OpenSearch-VL JSONL or Parquet file}"

TRAIN_ENV=$(python3 - <<'ENV'
import json
import os

env = {"CPU_AFFINITY_CONF": "1", "MULTI_STREAM_MEMORY_REUSE": "2", "TASK_QUEUE_ENABLE": "1"}
if os.getenv("FSDP_TURBO_D2H_WINDOW") not in (None, "", "0"):
    env["FSDP_TURBO_D2H_WINDOW"] = os.environ["FSDP_TURBO_D2H_WINDOW"]
print(json.dumps(env))
ENV
)
RESOURCE_ARGS=(
    --resource '{"sft":[1,0],"actor":[1,1024]}'
    --nnodes 64 --num-gpus-per-node 16 --colocate
)
BACKEND_ARGS=(
    --train-env-vars "$TRAIN_ENV"
    --train-backend fsdp_turbo --turbo-config "$TURBO_CONFIG"
)
CKPT_ARGS=(
    --hf-checkpoint "$HF_CHECKPOINT"
)
SFT_ARGS=(
    --loss-type sft --num-rollout "${NUM_STEPS:-8}"
    --global-batch-size "256" --micro-batch-size 1
    --max-tokens-per-gpu 32768 --seq-length 32768 --rollout-max-context-len 32768
    --calculate-per-token-loss --use-dynamic-batch-size
    --sft-max-in-flight-steps 2 --num-data-storage-units 32
    --prompt-data "$DATA_PATH" --input-key messages --tool-key tools
    --apply-chat-template --apply-chat-template-kwargs '{"preserve_thinking":true}'
    --multimodal-keys '{"image":"images"}' --image-min-token-num 1 --image-max-token-num 256
    --sft-invalid-multimodal-strategy error --sft-oversize-strategy skip
    --rollout-shuffle --seed 1234 --balance-data
    --sft-prefetch-num-workers 16 --sft-prefetch-buffer-size 512 --sft-tq-timeout-minutes 60
    --freeze-params-name-list '^vision_tower[.]' '[.]self_attn[.]indexer[.]'
)
MISC_ARGS=(
    --distributed-timeout-minutes 90
)
args=(
    "${RESOURCE_ARGS[@]}" "${BACKEND_ARGS[@]}" "${CKPT_ARGS[@]}"
    "${SFT_ARGS[@]}" "${MISC_ARGS[@]}"
)
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' python3 -P -m relax.entrypoints.train "${args[@]}"
    printf '\n'
    exit 0
fi

: "${MASTER_ADDR:?Set MASTER_ADDR to the Ray head IP or the dedicated head pod name}"
KIMI_TURBO_ROOT="${KIMI_TURBO_ROOT:-${FSDPTURBO_ROOT:-}}"
: "${KIMI_TURBO_ROOT:?Use the Relax NPU Turbo image with Kimi support or set KIMI_TURBO_ROOT to a compatible FSDPTurbo checkout}"
KIMI_TURBO_ROOT="$(cd "$KIMI_TURBO_ROOT" && pwd)"
if [[ ! -r "$KIMI_TURBO_ROOT/fsdp_turbo/models/kimi/kimi_k31_pro/adapter.py" ]]; then
    echo "Missing Kimi adapter in $KIMI_TURBO_ROOT" >&2
    exit 1
fi
export KIMI_TURBO_ROOT RELAX_ROOT
test -r "$HF_CHECKPOINT/model.safetensors.index.json" || { echo "Missing Kimi safetensors index" >&2; exit 1; }
test -r "$DATA_PATH" && test -r "$TURBO_CONFIG" || { echo "Missing training data or config" >&2; exit 1; }
test -r "$KIMI_TURBO_ROOT/fsdp_turbo/fsdp_turbo_config.py" || { echo "Missing FSDPTurbo source" >&2; exit 1; }
if [[ "${FSDP_TURBO_D2H_WINDOW:-0}" != 0 ]]; then
    grep -q FSDP_TURBO_D2H_WINDOW "$KIMI_TURBO_ROOT/fsdp_turbo/memory/swap_optimizer/swap_optimizer.py" || {
        echo "Use a Relax NPU Turbo image with AdamWSwap D2H window support or unset FSDP_TURBO_D2H_WINDOW" >&2
        exit 1
    }
fi
# Never fall back to process cleanup when an existing Ray cluster is unavailable.
case "${START_LOCAL_RAY:-0}" in
    0)
        # A pod name alone cannot identify the head when MASTER_ADDR is an IP.
        if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" && -n "${POD_NAME:-}" && "$MASTER_ADDR" != "$POD_NAME" &&
              "$MASTER_ADDR" != "${HOST_IP:-}" &&
              ( -n "${HOST_IP:-}" || ! "$MASTER_ADDR" =~ ^[0-9]+(\.[0-9]+){3}$ ) ]]; then
            echo "Submit on the Ray head only" >&2
            exit 1
        fi
        ;;
    1)
        if [[ -n "${RELAX_ENTRYPOINT_MODE:-}${RAY_ADDRESS:-}${RAY_DASHBOARD_ADDRESS:-}" ]]; then
            echo "START_LOCAL_RAY conflicts with an externally managed Ray cluster" >&2
            exit 1
        fi
        : "${POD_NAME:?Set POD_NAME on each dedicated host}"
        : "${HOST_IP:?Set HOST_IP on each dedicated host}"
        if [[ "${WORLD_SIZE:-}" != 64 || "${NUM_NPUS:-16}" != 16 ]]; then
            echo "Dedicated launch requires WORLD_SIZE=64 and NUM_NPUS=16" >&2
            exit 1
        fi
        ;;
    *) echo "START_LOCAL_RAY must be 0 or 1" >&2; exit 1 ;;
esac
ulimit -l unlimited
export MASTER_ADDR
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-22000-22999}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-3600}" HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-1800}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-6}"
export OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1 RAY_OVERRIDE_JOB_RUNTIME_ENV=1
if [[ "${START_LOCAL_RAY:-0}" == 1 ]]; then
    # This entrypoint cleans up local processes. Workers remain in the entrypoint.
    source "$SCRIPT_DIR/../../entrypoint/local-npu-multinode.sh"
    [[ "$MASTER_ADDR" == "$POD_NAME" ]] || exit 0
    export MASTER_ADDR="$HOST_IP"
fi
RUNTIME_ENV_JSON=$(python3 - <<'ENV'
import json
import os

runtime = json.loads(os.environ.get("RUNTIME_ENV_JSON", "{}"))
env = runtime.setdefault("env_vars", {})
paths = [os.environ["KIMI_TURBO_ROOT"], os.environ["RELAX_ROOT"], env.get("PYTHONPATH", os.getenv("PYTHONPATH"))]
env["PYTHONPATH"] = os.pathsep.join(p for p in paths if p)
for key in ("HCCL_NPU_SOCKET_PORT_RANGE", "HCCL_HOST_SOCKET_PORT_RANGE", "HCCL_CONNECT_TIMEOUT", "HCCL_EXEC_TIMEOUT",
            "HCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME", "MASTER_ADDR", "PYTORCH_NPU_ALLOC_CONF",
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TOKENIZERS_PARALLELISM", "HF_HUB_OFFLINE",
            "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES", "RAY_OVERRIDE_JOB_RUNTIME_ENV"):
    if key in os.environ:
        env[key] = os.environ[key]
print(json.dumps(runtime))
ENV
)
LOG_DIR="${LOG_DIR:-$RELAX_ROOT/log}"
mkdir -p "$LOG_DIR"
LOG_PATH="$LOG_DIR/kimi-k3.1-pro-sft-$(date +%Y%m%d-%H%M%S).log"
ray job submit ${RAY_NO_WAIT:+--no-wait} --address="${RAY_DASHBOARD_ADDRESS:-http://${MASTER_ADDR}:8265}" \
    --runtime-env-json="$RUNTIME_ENV_JSON" \
    -- python3 -P -m relax.entrypoints.train "${args[@]}" 2>&1 | tee "$LOG_PATH"
