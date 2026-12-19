#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Kimi K3.1 Pro full SFT on an existing Ray cluster. Run once on the head.
# 64 hosts x 8 physical 910C devices x 2 logical NPUs = 1024 ranks.
# Prepare the isolated FSDPTurbo checkout as described in configs/turbo_config/kimi_k31_pro.md.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TURBO_CONFIG="${TURBO_CONFIG:-$RELAX_ROOT/configs/turbo_config/kimi_k31_pro_1024xnpu.yaml}"
: "${KIMI_TURBO_ROOT:?Set KIMI_TURBO_ROOT to the patched Kimi FSDPTurbo checkout}"
: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to the full Kimi checkpoint}"
: "${DATA_PATH:?Set DATA_PATH to an OpenSearch-VL JSONL or Parquet file}"

TRAIN_ENV=$(python3 - <<'ENV'
import json
import os

env = {"CPU_AFFINITY_CONF": "1", "MULTI_STREAM_MEMORY_REUSE": "2", "TASK_QUEUE_ENABLE": "1"}
if "FSDP_TURBO_D2H_WINDOW" in os.environ:
    env["FSDP_TURBO_D2H_WINDOW"] = os.environ["FSDP_TURBO_D2H_WINDOW"]
print(json.dumps(env))
ENV
)
args=(
    --resource '{"sft":[1,0],"actor":[1,1024]}'
    --nnodes 64 --num-gpus-per-node 16 --colocate
    --train-backend fsdp_turbo --turbo-config "$TURBO_CONFIG"
    --hf-checkpoint "$HF_CHECKPOINT"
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
    --distributed-timeout-minutes 90 --train-env-vars "$TRAIN_ENV"
    --freeze-params-name-list '^vision_tower[.]' '[.]self_attn[.]indexer[.]'
)
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' python3 -P -m relax.entrypoints.train "${args[@]}"
    printf '\n'
    exit 0
fi

: "${MASTER_ADDR:?Set MASTER_ADDR to the existing Ray head IP}"
KIMI_TURBO_ROOT="$(cd "$KIMI_TURBO_ROOT" && pwd)"
export KIMI_TURBO_ROOT RELAX_ROOT
test -r "$HF_CHECKPOINT/model.safetensors.index.json" || { echo "Missing Kimi safetensors index" >&2; exit 1; }
test -r "$DATA_PATH" && test -r "$TURBO_CONFIG" || { echo "Missing training data or config" >&2; exit 1; }
test -r "$KIMI_TURBO_ROOT/fsdp_turbo/fsdp_turbo_config.py" || { echo "Missing FSDPTurbo source" >&2; exit 1; }
if [[ "${FSDP_TURBO_D2H_WINDOW:-0}" != 0 ]]; then
    grep -q FSDP_TURBO_D2H_WINDOW "$KIMI_TURBO_ROOT/fsdp_turbo/memory/swap_optimizer/swap_optimizer.py" || {
        echo "Apply the optional AdamWSwap window patch before setting FSDP_TURBO_D2H_WINDOW" >&2
        exit 1
    }
fi
ulimit -l unlimited
export MASTER_ADDR
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-22000-22999}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-3600}" HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-1800}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-6}"
export OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1 RAY_OVERRIDE_JOB_RUNTIME_ENV=1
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
ray job submit ${RAY_NO_WAIT:+--no-wait} --address="${RAY_DASHBOARD_ADDRESS:-http://${MASTER_ADDR}:8265}" \
    --runtime-env-json="$RUNTIME_ENV_JSON" \
    -- python3 -P -m relax.entrypoints.train "${args[@]}"
