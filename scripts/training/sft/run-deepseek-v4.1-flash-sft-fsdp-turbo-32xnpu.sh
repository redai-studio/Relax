#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Two 910C hosts, 16 logical devices per host. See configs/turbo_config/deepseek_v41_flash.md.
set -euo pipefail

RELAX_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
TURBO_CONFIG="${TURBO_CONFIG:-$RELAX_ROOT/configs/turbo_config/deepseek_v41_flash_4l.yaml}"
: "${FSDP_TURBO_ROOT:?Set FSDP_TURBO_ROOT to the patched FSDPTurbo checkout}"
: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to the composite DeepSeek V4.1 Flash checkpoint}"
: "${DATA_PATH:?Set DATA_PATH to a multimodal SFT JSONL or Parquet file}"

RESOURCE_ARGS=(
    --resource '{"sft":[1,0],"actor":[1,32]}'
    --nnodes 2
    --num-gpus-per-node 16
    --colocate
)

BACKEND_ARGS=(
    --train-backend fsdp_turbo
    --turbo-config "$TURBO_CONFIG"
)

CKPT_ARGS=(
    --hf-checkpoint "$HF_CHECKPOINT"
)

SFT_ARGS=(
    --loss-type sft
    --num-rollout "${NUM_STEPS:-14}"
    --num-epoch 1
    --global-batch-size 16
    --micro-batch-size "${MICRO_BATCH_SIZE:-1}"
    --max-tokens-per-gpu 8192
    --seq-length 8192
    --rollout-max-context-len 8192
    --calculate-per-token-loss
    --use-dynamic-batch-size
    --balance-data
    --sft-max-in-flight-steps 1
    --num-data-storage-units 4
)

DATA_ARGS=(
    --prompt-data "$DATA_PATH"
    --input-key messages
    --tool-key tools
    --apply-chat-template-kwargs '{"thinking_mode":"thinking","preserve_thinking":true}'
    --multimodal-keys '{"image":"images"}'
    --sft-invalid-multimodal-strategy error
    --sft-oversize-strategy skip
    --seed 1234
    --sft-prefetch-num-workers 4
    --sft-prefetch-buffer-size 32
    --sft-tq-timeout-minutes 60
)

FREEZE_ARGS=(
    --freeze-params-name-list
    '^model[.]vision[.]'
    '^model[.]aligner[.]'
    '^model[.]image_'
    '[.]ffn[.]gate[.]'
    '[.]attn[.]indexer[.]'
    '[.]engram[.]embed[.]'
)

TRAIN_ARGS=(
    "${RESOURCE_ARGS[@]}"
    "${BACKEND_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${SFT_ARGS[@]}"
    "${DATA_ARGS[@]}"
    "${FREEZE_ARGS[@]}"
)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
    printf '\n'
    exit 0
fi

: "${RAY_JOB_ADDRESS:?Set RAY_JOB_ADDRESS to the existing Ray dashboard URL}"
test -r "$HF_CHECKPOINT/model.safetensors.index.json" || { echo "Missing checkpoint index" >&2; exit 1; }
export FSDP_TURBO_ROOT RELAX_ROOT
: "${GLOO_SOCKET_IFNAME:?Set GLOO_SOCKET_IFNAME to the inter-host interface shared by both hosts}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-$GLOO_SOCKET_IFNAME}"
export TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME:-$GLOO_SOCKET_IFNAME}"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-600}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-900}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
RUNTIME_ENV_JSON=$(python3 - <<'PY'
import json
import os

runtime = json.loads(os.environ.get("RUNTIME_ENV_JSON", "{}"))
env = runtime.setdefault("env_vars", {})
paths = [os.environ["FSDP_TURBO_ROOT"], os.environ["RELAX_ROOT"], env.get("PYTHONPATH", os.getenv("PYTHONPATH", ""))]
env["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
env["RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"] = "1"
env["RAY_OVERRIDE_JOB_RUNTIME_ENV"] = "1"
env.setdefault("RELAX_SFT_SELECTIVE_LOGITS", os.getenv("RELAX_SFT_SELECTIVE_LOGITS", "1"))
for key in ("GLOO_SOCKET_IFNAME", "HCCL_SOCKET_IFNAME", "TP_SOCKET_IFNAME", "HCCL_NPU_SOCKET_PORT_RANGE", "HCCL_CONNECT_TIMEOUT", "HCCL_EXEC_TIMEOUT",
            "PYTORCH_NPU_ALLOC_CONF", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    env[key] = os.environ[key]
print(json.dumps(runtime))
PY
)
ray job submit ${RAY_NO_WAIT:+--no-wait} --address="$RAY_JOB_ADDRESS" \
    --runtime-env-json="$RUNTIME_ENV_JSON" \
    -- python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
