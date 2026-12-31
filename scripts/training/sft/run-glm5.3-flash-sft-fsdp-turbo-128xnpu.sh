#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Full 45-layer GLM-5.3-Flash multimodal SFT on native FSDPTurbo (8x 910C hosts / 128 logical dies).
# See configs/turbo_config/glm5_3_flash/README.md for setup and parallelism details.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
export RELAX_ROOT
NNODES="${NNODES:-8}"
NUM_GPUS_PER_NODE="${NUM_GPUS_PER_NODE:-16}"
TOTAL_DEVICES=$((NNODES * NUM_GPUS_PER_NODE))
TURBO_CONFIG="${TURBO_CONFIG:-$RELAX_ROOT/configs/turbo_config/glm5_3_flash/128die.yaml}"
FSDPTURBO_ROOT="${FSDPTURBO_ROOT:-/root/FSDPTurbo}"
MEGATRON="${MEGATRON:-/root/Megatron-LM}"
MEGATRON_BRIDGE_SRC="${MEGATRON_BRIDGE_SRC:-/root/Megatron-Bridge/src}"
MINDSPEED="${MINDSPEED:-/root/MindSpeed}"
: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to the full 45-layer GLM-5.3-Flash BF16 checkpoint directory}"
: "${DATA_PATH:?Set DATA_PATH to an OpenSearch-VL JSONL or Parquet file}"

GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-128}"
OPENSEARCH_TOOL_TEMPLATE="${OPENSEARCH_TOOL_TEMPLATE:-0}"
SFT_LOGITS_CHUNK_SIZE="${SFT_LOGITS_CHUNK_SIZE-1024}"
DATA_PAD_SIZE_MULTIPLIER="${DATA_PAD_SIZE_MULTIPLIER-2048}"

if [[ -n "${CHAT_KWARGS_FILE:-}" ]]; then
    if [[ ! -r "$CHAT_KWARGS_FILE" ]]; then
        echo "Missing CHAT_KWARGS_FILE: $CHAT_KWARGS_FILE" >&2
        exit 1
    fi
    CHAT_TEMPLATE_KWARGS="$(cat "$CHAT_KWARGS_FILE")"
elif [[ -n "${APPLY_CHAT_TEMPLATE_KWARGS:-}" ]]; then
    CHAT_TEMPLATE_KWARGS="$APPLY_CHAT_TEMPLATE_KWARGS"
elif [[ "$OPENSEARCH_TOOL_TEMPLATE" == 1 ]]; then
    if [[ ! -r "$HF_CHECKPOINT/chat_template.jinja" ]]; then
        echo "OPENSEARCH_TOOL_TEMPLATE=1 requires readable $HF_CHECKPOINT/chat_template.jinja" >&2
        exit 1
    fi
    CHAT_TEMPLATE_KWARGS=$(python3 - "$HF_CHECKPOINT" <<'PY'
import json
import sys
from pathlib import Path

template = (Path(sys.argv[1]) / "chat_template.jinja").read_text()
start = template.index("For each function call, output")
end = template.index("{%- endif -%}", start)
if "<arg_key>" not in template[start:end] or template.count("<|observation|>") != 1:
    raise ValueError("Unrecognized GLM tool template")
prompt = (
    "For each function call, return a JSON object with the function name and arguments "
    "inside <tool_call></tool_call> tags, for example:\n"
    '<tool_call>{"name":"function_name","arguments":{"key":"value"}}</tool_call>'
)
template = (template[:start] + prompt + template[end:]).replace("<|observation|>", "<|user|>")
print(json.dumps(dict(chat_template=template, reasoning_effort="high", clear_thinking=False, enable_thinking=True)))
PY
    )
else
    CHAT_TEMPLATE_KWARGS='{"reasoning_effort":"high","clear_thinking":false,"enable_thinking":true}'
fi

CLUSTER_ARGS=(
    --resource "{\"sft\":[1,0],\"actor\":[1,${TOTAL_DEVICES}]}"
    --nnodes "$NNODES"
    --num-gpus-per-node "$NUM_GPUS_PER_NODE"
    --colocate
    --distributed-timeout-minutes 120
)

BACKEND_ARGS=(
    --train-backend fsdp_turbo
    --turbo-config "$TURBO_CONFIG"
    --hf-checkpoint "$HF_CHECKPOINT"
    --freeze-params-name-list '^model[.]visual[.]'
)

TRAIN_ARGS=(
    --loss-type sft
    --num-epoch "${NUM_EPOCH:-1}"
    --rollout-batch-size "$GLOBAL_BATCH_SIZE"
    --global-batch-size "$GLOBAL_BATCH_SIZE"
    --micro-batch-size 1
    --max-tokens-per-gpu 32768
    --seq-length 32768
    --rollout-max-context-len 32768
    --calculate-per-token-loss
    --use-dynamic-batch-size
    --seed "${SEED:-42}"
    --balance-data
)
if [[ -n "${NUM_STEPS:-}" ]]; then
    TRAIN_ARGS+=(--num-rollout "$NUM_STEPS")
fi
if [[ -n "${SFT_LOGITS_CHUNK_SIZE:-}" ]]; then
    TRAIN_ARGS+=(
        --sft-chunked-logits
        --sft-logits-chunk-size "$SFT_LOGITS_CHUNK_SIZE"
    )
fi

DATA_ARGS=(
    --prompt-data "$DATA_PATH"
    --input-key messages
    --tool-key tools
    --apply-chat-template-kwargs "$CHAT_TEMPLATE_KWARGS"
    --multimodal-keys '{"image":"images"}'
    --image-max-token-num 1024
    --sft-ignore-empty-think
    --sft-invalid-multimodal-strategy skip
    --sft-oversize-strategy skip
    --sft-max-in-flight-steps 1
    --num-data-storage-units 1
    --sft-prefetch-num-workers 16
    --sft-prefetch-buffer-size 256
    --sft-tq-timeout-minutes 120
)
if [[ -n "${DATA_PAD_SIZE_MULTIPLIER:-}" ]]; then
    DATA_ARGS+=(--data-pad-size-multiplier "$DATA_PAD_SIZE_MULTIPLIER")
fi

args=(
    "${CLUSTER_ARGS[@]}"
    "${BACKEND_ARGS[@]}"
    "${TRAIN_ARGS[@]}"
    "${DATA_ARGS[@]}"
    "$@"
)
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' python3 -m relax.entrypoints.train "${args[@]}"
    printf '\n'
    exit 0
fi

if [[ -r /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
if [[ -r /usr/local/Ascend/nnal/atb/set_env.sh ]]; then
    source /usr/local/Ascend/nnal/atb/set_env.sh
fi

if [[ -d "$FSDPTURBO_ROOT" ]]; then
    FSDPTURBO_ROOT="$(cd "$FSDPTURBO_ROOT" && pwd)"
    export FSDPTURBO_ROOT
fi
if [[ ! -r "$HF_CHECKPOINT/model.safetensors.index.json" && ! -r "$HF_CHECKPOINT/model.safetensors" ]]; then
    echo "Missing GLM-5.3-Flash safetensors weights in $HF_CHECKPOINT" >&2
    exit 1
fi

export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-600}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-1800}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}"
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-2}"
export MULTI_STREAM_MEMORY_REUSE="${MULTI_STREAM_MEMORY_REUSE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export FSDPTURBO_ROOT MEGATRON MEGATRON_BRIDGE_SRC MINDSPEED
BASE_PYTHONPATH=$(python3 - <<'PY'
import os

parts = []
for candidate in (
    os.environ["RELAX_ROOT"],
    os.environ.get("FSDPTURBO_ROOT", ""),
    "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages",
    os.environ.get("MEGATRON_BRIDGE_SRC", ""),
    os.environ.get("MINDSPEED", ""),
    os.environ.get("MEGATRON", ""),
):
    if candidate and candidate not in parts:
        parts.append(candidate)
print(":".join(parts))
PY
)
export BASE_PYTHONPATH
PYTHONPATH=$(python3 - <<'PY'
import os

parts = []
for candidate in (
    *os.environ["BASE_PYTHONPATH"].split(":"),
    *os.environ.get("PYTHONPATH", "").split(":"),
):
    if candidate and candidate not in parts:
        parts.append(candidate)
print(":".join(parts))
PY
)
export PYTHONPATH

WORLD_SIZE="$TOTAL_DEVICES" python3 - "$TURBO_CONFIG" <<'PY'
import importlib
import sys

for module_name in (
    "torch_npu",
    "fsdp_turbo.models.glm5_next.modeling_glm5_next",
    "megatron.training.arguments",
):
    importlib.import_module(module_name)
from relax.backends.fsdp_turbo.turbo_config_utils import load_turbo_config

load_turbo_config(sys.argv[1])
PY

export no_proxy="${no_proxy:+$no_proxy,}127.0.0.1,localhost"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
# Avoid spawning hundreds of idle Ray workers on high-core-count 910C hosts during driver connect.
export RAY_prestart_worker_first_driver="${RAY_prestart_worker_first_driver:-0}"
case "${RELAX_ENTRYPOINT_MODE:-}" in
    external|ray-job|spmd-multinode|npu-multinode) ;;
    *)
        echo "ERROR: Full 45-layer 128-die training (NNODES=$NNODES) requires an externally managed Ray cluster with RELAX_ENTRYPOINT_MODE set to external|ray-job|spmd-multinode|npu-multinode (got '${RELAX_ENTRYPOINT_MODE:-}')." >&2
        exit 1
        ;;
esac
if [[ -z "${MASTER_ADDR:-}" && -z "${RAY_ADDRESS:-}" ]]; then
    echo "ERROR: Full 45-layer 128-die training (NNODES=$NNODES) requires MASTER_ADDR or RAY_ADDRESS to be set." >&2
    exit 1
fi
if [[ -n "${MASTER_ADDR:-}" && ",$no_proxy," != *",$MASTER_ADDR,"* ]]; then
    export no_proxy="$no_proxy,$MASTER_ADDR"
    export NO_PROXY="$NO_PROXY,$MASTER_ADDR"
fi
RUNTIME_ENV_JSON=$(python3 - <<'PY'
import json
import os

runtime = json.loads(os.environ.get("RUNTIME_ENV_JSON", "{}"))
env = runtime.setdefault("env_vars", {})
merged_parts = []
for p in (
    *os.environ["BASE_PYTHONPATH"].split(":"),
    *env.get("PYTHONPATH", "").split(":"),
    *os.environ.get("PYTHONPATH", "").split(":"),
):
    if p and p not in merged_parts:
        merged_parts.append(p)
env["PYTHONPATH"] = ":".join(merged_parts)
env["RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"] = "1"
for key in (
    "HCCL_NPU_SOCKET_PORT_RANGE",
    "HCCL_CONNECT_TIMEOUT",
    "HCCL_EXEC_TIMEOUT",
    "PYTORCH_NPU_ALLOC_CONF",
    "TASK_QUEUE_ENABLE",
    "CPU_AFFINITY_CONF",
    "MULTI_STREAM_MEMORY_REUSE",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "no_proxy",
    "NO_PROXY",
):
    env[key] = os.environ[key]
for opt_key in (
    "HCCL_SOCKET_IFNAME",
    "GLOO_SOCKET_IFNAME",
    "TP_SOCKET_IFNAME",
    "HCCL_HOST_SOCKET_PORT_RANGE",
    "ASCEND_RT_VISIBLE_DEVICES",
):
    if os.environ.get(opt_key):
        env[opt_key] = os.environ[opt_key]
if os.environ.get("RELAX_SFT_PACK_TARGET_TOKENS"):
    env.setdefault("RELAX_SFT_PACK_TARGET_TOKENS", os.environ["RELAX_SFT_PACK_TARGET_TOKENS"])
print(json.dumps(runtime))
PY
)
submit_args=(
    --address="${RAY_ADDRESS:-http://${MASTER_ADDR}:8265}"
    --runtime-env-json="$RUNTIME_ENV_JSON"
)
if [[ "${RAY_NO_WAIT:-0}" == 1 ]]; then
    submit_args+=(--no-wait)
fi
if [[ -n "${SUBMISSION_ID:-}" ]]; then
    submit_args+=(--submission-id "$SUBMISSION_ID")
fi
if [[ -n "${WORKING_DIR:-}" ]]; then
    submit_args+=(--working-dir "$WORKING_DIR")
fi
ray job submit "${submit_args[@]}" -- python3 -m relax.entrypoints.train "${args[@]}"
