#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Kimi K3.1 Pro full-parameter MXFP8 SFT on 128x Blackwell GPUs using intra-node
# NVLink EP8 + MoK megakernel + native FlashMLA/cuDNN DSA.
# Submit through scripts/entrypoint/ray-job.sh; DRY_RUN=1 only prints arguments.

set -eo pipefail
export RAY_NO_WAIT="${RAY_NO_WAIT-}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RELAX_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." &>/dev/null && pwd)"
MODEL_CONFIG_DIR="${MODEL_CONFIG_DIR:-${RELAX_ROOT}/scripts/models}"
source "${MODEL_CONFIG_SCRIPT:-${MODEL_CONFIG_DIR}/kimi-k3.1-pro.sh}"

: "${MODEL_DIR:?Set MODEL_DIR to the shared Kimi-K3.1-Pro HF model directory}"
: "${DATA_DIR:?Set DATA_DIR to the shared dataset directory}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent shared checkpoint root}"
PROMPT_DATA="${PROMPT_DATA:-${DATA_DIR}/${TRAIN_FILE:-train.parquet}}"
PROJECT_NAME="${PROJECT_NAME:-Relax/sft/kimi-k3.1-pro-mxfp8}"
EXP_NAME="${EXP_NAME:-kimi-k3.1-pro-sft-mxfp8}"
NUM_STEPS="${NUM_ROLLOUT-${NUM_STEPS-1000}}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-8192}"
MOK_FIXED_LOCAL_TOKENS="${MOK_FIXED_LOCAL_TOKENS:-${MAX_TOKENS_PER_GPU}}"
FREEZE_VISION_TOWER="${FREEZE_VISION_TOWER:-1}"
EVAL_INTERVAL="${EVAL_INTERVAL:-0}"
export RAW_TEXT="${RAW_TEXT:-0}"

# Keep EP8 strictly inside each 8-GPU NVLink island (PP16[5,6x14,4] x TP1 x CP4 x DP2 x EP8).
NUM_GPUS="${NUM_GPUS:-128}"
TP_SIZE="${TP_SIZE:-1}"
PP_SIZE="${PP_SIZE:-16}"
CP_SIZE="${CP_SIZE:-4}"
ETP_SIZE="${ETP_SIZE:-1}"
EP_SIZE="${EP_SIZE:-8}"
if (( NUM_GPUS % (TP_SIZE * PP_SIZE * CP_SIZE) != 0 )); then
    echo "Invalid parallelism: NUM_GPUS=${NUM_GPUS} must be divisible by TP*PP*CP=$((TP_SIZE * PP_SIZE * CP_SIZE))" >&2
    exit 1
fi
if (( EP_SIZE < 1 || NUM_GPUS % (ETP_SIZE * EP_SIZE * PP_SIZE) != 0 )); then
    echo "Invalid expert parallelism: NUM_GPUS=${NUM_GPUS} must be divisible by ETP*EP*PP=$((ETP_SIZE * EP_SIZE * PP_SIZE))" >&2
    exit 1
fi
if [ -n "${OPTIMIZER_OFFLOAD_MODE:-}" ] && [ "${OPTIMIZER_OFFLOAD_MODE}" != "chunked" ]; then
    echo "Unsupported OPTIMIZER_OFFLOAD_MODE=${OPTIMIZER_OFFLOAD_MODE} for MXFP8 SFT (only chunked is supported with --fp8-param-gather)" >&2
    exit 1
fi
# Preserve recipe/caller setting before ray-job.sh forces CUDA_DEVICE_MAX_CONNECTIONS=1.
if [ -n "${KIMI_CUDA_DEVICE_MAX_CONNECTIONS:-}" ]; then
    TARGET_CUDA_DEVICE_MAX_CONNECTIONS="${KIMI_CUDA_DEVICE_MAX_CONNECTIONS}"
elif [ -z "${RELAX_ENTRYPOINT_MODE:-}" ] && [ -n "${CUDA_DEVICE_MAX_CONNECTIONS:-}" ]; then
    TARGET_CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS}"
else
    TARGET_CUDA_DEVICE_MAX_CONNECTIONS="8"
fi
export KIMI_CUDA_DEVICE_MAX_CONNECTIONS="${TARGET_CUDA_DEVICE_MAX_CONNECTIONS}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
now=$(date "+%Y-%m-%d-%H-%M-%S")

if [ "${RAW_TEXT}" = 1 ]; then
    export RELAX_SFT_RAW_TEXT_CONCAT=1
else
    unset RELAX_SFT_RAW_TEXT_CONCAT
fi

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_DIR}"
    --trust-remote-code
    --ref-load "${MODEL_DIR}"
    --megatron-to-hf-mode bridge
    --load "${LOAD_DIR:-${SAVE_DIR}/${EXP_NAME}}"
    --use-checkpoint-opt-param-scheduler
    --save "${SAVE_DIR}/${EXP_NAME}"
    --save-interval "${SAVE_INTERVAL:-100}"
    --max-actor-ckpt-to-keep "${MAX_CKPT_TO_KEEP:-1}"
    --num-epoch "${NUM_EPOCH:-1000}"
)
if [ -n "${NUM_STEPS}" ]; then
    CKPT_ARGS+=(--num-rollout "${NUM_STEPS}")
fi
if [ "${SAVE_OPTIMIZER:-0}" != 1 ]; then
    CKPT_ARGS+=(--no-save-optim)
    if [ -z "${LOAD_DIR:-}" ]; then
        CKPT_ARGS+=(--no-load-optim)
    fi
fi

SFT_ARGS=(
    --loss-type sft
    --prompt-data "${PROMPT_DATA}"
    --input-key "${INPUT_KEY:-messages}"
    --global-batch-size "${GLOBAL_BATCH_SIZE:-256}"
    --rollout-shuffle
    --use-dynamic-batch-size
    --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
    --sft-oversize-strategy skip
    --sft-invalid-multimodal-strategy "${INVALID_MULTIMODAL_STRATEGY:-error}"
    --balance-data
    --sft-packing-strategy "${SFT_PACKING_STRATEGY:-binpack}"
    --per-rank-fetch
    --sft-prefetch-num-workers 16
    --sft-prefetch-buffer-size "${SFT_PREFETCH_BUFFER_SIZE:-512}"
    --sft-tq-timeout-minutes 60
)

if [ "${RAW_TEXT}" != 1 ]; then
    if [ -z "${MULTIMODAL_KEYS:-}" ]; then
        MULTIMODAL_KEYS='{"image":"images"}'
    fi
    SFT_ARGS+=(
        --multimodal-keys "${MULTIMODAL_KEYS}"
        --image-max-token-num "${IMAGE_MAX_TOKENS:-256}"
    )
fi

EVAL_ARGS=()
if [ "${EVAL_INTERVAL}" != 0 ]; then
    EVAL_ARGS=(
        --eval-prompt-data "${EVAL_NAME:-validation}" "${DATA_DIR}/${EVAL_FILE:?Set EVAL_FILE when EVAL_INTERVAL is enabled}"
        --eval-interval "${EVAL_INTERVAL}"
    )
fi

VISION_ARGS=()
if [ "${FREEZE_VISION_TOWER}" = 1 ]; then
    VISION_ARGS=(--freeze-vision-model)
fi
if [ "${FREEZE_VISION_PROJECTION:-${RAW_TEXT}}" = 1 ]; then
    VISION_ARGS+=(--freeze-vision-projection)
fi

# Omit --overlap-param-gather so chunked offload frees FP32 master weights before forward,
# and omit --moe-router-fusion which can cause loss drift under MXFP8.
PERF_ARGS=(
    --tensor-model-parallel-size "${TP_SIZE}"
    "${VISION_ARGS[@]}"
    --pipeline-model-parallel-size "${PP_SIZE}"
    --decoder-first-pipeline-num-layers "${PP_FIRST_LAYERS:-5}"
    --decoder-last-pipeline-num-layers "${PP_LAST_LAYERS:-4}"
    --context-parallel-size "${CP_SIZE}"
    --linear-cp-mode headwise
    --cp-partition-mode zigzag
    --data-pad-size-multiplier 128
    --calculate-per-token-loss
    --expert-model-parallel-size "${EP_SIZE}"
    --expert-tensor-parallel-size "${ETP_SIZE}"
    --overlap-grad-reduce
    --moe-megakernel-backend mok
    --moe-megakernel-backend-config "{\"fixed_num_local_tokens\": ${MOK_FIXED_LOCAL_TOKENS}}"
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --chunked-optimizer-state-offload
    --optimizer-state-offload-fraction "${OPTIMIZER_STATE_OFFLOAD_FRACTION:-1.0}"
    --optimizer-state-offload-chunk-size-mb "${OPTIMIZER_STATE_OFFLOAD_CHUNK_SIZE_MB:-1024}"
    --use-distributed-optimizer
    --use-precision-aware-optimizer
    --exp-avg-dtype bf16
    --exp-avg-sq-dtype bf16
    --fp8-format e4m3
    --fp8-recipe mxfp8
    --fp8-param-gather
    --reuse-grad-buf-for-mxfp8-param-ag
    --empty-unused-memory-level "${EMPTY_UNUSED_MEMORY_LEVEL:-0}"
    --disable-weights-backuper
    --cross-entropy-loss-fusion
    --moe-token-dispatcher-type alltoall
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr "${LR:-1e-5}"
    --lr-decay-style cosine
    --min-lr "${MIN_LR:-1e-6}"
    --weight-decay "${WEIGHT_DECAY:-0.0}"
    --adam-beta1 0.9
    --adam-beta2 0.95
    --adam-eps 1e-8
    --clip-grad 1.0
)
if [ -n "${LR_DECAY_STEPS:-}" ]; then
    OPTIMIZER_ARGS+=(--lr-decay-iters "${LR_DECAY_STEPS}")
fi

METRICS_ARGS=(
    --use-clearml
    --use-metrics-service
    --use-tensorboard
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${EXP_NAME}-${now}"
)

MISC_ARGS=(
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --attention-backend "${ATTENTION_BACKEND:-flash}"
    --dsa-kernel-backend "${DSA_KERNEL_BACKEND:-cudnn}"
    --seed "${SEED:-1234}"
)

export TRAIN_ENV_VARS
TRAIN_ENV_VARS=$(python3 - <<'PYENV'
import json, os
values = {
    "FLA_CACHE_RESULTS": "1",
    "FLA_TILELANG": "0",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "RELAX_KIMI_K31_EXPANDED_DSA_BACKEND": "core",
    "RELAX_KIMI_K3_FUSED_SITU": "1",
    "RELAX_KIMI_K3_FUSED_ATTN_RES": "1",
    "RELAX_KIMI_K31_DSA_SELECTION_REUSE": "0",
    "RELAX_KIMI_K31_DSA_FUSED_INDEXER": "0",
    "RELAX_KIMI_K31_DSA_QUERY_CHUNK_SIZE": "8192",
    "RELAX_KIMI_K3_EXPERT_SPLIT": "1",
    "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
    "NVTE_FWD_LAYERNORM_SM_MARGIN": "16",
    "NVTE_BWD_LAYERNORM_SM_MARGIN": "16",
    "TORCHINDUCTOR_COMPILE_THREADS": "1",
    "MEGATRON_SYNC_SAVE_BOUNDED_STAGING": "1",
    "MEGATRON_SYNC_SAVE_STAGE_BYTES": "1073741824",
}
values = {key: os.environ.get(key, default) for key, default in values.items()}
values["CUDA_DEVICE_MAX_CONNECTIONS"] = os.environ["KIMI_CUDA_DEVICE_MAX_CONNECTIONS"]
values.update(json.loads(os.environ.get("TRAIN_ENV_VARS") or "{}"))
print(json.dumps(values))
PYENV
)

TRAIN_ARGS=(
    --train-env-vars "${TRAIN_ENV_VARS}"
    --resource "{\"sft\": [1, 0], \"actor\": [1, ${NUM_GPUS}]}"
    --sft-max-in-flight-steps "${SFT_MAX_IN_FLIGHT_STEPS:-2}"
    --num-data-storage-units "${NUM_DATA_STORAGE_UNITS:-32}"
    "${MODEL_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${SFT_ARGS[@]}"
    "${EVAL_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    "${METRICS_ARGS[@]}"
    "${PERF_ARGS[@]}"
    "${MISC_ARGS[@]}"
    "$@"
)

if [ "${DRY_RUN:-0}" = 1 ]; then
    printf '%q ' python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
    printf '\n'
    exit 0
fi

: "${RAY_DASHBOARD_ADDRESS:?Set RAY_DASHBOARD_ADDRESS to the Ray Jobs HTTP address}"
if [ -z "${RELAX_ENTRYPOINT_MODE:-}" ]; then
    source "${RELAX_ROOT}/scripts/entrypoint/ray-job.sh"
fi
source "${RELAX_ROOT}/examples/models/kimi-k3/tools/configure_kernel_cache.sh" "$@"

if [ -n "${RUNTIME_ENV_JSON:-}" ]; then
    RUNTIME_ENV_JSON=$(python3 - <<'PY'
import json
import os

runtime = json.loads(os.environ["RUNTIME_ENV_JSON"])
env = runtime.setdefault("env_vars", {})
if os.environ.get("RAW_TEXT") == "1":
    env["RELAX_SFT_RAW_TEXT_CONCAT"] = "1"
else:
    env.pop("RELAX_SFT_RAW_TEXT_CONCAT", None)
env["CUDA_DEVICE_MAX_CONNECTIONS"] = os.environ["KIMI_CUDA_DEVICE_MAX_CONNECTIONS"]
env["NVIDIA_TF32_OVERRIDE"] = os.environ.get("NVIDIA_TF32_OVERRIDE", "1")
passthrough_vars = (
    "NVIDIA_TF32_OVERRIDE",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "CLEARML_CONFIG_FILE",
    "RELAX_SFT_RAW_TEXT_CONCAT",
)
for name in passthrough_vars:
    if name in os.environ:
        env[name] = os.environ[name]
propagate_vars = ("CUDA_DEVICE_MAX_CONNECTIONS", *passthrough_vars)
propagate = env.get("RELAX_PROPAGATE_ENV_VARS", "").split(",")
env["RELAX_PROPAGATE_ENV_VARS"] = ",".join(
    dict.fromkeys(
        name for name in [*propagate, *propagate_vars] if name and (name != "RELAX_SFT_RAW_TEXT_CONCAT" or os.environ.get("RAW_TEXT") == "1")
    )
)
print(json.dumps(runtime))
PY
    )
    export RUNTIME_ENV_JSON
fi

if [ "${WARMUP_HF_CACHE:-1}" = 1 ]; then
    : "${RAY_ADDRESS:?Set RAY_ADDRESS to the same cluster as RAY_DASHBOARD_ADDRESS}"
    python3 - "${MODEL_DIR}" <<'PYWARM'
import json
import os
import sys

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy


@ray.remote(num_cpus=1)
def warmup(model: str) -> str:
    import fcntl
    import socket
    from pathlib import Path

    from transformers import AutoConfig, AutoProcessor, AutoTokenizer
    from transformers.dynamic_module_utils import HF_MODULES_CACHE

    cache = Path(HF_MODULES_CACHE)
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".relax-kimi-tokenizer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        AutoConfig.from_pretrained(model, trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        AutoProcessor.from_pretrained(model, trust_remote_code=True)
        assert tokenizer.encode("Kimi K3.1 validation")
    return f"{socket.gethostname()}: {type(tokenizer).__name__} cache ready"


ray.init(address=os.environ["RAY_ADDRESS"], runtime_env=json.loads(os.environ["RUNTIME_ENV_JSON"]))
try:
    nodes = [node for node in ray.nodes() if node["Alive"] and node["Resources"].get("GPU", 0) > 0]
    if not nodes:
        raise RuntimeError("No live GPU nodes for HF cache warmup")
    pending = [
        warmup.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node["NodeID"], soft=False)).remote(sys.argv[1])
        for node in nodes
    ]
    for result in ray.get(pending, timeout=300):
        print(result)
finally:
    ray.shutdown()
PYWARM
fi

mkdir -p "${SCRIPT_DIR}/log"
ray job submit \
    ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_DASHBOARD_ADDRESS}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train \
    "${TRAIN_ARGS[@]}" \
    2>&1 | tee "${SCRIPT_DIR}/log/${EXP_NAME}-${now}.log"
