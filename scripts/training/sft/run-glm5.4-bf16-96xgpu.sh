#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Full-depth GLM-5.4 on 12 eight-GPU RDMA nodes. TP8 stays within a node.
# PP3 splits the prelude, recurrent region and coda across 26 / 28 / 24 layers.
# Export NCCL_IB_GID_INDEX and NVSHMEM_IB_GID_INDEX if the fabric requires a specific GID.
# The long-pack recipe uses the GLM Flash Megatron patch, FlashMLA and cuDNN DSA when available.
# Set SAVE_INTERVAL=0 for benchmarks, or keep EXP_NAME and SAVE_DIR to resume a native checkpoint.
# MODEL_DIR=... DATA_DIR=... SAVE_DIR=... RAY_JOBS_ADDRESS=... SAVE_INTERVAL=0 \
#   bash scripts/training/sft/run-glm5.4-bf16-96xgpu.sh

set -eo pipefail
export RAY_NO_WAIT="${RAY_NO_WAIT-}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${MODEL_DIR:?Set MODEL_DIR to the HF checkpoint directory or its parent when using MODEL_NAME}"
: "${DATA_DIR:?Set DATA_DIR to the dataset root containing messages, tools and images}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
: "${RAY_JOBS_ADDRESS:?Set RAY_JOBS_ADDRESS to the Ray Jobs HTTP URL}"
HF_CHECKPOINT="${MODEL_DIR}${MODEL_NAME:+/${MODEL_NAME}}"
TRAIN_FILE="${TRAIN_FILE:-train.jsonl}"

EXP_NAME="${EXP_NAME:-glm5.4-bf16-full-sft-pp3}"
export TP_SIZE=8 PP_SIZE=3 EP_SIZE=32

if [[ ! -f "${DATA_DIR}/${TRAIN_FILE}" ]]; then
    echo "Missing training data: ${DATA_DIR}/${TRAIN_FILE}" >&2
    exit 1
fi
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    export RELAX_SKIP_CLUSTER_CLEANUP="${RELAX_SKIP_CLUSTER_CLEANUP:-1}"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
    export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
    exec bash "${SCRIPT_DIR}/../../entrypoint/ray-job.sh" "${BASH_SOURCE[0]}" "$@"
fi

source "${SCRIPT_DIR}/../../models/glm5.4-754B-A40B.sh"

# DeepEP needs RDMA across nodes. Use the native NCCL dispatcher for TCP runs.
if [[ "${NCCL_IB_DISABLE:-0}" == 1 ]]; then
    DISPATCH_ARGS=(--moe-token-dispatcher-type alltoall)
else
    DISPATCH_ARGS=(--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend deepep --moe-flex-dispatcher-num-sms 24)
fi

# Forward the submitter's network selection to Ray workers.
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

TRAIN_ENV_VARS='{"PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True","TORCHINDUCTOR_COMPILE_THREADS":"1"}'

CKPT_ARGS=(
    --hf-checkpoint "${HF_CHECKPOINT}"
    --megatron-to-hf-mode bridge
    --ckpt-format torch_dist
)
# Short benchmarks can skip both native and HF checkpoint writes.
if [[ "${SAVE_INTERVAL:-20}" != 0 ]]; then
    CKPT_ARGS+=(
        --load "${SAVE_DIR}/${EXP_NAME}/native"
        --save "${SAVE_DIR}/${EXP_NAME}/native"
        --save-interval "${SAVE_INTERVAL:-20}"
        --max-actor-ckpt-to-keep 2
        --save-hf "${SAVE_DIR}/${EXP_NAME}/hf"
        --save-hf-dtype bf16
    )
fi

SFT_ARGS=(
    --loss-type sft
    --num-rollout "${NUM_ROLLOUT:-20}"
    --freeze-vision-model
    --freeze-vision-projection
    --vision-dp-when-tp
    --prompt-data "${DATA_DIR}/${TRAIN_FILE}"
    --input-key messages
    --tool-key tools
    --apply-chat-template-kwargs '{"reasoning_effort":"high"}'
    --multimodal-keys '{"image":"images"}'
    --image-max-token-num 1024
    --sft-oversize-strategy skip
    --rollout-batch-size 128
    --global-batch-size 128
    --seq-length 32768
    --use-dynamic-batch-size
    --max-tokens-per-gpu 32768
    --qkv-format thd
    --data-pad-size-multiplier 128
    --balance-data
    --sft-max-in-flight-steps 2
    --sft-prefetch-num-workers 16
    --sft-prefetch-buffer-size 256
    --sft-tq-timeout-minutes 120
    --sft-chunked-logits
    --sft-logits-chunk-size 1024
    --calculate-per-token-loss
    --seed 42
)

PERF_ARGS=(
    --train-env-vars "${TRAIN_ENV_VARS}"
    --distributed-timeout-minutes 120
    --bf16
    --tensor-model-parallel-size "${TP_SIZE}"
    --sequence-parallel
    # Both backward passes through the recurrent layers must add to main_grad.
    --disable-parameter-transpose-cache
    --pipeline-model-parallel-size "${PP_SIZE}"
    --context-parallel-size 1
    --cp-comm-type allgather
    --expert-model-parallel-size "${EP_SIZE}"
    --expert-tensor-parallel-size 1
    --moe-router-fusion
    "${DISPATCH_ARGS[@]}"
    --moe-shared-expert-overlap
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 2
    --disable-weights-backuper
    --no-offload-train
    --attention-backend flash
    --attention-softmax-in-fp32
    --attention-dropout 0
    --hidden-dropout 0
    --manual-gc
    --manual-gc-interval 10
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-5
    --min-lr 0
    --lr-decay-style constant
    --lr-warmup-iters 0
    --weight-decay 0.01
    --adam-beta1 0.9
    --adam-beta2 0.999
    --adam-eps 1e-8
    --clip-grad 1.0
    --chunked-optimizer-state-offload
    --optimizer-state-offload-fraction 1.0
    --optimizer-state-offload-chunk-size-mb 192
    --use-precision-aware-optimizer
    --main-grads-dtype fp32
    --accumulate-allreduce-grads-in-fp32
)

# Leave room for NCCL buffers on the first gradient-norm reduction.
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_JOBS_ADDRESS}" \
    ${RAY_SUBMISSION_ID:+--submission-id "${RAY_SUBMISSION_ID}"} \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train \
    --resource '{"actor":[1,96],"sft":[1,0]}' \
    --num-gpus-per-node 8 \
    --num-data-storage-units 1 \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${SFT_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    --empty-unused-memory-level 1 \
    "$@"
