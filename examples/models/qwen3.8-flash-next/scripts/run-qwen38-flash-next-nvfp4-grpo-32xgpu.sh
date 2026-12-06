#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# 4 x 8 Blackwell GPUs. The GRPO actor trains the full model with BF16 parameters,
# native NVFP4 routed experts and FP32 Adam. Each node also hosts a BF16 TP8 rollout engine.
# MODEL_DIR, DATA_DIR and SAVE_DIR follow the DAPO recipe.
# Set the network interface and HybridEP revision from the installed image. QWEN38_CUBLAS_LIB_DIR
# selects a job-local cuBLAS 13.4+ pair and enables fused grouped GEMM.
set -eo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "${script_dir}/../../../.." && pwd)"
export WORLD_SIZE="${WORLD_SIZE:-4}"
[[ "${WORLD_SIZE}" == 4 ]] || { echo "This NVFP4 GRPO layout requires four 8-GPU nodes" >&2; exit 2; }
export RELAX_SKIP_CLUSTER_CLEANUP=1
if [[ "${DRY_RUN:-0}" != 1 && -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    exec bash "${root}/scripts/entrypoint/ray-job.sh" "${BASH_SOURCE[0]}" "$@"
fi
: "${RELAX_HYBRID_EP_COMMIT:?Set the installed HybridEP revision}"
: "${GLOO_SOCKET_IFNAME:?Set the cross-node network interface}"
source "${root}/scripts/models/qwen38-flash-next.sh"
export QWEN38_TRAIN_FULL_MODEL=1
export CPU_OFFLOAD=1
export DYNAMIC_FILTER="${DYNAMIC_FILTER:-0}"
export EXP_NAME="${EXP_NAME:-qwen38-full-nvfp4-grpo-32xgpu}"
export RELAX_QWEN38_PLE_COMPACT_GRAD=1
export RELAX_QWEN38_QSA_COMMUNITY_BACKEND=
export RELAX_QWEN38_QSA_FUSED_SELECTOR=0
export RELAX_QWEN38_QSA_FUSED_ATTENTION=0
export RELAX_QWEN38_GDN_OUTPUT_SAFE_CONFIG=1
export MCORE_QSA_SPARSE_BACKEND=id_sparse

cache="${RELAX_KERNEL_CACHE_LOCAL_DIR:-${TMPDIR:-/tmp}/relax-kernel-cache/qwen38-grpo}"
fused=0
worker_env=()
if [[ -n "${QWEN38_CUBLAS_LIB_DIR:-}" ]]; then
    cublas_preload=$(qwen38_cublas_preload)
    worker_env+=("LD_PRELOAD=${cublas_preload}")
    fused=1
fi
worker_env+=(
    # The rollout manager may be placed on any GPU node. With a wildcard it binds locally and advertises its LAN IP.
    MASTER_ADDR=0.0.0.0
    "GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME}" "NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-${GLOO_SOCKET_IFNAME}}"
    "NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=${NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME:-${GLOO_SOCKET_IFNAME}}"
    "RELAX_HYBRID_EP_COMMIT=${RELAX_HYBRID_EP_COMMIT}" NVLINK_DOMAIN_SIZE=8 USE_MNNVL=0 NCCL_NVLS_ENABLE=0
    "NVTE_GROUPED_LINEAR_USE_FUSED_GROUPED_GEMM=${NVTE_GROUPED_LINEAR_USE_FUSED_GROUPED_GEMM:-${fused}}"
    "RELAX_QWEN38_NVFP4_QKVO=${RELAX_QWEN38_NVFP4_QKVO:-0}"
    "RELAX_QWEN38_NVFP4_QKVO_BF16_EVAL=${RELAX_QWEN38_NVFP4_QKVO_BF16_EVAL:-0}"
    "RELAX_QWEN38_NVFP4_SHARED_EXPERT=${RELAX_QWEN38_NVFP4_SHARED_EXPERT:-0}"
    NVTE_USE_CUTLASS_GROUPED_GEMM=0 CUDA_DEVICE_MAX_CONNECTIONS=1
    "PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}" RELAX_SKIP_NONFINITE_GRAD=0
    "RELAX_KERNEL_CACHE_LOCAL_DIR=${cache}" "TORCHINDUCTOR_CACHE_DIR=${cache}/inductor"
    "TRITON_CACHE_DIR=${cache}/triton" "TILELANG_CACHE_DIR=${cache}/tilelang"
    "CUDA_CACHE_PATH=${cache}/cuda" "TORCH_EXTENSIONS_DIR=${cache}/extensions"
)
export RUNTIME_ENV_JSON
RUNTIME_ENV_JSON=$(python3 - "${worker_env[@]}" <<'PY'
import json
import os
import sys
runtime = json.loads(os.environ.get("RUNTIME_ENV_JSON") or "{}")
runtime.setdefault("env_vars", {}).update(item.split("=", 1) for item in sys.argv[1:])
print(json.dumps(runtime))
PY
)

# The colocate train actor reloads its process groups after rollout. Use eager execution for
# Dynamo-decorated Megatron functions on this role. TE still launches its native NVFP4 CUDA kernels.
exec bash "${script_dir}/run-qwen38-flash-next-dapo-math-grpo-blackwell.sh" \
    --tensor-model-parallel-size 2 --pipeline-model-parallel-size 2 --context-parallel-size 1 \
    --pipeline-model-parallel-layout 'Et*8|t*40mL' --moe-token-dispatcher-type flex \
    --moe-flex-dispatcher-backend hybridep --moe-hybridep-pad-variable-tokens --moe-shared-expert-overlap \
    --fp4-format e2m1 --fp4-recipe nvfp4 --qsa-indexer-loss-coeff 0.01 \
    --enable-mtp-training --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1 --mtp-detach-paths none \
    --seq-length 2048 --recompute-num-layers 2 --max-tokens-per-gpu 2048 \
    --overlap-grad-reduce --use-distributed-optimizer --no-store-param-remainders --selective-offload \
    --optimizer-offload-fraction "${OPTIMIZER_OFFLOAD_FRACTION:-1.0}" \
    --train-env-vars '{"CUDA_MODULE_LOADING":"EAGER","TORCHDYNAMO_DISABLE":"1"}' \
    --rollout-batch-size 8 --n-samples-per-prompt 4 --global-batch-size 32 --entropy-coef 0.001 \
    --rollout-max-prompt-len 1024 --rollout-max-response-len 256 --rollout-max-context-len 1280 \
    --eval-max-prompt-len 1024 --eval-max-response-len 256 --eval-max-context-len 1280 \
    --sglang-dtype bfloat16 --sglang-disable-cuda-graph --sglang-context-length 2048 \
    --sglang-max-total-tokens 16384 --sglang-max-running-requests 8 --sglang-max-mamba-cache-size 32 \
    "$@"
