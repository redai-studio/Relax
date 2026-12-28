#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Single-node multimodal DeepSeek V4.1 Flash W4A8 GenRM on 16 logical Ascend 910C devices.
# Build docker/Dockerfile.npu from this checkout, then run in the resulting image.
# GENRM_DIR=/path/to/checkpoint bash examples/models/deepseek-v41/scripts/start-genrm-910c.sh
# Pass --dry-run to print the command without loading CANN or checking the weights.
set -eo pipefail
umask 077

if [[ $# -gt 1 || ($# -eq 1 && $1 != --dry-run) ]]; then
    echo "Usage: bash $0 [--dry-run]" >&2
    exit 2
fi

# Keep the client-facing alias independent of the checkpoint revision.
GENRM_MODEL_NAME=${GENRM_MODEL_NAME:-deepseek-v4.1-flash-1017}
GENRM_HOST=${GENRM_HOST:-127.0.0.1}
GENRM_PORT=${GENRM_PORT:-31018}
DIST_PORT=${DIST_PORT:-24907}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

if [[ ${1:-} == --dry-run ]]; then
    GENRM_DIR=${GENRM_DIR:-GENRM_DIR}
else
    : "${GENRM_DIR:?Set GENRM_DIR to the multimodal ModelSlim W4A8 checkpoint directory}"
    [[ -r "$GENRM_DIR/config.json" ]] || { echo "Cannot read $GENRM_DIR/config.json" >&2; exit 1; }
    GENRM_DIR=$(realpath "$GENRM_DIR")
    unset RANK WORLD_SIZE LOCAL_RANK MASTER_PORT RAY_ADDRESS RUNTIME_ENV_JSON
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
    if [[ -n ${SGLANG_PYTHON_DIR:-} ]]; then
        [[ -r "$SGLANG_PYTHON_DIR/sglang/__init__.py" ]] || { echo "Expected sglang/ under SGLANG_PYTHON_DIR" >&2; exit 1; }
        export PYTHONPATH="$SGLANG_PYTHON_DIR${PYTHONPATH:+:$PYTHONPATH}"
    fi

    # Initialize CANN 9.2, ATB and the communication interface.
    source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null
    source /usr/local/Ascend/cann-9.2.0/share/info/ascendnpu-ir/bin/set_env.sh >/dev/null
    source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 >/dev/null
    hm=/usr/local/hyper-multicore/lib/vendors/hyper_multicore_nn
    qsa=${QWEN38_FUSED_TRAIN_OPP_PATH:-/usr/local/Ascend/cann-9.2.0/opp/vendors/qwen38_qsa_hc_transformer}
    shmem=/usr/local/hyper-multicore/shmem/lib
    driver=/usr/local/Ascend/driver/lib64
    export ASCEND_CUSTOM_OPP_PATH="$hm:$qsa${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    export LD_LIBRARY_PATH="$hm/op_api/lib:$qsa/op_api/lib:$shmem:$shmem/shmem:$driver/common:$driver/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    if [[ -z ${HOST_IP:-} || -z ${HCCL_SOCKET_IFNAME:-} ]]; then
        nic=$(python3 - <<'PY'
import os
import socket

import psutil

ip, iface = os.getenv("HOST_IP"), os.getenv("HCCL_SOCKET_IFNAME")
with open("/proc/net/route") as routes:
    default = next((r.split()[0] for r in routes if r.split()[1] == "00000000"), "")
for name, addresses in psutil.net_if_addrs().items():
    if iface and name != iface:
        continue
    if not iface and not ip and name != default:
        continue
    for addr in addresses:
        if addr.family == socket.AF_INET and (not ip or addr.address == ip):
            print(name, addr.address)
            raise SystemExit
raise SystemExit("Set HOST_IP and HCCL_SOCKET_IFNAME to select a local IPv4 interface")
PY
        )
        read -r HCCL_SOCKET_IFNAME HOST_IP <<< "$nic"
    fi
    export HOST_IP HCCL_SOCKET_IFNAME
    export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}
    export TP_SOCKET_IFNAME=${TP_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}
fi

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_MAX_CONNECTIONS=1 ASCEND_COREDUMP_SIGNAL=none
export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-63000-63150}
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-64000-64150}
export HCCL_CONNECT_TIMEOUT=1200 HCCL_BUFFSIZE=64 DEEPEP_HCCL_BUFFSIZE=800
export HCCL_OP_EXPANSION_MODE=AIV STREAMS_PER_DEVICE=16 TASK_QUEUE_ENABLE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
export SGLANG_NPU_DSV41_FASTPATH=1
export SGLANG_NPU_USE_MULTI_STREAM=1
export SGLANG_NPU_DECODE_FASTPATH=1
export SGLANG_NPU_OFFLOAD_STATIC_BUFFERS=1
export SGLANG_PROMETHEUS_USE_PWRITE=1
export SGLANG_MEMORY_SAVER_CUDA_GRAPH=false
export SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=0
export SGLANG_DSV4_FP4_EXPERTS=0
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0
export SGLANG_OPT_USE_TILELANG_MHC_PRE=0
export SGLANG_OPT_USE_TILELANG_MHC_POST=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_FP8_WO_A_GEMM=0
export SGLANG_OPT_USE_FUSED_HASH_TOPK=0
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=0
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=false
export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=false
export SGLANG_TIMEOUT_KEEP_ALIVE=3540

cmd=(
    python3 -m sglang.launch_server
    --model-path "$GENRM_DIR"
    --served-model-name "$GENRM_MODEL_NAME"
    --device npu
    --host "$GENRM_HOST" --port "$GENRM_PORT"
    --nnodes 1 --node-rank 0
    --dist-init-addr "${HOST_IP:-HOST_IP}:$DIST_PORT" --dist-timeout 1800
    --tp-size 16 --ep-size 16 --attn-dp-size 16
    --attention-backend dsv4 --page-size 128
    --context-length 131072 --mem-fraction-static 0.87
    --dtype bfloat16 --kv-cache-dtype auto
    --max-running-requests 384
    --prefill-decode-interval 4 --prefill-decode-interval-min-bs 3
    --swa-prefix-tails 16
    --chunked-prefill-size 16384 --max-prefill-tokens 16384
    --quantization modelslim
    --json-model-override-args '{"quantization_config":null}'
    --moe-a2a-backend ascend_ops
    --moe-ascend-ops-config '{"prefill":"allgather","decode":"low_latency"}'
    --enable-dp-lm-head --disable-shared-experts-fusion
    --image-processor-backend pil
    --reasoning-parser deepseek-v4 --sampling-backend pytorch
    --disable-custom-all-reduce
    --cuda-graph-backend-prefill disabled
    --cuda-graph-bs-decode 1 2 4 8 12 16 20 24
    --watchdog-timeout 9000
    --speculative-algorithm DSPARK --speculative-dspark-block-size 3
)
if [[ ${1:-} == --dry-run ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi
echo "GenRM http://$GENRM_HOST:$GENRM_PORT/v1  |  $GENRM_DIR  |  $HCCL_SOCKET_IFNAME $HOST_IP"
exec "${cmd[@]}"
