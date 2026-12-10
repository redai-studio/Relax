#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
set -euo pipefail

if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then
    echo "Usage: bash $0 [--prepare | -- <recipe arguments>]"
    echo "Run on the existing Ray head. --prepare initializes only this node."
    echo "TRIAL_CONFIG selects the required recipe YAML; default: scripts/trial_104.yaml."
    exit 0
fi

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export HARBOR_RUNTIME_ROOT="${HARBOR_RUNTIME_ROOT:-/root/harbor/runtime}"
export HARBOR_SIF_CACHE_ROOT="${HARBOR_SIF_CACHE_ROOT:-/data/temp/claude-code-harbor}"
export HARBOR_USER_NS_MIN="${HARBOR_USER_NS_MIN:-65536}"
export HARBOR_SET_USER_NS="${HARBOR_SET_USER_NS:-1}"

# The same scripts/start.sh initializes each worker through the existing node tool.
if [[ "${1:-}" == --prepare ]]; then
    minimum="$HARBOR_USER_NS_MIN"
    if [[ ! "$minimum" =~ ^[1-9][0-9]*$ ]] || (( minimum < 65536 )); then
        echo "HARBOR_USER_NS_MIN must be an integer >= 65536" >&2; exit 1
    fi
    current="$(sysctl -n user.max_user_namespaces)"
    if (( current < minimum )); then
        if [[ "$HARBOR_SET_USER_NS" != 1 ]] || ! sysctl -w "user.max_user_namespaces=$minimum"; then
            echo "Configure the host/privileged init step: sysctl -w user.max_user_namespaces=$minimum" >&2
            exit 1
        fi
        if (( $(sysctl -n user.max_user_namespaces) < minimum )); then
            echo "user.max_user_namespaces is still below $minimum" >&2; exit 1
        fi
    fi
    [[ -d "$HARBOR_RUNTIME_ROOT" ]] || { echo "Missing runtime: $HARBOR_RUNTIME_ROOT" >&2; exit 1; }
    # Claude/SRT nests bubblewrap inside Apptainer. Slave propagation can
    # make its /.singularity.d bind mount fail before the first model request.
    mount_slave="$(apptainer config global --get "mount slave")"
    if [[ "$mount_slave" != no ]]; then
        if ! apptainer config global --set "mount slave" no; then
            echo "Harbor requires Apptainer mount slave=no; configure it as root before launch." >&2
            exit 1
        fi
        if [[ "$(apptainer config global --get "mount slave")" != no ]]; then
            echo "Apptainer mount slave is still not no after configuration; refusing to launch Harbor." >&2
            exit 1
        fi
    fi
    mkdir -p "$HARBOR_SIF_CACHE_ROOT"/{images,locks,work,session-pools}
    link="$HARBOR_SIF_CACHE_ROOT/runtime"
    if [[ -e "$link" || -L "$link" ]]; then
        if [[ ! -L "$link" || "$(readlink -f "$link")" != "$(readlink -f "$HARBOR_RUNTIME_ROOT")" ]]; then
            echo "Refusing to overwrite $link; select a fresh HARBOR_SIF_CACHE_ROOT" >&2; exit 1
        fi
    else
        ln -s "$HARBOR_RUNTIME_ROOT" "$link"
    fi
    exit 0
fi

export TRIAL_CONFIG="${TRIAL_CONFIG:-${HERE}/trial_104.yaml}"
if [[ ! -f "$TRIAL_CONFIG" ]]; then
    echo "Missing required trial YAML: $TRIAL_CONFIG" >&2; exit 1
fi

if [[ -z "${TRAIN_PYTHON:-}" ]]; then
    if [[ -r /root/harbor/training-python.path ]]; then
        IFS= read -r TRAIN_PYTHON < /root/harbor/training-python.path
    else
        TRAIN_PYTHON="$(command -v python3)"
    fi
fi
export TRAIN_PYTHON
export PATH="$(dirname -- "$TRAIN_PYTHON"):/usr/local/cuda/bin:$PATH"
export RELAX="${RELAX:-$(cd -- "${HERE}/../../.." && pwd)}"
export PYTHONPATH="${RELAX}:${MEGATRON:-/root/Megatron-LM}${PYTHONPATH:+:${PYTHONPATH}}"

# The head and workers may use different driver branches; forward the image's
# CUDA compatibility libraries to every Ray worker when they are available.
if [[ -r /usr/local/cuda/compat/libcuda.so.1 ]]; then
    export LD_LIBRARY_PATH="/usr/local/cuda/compat${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    if [[ -n "${RELAX_RAY_LD_LIBRARY_PATH:-}" ]]; then
        export RELAX_RAY_LD_LIBRARY_PATH="/usr/local/cuda/compat:${RELAX_RAY_LD_LIBRARY_PATH}"
    fi
fi

# The platform prepares Ray. Resolve the existing head and its network interface.
nodes="$(NO_PROXY='*' no_proxy='*' ray list nodes --format json)"
MASTER_ADDR="$(jq -er '[.[] | select(.state == "ALIVE" and (.resources_total.GPU // 0) > 0)] |
    sort_by(.is_head_node | not) | .[0].node_ip' <<< "$nodes")"
export MASTER_ADDR
export RAY_DASHBOARD_ADDRESS="${RAY_DASHBOARD_ADDRESS:-http://${MASTER_ADDR}:8265}"
if [[ -z "${NCCL_SOCKET_IFNAME:-}" ]]; then
    NCCL_SOCKET_IFNAME="$(ip -o -4 addr show | awk -v head="$MASTER_ADDR" \
        '{split($4, addr, "/"); if (addr[1] == head) {print $2; exit}}')"
fi
: "${NCCL_SOCKET_IFNAME:?Run on the Ray head or set NCCL_SOCKET_IFNAME}"
export NCCL_SOCKET_IFNAME
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$NCCL_SOCKET_IFNAME}"
export NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME="${NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME:-$NCCL_SOCKET_IFNAME}"
internal_ips="$(jq -r '.[].node_ip' <<< "$nodes" | paste -sd, -)"
export NO_PROXY="${NO_PROXY:-${no_proxy:-}},127.0.0.1,localhost,${internal_ips}"
export no_proxy="$NO_PROXY"
TORCH_LIB_PATH="$("$TRAIN_PYTHON" -c 'import importlib.metadata as m; print(m.distribution("torch").locate_file("torch/lib"))')"
NVSHMEM_LIB_PATH="$("$TRAIN_PYTHON" -c 'import importlib.metadata as m; print(m.distribution("nvidia-nvshmem-cu13").locate_file("nvidia/nvshmem/lib"))')"
export TORCH_LIB_PATH NVSHMEM_LIB_PATH

printf -v prepare_command '%q ' env \
    "HARBOR_RUNTIME_ROOT=$HARBOR_RUNTIME_ROOT" "HARBOR_SIF_CACHE_ROOT=$HARBOR_SIF_CACHE_ROOT" \
    "HARBOR_USER_NS_MIN=$HARBOR_USER_NS_MIN" "HARBOR_SET_USER_NS=$HARBOR_SET_USER_NS" \
    bash "${HERE}/start.sh" --prepare
"$TRAIN_PYTHON" "${RELAX}/scripts/tools/run_on_each_ray_node.py" --timeout 60 "$prepare_command"

export RELAX_SKIP_CLUSTER_CLEANUP=1
if [[ "${1:-}" == -- ]]; then shift; fi
exec bash "${RELAX}/scripts/entrypoint/ray-job.sh" \
    "${RELAX}/examples/claude_code_harbor/scripts/run-qwen38-flash-next-192xgpu-8p8d-async-muon-sc.sh" "$@"
