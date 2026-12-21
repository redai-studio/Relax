#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# Sourced by the 910C colocated recipes. Keep model and topology choices in the caller.
setup_910c_env() {
    # Non-interactive SSH can start with the system Python and an empty CANN environment.
    export PATH="/usr/local/python3.12.15/bin:$PATH"
    source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null
    source /usr/local/Ascend/cann-9.2.0/share/info/ascendnpu-ir/bin/set_env.sh >/dev/null
    source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 >/dev/null
    local qsa_vendor=${QWEN38_FUSED_TRAIN_OPP_PATH:-/usr/local/Ascend/cann-9.2.0/opp/vendors/qwen38_qsa_hc_transformer}
    local hm_vendor=/usr/local/hyper-multicore/lib/vendors/hyper_multicore_nn
    export ASCEND_CUSTOM_OPP_PATH="$hm_vendor:$qsa_vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    local shmem=/usr/local/hyper-multicore/shmem/lib
    local driver=/usr/local/Ascend/driver/lib64
    local lib_paths="$hm_vendor/op_api/lib:$qsa_vendor/op_api/lib:$shmem:$shmem/shmem:$driver/common:$driver/driver"
    export LD_LIBRARY_PATH="$lib_paths${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
    export MEGATRON=${MEGATRON:-/root/Megatron-LM}
    export MINDSPEED=${MINDSPEED:-/root/MindSpeed}
    export MEGATRON_BRIDGE_SRC=${MEGATRON_BRIDGE_SRC:-/root/Megatron-Bridge/src}
    local python_paths="$RELAX:/root/MindSpeed-Bridge:$MEGATRON_BRIDGE_SRC:$MINDSPEED:$MEGATRON"
    export PYTHONPATH="$python_paths${PYTHONPATH:+:$PYTHONPATH}"
    export PYTHONUNBUFFERED=1 CUDA_DEVICE_MAX_CONNECTIONS=1 RAY_OVERRIDE_JOB_RUNTIME_ENV=1
    export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
    export TMS_HOOK_MODE=preload SGLANG_MEMORY_SAVER_CUDA_GRAPH=false
    export MINDSPEED_BRIDGE_GDN_USE_TORCH_CONV=1
    if [[ -z ${HCCL_SOCKET_IFNAME:-} ]]; then
        HCCL_SOCKET_IFNAME=$(python3 -c 'import os, psutil
print(next((name for name, addrs in psutil.net_if_addrs().items()
            if any(a.address == os.getenv("HOST_IP") for a in addrs)), ""))')
        HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-$(awk '$2=="00000000" {print $1; exit}' /proc/net/route)}
    fi
    export HCCL_SOCKET_IFNAME
    export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}
    export TP_SOCKET_IFNAME=${TP_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}
    export HCCL_CONNECT_TIMEOUT=1200 RAY_DEDUP_LOGS=0
    export ASCEND_COREDUMP_SIGNAL=none
}

# Pass only selected variables to the Ray driver and its remote actors.
build_910c_runtime_env() {
    local common_env=(
        MASTER_ADDR_IP ASCEND_COREDUMP_SIGNAL RAY_DEDUP_LOGS TOOLCHAIN_HOME CMAKE_PREFIX_PATH
        ASCEND_TOOLKIT_HOME ASCEND_TOOLKIT_LATEST_HOME ASCEND_RUNTIME_OPTIONS ATB_CXX_ABI
        ATB_OPSRUNNER_KERNEL_CACHE_LOCAL_COUNT ATB_OPSRUNNER_KERNEL_CACHE_GLOABL_COUNT
        ATB_STREAM_SYNC_EVERY_RUNNER_ENABLE ATB_STREAM_SYNC_EVERY_KERNEL_ENABLE
        ATB_STREAM_SYNC_EVERY_OPERATION_ENABLE ATB_COMPARE_TILING_EVERY_KERNEL ATB_MATMUL_SHUFFLE_K_ENABLE
        ATB_WORKSPACE_MEM_ALLOC_ALG_TYPE ATB_SHARE_MEMORY_NAME_SUFFIX ASCEND_AICPU_PATH
        ASCEND_CUSTOM_OPP_PATH ASCEND_HOME_PATH ASCEND_OPP_PATH ATB_HOME_PATH CUDA_DEVICE_MAX_CONNECTIONS
        GLOO_SOCKET_IFNAME HCCL_CONNECT_TIMEOUT HCCL_HOST_SOCKET_PORT_RANGE HCCL_NPU_SOCKET_PORT_RANGE
        HCCL_SOCKET_IFNAME HF_HUB_OFFLINE LD_LIBRARY_PATH MEGATRON MEGATRON_BRIDGE_SRC MINDSPEED
        MINDSPEED_BRIDGE_GDN_BACKEND MINDSPEED_BRIDGE_GDN_USE_TORCH_CONV PATH PYTHONPATH PYTHONUNBUFFERED
        PYTORCH_NPU_ALLOC_CONF QWEN38_FUSED_TRAIN_OPP_PATH RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES
        RAY_OVERRIDE_JOB_RUNTIME_ENV RELAX SGLANG_MEMORY_SAVER_CUDA_GRAPH TMS_HOOK_MODE TP_SOCKET_IFNAME
        TRANSFORMERS_OFFLINE
    )
    # Preserve a job override, then a shell override. Otherwise the driver shares a generated key.
    jq -ce --args '
        .env_vars //= {}
        | reduce ($ARGS.positional[] | select($ENV[.] != null)) as $name
            (.; .env_vars[$name] = $ENV[$name])
        | if (.env_vars.SGLANG_ADMIN_API_KEY // "") == "" and ($ENV.SGLANG_ADMIN_API_KEY // "") != ""
          then .env_vars.SGLANG_ADMIN_API_KEY = $ENV.SGLANG_ADMIN_API_KEY else . end
        | .env_vars.MASTER_ADDR //= ($ENV.MASTER_ADDR // $ENV.MASTER_ADDR_IP // $ENV.HOST_IP)
        | .env_vars |= with_entries(select(.value != null))
        | .env_vars.RELAX_PROPAGATE_ENV_VARS = (
            ((.env_vars.RELAX_PROPAGATE_ENV_VARS // "" | split(",")) + (.env_vars | keys))
            | map(select(length > 0)) | unique | join(","))
    ' -- "${common_env[@]}" "$@"
}

# Arguments: mode, default dashboard address, extra environment array name, then training argv.
submit_910c_job() {
    { set +x; } 2>/dev/null
    local mode=$1 default_address=$2
    local -n recipe_env=$3
    shift 3
    local runtime=${RUNTIME_ENV_JSON:-'{}'}
    if [[ ${DRY_RUN:-0} != 1 && $mode == multinode ]]; then
        : "${MASTER_ADDR:?platform head hostname required}"
        : "${POD_NAME:?platform pod name required}"
        : "${HOST_IP:?pod IP required}"
        export WORLD_SIZE=$NNODES
        source "$RELAX/scripts/entrypoint/local-npu-multinode.sh"
        { set +x; } 2>/dev/null
        [[ $POD_NAME == "$MASTER_ADDR" ]] || return 0
        local base_runtime=${RUNTIME_ENV_JSON:-'{}'}
        runtime=$(printf '%s\n' "$base_runtime" "$runtime" | jq -cs '.[0] * .[1]')
    fi

    runtime=$(build_910c_runtime_env "${recipe_env[@]}" <<< "$runtime")
    if [[ ${DRY_RUN:-0} == 1 ]]; then
        jq --args '
            .env_vars |= with_entries(
                if .key == "SGLANG_ADMIN_API_KEY" or (.key | startswith("CLEARML_")) then .value = "***" else . end
            )
            | {runtime_env:., argv:$ARGS.positional}
        ' -- python3 -m relax.entrypoints.train "$@" <<< "$runtime"
        return 0
    fi

    local log_dir=${LOG_DIR:-$SAVE_DIR/logs}
    mkdir -p "$log_dir"
    local ray_args=(--address "${RAY_DASHBOARD_ADDRESS:-$default_address}" --runtime-env-json "$runtime")
    if [[ ${RAY_NO_WAIT:-0} == 1 ]]; then ray_args+=(--no-wait); fi
    ray job submit "${ray_args[@]}" -- python3 -m relax.entrypoints.train "$@" \
        2>&1 | tee "$log_dir/$EXP_NAME-$(date +%Y%m%d-%H%M%S).log"
}
