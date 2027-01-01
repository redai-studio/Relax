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
    export TMS_HOOK_MODE=${TMS_HOOK_MODE:-preload} SGLANG_MEMORY_SAVER_CUDA_GRAPH=${SGLANG_MEMORY_SAVER_CUDA_GRAPH:-false}
    export MINDSPEED_BRIDGE_GDN_USE_TORCH_CONV=${MINDSPEED_BRIDGE_GDN_USE_TORCH_CONV:-1}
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
    export ASCEND_COREDUMP_SIGNAL=${ASCEND_COREDUMP_SIGNAL:-none}
}

_RELAX_910C_COMMON_ENV=(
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

# Pass only selected variables to the Ray driver and its remote actors.
build_910c_runtime_env() {
    # Overlay setup_910c_env/shell values onto the entrypoint base; share generated admin key otherwise.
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
    ' -- "${_RELAX_910C_COMMON_ENV[@]}" "$@"
}

# Shared pure-Python runtime_env merge for standalone 910C scripts (used in both DRY_RUN and live submit).
# Precedence: explicit RUNTIME_ENV_JSON.env_vars > shell environment > recipe defaults.
merge_910c_recipe_runtime_env() {
    local redact=${1:-0}
    shift || true
    python3 - "$redact" "${_RELAX_910C_COMMON_ENV[@]}" HYDRA_FULL_ERROR GDN_ATTN_BACKEND_TRITON CLEARML_OFFLINE_MODE -- "$@" <<'PY'
import json
import os
import sys

SENSITIVE_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "PASSWD", "AUTH")


def is_sensitive_key(name: str) -> bool:
    upper = name.upper()
    if upper == "TOKENIZERS_PARALLELISM":
        return False
    return upper.startswith("CLEARML_API_") or any(marker in upper for marker in SENSITIVE_MARKERS)


redact = sys.argv[1] == "1"
sep_idx = sys.argv.index("--", 2)
common_keys = tuple(sys.argv[2:sep_idx])
extra_defaults = {}
for item in sys.argv[sep_idx + 1 :]:
    key, sep, val = item.partition("=")
    if sep:
        extra_defaults[key] = val

raw_runtime = os.environ.get("RUNTIME_ENV_JSON") or "{}"
runtime = json.loads(raw_runtime)
if not isinstance(runtime, dict):
    raise ValueError("RUNTIME_ENV_JSON must be a JSON object")
env_vars = runtime.setdefault("env_vars", {})
if not isinstance(env_vars, dict):
    raise ValueError("RUNTIME_ENV_JSON.env_vars must be a JSON object")

for key in common_keys:
    if key not in env_vars and key in os.environ:
        env_vars[key] = os.environ[key]

for key, default_val in extra_defaults.items():
    if key not in env_vars:
        env_vars[key] = os.environ.get(key) or default_val

if not env_vars.get("SGLANG_ADMIN_API_KEY") and os.environ.get("SGLANG_ADMIN_API_KEY"):
    env_vars["SGLANG_ADMIN_API_KEY"] = os.environ["SGLANG_ADMIN_API_KEY"]

if "MASTER_ADDR" not in env_vars:
    master = os.environ.get("MASTER_ADDR") or os.environ.get("MASTER_ADDR_IP") or os.environ.get("HOST_IP")
    if master:
        env_vars["MASTER_ADDR"] = master

env_vars = {k: v for k, v in env_vars.items() if v is not None}
existing_prop = [k for k in str(env_vars.get("RELAX_PROPAGATE_ENV_VARS", "")).split(",") if k]
env_vars["RELAX_PROPAGATE_ENV_VARS"] = ",".join(sorted(set(existing_prop) | set(env_vars.keys())))

if redact:
    for key in list(env_vars.keys()):
        if is_sensitive_key(key) and env_vars[key]:
            env_vars[key] = "***"

runtime["env_vars"] = env_vars
print(json.dumps(runtime, ensure_ascii=False))
PY
}

emit_910c_dry_run_json() {
    local runtime_json=$1
    shift
    python3 - "$runtime_json" "$@" <<'PY'
import json
import sys

print(json.dumps({"runtime_env": json.loads(sys.argv[1]), "argv": sys.argv[2:]}, ensure_ascii=False))
PY
}

# Return codes: 0 = shlex.join (Ray >= 2.56), 1 = subprocess.list2cmdline (Ray <= 2.55), 2 = probe failed.
_detect_ray_submit_serializer() {
    local ray_bin=${RELAX_REAL_RAY:-$(command -v ray 2>/dev/null || true)}
    local ray_shebang=""
    if [[ -r $ray_bin ]]; then
        ray_shebang=$(head -n 1 "$ray_bin" | sed -n 's/^#![[:space:]]*//p')
    fi
    local py_cmd=(python3) candidate=""
    if [[ $ray_shebang == "/usr/bin/env "* ]]; then
        # shellcheck disable=SC2206
        local env_tokens=(${ray_shebang#/usr/bin/env })
        for candidate in "${env_tokens[@]}"; do
            [[ $candidate == -* ]] && continue
            if [[ $(basename -- "$candidate") == *python* ]]; then
                py_cmd=("$candidate")
            fi
            break
        done
    elif [[ -n $ray_shebang ]]; then
        candidate=${ray_shebang%% *}
        if [[ -x $candidate && $(basename -- "$candidate") == *python* ]]; then
            py_cmd=("$candidate")
        fi
    fi
    "${py_cmd[@]}" - <<'PY'
import inspect
import sys

try:
    from ray.dashboard.modules.job import cli
    target = getattr(cli.submit, "callback", cli.submit)
    src = inspect.getsource(target)
except Exception as exc:
    print(f"ERROR: failed to inspect ray.dashboard.modules.job.cli.submit: {exc}", file=sys.stderr)
    sys.exit(2)

if "shlex.join" in src:
    sys.exit(0)
if "list2cmdline" in src:
    sys.exit(1)
print("ERROR: unrecognized Ray job submit entrypoint serializer (expected shlex.join or list2cmdline)", file=sys.stderr)
sys.exit(2)
PY
}

_quote_arg_for_ray_list2cmdline() {
    local arg=$1
    # list2cmdline already quotes empty args and args with spaces or tabs.
    if [[ -z $arg || $arg == *$' '* || $arg == *$'\t'* || ! $arg =~ [^A-Za-z0-9_@%+=:,./-] ]]; then
        REPLY=$arg
        return 0
    fi
    # Split on '"' so list2cmdline emits '\"' outside single quotes, which /bin/sh unescapes back to '"'.
    local out="" rest=$arg piece
    while [[ $rest == *\"* ]]; do
        piece=${rest%%\"*}
        if [[ -n $piece ]]; then
            out+="'${piece//\'/\'\\\'\'}'"
        fi
        out+='"'
        rest=${rest#*\"}
    done
    if [[ -n $rest ]]; then
        out+="'${rest//\'/\'\\\'\'}'"
    fi
    REPLY=$out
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
                if (.key | ascii_upcase) != "TOKENIZERS_PARALLELISM"
                   and (.key | ascii_upcase | (startswith("CLEARML_API_") or test("KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL|PASSWD|AUTH")))
                   and ((.value // "") | tostring | length) > 0
                then .value = "***" else . end
            )
            | {runtime_env:., argv:$ARGS.positional}
        ' -- python3 -m relax.entrypoints.train "$@" <<< "$runtime"
        return 0
    fi

    local log_dir=${LOG_DIR:-$SAVE_DIR/logs}
    mkdir -p "$log_dir"
    local ray_args=(--address "${RAY_DASHBOARD_ADDRESS:-$default_address}" --runtime-env-json "$runtime")
    if [[ ${RAY_NO_WAIT:-0} == 1 ]]; then ray_args+=(--no-wait); fi
    # Ray >= 2.56 uses shlex.join(entrypoint) on POSIX; pass argv raw to avoid double quoting.
    # Ray <= 2.55 uses subprocess.list2cmdline(entrypoint), leaving unquoted shell metacharacters exposed.
    local ray_serializer_rc=0
    _detect_ray_submit_serializer || ray_serializer_rc=$?
    local ray_train_args=() arg
    case $ray_serializer_rc in
        0)
            ray_train_args=("$@")
            ;;
        1)
            for arg in "$@"; do
                _quote_arg_for_ray_list2cmdline "$arg"
                ray_train_args+=("$REPLY")
            done
            ;;
        *)
            echo "ERROR: aborting ray job submit because Ray CLI entrypoint serializer could not be determined." >&2
            return 2
            ;;
    esac
    ray job submit "${ray_args[@]}" -- python3 -m relax.entrypoints.train "${ray_train_args[@]}" \
        2>&1 | tee "$log_dir/$EXP_NAME-$(date +%Y%m%d-%H%M%S).log"
}
