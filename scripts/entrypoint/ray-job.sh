#!/bin/bash

# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Entrypoint / source helper for Ray Job tasks.
# The Ray cluster is already running. This script MUST NOT kill ray or stop the
# cluster. It only cleans up residual python/sglang processes and then sets up
# the environment for running training against an existing Ray cluster.
#
# Two usage modes:
#   1) Entry-point mode — first argument is a .sh script path:
#        bash scripts/entrypoint/ray-job.sh <run-script> [extra-args...]
#      Sets up env, cleans residual processes, then execs the run script.
#
#      Example:
#        bash scripts/entrypoint/ray-job.sh scripts/training/text/run-qwen35-9B-8xgpu-async.sh
#        bash scripts/entrypoint/ray-job.sh scripts/training/text/run-qwen35-9B-8xgpu-async.sh --lr 5e-7
#
#   2) Source mode — no .sh script arg (like local.sh):
#        source scripts/entrypoint/ray-job.sh
#      Sets up env only, so the caller can continue execution.
#
# Environment variables (optional):
#   MEGATRON      - Path to Megatron-LM (default: /root/Megatron-LM/)
#   RELAX         - Path to Relax project (default: ../../)
#   RELAX_KERNEL_CACHE_DIR - Shared directory for portable Inductor/Triton cache deltas.
#   RELAX_KERNEL_CACHE_KEY - Optional graph/topology profile key. Defaults to a hash of the run script and overrides.

# Guard: skip if already sourced by another entrypoint
if [ -n "${RELAX_ENTRYPOINT_MODE:-}" ]; then
    return 0 2>/dev/null || exit 0
fi

# ── mode detection ──────────────────────────────────────────────────────────
# Entry-point mode: directly executed AND first arg is an existing .sh file.
# Otherwise act as a sourced setup script.
_RAY_JOB_RUN_SCRIPT="${_RAY_JOB_RUN_SCRIPT:-}"
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    _RAY_JOB_FIRST_ARG="${1:-}"
    if [ -n "$_RAY_JOB_FIRST_ARG" ] && [ -f "$_RAY_JOB_FIRST_ARG" ] && [[ "$_RAY_JOB_FIRST_ARG" == *.sh ]]; then
        _RAY_JOB_RUN_SCRIPT="$_RAY_JOB_FIRST_ARG"
        shift
    else
        echo "Usage: $0 <run-script.sh> [extra-args...]" >&2
        exit 1
    fi
fi

set -eo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
# shellcheck source=./kernel-cache.sh
source "${DIR}/kernel-cache.sh"

# ── clean up residual Relax/SGLang WORKER processes (NOT ray daemons) ────────
# IMPORTANT: Do NOT pkill ray or run ray stop — the cluster is managed externally.
# kill_for_ray.sh was rewritten to a WHITELIST (positive-match) that only kills
# MegatronTrainRayActor / relax.entrypoints.train / sglang workers, with a hard guard
# against ray start/raylet/gcs_server/dashboard/log_monitor/etc. The old blacklist version
# SIGKILLed `/usr/bin/python3 ... ray start --head` on the head node → GCS reset → jobs
# vanished + SSH/dashboard flapped (see project memory "ray-job.sh kills head"). The new
# script is structurally incapable of hitting a ray daemon, so it is safe to run clusterwide.
# Ray's State and Jobs clients prefer this environment variable over --address.
if [[ -n "${RAY_JOBS_ADDRESS:-}" ]]; then
    export RAY_API_SERVER_ADDRESS="$RAY_JOBS_ADDRESS"
fi
# Fresh/dedicated clusters can preserve all existing jobs and placements.
if [[ "${RELAX_SKIP_CLUSTER_CLEANUP:-0}" != 1 ]]; then
if [[ -n "${RAY_JOBS_ADDRESS:-}" ]]; then
    # The cleanup helpers connect via Ray Core; Jobs and Serve use the dashboard.
    if ! _cleanup_dashboard=$(timeout 30 python - <<'PYRAY'
import os
from urllib.parse import urlsplit

import ray
from ray.dashboard.utils import get_address_for_submission_client
from ray.util.state import get_node

if os.environ.get("RAY_ADDRESS") == "local":
    raise SystemExit("RAY_ADDRESS=local creates a new cluster")
dashboard = get_address_for_submission_client(None)
url = urlsplit(dashboard)
if url.scheme not in ("http", "https") or not url.hostname:
    raise SystemExit("Ray Serve cleanup requires an HTTP(S) dashboard URL")
os.environ["RAY_API_SERVER_ADDRESS"] = dashboard
ray.init(address="auto", log_to_driver=False)
node = get_node(ray.get_runtime_context().get_node_id(), timeout=10)
if node is None or node.state != "ALIVE":
    raise SystemExit("The Jobs endpoint does not report the connected Ray Core node as alive")
print(dashboard)
PYRAY
    ); then
        echo "Cleanup aborted: could not verify that Ray Core and RAY_JOBS_ADDRESS target the same cluster." >&2
        exit 1
    fi
    export RAY_API_SERVER_ADDRESS="$_cleanup_dashboard"
    export RAY_JOBS_ADDRESS="$_cleanup_dashboard"
    export RAY_DASHBOARD_ADDRESS="$_cleanup_dashboard"
fi
echo "=== Cleaning up residual Relax/SGLang worker processes ==="
python ${DIR}/../tools/run_on_each_ray_node.py ${DIR}/../tools/kill_for_ray.sh || echo "failed"

# ── reserve sglang port range from kernel ephemeral pool ────────────────────
# Keep NCCL/Gloo ephemeral bootstrap ports from overlapping SGLang's ports.
echo "=== Reserving sglang port ranges on all GPU nodes ==="
# Reserved ranges:
#   15000-20000 — SGLang scheduler and bootstrap ports.
#   30000-32768 — fallback range for SGLang port_base adjustments.
#   41955 — monitoring scrape target; exclude from NCCL/Gloo ephemeral allocation.
#   65001-65500 — exclude the upper ephemeral range to avoid bootstrap conflicts
#                 on nodes whose ip_local_port_range extends above 65000.
python ${DIR}/../tools/run_on_each_ray_node.py --timeout 30 "sysctl -w net.ipv4.ip_local_reserved_ports=15000-20000,30000-32768,41955,65001-65500" || echo "reserve_ports failed (non-fatal)"

# Two run scenarios, distinguished by whether we are inside a ray job driver:
#   A) Entry-point mode — `bash ray-job.sh <run-script>`: this script runs in the
#      launcher shell BEFORE our own `ray job submit`, so every RUNNING relax job
#      in the list is a stale prior job — none is us. Safe to stop them all.
#   B) Driver mode — `ray job submit -- bash ray-job.sh ...`: this script runs
#      inside our own driver, so we MUST exclude our own submission_id or we
#      suicide. Resolve it with two strategies:
#        1) RAY_JOB_SUBMISSION_ID env var — set by Ray ≥ 2.6 via `ray job submit`.
#        2) Fallback: Ray's job_supervisor redirects driver stdout/stderr to
#           /tmp/ray/session_latest/logs/job-driver-<sub_id>.log, so readlink
#           fd 1/2 recovers <sub_id>.
SELF_SUB_ID="${RAY_JOB_SUBMISSION_ID:-}"
if [ -z "$SELF_SUB_ID" ]; then
    for _fd in 1 2; do
        _path=$(readlink -f "/proc/self/fd/${_fd}" 2>/dev/null || true)
        if [[ "$_path" =~ /job-driver-(.+)\.(log|out|err)$ ]]; then
            SELF_SUB_ID="${BASH_REMATCH[1]}"
            break
        fi
    done
fi
echo "=== Own ray submission_id: ${SELF_SUB_ID:-<none — pre-submit entry-point mode>} ==="
# Collect submission_ids of RUNNING relax training jobs (skip placeholder jobs).
# `ray job list` emits one JobDetails(...) per line; jq is unavailable for this
# Python-repr output, so match on the same line: status RUNNING + entrypoint
# contains `relax.entrypoints.train`, then extract submission_id.
_OLD_RELAX_JOBS=$(ray job list 2>/dev/null \
    | grep RUNNING \
    | grep -F 'relax.entrypoints.train' \
    | grep -oP "submission_id='\\K[^']+" || true)
if [ -n "$SELF_SUB_ID" ]; then
    # Driver mode: never stop ourselves.
    _OLD_RELAX_JOBS=$(printf '%s\n' "$_OLD_RELAX_JOBS" | grep -vFx "$SELF_SUB_ID" || true)
fi
if [ -z "$_OLD_RELAX_JOBS" ]; then
    echo "=== No stale relax training jobs to stop ==="
else
    echo "=== Stopping stale relax training jobs ==="
    printf '%s\n' "$_OLD_RELAX_JOBS" | xargs --no-run-if-empty -n1 ray job stop || true
fi
ray serve shutdown -y

# ── remove orphan placement groups ──────────────────────────────────────────
# `ray job stop` / `ray serve shutdown` do NOT delete placement groups. When a
# prior driver dies abnormally (e.g. SIGKILL leaving a zombie), its PGs stay in
# CREATED state forever — GCS still thinks the owner is alive — and keep the GPUs
# reserved, so the next training's PG request hangs in Pending Demands and this
# script's process/job cleanup above cannot free it. At this point (before our
# own `ray job submit`) every CREATED PG is necessarily stale, so remove them.
echo "=== Removing orphan placement groups ==="
python - <<'PY' || echo "orphan PG cleanup failed (non-fatal)"
import ray
from ray.util.placement_group import remove_placement_group, placement_group_table, PlacementGroup

ray.init(address="auto", log_to_driver=False)
try:
    removed = 0
    for pg_id, info in placement_group_table().items():
        if info.get("state") == "CREATED":
            try:
                remove_placement_group(PlacementGroup(ray._raylet.PlacementGroupID(bytes.fromhex(pg_id))))
                removed += 1
            except Exception as exc:  # noqa: BLE001 - best-effort cleanup
                print(f"  failed to remove PG {pg_id}: {exc!r}")
    print(f"  removed {removed} orphan placement group(s)")
finally:
    ray.shutdown()
PY

else
    echo "=== Skipping cluster cleanup (RELAX_SKIP_CLUSTER_CLEANUP=1) ==="
fi

if [ -n "$_RAY_JOB_RUN_SCRIPT" ]; then
    set -x
fi

# ── environment setup ───────────────────────────────────────────────────────
# Prefer a stable node with schedulable CPUs (head first), then a schedulable
# head or GPU worker. A CPU head keeps the Manager outside GPU placement-group
# reservations. Fall back to a zero-CPU head when no such node exists.
# NOTE: assignment is split from `export` on purpose — `export VAR=$(...)`
# always returns 0 (export's own exit code), which would mask failures of
# the command substitution and defeat `set -eo pipefail` set above.
# Filter before Ray applies its default 100-row limit so churn cannot hide the Jobs head.
MASTER_ADDR=$(ray list nodes --filter 'state=ALIVE' --filter 'is_head_node=true' --format json | jq -r '.[0].node_ip')
if [ -z "$MASTER_ADDR" ] || [ "$MASTER_ADDR" = "null" ]; then
    echo "ERROR: failed to resolve Ray head address." >&2
    exit 1
fi
_RAY_JOB_ROUTER_ADDR=$(ray list nodes --filter 'state=ALIVE' --limit 10000 --format json | jq -r \
  --arg stable "${RELAX_INITIAL_NODE_GROUP:-stable}_cpu" \
  --arg elastic "${RELAX_ELASTIC_NODE_GROUP:-elastic}_cpu" '
  (map(select((.resources_total[$stable] // 0) > 0)) |
    sort_by([(.resources_total.CPU // 0) == 0, (.is_head_node | not), (.resources_total.GPU // 0) == 0, -(.resources_total.GPU // 0), -(.resources_total.CPU // 0), .node_ip])) as $stable_nodes |
  (map(select((.resources_total.CPU // 0) > 0 and (.is_head_node or (.resources_total.GPU // 0) > 0))) |
    sort_by([(.is_head_node | not), (.resources_total[$elastic] // 0) > 0, -(.resources_total.GPU // 0), -(.resources_total.CPU // 0), .node_ip])) as $schedulable_nodes |
  (
    if ($stable_nodes | length) > 0 then $stable_nodes
    elif ($schedulable_nodes | length) > 0 then $schedulable_nodes
    else map(select(.is_head_node))
    end
  ) |
  .[0].node_ip
')
if [ -z "$_RAY_JOB_ROUTER_ADDR" ] || [ "$_RAY_JOB_ROUTER_ADDR" = "null" ]; then
    echo "ERROR: failed to resolve MASTER_ADDR (no ALIVE stable, GPU, or Ray head node)." >&2
    exit 1
fi
export MASTER_ADDR

export PYTHONUNBUFFERED=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export MEGATRON=${MEGATRON:-/root/Megatron-LM/}
export RELAX=${RELAX:-${DIR}/../../}
export PYTHONPATH=${RELAX}:$MEGATRON:$RELAX:${PYTHONPATH:-}
export MODEL_CONFIG_DIR="${DIR}/../models"

# ── NVLink detection ────────────────────────────────────────────────────────
if nvidia-smi -L 2>/dev/null | grep -q GPU; then
    NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l || true)
else
    NVLINK_COUNT=0
fi
if [ "$NVLINK_COUNT" -gt 0 ]; then
    export HAS_NVLINK=1
else
    export HAS_NVLINK=0
fi
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

# ── entrypoint mode & runtime env ──────────────────────────────────────────
export RELAX_ENTRYPOINT_MODE="ray-job"
RAY_DEBUG=${RAY_DEBUG:-"0"}
RAY_DEBUG_POST_MORTEM=${RAY_DEBUG_POST_MORTEM:-"0"}

# Runtime env for ray-job mode (env inherited from Ray cluster)
NVSHMEM_LIB_PATH="${NVSHMEM_LIB_PATH:-/usr/local/lib/python3.12/dist-packages/nvidia/nvshmem/lib}"
# torch lib path is required for fake_int4_quant_cuda.so to find libc10.so / libtorch.so
TORCH_LIB_PATH="${TORCH_LIB_PATH:-/usr/local/lib/python3.12/dist-packages/torch/lib}"
CURRENT_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}${NVSHMEM_LIB_PATH}:${TORCH_LIB_PATH}"

# When sourced, $0 still names the recipe, even through local.sh. Use it for
# the cache only, since the caller may already have consumed positional arguments.
relax_kernel_cache_configure "${_RAY_JOB_RUN_SCRIPT:-${RELAX_RUN_SCRIPT_PATH:-$0}}" "$@"
relax_kernel_cache_start_agents cluster

# Cap OMP/MKL/OpenBLAS threads (default 24) to avoid CPU oversubscription when colocating multiple Ray actors per node.
# Let the driver finish its 60-second shutdown before Ray force-kills the job.
export RUNTIME_ENV_JSON="{
\"worker_process_setup_hook\": \"relax.utils.logging_utils.install_asyncio_noise_filter\",
\"env_vars\": {
   \"PATH\": \"${PATH}\",
   \"PYTHONUNBUFFERED\": \"1\",
   \"PYTHONPATH\": \"${PYTHONPATH}\",
   \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
   \"RAY_OVERRIDE_JOB_RUNTIME_ENV\": \"1\",
   \"RAY_JOB_STOP_WAIT_TIME_S\": \"${RAY_JOB_STOP_WAIT_TIME_S:-65}\",
   \"OMP_NUM_THREADS\": \"${OMP_NUM_THREADS:-24}\",
   \"MKL_NUM_THREADS\": \"${MKL_NUM_THREADS:-24}\",
   \"OPENBLAS_NUM_THREADS\": \"${OPENBLAS_NUM_THREADS:-24}\",
   \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
   \"MASTER_ADDR\": \"${_RAY_JOB_ROUTER_ADDR}\",
   \"RAY_DEBUG\": \"${RAY_DEBUG}\",
   \"RAY_DEBUG_POST_MORTEM\": \"${RAY_DEBUG_POST_MORTEM}\",
   \"SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK\": \"${SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-32}\",
   \"NVSHMEM_DISABLE_NCCL\": \"${NVSHMEM_DISABLE_NCCL:-1}\",
   \"SGLANG_HEALTH_CHECK_TIMEOUT\": \"${SGLANG_HEALTH_CHECK_TIMEOUT:-180}\",
   \"INDEXER_ROPE_NEOX_STYLE\": \"${INDEXER_ROPE_NEOX_STYLE:-0}\",
   \"NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME\": \"${NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME:-${NCCL_SOCKET_IFNAME}}\",
   \"NVTE_USE_CUTLASS_GROUPED_GEMM\": \"${NVTE_USE_CUTLASS_GROUPED_GEMM:-0}\",
   \"NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK\": \"${NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK:-1}\",
   \"LD_LIBRARY_PATH\": \"${CURRENT_LD_LIBRARY_PATH}\"
}
}"

relax_kernel_cache_inject_runtime_env

# Pass only explicit job settings to the Ray driver. Leave defaults to Relax.
_ray_job_env=()
for _ray_job_key in RELAX_INITIAL_NODE_GROUP RELAX_ELASTIC_NODE_GROUP RELAX_PROCESSOR_POOL_SIZE WDM_MEDIA_BUNDLE_ROOTS; do
    if [[ ${!_ray_job_key+x} ]]; then
        export "$_ray_job_key"
        _ray_job_env+=("$_ray_job_key")
    fi
done
if (( ${#_ray_job_env[@]} )); then
    RUNTIME_ENV_JSON="$(python3 - "${_ray_job_env[@]}" <<'PY'
import json
import os
import sys

runtime_env = json.loads(os.environ["RUNTIME_ENV_JSON"])
runtime_env["env_vars"].update({name: os.environ[name] for name in sys.argv[1:]})
print(json.dumps(runtime_env))
PY
)"
fi
unset _ray_job_key _ray_job_env

# Enforce terminal success for every local Ray submission from the launcher.
source "${DIR}/ray-status.sh"

echo "=== Ray-job environment ready ==="

# ── delegate to run script (entry-point mode only) ─────────────────────────
if [ -n "$_RAY_JOB_RUN_SCRIPT" ]; then
    echo "=== Launching training script: $_RAY_JOB_RUN_SCRIPT ==="
    exec bash "$_RAY_JOB_RUN_SCRIPT" "$@"
fi
