#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Qwen3.8-Flash-Next Harbor RL: 64 actor + 128 rollout GPUs (192 total), 8P8D, fully async, SC + Muon.
# From the repository root, after preparing Harbor runtimes on all workers:
#   MODEL_DIR=<model-root> DATA_DIR=<harbor-materialized> SAVE_DIR=<checkpoint-root> \
#   HARBOR_PYTHON=<worker-python> HARBOR_SIF_CACHE_ROOT=<worker-local-cache> \
#   RAY_DASHBOARD_ADDRESS=http://<head>:8265 RELAX_SKIP_CLUSTER_CLEANUP=1 \
#     bash scripts/entrypoint/ray-job.sh \
#       examples/claude_code_harbor/scripts/run-qwen38-flash-next-192xgpu-8p8d-async-muon-sc.sh
#
# The selected trial determines prompt groups, Sessions per group and update size.
# L3 is disabled by default. Enable it explicitly with ENABLE_MOONCAKE_L3=1
# and MOONCAKE_L3_CONFIG=/path/to/mooncake-store.json.
# Context length comes from the existing Harbor config.yaml (131072 tokens).
# Runs 200 updates by default; checkpoints use a stable EXP_NAME.
# TRIAL_CONFIG selects a required trial YAML (default trial_104.yaml).

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
EXAMPLE_DIR="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"
RELAX_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." &>/dev/null && pwd)"
export RELAX="${RELAX_ROOT}"
export RELAX_SKIP_CLUSTER_CLEANUP=1
# Read every run's recipe values from the required trial YAML.
TRIAL_CONFIG="${TRIAL_CONFIG:-${SCRIPT_DIR}/trial_104.yaml}"
RECIPE_ENV="$(python3 - "${TRIAL_CONFIG}" <<'PY'
import math
from pathlib import Path
import re
import shlex
import sys

import yaml

path = Path(sys.argv[1]).expanduser().resolve()
config = yaml.safe_load(path.read_text())
if not isinstance(config, dict) or set(config) != {"env"} or not isinstance(config["env"], dict):
    raise SystemExit("Trial YAML must contain only an env mapping")
required = set("""
SGLANG_CONFIG NUM_DATA_STORAGE_UNITS N_SAMPLES ROLLOUT_BATCH_SIZE
AGENTIC_RUNTIME_GROUPS AGENTIC_PREPARE_GROUPS HARBOR_SESSION_CAPACITY_PER_NODE
NUM_ROLLOUT SAVE_INTERVAL MAX_ACTOR_CKPT_TO_KEEP MAX_OUTPUT_TOKENS
ENABLE_MOONCAKE_L3
""".split())
raw = config["env"]
optional_integers = {"AGENTIC_SESSION_SHARD_COUNT"}
missing, unknown = required - raw.keys(), raw.keys() - required - optional_integers - {"MOONCAKE_L3_CONFIG"}
if missing or unknown:
    raise SystemExit(f"Trial YAML keys: missing={sorted(missing)}, unsupported={sorted(unknown)}")
values = {}
for key, value in raw.items():
    if isinstance(value, bool):
        value = str(int(value))
    elif isinstance(value, (str, int, float)) and not (
        isinstance(value, float) and not math.isfinite(value)
    ):
        value = str(value)
    else:
        raise SystemExit(f"Trial YAML env.{key} must be a finite scalar")
    values[key] = value
for key in (required | optional_integers) - {"SGLANG_CONFIG"}:
    if key not in values:
        continue
    value = values[key]
    if re.fullmatch(r"[0-9]+", value) is None or int(value) > 2147483647:
        raise SystemExit(f"{key} must be a nonnegative integer <= 2147483647")
    number = int(value)
    if key == "ENABLE_MOONCAKE_L3" and number not in (0, 1):
        raise SystemExit("ENABLE_MOONCAKE_L3 must be 0 or 1")
    if number == 0 and key not in {"HARBOR_SESSION_CAPACITY_PER_NODE", "SAVE_INTERVAL", "ENABLE_MOONCAKE_L3"}:
        raise SystemExit(f"{key} must be positive")
    values[key] = str(number)
if values["ENABLE_MOONCAKE_L3"] == "1" and not values.get("MOONCAKE_L3_CONFIG"):
    raise SystemExit("Set MOONCAKE_L3_CONFIG in the trial YAML when enabling L3")
for key in ("SGLANG_CONFIG", "MOONCAKE_L3_CONFIG"):
    if key in values:
        if not values[key]:
            raise SystemExit(f"{key} must not be empty")
        values[key] = str((path.parent / values[key]).expanduser().resolve())
models = yaml.safe_load(Path(values["SGLANG_CONFIG"]).read_text())["sglang"]
if len(models) != 1 or models[0]["num_gpus_per_engine"] != 8:
    raise SystemExit("SGLANG_CONFIG requires one TP8 model")
groups = models[0]["engine_groups"]
by_role = {group["worker_type"]: group for group in groups}
if len(groups) != 2 or set(by_role) != {"prefill", "decode"}:
    raise SystemExit("SGLANG_CONFIG requires exactly one Prefill and one Decode group")
counts = [by_role[role]["num_gpus"] for role in ("prefill", "decode")]
if any(type(n) is not int or n <= 0 or n % 8 for n in counts):
    raise SystemExit("Static P/D GPU counts must be positive multiples of 8")
prefill, decode = (n // 8 for n in counts)
rollout = sum(counts)
values.update(
    PREFILL_ENGINE_COUNT=str(prefill), DECODE_ENGINE_COUNT=str(decode),
    ROLLOUT_NUM_GPUS=str(rollout), TOTAL_NUM_GPUS=str(64 + rollout),
    AGENTIC_CONCURRENCY=str(int(values["AGENTIC_RUNTIME_GROUPS"]) + int(values["AGENTIC_PREPARE_GROUPS"])),
)
for key, value in values.items():
    print(f"export {key}={shlex.quote(value)}")
PY
)"
# Optional recipe values must also come only from YAML, never inherited shell state.
unset AGENTIC_SESSION_SHARD_COUNT
eval "${RECIPE_ENV}"

export RAY_NO_WAIT="${RAY_NO_WAIT-}"

: "${MODEL_DIR:?Set MODEL_DIR to the directory containing Qwen3.8-Flash-Next}"
: "${DATA_DIR:?Set DATA_DIR to the materialized Harbor dataset directory}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
: "${HARBOR_PYTHON:?Set HARBOR_PYTHON to the prepared Python path on every worker}"
: "${HARBOR_SIF_CACHE_ROOT:?Set HARBOR_SIF_CACHE_ROOT to the prepared worker-local cache}"
: "${RAY_DASHBOARD_ADDRESS:?Set RAY_DASHBOARD_ADDRESS to the existing Ray Jobs HTTP address}"

# Prefer the prepared worker-local Muon source; otherwise use the installed package.
if [[ -d "${HARBOR_SIF_CACHE_ROOT}/muon" ]]; then
    export PYTHONPATH="${HARBOR_SIF_CACHE_ROOT}/muon${PYTHONPATH:+:${PYTHONPATH}}"
fi

if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    source "${RELAX_ROOT}/scripts/entrypoint/ray-job.sh"
fi
set +x

PROJECT_NAME="Relax/agentic/claude-code-harbor"
EXP_NAME="${EXP_NAME:-qwen38-flash-next-cc-harness-harbor-${TOTAL_NUM_GPUS}xgpu-${PREFILL_ENGINE_COUNT}p${DECODE_ENGINE_COUNT}d-async-muon-sc}"
# Logical Groups may queue above this node-local physical execution limit.
[[ "${HARBOR_SESSION_CAPACITY_PER_NODE}" =~ ^(0|[1-9][0-9]*)$ ]] || {
    echo "HARBOR_SESSION_CAPACITY_PER_NODE must be a nonnegative integer" >&2; exit 1;
}
MAX_CONTEXT_TOKENS="$(python3 - "${EXAMPLE_DIR}/config.yaml" <<'PY'
import sys
from pathlib import Path

import yaml

print(int(yaml.safe_load(Path(sys.argv[1]).read_text())["claude_code"]["max_context_tokens"]))
PY
)"
(( NUM_ROLLOUT > 0 && N_SAMPLES >= 2 && ROLLOUT_BATCH_SIZE > 0 ))
(( AGENTIC_CONCURRENCY > 0 ))
(( AGENTIC_RUNTIME_GROUPS > 0 && AGENTIC_PREPARE_GROUPS > 0 ))
(( AGENTIC_CONCURRENCY >= AGENTIC_RUNTIME_GROUPS + AGENTIC_PREPARE_GROUPS ))
(( MAX_CONTEXT_TOKENS > MAX_OUTPUT_TOKENS && MAX_OUTPUT_TOKENS > 0 ))
now="$(date +%Y%m%d-%H%M%S)"
SUBMISSION_ID="${RELAX_SUBMISSION_ID:-${EXP_NAME}-${now}-${BASHPID}}"
BASE_SGLANG_CONFIG="${SGLANG_CONFIG}"
if [[ "${ENABLE_MOONCAKE_L3}" == "1" ]]; then
    : "${MOONCAKE_L3_CONFIG:?Set MOONCAKE_L3_CONFIG when enabling L3}"
    L3_RUN_DIR="${EXAMPLE_DIR}/tmp/mooncake-l3/${SUBMISSION_ID}"
    export RELAX_HICACHE_ADMIN_KEY_FILE="${L3_RUN_DIR}/admin.key"
    SGLANG_CONFIG="${L3_RUN_DIR}/pd.yaml"
    PYTHONPATH="${RELAX_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" python3 -m examples.claude_code_harbor.scripts.mooncake_l3 \
        --base-config "${BASE_SGLANG_CONFIG}" \
        --storage-config "${MOONCAKE_L3_CONFIG}" \
        --namespace "${SUBMISSION_ID}" \
        --output "${SGLANG_CONFIG}" \
        --admin-key-file "${RELAX_HICACHE_ADMIN_KEY_FILE}"
else
    unset MOONCAKE_L3_CONFIG RELAX_HICACHE_ADMIN_KEY_FILE
fi
AGENT_REQUIRE_RESOURCE_RELEASE=0
printf -v AGENT_COMMAND '%q -m examples.claude_code_harbor.agent' "${HARBOR_PYTHON}"
if [[ "${HARBOR_SESSION_CAPACITY_PER_NODE}" != 0 ]]; then
    AGENT_REQUIRE_RESOURCE_RELEASE=1
    printf -v AGENT_COMMAND '%q -m examples.claude_code_harbor.session_command' "${HARBOR_PYTHON}"
fi

# Checkpoint PLE by HC stream while keeping its projection, norm, and convolution
# weights trainable. The ngram table remains frozen for CPU offload.
export RELAX_QWEN38_PLE_STREAMED=1
# Project only response rows and checkpoint bounded SC vocabulary blocks.
export RELAX_SCORE_CENTERING_RESPONSE_ONLY_LM_HEAD=1
export QWEN38_PLE_CPU_OFFLOAD=1
export MCORE_QSA_SPARSE_BACKEND=flex
export RELAX_QWEN38_QSA_FUSED_ATTENTION=triton_v2
source "${RELAX_ROOT}/scripts/models/qwen38-flash-next.sh"

export NVTE_FLASH_ATTN_V2=1
export NVTE_FLASH_ATTN_V3=0
export NVTE_FLASH_ATTN_V4=0
export EP_DISABLE_GIN=1
export NVSHMEM_DISABLE_NCCL=1
export NCCL_P2P_PXN_LEVEL=0
export NCCL_NVLS_ENABLE=0
export SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0
export SGLANG_RETURN_ORIGINAL_LOGPROB=0
export SGLANG_TIMEOUT_KEEP_ALIVE=60
# KV completion can include waiting for prefill after decode metadata is sent.
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT="${SGLANG_DISAGGREGATION_WAITING_TIMEOUT:-600}"
export SGLANG_QSA_DETERMINISTIC_TOPK="${SGLANG_QSA_DETERMINISTIC_TOPK:-1}"
# Numerical alignment measured on the current Qwen3.8 runtime.
export RELAX_QWEN38_GDN_BF16_EXP="${RELAX_QWEN38_GDN_BF16_EXP:-1}"
export RELAX_QWEN38_FP32_ROUTER="${RELAX_QWEN38_FP32_ROUTER:-1}"
export RELAX_SG_ATTN_TP_FP32_REDUCE="${RELAX_SG_ATTN_TP_FP32_REDUCE:-0}"
export RELAX_GDN_PREFILL_FP32_PRODUCT="${RELAX_GDN_PREFILL_FP32_PRODUCT:-1}"
export RELAX_GDN_DECODE_FP32_PRODUCT="${RELAX_GDN_DECODE_FP32_PRODUCT:-1}"
export RELAX_GDN_NORM_BF16_ROUND="${RELAX_GDN_NORM_BF16_ROUND:-1}"
export RELAX_GDN_STABLE_SOFTPLUS="${RELAX_GDN_STABLE_SOFTPLUS:-1}"
export RELAX_GDN_PREFILL_BETA_BF16="${RELAX_GDN_PREFILL_BETA_BF16:-1}"
export RELAX_GDN_PREFILL_FULLCORE="${RELAX_GDN_PREFILL_FULLCORE:-1}"
export RELAX_HC_MCORE_PRECISION="${RELAX_HC_MCORE_PRECISION:-1}"
export RELAX_HC_MCORE_PRECISION_SCOPE="${RELAX_HC_MCORE_PRECISION_SCOPE:-both}"
export RELAX_QWEN38_PLE_MCORE_GATE="${RELAX_QWEN38_PLE_MCORE_GATE:-1}"
export RELAX_QWEN38_HC_FIXED_DOWN="${RELAX_QWEN38_HC_FIXED_DOWN:-1}"
export RELAX_MOE_MCORE_WEIGHTED_ACTIVATION="${RELAX_MOE_MCORE_WEIGHTED_ACTIVATION:-1}"
# Keep the former, differently rounded experimental paths disabled.
export RELAX_GDN_MATCH_TRAINING_CONV=0
export RELAX_HC_MATCH_TRAINING=0
export RELAX_MOE_MATCH_TRAINING_ROUTED_EXPERT=0
export RELAX_MOE_MATCH_TRAINING_SHARED_EXPERT=0
# R3 encoded route bodies share one global budget for the run.
export RELAX_REPLAY_CAPACITY_MB=524288
unset MC_FORCE_TCP
RUNTIME_ENV_JSON="$(python3 - <<'PY'
import json
import os

runtime = json.loads(os.environ["RUNTIME_ENV_JSON"])
env = runtime.setdefault("env_vars", {})
env.pop("MC_FORCE_TCP", None)
env.pop("RELAX_HICACHE_ADMIN_KEY_FILE", None)
if not os.environ.get("MOONCAKE_L3_CONFIG"):
    env.pop("MOONCAKE_L3_CONFIG", None)
env.update(
    # Disable Ray task-state telemetry only for this experiment's new processes.
    RAY_task_events_report_interval_ms="0",
    MOONCAKE_PROTOCOL="rdma",
    PYTORCH_ALLOC_CONF="expandable_segments:False",
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False",
)
for name in (
    "RELAX", "PYTHONPATH", "PATH", "MCORE_QSA_SPARSE_BACKEND",
    "RELAX_SCORE_CENTERING_RESPONSE_ONLY_LM_HEAD",
    "RELAX_REPLAY_CAPACITY_MB",
    "QWEN38_PLE_CPU_OFFLOAD", "NVTE_FLASH_ATTN_V2", "NVTE_FLASH_ATTN_V3",
    "NVTE_FLASH_ATTN_V4", "EP_DISABLE_GIN", "NVSHMEM_DISABLE_NCCL",
    "NCCL_P2P_PXN_LEVEL", "NCCL_NVLS_ENABLE",
    "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM", "SGLANG_RETURN_ORIGINAL_LOGPROB",
    "SGLANG_TIMEOUT_KEEP_ALIVE", "SGLANG_DISAGGREGATION_WAITING_TIMEOUT",
    "SGLANG_QSA_DETERMINISTIC_TOPK",
    "RELAX_SG_ATTN_TP_FP32_REDUCE",
    "RELAX_GDN_PREFILL_FP32_PRODUCT", "RELAX_GDN_NORM_BF16_ROUND",
    "RELAX_GDN_DECODE_FP32_PRODUCT",
    "RELAX_GDN_STABLE_SOFTPLUS", "RELAX_GDN_PREFILL_BETA_BF16",
    "RELAX_GDN_PREFILL_FULLCORE",
    "RELAX_HC_MCORE_PRECISION", "RELAX_HC_MCORE_PRECISION_SCOPE",
    "RELAX_MOE_MCORE_WEIGHTED_ACTIVATION",
    "RELAX_GDN_MATCH_TRAINING_CONV", "RELAX_HC_MATCH_TRAINING",
    "RELAX_MOE_MATCH_TRAINING_ROUTED_EXPERT", "RELAX_MOE_MATCH_TRAINING_SHARED_EXPERT",
):
    env[name] = os.environ[name]
env.update((name, value) for name, value in os.environ.items() if name.startswith("RELAX_QWEN38_"))
if os.environ.get("RELAX_HICACHE_ADMIN_KEY_FILE"):
    env["RELAX_HICACHE_ADMIN_KEY_FILE"] = os.environ["RELAX_HICACHE_ADMIN_KEY_FILE"]
disabled = {"MC_FORCE_TCP"}
if not os.environ.get("MOONCAKE_L3_CONFIG"):
    disabled.update({"MOONCAKE_L3_CONFIG", "RELAX_HICACHE_ADMIN_KEY_FILE"})
forwarded = [name for name in env.get("RELAX_PROPAGATE_ENV_VARS", "").split(",") if name and name not in disabled]
env["RELAX_PROPAGATE_ENV_VARS"] = ",".join(dict.fromkeys([*forwarded, *env]))
print(json.dumps(runtime))
PY
)"

RESOURCE_ARGS=(
    --resource "{\"actor\":[1,64],\"rollout\":[1,${ROLLOUT_NUM_GPUS}],\"advantages\":[1,0]}"
    --actor-num-nodes 8
    --actor-num-gpus-per-node 8
    --fully-async
    --max-staleness 2
    --num-data-storage-units "${NUM_DATA_STORAGE_UNITS}"
    --num-iters-per-train-update 1
    --update-weights-interval 1
    --update-weight-buffer-size 268435456
    --distributed-timeout-minutes 90
)

CKPT_ARGS=(
    --disable-s3-model-download
    --hf-checkpoint "${MODEL_DIR}/Qwen3.8-Flash-Next"
    --megatron-to-hf-mode bridge
    --load "${SAVE_DIR}/${EXP_NAME}"
    --save "${SAVE_DIR}/${EXP_NAME}"
    --save-interval "${SAVE_INTERVAL}"
    --max-actor-ckpt-to-keep "${MAX_ACTOR_CKPT_TO_KEEP}"
)

ROLLOUT_ARGS=(
    --prompt-data "${DATA_DIR}/prompts.jsonl"
    --input-key input
    --metadata-key metadata
    --rollout-shuffle
    --num-rollout "${NUM_ROLLOUT}"
    --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
    --dynamic-sampling-filter-path examples.claude_code_harbor.filters.check_outcome_reward_nonzero_std
    --n-samples-per-prompt "${N_SAMPLES}"
    --global-batch-size "$((ROLLOUT_BATCH_SIZE * N_SAMPLES))"
    --num-steps-per-rollout 1
    --rollout-temperature 1
    --rollout-max-response-len "${MAX_OUTPUT_TOKENS}"
    --rollout-max-context-len "${MAX_CONTEXT_TOKENS}"
    --balance-data
    --skip-eval-before-train
    --use-fault-tolerance
)

AGENTIC_ARGS=(
    --use-agentic-rollout
    --agentic-prelaunch
    --agentic-program-admission
    --agent-command "${AGENT_COMMAND}"
    --agent-cwd "${RELAX_ROOT}"
    --agent-timeout 10800
    --agentic-concurrency "${AGENTIC_CONCURRENCY}"
    --agentic-runtime-groups "${AGENTIC_RUNTIME_GROUPS}"
    --agentic-prepare-groups "${AGENTIC_PREPARE_GROUPS}"
    --agentic-admission-expected-decode-cap 4096
    --agentic-admission-max-wait-s 5
    --agentic-admission-pressure-threshold 0.92
    --agentic-reasoning-parser qwen3-thinking
    --agentic-tool-call-parser qwen3_coder
    --agentic-custom-advantage-path examples.claude_code_harbor.advantage.score_centering_advantage
    --agent-env
    "AGENT_REQUIRE_RESOURCE_RELEASE=${AGENT_REQUIRE_RESOURCE_RELEASE}"
    "MAX_OUTPUT_TOKENS=${MAX_OUTPUT_TOKENS}"
    "HARBOR_TASK_ROOT=${DATA_DIR}"
    "HARBOR_SIF_CACHE_ROOT=${HARBOR_SIF_CACHE_ROOT}"
    "HARBOR_SESSION_CAPACITY_PER_NODE=${HARBOR_SESSION_CAPACITY_PER_NODE}"
    "HARBOR_SESSION_POOL_SCOPE=${SUBMISSION_ID}"
)
if [[ -n "${AGENTIC_SESSION_SHARD_COUNT:-}" ]]; then
    AGENTIC_ARGS+=(--agentic-session-shard-count "${AGENTIC_SESSION_SHARD_COUNT}")
fi

SCORE_CENTERING_ARGS=(
    --advantage-estimator score_centering
    --rollout-top-logprobs-num 128
    --score-centering-is tis
    --score-centering-tis-clip 2
    --use-rollout-logprobs
    --use-rollout-routing-replay
    --get-mismatch-metrics
    --calculate-per-token-loss
    --entropy-coef 0
    --kl-coef 0
    --kl-loss-coef 0
)

OPTIMIZER_ARGS=(
    --optimizer muon
    --lr 1e-6
    --lr-decay-style constant
    --weight-decay 0.1
    --clip-grad 1
    --muon-momentum 0.95
    --muon-nesterov
    --muon-coefficient-type polar_express
    --muon-num-ns-steps 8
    --muon-scale-mode spectral
    --muon-extra-scale-factor 0.2
    --muon-tp-mode blockwise
    --adam-beta1 0.9
    --adam-beta2 0.98
    --use-distributed-optimizer
    --no-use-precision-aware-optimizer
    --no-store-param-remainders
    --chunked-optimizer-state-offload
    --optimizer-state-offload-fraction 1
    --optimizer-state-offload-chunk-size-mb 128
)

FREEZE_ARGS=(
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list
    'self_attention\.indexer\.'
    '(^|\.)per_layer_embedding\.ple_embedding\.ngram_embedding\.weight$'
    --qwen-ple-skip-frozen-sync # Skip frozen CPU PLE after the first full sync; rebuilds get a full sync.
)

PERF_ARGS=(
    --tensor-model-parallel-size 4
    --pipeline-model-parallel-size 8
    # Decoder layers per PP stage: 4,6,6,6,8,8,6,4.
    --pipeline-model-parallel-layout 'Et*4|t*6|t*6|t*6|t*8|t*8|t*6|t*4L'
    --context-parallel-size 2
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --sequence-parallel
    --qkv-format thd
    --moe-token-dispatcher-type flex
    --moe-flex-dispatcher-backend deepep
    --moe-flex-dispatcher-num-sms 24
    --moe-shared-expert-overlap
    --moe-grouped-gemm
    --moe-router-load-balancing-type none
    --moe-aux-loss-coeff 0
    --seq-length "${MAX_CONTEXT_TOKENS}"
    --micro-batch-size 1
    --use-dynamic-batch-size
    --max-tokens-per-gpu "$((MAX_CONTEXT_TOKENS / 2))"
    --log-probs-max-tokens-per-gpu "$((MAX_CONTEXT_TOKENS / 2))"
    --log-probs-chunk-size 512
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --recompute-loss-function
    --empty-unused-memory-level 1
    --train-env-vars '{"PYTORCH_ALLOC_CONF":"expandable_segments:True","PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True"}'
    --bf16
    --accumulate-allreduce-grads-in-fp32
    --attention-backend flash
    --attention-softmax-in-fp32
    --attention-dropout 0
    --hidden-dropout 0
    --no-rope-fusion
)

SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 8
    --sglang-config "${SGLANG_CONFIG}"
    --sglang-served-model-name relax_model
    --sglang-load-format dummy
    --sglang-enable-dp-attention
    --sglang-dp-size 2
    --sglang-ep-size 8
    --sglang-kv-cache-dtype fp8_e4m3
    --sglang-mem-fraction-static 0.78
    --sglang-context-length "${MAX_CONTEXT_TOKENS}"
    --sglang-max-running-requests 128
    --sglang-max-mamba-cache-size 640
    --sglang-server-concurrency 128
    --sglang-disable-prefill-cuda-graph
    --sglang-cuda-graph-max-bs-decode 64
    --sglang-disaggregation-transfer-backend mooncake
    --sglang-radix-eviction-policy priority
    --sglang-router-policy consistent_hashing
    --sglang-router-prefill-policy cache_aware
    --sglang-router-cache-threshold 0.3 \
    --sglang-router-balance-abs-threshold 10 \
    --sglang-router-balance-rel-threshold 1.2 \
    --sglang-router-decode-policy session_least_load
    --sglang-router-health-check-timeout-secs 360
)

TRACKING_ARGS=(
    --use-clearml
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${EXP_NAME}-${now}"
)

[[ -s "${MODEL_DIR}/Qwen3.8-Flash-Next/model.safetensors.index.json" ]]
[[ -s "${DATA_DIR}/prompts.jsonl" && -x "${HARBOR_PYTHON}" ]]
mkdir -p "${SCRIPT_DIR}/log"
cd "${RELAX_ROOT}"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --submission-id="${SUBMISSION_ID}" \
    --address="${RAY_DASHBOARD_ADDRESS}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train \
    "${RESOURCE_ARGS[@]}" \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${ROLLOUT_ARGS[@]}" \
    "${AGENTIC_ARGS[@]}" \
    "${SCORE_CENTERING_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${FREEZE_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${SGLANG_ARGS[@]}" \
    "${TRACKING_ARGS[@]}" \
    "$@" 2>&1 | tee "${SCRIPT_DIR}/log/${EXP_NAME}-${now}.log"
