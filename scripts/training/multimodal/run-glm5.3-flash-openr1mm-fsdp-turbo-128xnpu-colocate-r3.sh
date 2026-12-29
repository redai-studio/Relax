#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Full 45-layer GLM-5.3-Flash multimodal OpenR1MM Colocate GRPO with R3 on 8x 910C
# (64 physical cards / 128 logical dies), aligned with the 6k R3 OpenR1MM baseline:
#   - Dataset & Eval: OpenR1MM {train,eval}.parquet (non-streaming,
#     rollout-seed 42, seed 1234, holdout eval every 10 steps at temp=0)
#   - Context & Thinking: prompt=2048, response=6144, context=8192,
#     reasoning_effort=low, short <answer> system prompt, strict final-answer RM
#   - R3 & Alignment: --use-rollout-routing-replay, --true-on-policy-mode,
#     --get-mismatch-metrics, max_tokens_per_gpu=12288, Unified Shard P2P (HIXL)
#   - Rollout SGLang: 8x16-Die pure TP16/EP1 (moe_a2a=none), mem_fraction=0.80,
#     max_running_requests=64, server_concurrency=64, Decode ACLGraph bs=1..64
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
export RELAX_ROOT

NNODES="${NNODES:-8}"
NUM_GPUS_PER_NODE="${NUM_GPUS_PER_NODE:-16}"
TOTAL_DEVICES=$((NNODES * NUM_GPUS_PER_NODE))
ROLLOUT_NUM_GPUS_PER_ENGINE="${ROLLOUT_NUM_GPUS_PER_ENGINE:-16}"
SGLANG_EP_SIZE="${SGLANG_EP_SIZE:-1}"
SGLANG_MOE_A2A_BACKEND="${SGLANG_MOE_A2A_BACKEND:-}"
TURBO_CONFIG="${TURBO_CONFIG:-$RELAX_ROOT/configs/turbo_config/glm5_3_flash/128die_rl_openr1mm_r3.yaml}"
FSDPTURBO_ROOT="${FSDPTURBO_ROOT:-/root/FSDPTurbo}"
MEGATRON="${MEGATRON:-/root/Megatron-LM}"
MEGATRON_BRIDGE_SRC="${MEGATRON_BRIDGE_SRC:-/root/Megatron-Bridge/src}"
MINDSPEED="${MINDSPEED:-/root/MindSpeed}"

: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to the GLM-5.3-Flash BF16 HF checkpoint directory}"
: "${SPLIT_DIR:?Set SPLIT_DIR to the OpenR1MM split directory containing train.parquet and eval.parquet}"

NUM_ROLLOUT="${NUM_ROLLOUT:-200}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-64}"
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-8}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-$((ROLLOUT_BATCH_SIZE * SAMPLES_PER_PROMPT))}"
MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-2048}"
MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-6144}"
MAX_CONTEXT_LEN="${MAX_CONTEXT_LEN:-$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))}"
SGLANG_CONTEXT_LEN="${SGLANG_CONTEXT_LEN:-$MAX_CONTEXT_LEN}"
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-1.0}"
IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-1024}"
LOG_PROBS_CHUNK_SIZE="${LOG_PROBS_CHUNK_SIZE:-1024}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-12288}"
SEED="${SEED:-1234}"
EVAL_INTERVAL="${EVAL_INTERVAL:-10}"
SAVE_INTERVAL="${SAVE_INTERVAL:-100}"
MAX_ACTOR_CKPT_TO_KEEP="${MAX_ACTOR_CKPT_TO_KEEP:-1}"
ROUTING_REPLAY_LOG_STEPS="${ROUTING_REPLAY_LOG_STEPS:-3}"
ROUTING_REPLAY_NUM_LAYERS="${ROUTING_REPLAY_NUM_LAYERS:-45}"
ROUTING_REPLAY_TOPK="${ROUTING_REPLAY_TOPK:-8}"
SHARD_P2P_STAGING_MB="${SHARD_P2P_STAGING_MB:-256}"

SGLANG_LOAD_FORMAT="${SGLANG_LOAD_FORMAT:-dummy}"
SGLANG_MEM_FRACTION_STATIC="${SGLANG_MEM_FRACTION_STATIC:-0.80}"
SGLANG_MAX_RUNNING_REQUESTS="${SGLANG_MAX_RUNNING_REQUESTS:-64}"
SGLANG_SERVER_CONCURRENCY="${SGLANG_SERVER_CONCURRENCY:-64}"
SGLANG_CHUNKED_PREFILL_SIZE="${SGLANG_CHUNKED_PREFILL_SIZE:-4096}"
SGLANG_ATTENTION_BACKEND="${SGLANG_ATTENTION_BACKEND:-ascend}"
SGLANG_SAMPLING_BACKEND="${SGLANG_SAMPLING_BACKEND:-ascend}"
SGLANG_CUDA_GRAPH_BS_DECODE="${SGLANG_CUDA_GRAPH_BS_DECODE:-1 2 4 8 16 24 32 48 64}"
read -r -a _SGLANG_CG_BS_DECODE_ARR <<< "$SGLANG_CUDA_GRAPH_BS_DECODE"

PROJECT_NAME="${PROJECT_NAME:-Relax/rl/openr1mm-910c-r3}"
EXP_NAME="${EXP_NAME:-glm5.3-flash-openr1mm-128xnpu-colocate-r3-6k-think-low}"
now="$(date +%Y%m%d-%H%M%S)"

SYSTEM_PROMPT="Solve the problem and put your final answer inside <answer> </answer> tags."

args=(
    --resource "{\"actor\":[1,${TOTAL_DEVICES}],\"rollout\":[1,${TOTAL_DEVICES}]}"
    --nnodes "$NNODES" --num-gpus-per-node "$NUM_GPUS_PER_NODE"
    --colocate --max-staleness 0 --num-data-storage-units 1
    --train-backend fsdp_turbo --turbo-config "$TURBO_CONFIG"
    --hf-checkpoint "$HF_CHECKPOINT"
    --loss-type policy_loss
    --advantage-estimator grpo
    --true-on-policy-mode
    --calculate-per-token-loss
    --kl-coef 0.0
    --kl-loss-coef 0.0
    --entropy-coef 0.0
    --eps-clip 0.2
    --eps-clip-high 0.28
    --get-mismatch-metrics
    --log-probs-chunk-size "$LOG_PROBS_CHUNK_SIZE"
    --micro-batch-size 1
    --max-tokens-per-gpu "$MAX_TOKENS_PER_GPU"
    --prompt-data "${SPLIT_DIR}/train.parquet"
    --input-key prompt
    --label-key label
    --multimodal-keys '{"image":"image"}'
    --system-prompt "$SYSTEM_PROMPT"
    --apply-chat-template
    --apply-chat-template-kwargs '{"reasoning_effort":"low"}'
    --image-max-token-num "$IMAGE_MAX_TOKEN_NUM"
    --rollout-shuffle
    --rollout-seed 42
    --custom-rm-path examples.models.deepseek-v41.rewards.openr1mm.reward_func
    --num-rollout "$NUM_ROLLOUT"
    --rollout-batch-size "$ROLLOUT_BATCH_SIZE"
    --n-samples-per-prompt "$SAMPLES_PER_PROMPT"
    --global-batch-size "$GLOBAL_BATCH_SIZE"
    --num-steps-per-rollout 1
    --num-iters-per-train-update 1
    --rollout-max-prompt-len "$MAX_PROMPT_LEN"
    --rollout-max-response-len "$MAX_RESPONSE_LEN"
    --rollout-max-context-len "$MAX_CONTEXT_LEN"
    --rollout-temperature "$ROLLOUT_TEMPERATURE"
    --balance-data
    --use-rollout-routing-replay
    --routing-replay-num-layers "$ROUTING_REPLAY_NUM_LAYERS"
    --routing-replay-topk "$ROUTING_REPLAY_TOPK"
    --routing-replay-log-steps "$ROUTING_REPLAY_LOG_STEPS"
    --seed "$SEED"
    --distributed-timeout-minutes 120
    --freeze-params-name-list '^model[.]visual[.]'
    --use-shard-p2p-weight-sync
    --shard-p2p-staging-buffer-size "$SHARD_P2P_STAGING_MB"
    --update-weight-buffer-size "${UPDATE_WEIGHT_BUFFER_SIZE:-1073741824}"

    --rollout-num-gpus-per-engine "$ROLLOUT_NUM_GPUS_PER_ENGINE"
    --sglang-pp-size 1
    --sglang-dp-size 1
    --sglang-attn-dp-size 1
    --sglang-ep-size "$SGLANG_EP_SIZE"
    --sglang-device npu
    --sglang-dtype bfloat16
    --sglang-load-format "$SGLANG_LOAD_FORMAT"
    --sglang-mem-fraction-static "$SGLANG_MEM_FRACTION_STATIC"
    --sglang-attention-backend "$SGLANG_ATTENTION_BACKEND"
    --sglang-mm-attention-backend "${SGLANG_MM_ATTENTION_BACKEND:-sdpa}"
    --sglang-sampling-backend "$SGLANG_SAMPLING_BACKEND"
    --sglang-enable-multimodal
    --sglang-disable-radix-cache
    --sglang-disable-custom-all-reduce
    --sglang-disable-prefill-cuda-graph
    --sglang-cuda-graph-bs-decode "${_SGLANG_CG_BS_DECODE_ARR[@]}"
    --sglang-context-length "$SGLANG_CONTEXT_LEN"
    --sglang-max-running-requests "$SGLANG_MAX_RUNNING_REQUESTS"
    --sglang-server-concurrency "$SGLANG_SERVER_CONCURRENCY"
    --sglang-chunked-prefill-size "$SGLANG_CHUNKED_PREFILL_SIZE"
    --sglang-dist-timeout 1800
    --sglang-watchdog-timeout 3600
)

if [[ "${EVAL_INTERVAL}" -gt 0 ]]; then
    args+=(
        --eval-prompt-data openr1_holdout "${SPLIT_DIR}/eval.parquet"
        --eval-interval "$EVAL_INTERVAL"
        --eval-max-prompt-len "$MAX_PROMPT_LEN"
        --n-samples-per-eval-prompt 1
        --eval-temperature 0
    )
    if [[ "${SKIP_EVAL_BEFORE_TRAIN:-0}" == 1 ]]; then
        args+=(--skip-eval-before-train)
    fi
fi
if [[ -n "${SGLANG_MOE_A2A_BACKEND}" ]]; then
    args+=(--sglang-moe-a2a-backend "$SGLANG_MOE_A2A_BACKEND")
fi
if [[ "${USE_CLEARML:-0}" == 1 ]]; then
    args+=(--use-clearml --use-metrics-service --tb-project-name "$PROJECT_NAME" --tb-experiment-name "${EXP_NAME}-${now}")
fi
if [[ -n "${SAVE_DIR:-}" && "${SAVE_INTERVAL}" -gt 0 ]]; then
    args+=(--save "$SAVE_DIR" --save-interval "$SAVE_INTERVAL" --max-actor-ckpt-to-keep "$MAX_ACTOR_CKPT_TO_KEEP")
fi
args+=("$@")

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' python3 -m relax.entrypoints.train "${args[@]}"
    printf '\n'
    exit 0
fi

if [[ -r /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
if [[ -r /usr/local/Ascend/cann-9.2.0/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/cann-9.2.0/set_env.sh
fi
if [[ -r /usr/local/Ascend/nnal/atb/set_env.sh ]]; then
    # shellcheck disable=SC1091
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
if [[ ! -r "${SPLIT_DIR}/train.parquet" ]]; then
    echo "Missing OpenR1MM train split file: ${SPLIT_DIR}/train.parquet" >&2
    exit 1
fi
if [[ "${EVAL_INTERVAL}" -gt 0 && ! -r "${SPLIT_DIR}/eval.parquet" ]]; then
    echo "Missing OpenR1MM eval split file: ${SPLIT_DIR}/eval.parquet" >&2
    exit 1
fi

export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:False}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1200}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-1800}"
export ASCEND_USE_FIA="${ASCEND_USE_FIA:-1}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
export STREAMS_PER_DEVICE="${STREAMS_PER_DEVICE:-32}"
export SGLANG_SET_CPU_AFFINITY="${SGLANG_SET_CPU_AFFINITY:-1}"
export SGLANG_NPU_FUSED_MOE_MODE="${SGLANG_NPU_FUSED_MOE_MODE:-1}"
export TORCH_NPU_DEVICE_CAPABILITY="${TORCH_NPU_DEVICE_CAPABILITY:-8.0}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-2}"
export MULTI_STREAM_MEMORY_REUSE="${MULTI_STREAM_MEMORY_REUSE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export TMS_HOOK_MODE="${TMS_HOOK_MODE:-preload}"
export SGLANG_NPU_SLEEP_COMM="${SGLANG_NPU_SLEEP_COMM:-1}"
export SGLANG_MEMORY_SAVER_CUDA_GRAPH="${SGLANG_MEMORY_SAVER_CUDA_GRAPH:-false}"
export TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-1}"
export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"
export SGLANG_OPT_FUSE_MHC_POST_PRE="${SGLANG_OPT_FUSE_MHC_POST_PRE:-0}"
export SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT="${SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT:-1}"
export FSDPTURBO_SYNC_CPU_SHM="${FSDPTURBO_SYNC_CPU_SHM:-1}"
export RELAX_SFT_ROUTER_FP32="${RELAX_SFT_ROUTER_FP32:-1}"
export RELAX_FSDPTURBO_WEIGHT_SWITCH_TIMING="${RELAX_FSDPTURBO_WEIGHT_SWITCH_TIMING:-1}"
export RELAX_FSDPTURBO_WEIGHT_SWITCH_MEMORY="${RELAX_FSDPTURBO_WEIGHT_SWITCH_MEMORY:-1}"

_REQUIRED_PROPAGATE_VARS="SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT,SGLANG_OPT_FUSE_MHC_POST_PRE,SGLANG_NPU_SLEEP_COMM,SGLANG_MEMORY_SAVER_CUDA_GRAPH,TMS_HOOK_MODE,PYTORCH_NPU_ALLOC_CONF,FSDPTURBO_SYNC_CPU_SHM,FSDPTURBO_ADMIN_KEY_FILE,TASK_QUEUE_ENABLE,ASCEND_USE_FIA,HCCL_OP_EXPANSION_MODE,STREAMS_PER_DEVICE,SGLANG_SET_CPU_AFFINITY,SGLANG_NPU_FUSED_MOE_MODE,TORCH_NPU_DEVICE_CAPABILITY,RELAX_SFT_ROUTER_FP32,RELAX_FSDPTURBO_WEIGHT_SWITCH_TIMING,RELAX_FSDPTURBO_WEIGHT_SWITCH_MEMORY"
export RELAX_PROPAGATE_ENV_VARS="${RELAX_PROPAGATE_ENV_VARS:+$RELAX_PROPAGATE_ENV_VARS,}$_REQUIRED_PROPAGATE_VARS"
export FSDPTURBO_ROOT MEGATRON MEGATRON_BRIDGE_SRC MINDSPEED

PYTHONPATH=$(python3 - <<'PY'
import os

parts = []
for candidate in (
    os.environ["RELAX_ROOT"],
    os.environ.get("FSDPTURBO_ROOT", ""),
    "/usr/local/Ascend/cann-9.2.0/python/site-packages",
    "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages",
    os.environ.get("MEGATRON_BRIDGE_SRC", ""),
    os.environ.get("MINDSPEED", ""),
    os.environ.get("MEGATRON", ""),
    *os.environ.get("PYTHONPATH", "").split(":"),
):
    if candidate and candidate not in parts:
        parts.append(candidate)
print(":".join(parts))
PY
)
export PYTHONPATH

export no_proxy="${no_proxy:+$no_proxy,}127.0.0.1,localhost"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export RAY_prestart_worker_first_driver="${RAY_prestart_worker_first_driver:-0}"
case "${RELAX_ENTRYPOINT_MODE:-}" in
    external|ray-job|spmd-multinode|npu-multinode) ;;
    *)
        echo "ERROR: GLM-5.3-Flash R3 RL requires RELAX_ENTRYPOINT_MODE=external|ray-job|spmd-multinode|npu-multinode." >&2
        exit 1
        ;;
esac
if [[ -z "${MASTER_ADDR:-}" && -z "${RAY_ADDRESS:-}" ]]; then
    echo "ERROR: GLM-5.3-Flash R3 RL requires MASTER_ADDR or RAY_ADDRESS." >&2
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
    os.environ["RELAX_ROOT"],
    os.environ.get("FSDPTURBO_ROOT", ""),
    "/usr/local/Ascend/cann-9.2.0/python/site-packages",
    "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages",
    os.environ.get("MEGATRON_BRIDGE_SRC", ""),
    os.environ.get("MINDSPEED", ""),
    os.environ.get("MEGATRON", ""),
    *env.get("PYTHONPATH", "").split(":"),
    *os.environ.get("PYTHONPATH", "").split(":"),
):
    if p and p not in merged_parts:
        merged_parts.append(p)
env["PYTHONPATH"] = ":".join(merged_parts)
env["RAY_OVERRIDE_JOB_RUNTIME_ENV"] = "1"
env["RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"] = "1"
for key in (
    "HCCL_NPU_SOCKET_PORT_RANGE",
    "HCCL_CONNECT_TIMEOUT",
    "HCCL_EXEC_TIMEOUT",
    "ASCEND_USE_FIA",
    "HCCL_OP_EXPANSION_MODE",
    "STREAMS_PER_DEVICE",
    "SGLANG_SET_CPU_AFFINITY",
    "SGLANG_NPU_FUSED_MOE_MODE",
    "TORCH_NPU_DEVICE_CAPABILITY",
    "PYTORCH_NPU_ALLOC_CONF",
    "TASK_QUEUE_ENABLE",
    "CPU_AFFINITY_CONF",
    "MULTI_STREAM_MEMORY_REUSE",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "TMS_HOOK_MODE",
    "SGLANG_NPU_SLEEP_COMM",
    "SGLANG_MEMORY_SAVER_CUDA_GRAPH",
    "TORCH_COMPILE_DISABLE",
    "TORCHDYNAMO_DISABLE",
    "SGLANG_OPT_FUSE_MHC_POST_PRE",
    "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT",
    "FSDPTURBO_SYNC_CPU_SHM",
    "RELAX_SFT_ROUTER_FP32",
    "RELAX_FSDPTURBO_WEIGHT_SWITCH_TIMING",
    "RELAX_FSDPTURBO_WEIGHT_SWITCH_MEMORY",
):
    env.setdefault(key, os.environ[key])
for list_key in ("RELAX_PROPAGATE_ENV_VARS", "no_proxy", "NO_PROXY"):
    merged = [
        item.strip()
        for part in (env.get(list_key, ""), os.environ.get(list_key, ""))
        for item in part.split(",")
        if item.strip()
    ]
    env[list_key] = ",".join(dict.fromkeys(merged))
for opt_key in (
    "HCCL_SOCKET_IFNAME",
    "GLOO_SOCKET_IFNAME",
    "TP_SOCKET_IFNAME",
    "HCCL_HOST_SOCKET_PORT_RANGE",
    "HCCL_BUFFSIZE",
    "ASCEND_RT_VISIBLE_DEVICES",
    "FSDPTURBO_ADMIN_KEY_FILE",
    "FSDPTURBO_SYNC_DENSE_BUCKET_MB",
    "FSDPTURBO_SYNC_REPLICATED_EXPERT_BUCKET_MB",
    "FSDPTURBO_SYNC_SETTLE_TIMEOUT_S",
):
    if os.environ.get(opt_key):
        env.setdefault(opt_key, os.environ[opt_key])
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
