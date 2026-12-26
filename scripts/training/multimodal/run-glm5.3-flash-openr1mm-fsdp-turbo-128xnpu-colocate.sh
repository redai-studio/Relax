#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Full 45-layer GLM-5.3-Flash multimodal OpenR1MM colocate GRPO on native FSDPTurbo + SGLang
# (8x 910C hosts = 64 physical cards / 128 logical dies).
#
# Hyperparameters follow Relax CE 35B colocate OpenR1MM (run-qwen35-35B-A3B-8xgpu-openr1mm-r3):
#   - OpenR1MM parquet + openr1mm reward + <think>/<answer> system prompt
#   - rollout_batch_size=64, n_samples_per_prompt=8, global_batch_size=512 (4 samples/die)
#   - max_prompt_len=2048, max_response_len=2048, temperature=1.0, GRPO eps=(0.2, 0.28), kl=0
#   - lr=1e-6 constant, weight_decay=0.1, AdamW betas=(0.9, 0.98), clip_grad=1.0
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
export RELAX_ROOT

NNODES="${NNODES:-8}"
NUM_GPUS_PER_NODE="${NUM_GPUS_PER_NODE:-16}"
TOTAL_DEVICES=$((NNODES * NUM_GPUS_PER_NODE))
ROLLOUT_NUM_GPUS_PER_ENGINE="${ROLLOUT_NUM_GPUS_PER_ENGINE:-16}"
# Ascend NPU SGLang requires --moe-a2a-backend deepep/ascend_fuseep when ep_size > 1;
# default to pure TP=16 (ep_size=1) for BF16 multimodal rollout (FSDPTurbo still trains with EP=16).
SGLANG_EP_SIZE="${SGLANG_EP_SIZE:-1}"
SGLANG_MOE_A2A_BACKEND="${SGLANG_MOE_A2A_BACKEND:-}"
TURBO_CONFIG="${TURBO_CONFIG:-$RELAX_ROOT/configs/turbo_config/glm5_3_flash/128die_rl_openr1mm.yaml}"
FSDPTURBO_ROOT="${FSDPTURBO_ROOT:-/root/FSDPTurbo}"
MEGATRON="${MEGATRON:-/root/Megatron-LM}"
MEGATRON_BRIDGE_SRC="${MEGATRON_BRIDGE_SRC:-/root/Megatron-Bridge/src}"
MINDSPEED="${MINDSPEED:-/root/MindSpeed}"

: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to the GLM-5.3-Flash BF16 HF checkpoint directory}"
: "${DATA_PATH:?Set DATA_PATH to multimodal-open-r1-8k-verified train-00000-of-00001_converted_noextract.parquet}"

NUM_ROLLOUT="${NUM_ROLLOUT:-200}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-64}"
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-8}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-$((ROLLOUT_BATCH_SIZE * SAMPLES_PER_PROMPT))}"
MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-2048}"
MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-2048}"
MAX_CONTEXT_LEN="${MAX_CONTEXT_LEN:-$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))}"
SGLANG_CONTEXT_LEN="${SGLANG_CONTEXT_LEN:-8192}"
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-1.0}"
IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-1024}"
LOG_PROBS_CHUNK_SIZE="${LOG_PROBS_CHUNK_SIZE:-1024}"
SGLANG_LOAD_FORMAT="${SGLANG_LOAD_FORMAT:-dummy}"
SGLANG_MEM_FRACTION_STATIC="${SGLANG_MEM_FRACTION_STATIC:-0.75}"
SGLANG_MAX_RUNNING_REQUESTS="${SGLANG_MAX_RUNNING_REQUESTS:-64}"
SGLANG_CHUNKED_PREFILL_SIZE="${SGLANG_CHUNKED_PREFILL_SIZE:-4096}"
SGLANG_ATTENTION_BACKEND="${SGLANG_ATTENTION_BACKEND:-ascend}"
SGLANG_SAMPLING_BACKEND="${SGLANG_SAMPLING_BACKEND:-ascend}"
SGLANG_CUDA_GRAPH_BS_DECODE="${SGLANG_CUDA_GRAPH_BS_DECODE:-1 2 4 8 16 24 32 48 64}"
read -r -a _SGLANG_CG_BS_DECODE_ARR <<< "$SGLANG_CUDA_GRAPH_BS_DECODE"
PROJECT_NAME="${PROJECT_NAME:-Relax/rl/openr1mm-910c}"
EXP_NAME="${EXP_NAME:-glm5.3-flash-openr1mm-fsdp-turbo-128xnpu-colocate}"
now="$(date +%Y%m%d-%H%M%S)"

SYSTEM_PROMPT="A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>"

args=(
    --resource "{\"actor\":[1,${TOTAL_DEVICES}],\"rollout\":[1,${TOTAL_DEVICES}]}"
    --nnodes "$NNODES" --num-gpus-per-node "$NUM_GPUS_PER_NODE"
    --colocate --max-staleness 0 --num-data-storage-units 1
    --train-backend fsdp_turbo --turbo-config "$TURBO_CONFIG"
    --hf-checkpoint "$HF_CHECKPOINT"
    --loss-type policy_loss
    --advantage-estimator grpo
    --calculate-per-token-loss
    --kl-coef 0.0
    --kl-loss-coef 0.0
    --entropy-coef 0.0
    --eps-clip 0.2
    --eps-clip-high 0.28
    --get-mismatch-metrics
    --log-probs-chunk-size "$LOG_PROBS_CHUNK_SIZE"
    --micro-batch-size 1
    --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-$MAX_CONTEXT_LEN}"
    --prompt-data "$DATA_PATH"
    --input-key prompt
    --label-key label
    --multimodal-keys '{"image":"image"}'
    --system-prompt "$SYSTEM_PROMPT"
    --apply-chat-template
    --image-max-token-num "$IMAGE_MAX_TOKEN_NUM"
    --image-min-token-num 1
    --rollout-shuffle
    --rm-type openr1mm
    --num-rollout "$NUM_ROLLOUT"
    --rollout-batch-size "$ROLLOUT_BATCH_SIZE"
    --n-samples-per-prompt "$SAMPLES_PER_PROMPT"
    --global-batch-size "$GLOBAL_BATCH_SIZE"
    --rollout-max-prompt-len "$MAX_PROMPT_LEN"
    --rollout-max-response-len "$MAX_RESPONSE_LEN"
    --rollout-max-context-len "$MAX_CONTEXT_LEN"
    --rollout-temperature "$ROLLOUT_TEMPERATURE"
    --use-streaming-dataset
    --balance-data
    --seed "${SEED:-42}"
    --distributed-timeout-minutes 120
    --freeze-params-name-list '^model[.]visual[.]'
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
    --sglang-chunked-prefill-size "$SGLANG_CHUNKED_PREFILL_SIZE"
    --sglang-dist-timeout 1800
    --sglang-watchdog-timeout 3600
)

if [[ -n "${SGLANG_MOE_A2A_BACKEND}" ]]; then
    args+=(--sglang-moe-a2a-backend "$SGLANG_MOE_A2A_BACKEND")
fi
if [[ "${USE_CLEARML:-0}" == 1 ]]; then
    args+=(--use-clearml --use-metrics-service --tb-project-name "$PROJECT_NAME" --tb-experiment-name "${EXP_NAME}-${now}")
fi
if [[ -n "${SAVE_DIR:-}" ]]; then
    args+=(--save "$SAVE_DIR" --save-interval "${SAVE_INTERVAL:-50}" --max-actor-ckpt-to-keep "${MAX_ACTOR_CKPT_TO_KEEP:-2}")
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
if [[ ! -r "$DATA_PATH" ]]; then
    echo "Missing OpenR1MM dataset at $DATA_PATH" >&2
    exit 1
fi

export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:False}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1200}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-1800}"
# Verified G2a-safe Ascend 910C runtime knobs (128-Die colocate RL A/B:
# -18.3% steady step time, 2.19x faster update_weights/ACLGraph capture,
# -10.0% rollout, -12.2% actor_train, zero OOM/consistency regression).
# Leave HCCL_BUFFSIZE at CANN default (200 MB): setting 1024 MB globally across
# colocated Actor (FSDP/EP/EFS) + SGLang TP comms consumes ~5-6 GB/Die extra HBM
# and causes TMS aclrtMallocPhysical OOM on Step 3.
export ASCEND_USE_FIA="${ASCEND_USE_FIA:-1}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
export STREAMS_PER_DEVICE="${STREAMS_PER_DEVICE:-32}"
export SGLANG_SET_CPU_AFFINITY="${SGLANG_SET_CPU_AFFINITY:-1}"
export SGLANG_NPU_FUSED_MOE_MODE="${SGLANG_NPU_FUSED_MOE_MODE:-1}"
export TORCH_NPU_DEVICE_CAPABILITY="${TORCH_NPU_DEVICE_CAPABILITY:-8.0}"
# NPU Decode ACLGraph capture requires TASK_QUEUE_ENABLE=1 (mode 2 is rejected by NPUGraph).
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
# Keep MoE weights in plain ND on Ascend 910C: SGLang FusedMoE._load_w2 copies
# ND tensors directly into w2_weight without FRACTAL_NZ unpack/repack, which
# silently corrupts routed expert down_proj weights during online RL weight sync
# (and moe_tp_size > 1 is unsupported by the NZ hot-reload path).
export SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT="${SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT:-1}"
export FSDPTURBO_SYNC_CPU_SHM="${FSDPTURBO_SYNC_CPU_SHM:-1}"
export RELAX_FSDPTURBO_WEIGHT_SWITCH_TIMING="${RELAX_FSDPTURBO_WEIGHT_SWITCH_TIMING:-1}"
export RELAX_FSDPTURBO_WEIGHT_SWITCH_MEMORY="${RELAX_FSDPTURBO_WEIGHT_SWITCH_MEMORY:-1}"
# Propagate NPU/SGLang runtime knobs through Relax's post_process_env so Ray Serve
# replicas and SGLangEngine actors always receive them even when reusing a live ServeController.
_REQUIRED_PROPAGATE_VARS="SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT,SGLANG_OPT_FUSE_MHC_POST_PRE,SGLANG_NPU_SLEEP_COMM,SGLANG_MEMORY_SAVER_CUDA_GRAPH,TMS_HOOK_MODE,PYTORCH_NPU_ALLOC_CONF,FSDPTURBO_SYNC_CPU_SHM,FSDPTURBO_ADMIN_KEY_FILE,TASK_QUEUE_ENABLE,ASCEND_USE_FIA,HCCL_OP_EXPANSION_MODE,STREAMS_PER_DEVICE,SGLANG_SET_CPU_AFFINITY,SGLANG_NPU_FUSED_MOE_MODE,TORCH_NPU_DEVICE_CAPABILITY,RELAX_FSDPTURBO_WEIGHT_SWITCH_TIMING,RELAX_FSDPTURBO_WEIGHT_SWITCH_MEMORY"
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
        echo "ERROR: GLM-5.3-Flash RL (NNODES=$NNODES) requires an externally managed Ray cluster with RELAX_ENTRYPOINT_MODE set to external|ray-job|spmd-multinode|npu-multinode (got '${RELAX_ENTRYPOINT_MODE:-}')." >&2
        exit 1
        ;;
esac
if [[ -z "${MASTER_ADDR:-}" && -z "${RAY_ADDRESS:-}" ]]; then
    echo "ERROR: GLM-5.3-Flash RL (NNODES=$NNODES) requires MASTER_ADDR or RAY_ADDRESS to be set." >&2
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
env["RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"] = "1"
# Allow relax.entrypoints.train's ray.init(runtime_env=...) under Ray 2.55+ when launched via ray job submit.
env["RAY_OVERRIDE_JOB_RUNTIME_ENV"] = "1"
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
