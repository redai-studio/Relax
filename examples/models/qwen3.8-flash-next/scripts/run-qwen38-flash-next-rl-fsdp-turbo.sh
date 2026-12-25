#!/bin/bash
set -ex
set -o pipefail
ulimit -l unlimited
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi="${ATB_CXX_ABI:-1}"
source "$(command -v hyper_multicore_set_env.bash)"
# /opt/fused-ops/env.sh no longer needs sourcing here: the unified image
# (#1583) bakes the fused-ops runtime environment in.
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RELAX="${RELAX:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}"
export FSDPTURBO_DIR="${FSDPTURBO_DIR:-/root/FSDPTurbo}"
export SGLANG_DIR="${SGLANG_DIR:-/root/sglang}"
export PYTHONPATH="$RELAX:$FSDPTURBO_DIR:$SGLANG_DIR/python:/root/Megatron-Bridge/src:/root/MindSpeed:/root/Megatron-LM:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1 CUDA_DEVICE_MAX_CONNECTIONS=1
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:?Set HCCL_SOCKET_IFNAME to the inter-node interface}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${HCCL_SOCKET_IFNAME}}"
export TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME:-${HCCL_SOCKET_IFNAME}}"
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp}" RAY_NO_WAIT="${RAY_NO_WAIT:-}"
export USE_CLEARML="${USE_CLEARML:-0}" NUM_ROLLOUT="${NUM_ROLLOUT:-10000}"
# ENABLE_MTP toggles the inference side only: NEXTN speculative decoding, the
# mamba radix strategy and the -mtp experiment suffix. The training side keeps
# building and training the MTP head (mtp_num_layers /
# mtp_loss_scaling_factor in the turbo config) regardless of this switch.
ENABLE_MTP="${ENABLE_MTP:-1}"
case "${ENABLE_MTP}" in
    0|1) ;;
    *) echo "ENABLE_MTP must be 0 or 1." >&2; exit 1 ;;
esac
DEFAULT_EXP_NAME="qwen3.8-flash-next-rl-fsdp-turbo"
if [ "${ENABLE_MTP}" = 1 ]; then
    DEFAULT_EXP_NAME+="-mtp"
fi
export EXP_NAME="${EXP_NAME:-${DEFAULT_EXP_NAME}}"
export SAVE_DIR="${SAVE_DIR:?Set SAVE_DIR to a shared checkpoint root visible from every node}"
export LOG_DIR="${LOG_DIR:-${RELAX}/log/turbo}"
export MASTER_ADDR="${MASTER_ADDR:?Set MASTER_ADDR to the Ray head address}"
export RAY_OVERRIDE_JOB_RUNTIME_ENV=1 WORLD_SIZE=8 NUM_NPUS=16
# Direct multinode launches elect a submitter; explicit entrypoints already selected one.
# Without this, every node of an existing cluster would submit its own job.
if [ -z "${RELAX_ENTRYPOINT_MODE:-}" ] && [ -n "${RAY_ADDRESS:-}" ] && timeout 5 ray status >/dev/null 2>&1; then
    if [ "${MASTER_ADDR:?Set MASTER_ADDR}" != "${POD_NAME:?Set POD_NAME}" ]; then
        echo "Existing Ray cluster: worker skips training submission."
        exit 0
    fi
    # The cluster is alive and this is the head: source ray-job-npu.sh
    # directly. Going through local-npu-multinode.sh would re-probe the GCS
    # (timeout 5 ray status) and its failure branch runs `ray stop --force`,
    # killing the cluster that was just confirmed alive.
    source "${SCRIPT_DIR}/../../../../scripts/entrypoint/ray-job-npu.sh"
elif [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    source "${SCRIPT_DIR}/../../../../scripts/entrypoint/local-npu-multinode.sh"
fi
RAY_API_SERVER_ADDRESS="${RAY_API_SERVER_ADDRESS:-http://${MASTER_ADDR}:8265}"
MODEL_DIR="${MODEL_DIR:-${HOME}/models}"
HF_CHECKPOINT="${HF_CHECKPOINT:-${MODEL_DIR}/Qwen3.8-Flash-Next}"
PROMPT_SET="${PROMPT_SET:-${DATA_DIR:?Set DATA_DIR to the OpenR1MM dataset root}/multimodal-open-r1-8k-verified/data/train-00000-of-00001_converted_noextract.parquet}"
TURBO_CONFIG="${TURBO_CONFIG:-${SCRIPT_DIR}/../../../../configs/turbo_config/qwen3_8_flash_next_rl.yaml}"
export PROJECT_NAME="${PROJECT_NAME:-Relax/rl/openr1mm}"
now=$(date "+%Y%m%d-%H%M%S")
SUBMISSION_ID="${SUBMISSION_ID:-${EXP_NAME}-${now}}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/${SUBMISSION_ID}.log}"
for required in "${HF_CHECKPOINT}/config.json" "${PROMPT_SET}" "${TURBO_CONFIG}"; do
    [[ -f "${required}" ]] || { echo "Missing file: ${required}" >&2; exit 1; }
done

# Fail fast before submitting job: the checkpoint must be a
# qwen4_exp one and the Turbo config must build valid overrides. The rollout
# engines recompute json_model_override_args from --turbo-config at startup
# (sglang_engine._init_normal), so this heredoc's stdout goes to stderr only:
# the Turbo image's fused-ops ninja build and backend banners print to fd 1
# during the fsdp_turbo import and must never end up in CLI args.
python3 - "${TURBO_CONFIG}" "${HF_CHECKPOINT}" >&2 <<'PY'
import sys

from transformers import PretrainedConfig

source, model_path = sys.argv[1], sys.argv[2]
if PretrainedConfig.get_config_dict(model_path)[0].get("model_type") != "qwen4_exp":
    raise ValueError("Expected a Qwen3.8-Flash-Next qwen4_exp checkpoint")

from relax.backends.fsdp_turbo.turbo_config_utils import get_turbo_sglang_model_override

print(get_turbo_sglang_model_override(source, model_path))
PY

# ---- Shared CANN/HCCL runtime knobs (training actors + rollout engines) ----
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-7200}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-auto}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export ASCEND_COREDUMP_SIGNAL="${ASCEND_COREDUMP_SIGNAL:-none}"
export ACLNN_CACHE_LIMIT="${ACLNN_CACHE_LIMIT:-100000}"

export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-1,npu_affine:0}"
export MULTI_STREAM_MEMORY_REUSE="${MULTI_STREAM_MEMORY_REUSE:-2}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
export RAY_DEDUP_LOGS="${RAY_DEDUP_LOGS:-0}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"

# ---- Training-side (fsdp_turbo) knobs ----
# Megatron numerics parity for the training engine: FP32 router scores and
# FP32 rotary frequencies (defaults are on; export so they reach Ray workers).
export RELAX_SFT_ROUTER_FP32="${RELAX_SFT_ROUTER_FP32:-1}"
export RELAX_SFT_ROPE_FP32="${RELAX_SFT_ROPE_FP32:-1}"

export RELAX_FSDPTURBO_WEIGHT_SWITCH_TIMING="${RELAX_FSDPTURBO_WEIGHT_SWITCH_TIMING:-1}"
export RELAX_FSDPTURBO_WEIGHT_SWITCH_MEMORY="${RELAX_FSDPTURBO_WEIGHT_SWITCH_MEMORY:-1}"

export FSDPTURBO_SYNC_DENSE_BUCKET_MB="${FSDPTURBO_SYNC_DENSE_BUCKET_MB:-256}"

# ---- Routing-replay knobs (read by this script when building args below) ----
export USE_ROLLOUT_ROUTING_REPLAY="${USE_ROLLOUT_ROUTING_REPLAY:-1}"
export ROUTING_REPLAY_LOG_STEPS="${ROUTING_REPLAY_LOG_STEPS:-3}"
export ROUTING_REPLAY_TOPK="${ROUTING_REPLAY_TOPK:-10}"

# ---- Rollout-engine-only env vars ----
# RELAX_ROLLOUT_EXTRA_ENV_VARS is applied solely to the SGLang engine actors
# (relax/distributed/ray/rollout.py); the training actors never inherit these,
# so rollout-only compile/memory/CANN knobs cannot disturb FSDP backward.
ROLLOUT_EXTRA_ENV=(
    "TASK_QUEUE_ENABLE=1"
    "SGLANG_SKIP_FREEZE_GC=1"
    "SGLANG_VLM_CACHE_SIZE_MB=0"
    "SGLANG_NPU_QWEN_MOE_STAGED=${SGLANG_NPU_QWEN_MOE_STAGED:-1}"
    "SGLANG_NPU_QWEN4_GREEDY_SHARDS=${SGLANG_NPU_QWEN4_GREEDY_SHARDS:-1}"
    "SGLANG_MM_PRECOMPUTE_HASH=${SGLANG_MM_PRECOMPUTE_HASH:-1}"
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-128}"
    "TMS_HOOK_MODE=preload"
    "SGLANG_MEMORY_SAVER_CUDA_GRAPH=0"
    "SGLANG_NPU_SLEEP_COMM=${SGLANG_NPU_SLEEP_COMM:-0}"
    "SGLANG_ENABLE_SMG_GROUP_DP_ROUTING=${SGLANG_ENABLE_SMG_GROUP_DP_ROUTING:-1}"
    "HCCL_BUFFSIZE=1024"
    "STREAMS_PER_DEVICE=32"
    "ASCEND_USE_FIA=1"
    "TORCHDYNAMO_DISABLE=1"
    "SGLANG_TORCH_COMPILE=0"
    # Shard-p2p direct writes require ND weights: NZ params would demote the
    # experts to native fallback (or fail closed). The previous default (=0)
    # kept the NZ kernel fast path on patched images; that trade is accepted
    # here because direct p2p transfer is the point of ENABLE_SHARD_P2P. PR
    # #1238's 128-die validation also ran with =1.
    "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=${SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT:-1}"
    "SGLANG_SET_CPU_AFFINITY=1"
    "SGLANG_NPU_USE_SCATTER_PA_KV_CACHE=1"
)
export RELAX_ROLLOUT_EXTRA_ENV_VARS="${RELAX_ROLLOUT_EXTRA_ENV_VARS:-$(IFS=,; echo "${ROLLOUT_EXTRA_ENV[*]}")}"
export RELAX_GENRM_EXTRA_ENV_VARS="${RELAX_GENRM_EXTRA_ENV_VARS:-SGLANG_NPU_SLEEP_COMM=0,SGLANG_MEMORY_SAVER_CUDA_GRAPH=0}"

# Use separate shell-safe patterns with [.] for literal dots: ray==2.55.1
# joins argv with subprocess.list2cmdline and runs it through /bin/sh, so
# parentheses, '?' or '\.' fail or lose escaping, while ray>=2.56 (shlex.join)
# preserves literal quotes. FSDP parameter names always carry a layer prefix.
FREEZE_PARITY_ARGS=()
[ "${FREEZE_INDEXER_VISUAL:-1}" != "0" ] && FREEZE_PARITY_ARGS=(
    --freeze-params-name-list
    '[.]self_attn[.]indexer[.]'
    '[.]self_attn[.]compressor[.]indexer[.]'
    '[.]visual[.]'
    '[.]ple[.]'
    '[.]ngram_embedding[.]'
)
# Shard P2P weight sync (needs Relax main >= 9597822, i.e. PR #1238 + #1382):
# direct NPU IPC transfer; MTP/NextN params and unshared draft embed/lm_head
# auto-fall back to native sync (#1382), so ENABLE_MTP=1 no longer blocks
# admission. Consistency audit runs on the first sync only (weight_version==1
# baseline contract). ENABLE_SHARD_P2P=0 restores the plain native path for
# A/B timing comparison.
SHARD_P2P_ARGS=()
if [ "${ENABLE_SHARD_P2P:-1}" = 1 ]; then
    SHARD_P2P_ARGS=(
        --use-shard-p2p-weight-sync
        --check-shard-p2p-weight-consistency
    )
fi
BACKEND_ARGS=(
    --train-backend fsdp_turbo --turbo-config "${TURBO_CONFIG}"
    --micro-batch-size 1 --use-dynamic-batch-size --max-tokens-per-gpu 16384
    --update-weight-buffer-size "${UPDATE_WEIGHT_BUFFER_SIZE:-1073741824}"
    # The sgl-kernel-npu standard vendor's LightningIndexerV2Metadata kernel
    # expects the serving metadata layout and EZ0014-rejects training's; skip it
    # in training actors only (rollout keeps its default vendors).
    --train-env-vars '{"SGL_KERNEL_NPU_SKIP_STANDARD_OPP":"1"}'
    "${FREEZE_PARITY_ARGS[@]}"
    "${SHARD_P2P_ARGS[@]}"
)
# ---- Memory snapshot (OOM diagnosis): training process + SGLang engines ----
export RELAX_PROFILE_RANKS="${RELAX_PROFILE_RANKS:-0}"
MEMORY_SNAPSHOT_ARGS=()
if [ "${RECORD_MEMORY_HISTORY:-0}" = 1 ]; then
    MEMORY_SNAPSHOT_ARGS=(
        --record-memory-history
        --memory-snapshot-num-steps "${MEMORY_SNAPSHOT_NUM_STEPS:-5}"
        --memory-snapshot-dir "${MEMORY_SNAPSHOT_DIR:-${LOG_DIR}/memory_snapshot}"
    )
fi
CKPT_ARGS=(
    --hf-checkpoint "${HF_CHECKPOINT}"
    --save "${SAVE_DIR}/${EXP_NAME}"
    --save-interval "${SAVE_INTERVAL:-10000}" --max-actor-ckpt-to-keep 2
)
# fsdp_turbo has no cold-start fallback for --load: an empty or missing
# checkpoint directory aborts actor init, so only resume when asked to.
if [[ -n "${LOAD_PATH:-}" ]]; then
    CKPT_ARGS+=(--load "${LOAD_PATH}")
fi
SYSTEM_PROMPT="A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>"

ROLLOUT_ARGS=(
    --prompt-data "${PROMPT_SET}"
    --input-key prompt
    --label-key label
    --multimodal-keys '{"image":"image"}'
    --apply-chat-template
    # Qwen3.8's medium mode adds no extra reasoning instruction; retain the <think> prefix.
    --apply-chat-template-kwargs '{"enable_thinking":true,"reasoning_effort":"medium"}'
    --system-prompt "${SYSTEM_PROMPT}"
    --rollout-shuffle
    --rm-type openr1mm_accuracy_format
    --num-rollout "${NUM_ROLLOUT}"
    --rollout-batch-size 32
    --n-samples-per-prompt 16
    --global-batch-size 512
    --rollout-max-prompt-len 2048
    --rollout-max-response-len 8192
    --rollout-max-context-len 13240
    --rollout-temperature 1.0
    --balance-data
)

if [ "${DYNAMIC_FILTER:-0}" = 1 ]; then
    ROLLOUT_ARGS+=(
        --dynamic-sampling-filter-path relax.engine.filters.dynamic_sampling_filters.check_reward_nonzero_std
    )
fi

GRPO_ARGS=(
    --advantage-estimator grpo --calculate-per-token-loss
    --kl-coef 0 --entropy-coef 0 --eps-clip 0.2 --eps-clip-high 0.28
    --use-tis --get-mismatch-metrics --use-rollout-entropy
    --custom-tis-function-path relax.backends.fsdp_turbo.model_utils.vanilla_tis_function
)

ROUTING_REPLAY_ARGS=()
if [ "${USE_ROLLOUT_ROUTING_REPLAY}" = 1 ]; then
    ROUTING_REPLAY_ARGS=(
        --use-rollout-routing-replay
        --optimize-routing-replay
        --routing-replay-log-steps "${ROUTING_REPLAY_LOG_STEPS}"
        --routing-replay-topk "${ROUTING_REPLAY_TOPK}"
    )
fi

SGLANG_CONTEXT_LENGTH=10240
SGLANG_RADIX_ARGS=(--sglang-disable-radix-cache)
MTP_ARGS=()
if [ "${ENABLE_MTP}" = 1 ]; then
    SGLANG_CONTEXT_LENGTH=12240
    SGLANG_RADIX_ARGS=(
        --sglang-mamba-radix-cache-strategy extra_buffer
        --sglang-hybrid-cache-checkpoints-level 3
        --sglang-enable-cache-report
    )
    MTP_ARGS=(
        --sglang-speculative-algorithm NEXTN
        --sglang-speculative-num-steps 3
        --sglang-speculative-eagle-topk 1
        --sglang-speculative-num-draft-tokens 4
    )
fi

SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 16
    --sglang-device npu --sglang-attention-backend ascend
    --sglang-dtype bfloat16
    --sglang-mamba-ssm-dtype bfloat16
    --sglang-load-format auto
    --sglang-enable-weights-cpu-backup
    --sglang-mem-fraction-static 0.7
    --sglang-max-total-tokens 212992
    --sglang-ple-offload-embedding --sglang-ple-offload-backend pinned
    --sglang-max-running-requests 96 --sglang-context-length "${SGLANG_CONTEXT_LENGTH}"
    --sglang-cuda-graph-bs-decode 1 2 4 8 16 24 32 40 48
    --sglang-chunked-prefill-size 8192 --sglang-max-prefill-tokens 25952
    --sglang-attn-dp-size 2 --sglang-ep-size 16
    --sglang-moe-a2a-backend ascend_ops
    --sglang-moe-ascend-ops-config '{"prefill":"allgather","decode":"low_latency"}'
    --sglang-mm-enable-dp-encoder
    # Sticky group routing with the native manual policy: all samples of one
    # GRPO group share the X-SMG-Routing-Key header, which pins them to one
    # worker (engine + attn-DP rank) so the shared prompt prefix is prefilled
    # once per group.
    --sglang-router-policy manual --router-assignment-mode min_load --router-max-idle-secs 600
    --sglang-pre-warm-nccl
    "${MTP_ARGS[@]}" "${SGLANG_RADIX_ARGS[@]}"
)
WANDB_ARGS=()
if [[ "${USE_CLEARML}" == 1 ]]; then
    WANDB_ARGS=(--use-clearml --use-metrics-service
        --tb-project-name "${PROJECT_NAME}" --tb-experiment-name "${EXP_NAME}-${now}")
fi
mkdir -p "${LOG_DIR}" "$(dirname -- "${LOG_FILE}")"

# RUNTIME_ENV_JSON carries SGLANG_ADMIN_API_KEY / CLEARML_* secrets from the
# entrypoint: keep them out of the xtrace stream from here to job submission.
{ set +x; } 2>/dev/null
export RUNTIME_ENV_JSON
RUNTIME_ENV_JSON=$(python3 - <<'ENVJSON'
import json
import os

# Merge into the entrypoint-provided runtime env (local-npu-multinode.sh /
# ray-job-npu.sh pre-write SGLANG_ADMIN_API_KEY, PYTORCH_NPU_ALLOC_CONF,
# RAY_DEBUG, ...) instead of overwriting it wholesale.
runtime = json.loads(os.environ.get("RUNTIME_ENV_JSON") or "{}")
env = runtime.setdefault("env_vars", {})
keys = (
    "PYTHONPATH", "PYTHONUNBUFFERED", "CUDA_DEVICE_MAX_CONNECTIONS",
    "RAY_DEDUP_LOGS", "HCCL_CONNECT_TIMEOUT", "HCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME",
    "HCCL_HOST_SOCKET_PORT_RANGE", "HCCL_NPU_SOCKET_PORT_RANGE", "TP_SOCKET_IFNAME",
    "ASCEND_COREDUMP_SIGNAL", "ACLNN_CACHE_LIMIT",
    "RELAX_SFT_ROPE_FP32", "RELAX_SFT_ROUTER_FP32",
    "ASCEND_CUSTOM_OPP_PATH", "LD_LIBRARY_PATH",
    "HCCL_OP_EXPANSION_MODE", "CPU_AFFINITY_CONF", "MULTI_STREAM_MEMORY_REUSE",
    "RELAX_FSDPTURBO_WEIGHT_SWITCH_TIMING", "RELAX_FSDPTURBO_WEIGHT_SWITCH_MEMORY",
    "RELAX_PROFILE_RANKS", "FSDPTURBO_SYNC_DENSE_BUCKET_MB",
    "TASK_QUEUE_ENABLE", "RELAX_ROLLOUT_EXTRA_ENV_VARS", "RELAX_GENRM_EXTRA_ENV_VARS",
    "FSDPTURBO_ADMIN_KEY_FILE"
)
env.update({key: os.environ[key] for key in keys if key in os.environ})
# local-npu-multinode.sh resolves MASTER_ADDR to the head's HOST_IP inside the
# runtime env while the outer shell still carries the pod name; never overwrite it.
env.setdefault("MASTER_ADDR", os.environ["MASTER_ADDR"])
for key in list(os.environ):
    if key.startswith("CLEARML_"):
        env[key] = os.environ[key]
env["RAY_OVERRIDE_JOB_RUNTIME_ENV"] = "1"
env["RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES"] = "1"
print(json.dumps(runtime))
ENVJSON
)
cd "$RELAX"
serve shutdown -y --address="${RAY_API_SERVER_ADDRESS}"

ray job submit ${RAY_NO_WAIT:+--no-wait} --address="${RAY_API_SERVER_ADDRESS}" \
    --submission-id "${SUBMISSION_ID}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train \
    --resource '{"actor": [1, 128], "rollout": [1, 128]}' \
    --num-gpus-per-node 16 --colocate --max-staleness 0 \
    --skip-eval-before-train \
    "${BACKEND_ARGS[@]}" "${MEMORY_SNAPSHOT_ARGS[@]}" "${CKPT_ARGS[@]}" "${ROLLOUT_ARGS[@]}" \
    "${GRPO_ARGS[@]}" "${ROUTING_REPLAY_ARGS[@]}" "${SGLANG_ARGS[@]}" "${WANDB_ARGS[@]}" \
    "$@" \
    2>&1 | tee "${LOG_FILE}"
if [[ -n "${RAY_NO_WAIT}" ]]; then
    nohup ray job logs --address="${RAY_API_SERVER_ADDRESS}" --follow "${SUBMISSION_ID}" \
        >>"${LOG_FILE}" 2>&1 </dev/null &
    echo "$!" >"${LOG_FILE}.follower.pid"
fi
