#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Kimi K3.1 Pro OpenR1-MM GRPO on an existing 32-host Ray cluster.
# 256 physical 910C cards = 512 logical NPUs, shared by training and two PP2 engines.
# On the head, initialize CANN/ATB and Python 3.12. Mount Relax and its dependencies
# at the same paths on all workers. Use the Kimi FSDPTurbo and PP2 SGLang patches
# plus sglang_router 0.3.2+slime.dpaware for rollout routing replay.
# Export MODEL_DIR and DATA_DIR (or HF_CHECKPOINT and DATA_PATH directly).
# For submission also set RAY_DASHBOARD_ADDRESS, FSDPTURBO_ADMIN_KEY_FILE,
# HCCL_SOCKET_IFNAME and the cluster's HCCL_NPU_SOCKET_PORT_RANGE.
# DRY_RUN=1 bash scripts/training/multimodal/run-kimi-k31-pro-openr1mm-256x910c-pp2-cp8.sh
set -eo pipefail
{ set +x; } 2>/dev/null

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
source "$RELAX/scripts/entrypoint/runtime-env-npu.sh"

NNODES=32
NUM_GPUS_PER_NODE=16
TOTAL_DEVICES=$((NNODES * NUM_GPUS_PER_NODE))
TURBO_CONFIG="${TURBO_CONFIG:-$RELAX/configs/turbo_config/kimi_k31_pro_rl_pp2_cp8.yaml}"
HF_CHECKPOINT="${HF_CHECKPOINT:-${MODEL_DIR:?Set MODEL_DIR to the parent of kimi31-bf16}/kimi31-bf16}"
DATA_PATH="${DATA_PATH:-${DATA_DIR:?Set DATA_DIR to the OpenR1-MM data directory}/train-00000-of-00001_converted_noextract.parquet}"
PROJECT_NAME="${PROJECT_NAME:-Relax/rl/openr1mm-910c}"
EXP_NAME="${EXP_NAME:-kimi-k31-pro-openr1mm-256x910c-pp2-cp8}"
now="$(date +%Y%m%d-%H%M%S)"
[[ ${DRY_RUN:-0} =~ ^[01]$ ]] || { echo "DRY_RUN must be 0 or 1" >&2; exit 2; }
[[ $EXP_NAME =~ ^[a-zA-Z0-9_-][a-zA-Z0-9._-]*$ ]] || { echo "Invalid EXP_NAME" >&2; exit 2; }

ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-8}"
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-8}"
GLOBAL_BATCH_SIZE=$((ROLLOUT_BATCH_SIZE * SAMPLES_PER_PROMPT))
if (( GLOBAL_BATCH_SIZE <= 0 || GLOBAL_BATCH_SIZE % (TOTAL_DEVICES / 8) != 0 )); then
    echo "CP8 requires a positive global batch divisible by 64" >&2
    exit 2
fi
MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-2048}"
MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-8192}"
MAX_CONTEXT_LEN="${MAX_CONTEXT_LEN:-$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))}"
USE_ROLLOUT_ROUTING_REPLAY="${USE_ROLLOUT_ROUTING_REPLAY:-1}"
if [[ "$USE_ROLLOUT_ROUTING_REPLAY" == 1 ]]; then
    NUM_DATA_STORAGE_UNITS="${NUM_DATA_STORAGE_UNITS:-16}"
else
    NUM_DATA_STORAGE_UNITS="${NUM_DATA_STORAGE_UNITS:-1}"
fi

# Keep the training allocator and extension cache separate from SGLang's.
TRAIN_ENV_VARS="$(python3 - "${FSDP_XDG_CACHE_HOME:-$HOME/.cache/fsdp_py312_cann920}" <<'PY'
import json
import sys

print(json.dumps({
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "XDG_CACHE_HOME": sys.argv[1],
    "RELAX_DEFER_MEGATRON_BOOTSTRAP": "0",
    "RELAX_KIMI_FAST_SHARDED_LOAD": "1",
    "RELAX_KIMI_LOAD_EXPERT_BACKEND": "auto",
    "RELAX_KIMI_LOAD_DENSE_BACKEND": "gloo",
}, separators=(",", ":")))
PY
)"

RESOURCE_ARGS=(
    --resource "{\"actor\":[1,$TOTAL_DEVICES],\"rollout\":[1,$TOTAL_DEVICES]}"
    --nnodes "$NNODES"
    --num-gpus-per-node "$NUM_GPUS_PER_NODE"
    --colocate
    --offload-rollout
    --max-staleness 0
    --num-data-storage-units "$NUM_DATA_STORAGE_UNITS"
    --train-backend fsdp_turbo
    --turbo-config "$TURBO_CONFIG"
    --train-env-vars "$TRAIN_ENV_VARS"
    --distributed-timeout-minutes 120
)

# Match the no-checkpoint run. LOAD_DIR optionally restores weights only.
CKPT_ARGS=(
    --hf-checkpoint "$HF_CHECKPOINT"
    --no-save-optim
    --no-load-optim
)
if [[ -n ${LOAD_DIR:-} ]]; then
    CKPT_ARGS+=(--load "$LOAD_DIR")
fi

GRPO_ARGS=(
    --loss-type policy_loss
    --advantage-estimator grpo
    --calculate-per-token-loss
    --kl-coef 0.0
    --kl-loss-coef 0.0
    --entropy-coef 0.0
    --eps-clip 0.2
    --eps-clip-high 0.28
    --use-tis
    --tis-clip 2
    --tis-clip-low 0
    --log-probs-chunk-size=-1
    --micro-batch-size 1
    --use-dynamic-batch-size
    --max-tokens-per-gpu 16384
    --log-probs-max-tokens-per-gpu 16384
    --data-pad-size-multiplier 1024
    --balance-data
    --seed 1234
    --freeze-params-name-list '[.]self_attn[.]indexer[.]'
)

SYSTEM_PROMPT="A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>"

ROLLOUT_ARGS=(
    --prompt-data "$DATA_PATH"
    --input-key prompt
    --label-key label
    --multimodal-keys '{"image":"image"}'
    --system-prompt "$SYSTEM_PROMPT"
    --apply-chat-template
    --image-max-token-num 1024
    --rollout-shuffle
    --custom-rm-path examples.models.kimi-k3.rewards.openr1mm.reward_func
    --reward-max-concurrency 64
    --reward-num-workers 16
    --num-rollout "${NUM_ROLLOUT:-200}"
    --rollout-batch-size "$ROLLOUT_BATCH_SIZE"
    --n-samples-per-prompt "$SAMPLES_PER_PROMPT"
    --global-batch-size "$GLOBAL_BATCH_SIZE"
    --rollout-max-prompt-len "$MAX_PROMPT_LEN"
    --rollout-max-response-len "$MAX_RESPONSE_LEN"
    --rollout-max-context-len "$MAX_CONTEXT_LEN"
    --rollout-temperature "${ROLLOUT_TEMPERATURE:-1.0}"
)
if [[ "$USE_ROLLOUT_ROUTING_REPLAY" == 1 ]]; then
    ROLLOUT_ARGS+=(
        --use-rollout-routing-replay
        --routing-replay-num-layers 93
        --routing-replay-topk 16
        --routing-replay-log-steps 3
    )
fi

SYNC_ARGS=(
    --update-weight-buffer-size "${UPDATE_WEIGHT_BUFFER_SIZE:-8589934592}"
)
if [[ ${USE_SHARD_P2P_WEIGHT_SYNC:-1} == 1 ]]; then
    SYNC_ARGS+=(
        --use-shard-p2p-weight-sync
        --shard-p2p-staging-buffer-size "${SHARD_P2P_STAGING_BUFFER_SIZE:-256}"
    )
fi

# Each engine spans 16 hosts. TP128 is inferred from 256 ranks / PP2.
SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 256
    --sglang-pp-size 2
    --sglang-dp-size 1
    --sglang-attn-dp-size 8
    --sglang-enable-dp-lm-head
    --sglang-enable-shared-experts-attn-tp
    --sglang-enable-dense-mlp-attn-tp
    --sglang-moe-a2a-backend deepep
    --sglang-deepep-mode auto
    --sglang-ep-size 128
    --sglang-device npu
    --sglang-dtype bfloat16
    --sglang-load-format dummy
    --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC:-0.58}"
    --sglang-attention-backend ascend
    --sglang-mm-attention-backend sdpa
    --sglang-sampling-backend ascend
    --sglang-enable-multimodal
    --sglang-disable-custom-all-reduce
    --sglang-disable-prefill-cuda-graph
    --sglang-context-length "$MAX_CONTEXT_LEN"
    --sglang-max-running-requests 128
    --sglang-max-mamba-cache-size 512
    --sglang-chunked-prefill-size 65536
    --sglang-max-prefill-tokens 16384
    --sglang-dist-timeout 3600
    --sglang-watchdog-timeout 7200
    --sglang-cuda-graph-max-bs-decode 128
    --sglang-mm-preprocess-cache-size-mb 8192
)

LOGGING_ARGS=()
if [[ ${USE_CLEARML:-1} == 1 ]]; then
    LOGGING_ARGS+=(
        --use-clearml
        --use-metrics-service
        --tb-project-name "$PROJECT_NAME"
        --tb-experiment-name "$EXP_NAME-$now"
    )
fi

TRAIN_ARGS=(
    "${RESOURCE_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${GRPO_ARGS[@]}"
    "${ROLLOUT_ARGS[@]}"
    "${SYNC_ARGS[@]}"
    "${SGLANG_ARGS[@]}"
    "${LOGGING_ARGS[@]}"
    "$@"
)

# Use the patched checkouts when supplied, otherwise use the initialized image.
python_paths="${ROUTER_R3_PYTHON:+$ROUTER_R3_PYTHON:}$RELAX"
python_paths+="${FSDPTURBO_ROOT:+:$FSDPTURBO_ROOT}"
python_paths+="${SGLANG_ENV_DIR:+:$SGLANG_ENV_DIR:$SGLANG_ENV_DIR/deps}"
python_paths+="${MEGATRON_BRIDGE_SRC:+:$MEGATRON_BRIDGE_SRC}${MINDSPEED:+:$MINDSPEED}${MEGATRON:+:$MEGATRON}"
export PYTHONPATH="$python_paths${PYTHONPATH:+:$PYTHONPATH}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${HCCL_SOCKET_IFNAME:-}}"
export TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME:-${HCCL_SOCKET_IFNAME:-}}"
export RAY_OVERRIDE_JOB_RUNTIME_ENV=1
RECIPE_ENV=(
    PYTHONDONTWRITEBYTECODE=1
    RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
    no_proxy=127.0.0.1,localhost
    NO_PROXY=127.0.0.1,localhost
    HCCL_CONNECT_TIMEOUT=1200
    HCCL_EXEC_TIMEOUT=1800
    HCCL_OP_EXPANSION_MODE=AIV
    HCCL_BUFFSIZE=300
    DEEPEP_HCCL_BUFFSIZE=1800
    PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
    TASK_QUEUE_ENABLE=1
    CPU_AFFINITY_CONF=2
    MULTI_STREAM_MEMORY_REUSE=1
    OMP_NUM_THREADS=8
    MKL_NUM_THREADS=8
    TORCH_COMPILE_DISABLE=1
    TORCHDYNAMO_DISABLE=1
    TMS_HOOK_MODE=preload
    SGLANG_SET_CPU_AFFINITY=1
    STREAMS_PER_DEVICE=32
    SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1
    SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0
    SGLANG_PP_LAYER_PARTITION=48,45
    SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1
    SGLANG_DROP_CKPT_CACHE_AFTER_MODEL_INIT=1
    SGLANG_HEALTH_CHECK_TIMEOUT=90
    SGLANG_OPT_FUSE_MHC_POST_PRE=0
    SGLANG_NPU_SLEEP_COMM=1
    SGLANG_MEMORY_SAVER_CUDA_GRAPH=false
    FSDPTURBO_SYNC_CPU_SHM=1
    FSDPTURBO_SYNC_DENSE_BUCKET_MB=256
    RELAX_FSDPTURBO_WEIGHT_SWITCH_TIMING=1
    RELAX_FSDPTURBO_WEIGHT_SWITCH_MEMORY=1
    RELAX_SFT_ROUTER_FP32=1
)
if [[ -n ${FSDPTURBO_ADMIN_KEY_FILE:-} ]]; then
    RECIPE_ENV+=("FSDPTURBO_ADMIN_KEY_FILE=$FSDPTURBO_ADMIN_KEY_FILE")
fi

if [[ ${DRY_RUN:-0} == 1 ]]; then
    runtime="$(merge_910c_recipe_runtime_env 1 "${RECIPE_ENV[@]}")"
    emit_910c_dry_run_json "$runtime" python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
    exit 0
fi

: "${RAY_DASHBOARD_ADDRESS:?Set RAY_DASHBOARD_ADDRESS to the Ray Jobs HTTP address}"
: "${HCCL_SOCKET_IFNAME:?Set HCCL_SOCKET_IFNAME to the 910C communication interface}"
: "${FSDPTURBO_ADMIN_KEY_FILE:?Set FSDPTURBO_ADMIN_KEY_FILE to a private file shared by every node}"
for file in "$HF_CHECKPOINT/config.json" "$HF_CHECKPOINT/model.safetensors.index.json" \
            "$DATA_PATH" "$TURBO_CONFIG" "$FSDPTURBO_ADMIN_KEY_FILE"; do
    if [[ ! -f "$file" || ! -r "$file" || ! -s "$file" ]]; then
        echo "Missing, unreadable or empty file: $file" >&2
        exit 1
    fi
done

# A missing dashboard must never trigger local Ray startup or process cleanup.
ray job list --address="$RAY_DASHBOARD_ADDRESS" >/dev/null
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
RUNTIME_ENV_JSON="$(merge_910c_recipe_runtime_env 0 "${RECIPE_ENV[@]}")"
mkdir -p "$SCRIPT_DIR/log"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="$RAY_DASHBOARD_ADDRESS" \
    ${SUBMISSION_ID:+--submission-id "$SUBMISSION_ID"} \
    ${WORKING_DIR:+--working-dir "$WORKING_DIR"} \
    --runtime-env-json="$RUNTIME_ENV_JSON" \
    -- python3 -m relax.entrypoints.train \
    "${TRAIN_ARGS[@]}" \
    2>&1 | tee "$SCRIPT_DIR/log/$EXP_NAME-$now.log"
