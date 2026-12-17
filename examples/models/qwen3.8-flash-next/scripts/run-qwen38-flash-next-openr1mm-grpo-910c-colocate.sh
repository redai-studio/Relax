#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# qwen38-openr1mm, Megatron + SGLang colocate on 16 Ascend 910C NPUs per node.
# Set MODEL_DIR (HF checkpoint), SAVE_DIR (shared checkpoint root).
# Set DATA_DIR to the training dataset directory or PROMPT_DATA to the training file.
# On the head of an existing Ray cluster: NNODES=4 bash run-qwen38-flash-next-openr1mm-grpo-910c-colocate.sh submit
# On every pod of a new TorchJob: NNODES=4 bash run-qwen38-flash-next-openr1mm-grpo-910c-colocate.sh multinode
# DRY_RUN=1 prints the training arguments without starting Ray. RAY_NO_WAIT=1 submits asynchronously.
# SAVE_DIR is a shared checkpoint root. Reuse EXP_NAME to resume, change it for a new run.
set -eo pipefail
mode=${1:-submit}
case "$mode" in submit|multinode) ;; *) echo "Usage: $0 [submit|multinode]" >&2; exit 2 ;; esac
[[ $# -le 1 ]] || exit 2
RELAX=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)
export RELAX
NNODES=${NNODES:-${WORLD_SIZE:-4}}
NUM_NPUS=${NUM_NPUS:-16}
[[ $NNODES =~ ^[1-9][0-9]*$ && $NUM_NPUS == 16 ]] || { echo "Expected positive NNODES and NUM_NPUS=16" >&2; exit 2; }
TOTAL_NPUS=$((NNODES * NUM_NPUS))
DP_SIZE=$((TOTAL_NPUS / 4))
EP_SIZE=64
while (( TOTAL_NPUS % EP_SIZE )); do EP_SIZE=$((EP_SIZE / 2)); done
N_SAMPLES_PER_PROMPT=${N_SAMPLES_PER_PROMPT:-8}
NUM_ROLLOUT=${NUM_ROLLOUT:-200}
[[ $N_SAMPLES_PER_PROMPT =~ ^[1-9][0-9]*$ && $NUM_ROLLOUT =~ ^[1-9][0-9]*$ ]] || exit 2
if [[ -n ${GLOBAL_BATCH_SIZE:-} ]]; then
    [[ $GLOBAL_BATCH_SIZE =~ ^[1-9][0-9]*$ ]] || exit 2
    ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-$((GLOBAL_BATCH_SIZE / N_SAMPLES_PER_PROMPT))}
fi
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-64}
[[ $ROLLOUT_BATCH_SIZE =~ ^[1-9][0-9]*$ ]] || exit 2
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-$((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT))}
if (( GLOBAL_BATCH_SIZE != ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT || GLOBAL_BATCH_SIZE % DP_SIZE )); then
    echo "GBS must equal prompts x samples and be divisible by training DP=$DP_SIZE" >&2
    exit 2
fi
: "${MODEL_DIR:?Set MODEL_DIR to the HF checkpoint}"
PROMPT_DATA=${PROMPT_DATA:-${DATA_DIR:?Set DATA_DIR or PROMPT_DATA}/train-00000-of-00001_converted_noextract.parquet}
: "${SAVE_DIR:?Set SAVE_DIR to the shared checkpoint root}"
USE_ROLLOUT_ROUTING_REPLAY=${USE_ROLLOUT_ROUTING_REPLAY:-0}
EXP_NAME=${EXP_NAME:-qwen38-openr1mm-${NNODES}n-gbs${GLOBAL_BATCH_SIZE}-routereplay${USE_ROLLOUT_ROUTING_REPLAY}}
SAVE_INTERVAL=${SAVE_INTERVAL:-100}

# Non-interactive SSH can start with the system Python and an empty CANN environment.
export PATH="/usr/local/python3.12.15/bin:$PATH"
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null
source /usr/local/Ascend/cann-9.2.0/share/info/ascendnpu-ir/bin/set_env.sh >/dev/null
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 >/dev/null
qsa_vendor=${QWEN38_FUSED_TRAIN_OPP_PATH:-/usr/local/Ascend/cann-9.2.0/opp/vendors/qwen38_qsa_hc_transformer}
hm_vendor=/usr/local/hyper-multicore/lib/vendors/hyper_multicore_nn
export ASCEND_CUSTOM_OPP_PATH="$hm_vendor:$qsa_vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$hm_vendor/op_api/lib:$qsa_vendor/op_api/lib:/usr/local/hyper-multicore/shmem/lib:/usr/local/hyper-multicore/shmem/lib/shmem:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export MEGATRON=${MEGATRON:-/root/Megatron-LM}
export MINDSPEED=${MINDSPEED:-/root/MindSpeed}
export MEGATRON_BRIDGE_SRC=${MEGATRON_BRIDGE_SRC:-/root/Megatron-Bridge/src}
export PYTHONPATH="$RELAX:/root/MindSpeed-Bridge:$MEGATRON_BRIDGE_SRC:$MINDSPEED:$MEGATRON${PYTHONPATH:+:$PYTHONPATH}"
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
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME} TP_SOCKET_IFNAME=${TP_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}
export HCCL_CONNECT_TIMEOUT=1200 RAY_DEDUP_LOGS=0
# Colocated Megatron and SGLang communicators share each NPU.
export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-63000-63150}
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-64000-64150}
export ASCEND_COREDUMP_SIGNAL=none
export RAY_prestart_worker_first_driver=0 RAY_enable_worker_prestart=0
export MINDSPEED_BRIDGE_GDN_BACKEND=triton OMP_NUM_THREADS=2 HCCL_BUFFSIZE=1000
export RELAX_QWEN38_PLE_STREAMED=0 QWEN38_PLE_CPU_OFFLOAD=0 QWEN4_EXP_PLE_TABLE_IN_DCP=0
export QWEN4_EXP_MTP_INPUT_MASK=0 QWEN4_EXP_MHC_TEXT_GATED_RESIDUAL=0
export RELAX_MEGA_MOE=0 RELAX_QSA_UNION_G=0 RELAX_QSA_INDEXER_LOSS_COEFF=0
export SGLANG_USE_ATTN_TP_NGRAM=0 SGLANG_VLM_CACHE_SIZE_MB=0
export RELAX_QSA_MATCH_TRAINING_SCALE=1 RELAX_QWEN38_FP32_ROUTER=1

source "$RELAX/scripts/models/qwen38-flash-next.sh"

CKPT_ARGS=(
    --hf-checkpoint "$MODEL_DIR"
    --megatron-to-hf-mode bridge
    --load "$SAVE_DIR/$EXP_NAME"
    --save "$SAVE_DIR/$EXP_NAME"
    --save-interval "$SAVE_INTERVAL"
    --max-actor-ckpt-to-keep 2
)

SYSTEM_PROMPT="A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>"
ROLLOUT_ARGS=(
    --prompt-data "$PROMPT_DATA"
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
    --rollout-batch-size "$ROLLOUT_BATCH_SIZE"
    --n-samples-per-prompt "$N_SAMPLES_PER_PROMPT"
    --global-batch-size "$GLOBAL_BATCH_SIZE"
    --rollout-max-prompt-len 2048
    --rollout-max-response-len 8192
    --rollout-max-context-len 10240
    --rollout-temperature 1.0
    --balance-data
)
if [[ ${DYNAMIC_FILTER:-0} == 1 ]]; then
    ROLLOUT_ARGS+=(--dynamic-sampling-filter-path relax.engine.filters.dynamic_sampling_filters.check_reward_nonzero_std)
fi

PERF_ARGS=(
    --tensor-model-parallel-size 4
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --expert-model-parallel-size "${EP_SIZE}"
    --expert-tensor-parallel-size 1
    --sequence-parallel
    --moe-token-dispatcher-type alltoall
    --moe-grouped-gemm
    --micro-batch-size 1
    --use-dynamic-batch-size
    --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-10240}"
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list visual vision_model indexer 'ple[.]ple_embedding[.]weight$'
    --no-rope-fusion
    --seq-length 10240
    --log-probs-max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-10240}"
    --log-probs-chunk-size 2048
    --data-pad-size-multiplier 128
    --moe-router-score-function softmax
    --moe-token-drop-policy probs
    --attention-output-gate
    --moe-shared-expert-gate
    --no-gradient-accumulation-fusion
    --train-env-vars '{"HCCL_BUFFSIZE":"256"}'
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-6
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --clip-grad 1.0
    --use-precision-aware-optimizer
    --use-distributed-optimizer
    --no-store-param-remainders
)
if [[ ${CPU_OFFLOAD:-1} == 1 ]]; then
    OPTIMIZER_ARGS+=(--optimizer-cpu-offload --no-pin-cpu-grads --overlap-cpu-optimizer-d2h-h2d)
fi

GRPO_ARGS=(
    --advantage-estimator grpo
    --calculate-per-token-loss
    --eps-clip 0.2
    --eps-clip-high 0.28
    --entropy-coef 0.0
    --get-mismatch-metrics
    --use-tis
    --custom-tis-function-path relax.backends.megatron.loss.vanilla_tis_function
)

SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 16
    --sglang-device npu
    --sglang-attention-backend ascend
    --sglang-pp-size 1
    --sglang-dp-size 1
    --sglang-attn-dp-size 2
    --sglang-ep-size 16
    --sglang-moe-a2a-backend ascend_ops
    --sglang-moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}'
    --sglang-disable-shared-experts-fusion
    --sglang-disable-radix-cache
    --no-sglang-ple-offload-embedding
    --sglang-enable-weights-cpu-backup
    --sglang-mamba-ssm-dtype bfloat16
    --sglang-mem-fraction-static 0.8
    --sglang-context-length 10244
    --sglang-max-total-tokens 16384
    --sglang-chunked-prefill-size 4096
    --sglang-max-running-requests 16
    --sglang-router-policy round_robin
)

MISC_ARGS=(
    --bf16
    --attention-backend flash
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --moe-router-load-balancing-type none
    --moe-aux-loss-coeff 0.0
)

# ENABLE_MTP controls the training head only on 910C.
EXTRA_ARGS=()
if [[ ${ENABLE_MTP:-0} == 1 ]]; then
    EXTRA_ARGS+=(--enable-mtp-training --mtp-num-layers 1 --mtp-loss-scaling-factor 0.2
                 --mtp-detach-paths embedding backbone lm-head)
fi
if [[ $USE_ROLLOUT_ROUTING_REPLAY == 1 ]]; then EXTRA_ARGS+=(--use-rollout-routing-replay); fi

if [[ ${USE_CLEARML:-0} == 1 ]]; then
    EXTRA_ARGS+=(--use-metrics-service --use-clearml --tb-project-name "${PROJECT_NAME:-Relax/rl/openr1mm}" --tb-experiment-name "$EXP_NAME")
fi

TRAIN_ARGS=(
    --train-backend megatron --colocate --selective-offload --max-staleness 0 --use-health-check
    --actor-num-nodes "$NNODES" --actor-num-gpus-per-node 16 --num-gpus-per-node 16
    --resource "{\"actor\":[1,$TOTAL_NPUS],\"rollout\":[1,$TOTAL_NPUS]}"
    --num-data-storage-units "$NNODES"
    "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${ROLLOUT_ARGS[@]}"
    "${PERF_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${GRPO_ARGS[@]}"
    "${SGLANG_ARGS[@]}" "${MISC_ARGS[@]}" "${EXTRA_ARGS[@]}"
)

{ set +x; } 2>/dev/null
if [[ ${DRY_RUN:-0} != 1 && $mode == multinode ]]; then
    : "${MASTER_ADDR:?platform head hostname required}" "${POD_NAME:?platform pod name required}" "${HOST_IP:?pod IP required}"
    user_runtime=${RUNTIME_ENV_JSON:-'{}'}
    export WORLD_SIZE=$NNODES
    source "$RELAX/scripts/entrypoint/local-npu-multinode.sh"
    set +x
    [[ $POD_NAME == "$MASTER_ADDR" ]] || exit 0
    RUNTIME_ENV_JSON=$(jq -cn --argjson base "${RUNTIME_ENV_JSON:-'{}'}" --argjson user "$user_runtime" '$base * $user')
fi
# Pass the image paths and model controls explicitly to an already-running Ray cluster.
runtime=${RUNTIME_ENV_JSON:-'{}'}
# Keep an explicit job key, otherwise share one key across the driver and workers.
if [[ $mode == submit ]] && ! jq -e '.env_vars.SGLANG_ADMIN_API_KEY | length > 0' <<< "$runtime" >/dev/null; then
    export SGLANG_ADMIN_API_KEY="${SGLANG_ADMIN_API_KEY:-$(python3 -c 'import secrets; print(secrets.token_hex(32))')}"
    runtime=$(jq -c '.env_vars.SGLANG_ADMIN_API_KEY = $ENV.SGLANG_ADMIN_API_KEY' <<< "$runtime")
fi
forward_env=(
    RAY_prestart_worker_first_driver RAY_enable_worker_prestart
    MASTER_ADDR_IP ASCEND_COREDUMP_SIGNAL RAY_DEDUP_LOGS TOOLCHAIN_HOME CMAKE_PREFIX_PATH
    ASCEND_TOOLKIT_HOME ASCEND_TOOLKIT_LATEST_HOME ASCEND_RUNTIME_OPTIONS ATB_CXX_ABI
    ATB_OPSRUNNER_KERNEL_CACHE_LOCAL_COUNT ATB_OPSRUNNER_KERNEL_CACHE_GLOABL_COUNT
    ATB_STREAM_SYNC_EVERY_RUNNER_ENABLE ATB_STREAM_SYNC_EVERY_KERNEL_ENABLE ATB_STREAM_SYNC_EVERY_OPERATION_ENABLE
    ATB_COMPARE_TILING_EVERY_KERNEL ATB_MATMUL_SHUFFLE_K_ENABLE ATB_WORKSPACE_MEM_ALLOC_ALG_TYPE ATB_SHARE_MEMORY_NAME_SUFFIX
    ASCEND_AICPU_PATH ASCEND_CUSTOM_OPP_PATH ASCEND_HOME_PATH ASCEND_OPP_PATH ATB_HOME_PATH
    CUDA_DEVICE_MAX_CONNECTIONS GLOO_SOCKET_IFNAME HCCL_BUFFSIZE HCCL_CONNECT_TIMEOUT
    HCCL_HOST_SOCKET_PORT_RANGE HCCL_NPU_SOCKET_PORT_RANGE
    HCCL_SOCKET_IFNAME HF_HUB_OFFLINE LD_LIBRARY_PATH MCORE_QSA_SPARSE_BACKEND MEGATRON
    MEGATRON_BRIDGE_SRC MINDSPEED MINDSPEED_BRIDGE_GDN_BACKEND MINDSPEED_BRIDGE_GDN_USE_TORCH_CONV
    OMP_NUM_THREADS PATH PYTHONPATH PYTHONUNBUFFERED PYTORCH_NPU_ALLOC_CONF
    QWEN38_FUSED_TRAIN_OPP_PATH QWEN38_PLE_CPU_OFFLOAD QWEN4_EXP_MHC_TEXT_GATED_RESIDUAL
    QWEN4_EXP_MTP_INPUT_MASK QWEN4_EXP_PLE_TABLE_IN_DCP
    RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES RAY_OVERRIDE_JOB_RUNTIME_ENV RELAX
    RELAX_MEGA_MOE RELAX_QSA_INDEXER_LOSS_COEFF RELAX_QSA_MATCH_TRAINING_SCALE RELAX_QSA_UNION_G
    RELAX_QWEN38_FLA_CONV_CACHE_REUSE RELAX_QWEN38_FP32_ROUTER RELAX_QWEN38_PLE_STREAMED
    RELAX_QWEN38_QSA_COMMUNITY_BACKEND RELAX_QWEN38_QSA_FUSED_ATTENTION
    RELAX_QWEN38_QSA_FUSED_SELECTOR RELAX_QWEN38_QSA_LOCAL_QUERY RELAX_QWEN38_QSA_RECOMPUTE_REPLAY
    RELAX_QWEN38_QSA_SPARSE_BLOCKMASK
    SGLANG_MEMORY_SAVER_CUDA_GRAPH SGLANG_USE_ATTN_TP_NGRAM SGLANG_VLM_CACHE_SIZE_MB TMS_HOOK_MODE
    TP_SOCKET_IFNAME TRANSFORMERS_OFFLINE
)
if [[ ${USE_CLEARML:-0} == 1 ]]; then
    for key in ${!CLEARML_@}; do forward_env+=("$key"); done
fi
runtime=$(jq -c --args '
    .env_vars = ((.env_vars // {}) + ($ARGS.positional | map(. as $k | select($ENV[$k] != null) | {key:$k, value:$ENV[$k]}) | from_entries))
    | (.env_vars.MASTER_ADDR //= ($ENV.MASTER_ADDR // $ENV.MASTER_ADDR_IP // $ENV.HOST_IP))
    | .env_vars |= with_entries(select(.value != null))
    | .env_vars.RELAX_PROPAGATE_ENV_VARS = (((.env_vars.RELAX_PROPAGATE_ENV_VARS // "" | split(",")) + (.env_vars | keys)) | map(select(length > 0)) | unique | join(","))
' -- "${forward_env[@]}" <<< "$runtime")
if [[ ${DRY_RUN:-0} == 1 ]]; then
    display_runtime=$(jq -c '
        if .env_vars then
            .env_vars |= with_entries(
                if .key == "SGLANG_ADMIN_API_KEY" or (.key | startswith("CLEARML_")) then .value = "***" else . end
            )
        else . end
    ' <<< "$runtime")
    jq -n --argjson runtime_env "$display_runtime" --args '{runtime_env:$runtime_env, argv:$ARGS.positional}' -- python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
    exit 0
fi
LOG_DIR=${LOG_DIR:-$SAVE_DIR/logs}
mkdir -p "$LOG_DIR"
ray_args=(--address "${RAY_DASHBOARD_ADDRESS:-http://127.0.0.1:8265}" --runtime-env-json "$runtime")
if [[ ${RAY_NO_WAIT:-0} == 1 ]]; then ray_args+=(--no-wait); fi
ray job submit "${ray_args[@]}" -- python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}" \
    2>&1 | tee "$LOG_DIR/$EXP_NAME-$(date +%Y%m%d-%H%M%S).log"
