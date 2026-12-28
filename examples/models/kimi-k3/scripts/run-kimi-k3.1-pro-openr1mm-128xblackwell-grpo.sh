#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# GPU profile: 280G Blackwell per GPU.
#
# Full-parameter Kimi-K3.1-Pro GRPO on 128 or 256 x 280G Blackwell GPUs, actor/rollout colocated.
# Training default: TP2/PP4 (23+24+24+22)/CP4/ETP1 with auto EP (32 on 128 GPUs, 64 on 256 GPUs),
# keeping TP*CP=8 intra-node NVLink, CPU optimizer offload (chunked opt-in), and TileLang DSA reuse.
# Rollout: 16-GPU SGLang v1.0.0 engines (8 on 128 GPUs, 16 on 256 GPUs) with attention TP8/DP2 and MoE EP16.
# Requires the current SGLang MXFP4 reload patch on EVERY node.
# Source env.sh, then submit through scripts/entrypoint/ray-job.sh.
# DRY_RUN=1 bash <this-script> prints arguments without touching Ray.
# Initialize from HF_CHECKPOINT by default; LOAD_DIR enables checkpoint recovery.

set -eo pipefail
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RELAX_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." &>/dev/null && pwd)"
MODEL_CONFIG_DIR="${MODEL_CONFIG_DIR:-${RELAX_ROOT}/scripts/models}"
source "${MODEL_CONFIG_DIR}/kimi-k3.1-pro.sh"

NUM_GPUS="${NUM_GPUS:-128}"
TP_SIZE="${TP_SIZE:-2}"
PP_SIZE="${PP_SIZE:-4}"
PP_FIRST_LAYERS="${PP_FIRST_LAYERS:-23}"
PP_LAST_LAYERS="${PP_LAST_LAYERS:-22}"
CP_SIZE="${CP_SIZE:-4}"
ETP_SIZE="${ETP_SIZE:-1}"
EP_SIZE="${EP_SIZE:-$((NUM_GPUS / (PP_SIZE * ETP_SIZE)))}"
if (( NUM_GPUS % (TP_SIZE * PP_SIZE * CP_SIZE) != 0 )); then
    echo "Invalid parallelism: NUM_GPUS=${NUM_GPUS} must be divisible by TP*PP*CP=$((TP_SIZE * PP_SIZE * CP_SIZE))" >&2
    exit 1
fi
if (( EP_SIZE < 1 || NUM_GPUS % (ETP_SIZE * EP_SIZE * PP_SIZE) != 0 )); then
    echo "Invalid expert parallelism: NUM_GPUS=${NUM_GPUS} must be divisible by ETP*EP*PP=$((ETP_SIZE * EP_SIZE * PP_SIZE))" >&2
    exit 1
fi

HF_CHECKPOINT="${HF_CHECKPOINT:-${MODEL_DIR:?Set MODEL_DIR to the HF model directory}/${KIMI_MODEL_SUBDIR:-Kimi-K3.1-Pro}}"
PROMPT_SET="${PROMPT_SET:-${DATA_DIR:?Set DATA_DIR to the prepared dataset directory}/multimodal-open-r1-8k-verified/data/train-00000-of-00001_converted_noextract.parquet}"
now=$(date '+%Y-%m-%d-%H-%M-%S')
EXP_NAME="${EXP_NAME:-kimi-k3.1-pro-openr1mm-grpo-${NUM_GPUS}xblackwell-280g}"
PROJECT_NAME="${PROJECT_NAME:-Relax/rl/kimi-k3.1-pro-openr1mm}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}/${EXP_NAME}}"
LOAD_DIR="${LOAD_DIR:-${CHECKPOINT_DIR}}"
SAVE_OPTIMIZER="${SAVE_OPTIMIZER:-1}"
SYSTEM_PROMPT="A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer here </answer>"

CKPT_ARGS=(
    --hf-checkpoint "${HF_CHECKPOINT}"
    --trust-remote-code
    --megatron-to-hf-mode bridge
    --save "${CHECKPOINT_DIR}"
    --save-interval "${SAVE_INTERVAL:-200}"
    --max-actor-ckpt-to-keep "${MAX_ACTOR_CKPT_TO_KEEP:-1}"
)
if [ "${SAVE_OPTIMIZER}" = "0" ]; then
    CKPT_ARGS+=(--no-save-optim)
fi
if [ -n "${LOAD_DIR}" ]; then
    CKPT_ARGS+=(--load "${LOAD_DIR}")
    if [ "${SAVE_OPTIMIZER}" != "0" ]; then
        CKPT_ARGS+=(--use-checkpoint-opt-param-scheduler)
    fi
fi
if [ "${USE_KL_LOSS:-0}" = "1" ]; then
    CKPT_ARGS+=(--ref-load "${REF_LOAD:-${HF_CHECKPOINT}}")
fi
# Routed weight updates are enabled by default; set to 0 to use broadcast.
if [ "${COLOCATE_EXPERT_WEIGHT_ROUTING:-1}" = "1" ]; then
    CKPT_ARGS+=(--colocate-expert-weight-routing)
fi
if [ -n "${DUMP_DETAILS:-}" ]; then
    CKPT_ARGS+=(--dump-details "${DUMP_DETAILS}")
fi

EFFECTIVE_MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-8192}"
ROLLOUT_ARGS=(
    --prompt-data "${PROMPT_SET}"
    --input-key prompt
    --label-key label
    --multimodal-keys '{"image":"image"}'
    --system-prompt "${SYSTEM_PROMPT}"
    --apply-chat-template
    --rollout-shuffle
    --balance-data
    --custom-rm-path examples.models.kimi-k3.rewards.openr1mm.reward_func
    # --dynamic-sampling-filter-path relax.engine.filters.dynamic_sampling_filters.check_reward_nonzero_std
    # --over-sampling-batch-size "${OVER_SAMPLING_BATCH_SIZE:-128}"
    --num-rollout "${NUM_ROLLOUT:-200}"
    --rollout-batch-size "${ROLLOUT_BATCH_SIZE:-64}"
    --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT:-8}"
    --global-batch-size "${GLOBAL_BATCH_SIZE:-512}"
    --rollout-max-response-len "${EFFECTIVE_MAX_RESPONSE_LEN}"
    --rollout-temperature 1.0
    --image-max-token-num "${IMAGE_MAX_TOKEN_NUM:-1024}"
    --rollout-health-check-timeout 120
)
if [ -n "${MAX_PROMPT_LEN:-}" ]; then
    ROLLOUT_ARGS+=(--rollout-max-prompt-len "${MAX_PROMPT_LEN}")
elif [ -n "${ROLLOUT_MAX_CONTEXT_LEN:-}" ]; then
    DERIVED_MAX_PROMPT_LEN=$((ROLLOUT_MAX_CONTEXT_LEN - EFFECTIVE_MAX_RESPONSE_LEN))
    if (( DERIVED_MAX_PROMPT_LEN <= 0 )); then
        echo "Invalid context budget: ROLLOUT_MAX_CONTEXT_LEN=${ROLLOUT_MAX_CONTEXT_LEN} must exceed MAX_RESPONSE_LEN=${EFFECTIVE_MAX_RESPONSE_LEN}" >&2
        exit 1
    fi
    ROLLOUT_ARGS+=(--rollout-max-prompt-len "${DERIVED_MAX_PROMPT_LEN}")
else
    ROLLOUT_ARGS+=(--rollout-max-prompt-len 2048)
fi

CONTEXT_ARGS=()
if [ -n "${ROLLOUT_MAX_CONTEXT_LEN:-}" ]; then
    ROLLOUT_ARGS+=(--rollout-max-context-len "${ROLLOUT_MAX_CONTEXT_LEN}")
    CONTEXT_ARGS+=(--seq-length "${SEQ_LENGTH:-${ROLLOUT_MAX_CONTEXT_LEN}}")
fi

# Keep CPU offload default for colocated --selective-offload safety; chunked offload is opt-in.
OPTIMIZER_OFFLOAD_MODE="${OPTIMIZER_OFFLOAD_MODE:-cpu}"
if [ "${OPTIMIZER_OFFLOAD_MODE}" = "chunked" ]; then
    OFFLOAD_ARGS=(
        --chunked-optimizer-state-offload
        --optimizer-state-offload-fraction "${OPTIMIZER_STATE_OFFLOAD_FRACTION:-${OPTIMIZER_OFFLOAD_FRACTION:-0.6}}"
        --optimizer-state-offload-chunk-size-mb "${OPTIMIZER_STATE_OFFLOAD_CHUNK_SIZE_MB:-2048}"
        --selective-offload
        --use-precision-aware-optimizer
        --store-param-remainders
        --main-grads-dtype "${MAIN_GRADS_DTYPE:-bf16}"
        --exp-avg-dtype "${EXP_AVG_DTYPE:-bf16}"
        --exp-avg-sq-dtype "${EXP_AVG_SQ_DTYPE:-bf16}"
    )
elif [ "${OPTIMIZER_OFFLOAD_MODE}" = "cpu" ]; then
    OFFLOAD_ARGS=(
        --optimizer-cpu-offload
        --optimizer-offload-fraction "${OPTIMIZER_OFFLOAD_FRACTION:-0.9}"
        --selective-offload
        --overlap-cpu-optimizer-d2h-h2d
        --use-precision-aware-optimizer
        --main-grads-dtype "${MAIN_GRADS_DTYPE:-bf16}"
        --no-pin-cpu-grads
        --no-pin-cpu-params
    )
else
    echo "Unsupported OPTIMIZER_OFFLOAD_MODE=${OPTIMIZER_OFFLOAD_MODE} (expected chunked or cpu)" >&2
    exit 1
fi

# Clear inherited allocator settings before constructing TRAIN_ENV_VARS and RUNTIME_ENV_JSON.
unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF
DSA_KERNEL_BACKEND="${DSA_KERNEL_BACKEND:-tilelang}"
export TRAIN_ENV_VARS
TRAIN_ENV_VARS=$(DSA_KERNEL_BACKEND="${DSA_KERNEL_BACKEND}" python3 - <<'PYENV'
import json, os
use_tilelang = os.environ.get("DSA_KERNEL_BACKEND", "tilelang") == "tilelang"
values = {
    "FLA_CACHE_RESULTS": "1",
    "FLA_TILELANG": "0",
    "OPEN_TRAINING_MXFP4_FAKE_QAT_FLAG": "1",
    "TORCHINDUCTOR_COMPILE_THREADS": "1",
    # Empty allocator settings override inherited expandable segments under TMS.
    "PYTORCH_ALLOC_CONF": "",
    "PYTORCH_CUDA_ALLOC_CONF": "",
    "RELAX_KIMI_K3_FUSED_SITU": "1",
    "RELAX_KIMI_K3_FUSED_ATTN_RES": "1",
    "RELAX_KIMI_K3_EXPERT_SPLIT": "1",
    "RELAX_KIMI_K31_DSA_SELECTION_REUSE": "1" if use_tilelang else "0",
    "RELAX_KIMI_K31_DSA_FUSED_INDEXER": "1" if use_tilelang else "0",
    "RELAX_KIMI_K31_DSA_QUERY_CHUNK_SIZE": "8192",
    "RELAX_LOGPROB_FAST_PATH": "1",
    "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
    "NVTE_FWD_LAYERNORM_SM_MARGIN": "16",
    "NVTE_BWD_LAYERNORM_SM_MARGIN": "16",
}
no_inherit = {"PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"}
values = {key: (default if key in no_inherit else os.environ.get(key, default)) for key, default in values.items()}
if os.environ.get("RELAX_INLINE_OLD_LOG_PROBS"):
    values["RELAX_INLINE_OLD_LOG_PROBS"] = os.environ["RELAX_INLINE_OLD_LOG_PROBS"]
values.update(json.loads(os.environ.get("TRAIN_ENV_VARS") or "{}"))
print(json.dumps(values))
PYENV
)

PERF_ARGS=(
    --tensor-model-parallel-size "${TP_SIZE}"
    --sequence-parallel
    --pipeline-model-parallel-size "${PP_SIZE}"
    --decoder-first-pipeline-num-layers "${PP_FIRST_LAYERS}"
    --decoder-last-pipeline-num-layers "${PP_LAST_LAYERS}"
    --context-parallel-size "${CP_SIZE}"
    --linear-cp-mode headwise
    --cp-partition-mode zigzag
    --expert-model-parallel-size "${EP_SIZE}"
    --expert-tensor-parallel-size "${ETP_SIZE}"
    --overlap-grad-reduce
    --overlap-param-gather
    --overlap-dispatch-backward-with-experts-wgrad
    --moe-router-fusion
    --calculate-per-token-loss
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --use-dynamic-batch-size
    --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-16384}"
    --log-probs-max-tokens-per-gpu "${LOG_PROBS_MAX_TOKENS_PER_GPU:-${MAX_TOKENS_PER_GPU:-16384}}"
    --data-pad-size-multiplier "${DATA_PAD_SIZE_MULTIPLIER:-1024}"
    # Retain plain alltoall path without DeepEP/NVSHMEM.
    --moe-token-dispatcher-type alltoall
    "${OFFLOAD_ARGS[@]}"
    # Colocated sleep() clears HBM between steps; level 0 avoids per-microbatch cache flushes.
    --empty-unused-memory-level "${EMPTY_UNUSED_MEMORY_LEVEL:-0}"
    --keep-train-process-groups
    --dsa-kernel-backend "${DSA_KERNEL_BACKEND}"
    "${CONTEXT_ARGS[@]}"
    --train-env-vars "${TRAIN_ENV_VARS}"
)
if [ "${USE_KL_LOSS:-0}" != "1" ]; then
    PERF_ARGS+=(--disable-weights-backuper)
fi

GRPO_ARGS=(
    --advantage-estimator grpo
    --kl-coef 0.0
    --kl-loss-coef "${KL_LOSS_COEF:-0.0}"
    --entropy-coef 0.0
    --eps-clip 0.2
    --eps-clip-high 0.28
    --use-tis
)
if [ "${USE_KL_LOSS:-0}" = "1" ]; then
    GRPO_ARGS=(
        --advantage-estimator grpo
        --use-kl-loss
        --kl-coef 0.0
        --kl-loss-coef "${KL_LOSS_COEF:-0.003}"
        --kl-loss-type "${KL_LOSS_TYPE:-low_var_kl}"
        --entropy-coef 0.0
        --eps-clip 0.2
        --eps-clip-high 0.28
        --use-tis
    )
fi

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr "${LR:-1e-6}"
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --clip-grad 1.0
)

SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 16
    --sglang-attn-dp-size 2
    --sglang-ep-size 16
    --sglang-moe-runner-backend flashinfer_mxfp4
    --sglang-moe-a2a-backend none
    # The initial full actor push supplies real weights before the first rollout.
    --sglang-load-format "${SGLANG_LOAD_FORMAT:-dummy}"
    --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC:-0.7}"
    # Validation observed 74 concurrent requests on one engine, falling back to eager at 64.
    --sglang-cuda-graph-max-bs "${SGLANG_CUDA_GRAPH_MAX_BS:-128}"
    --sglang-server-concurrency "${SGLANG_SERVER_CONCURRENCY:-256}"
    --sglang-watchdog-timeout 3600
)
if [ -n "${ROLLOUT_MAX_CONTEXT_LEN:-}" ]; then
    SGLANG_ARGS+=(--sglang-context-length "${SGLANG_CONTEXT_LENGTH:-${ROLLOUT_MAX_CONTEXT_LEN}}")
fi

METRICS_ARGS=(
    --use-tensorboard
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${EXP_NAME}-${now}"
)
if [ "${USE_CLEARML:-1}" = 1 ]; then
    METRICS_ARGS+=(--use-clearml)
fi

TRAIN_ARGS=(
    --resource "{\"actor\": [1, ${NUM_GPUS}], \"rollout\": [1, ${NUM_GPUS}]}"
    --num-gpus-per-node 8
    --colocate
    --max-staleness 0
    --num-data-storage-units 16
    --use-health-check
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --attention-backend flash
    --update-weight-buffer-size "${UPDATE_WEIGHT_BUFFER_SIZE:-8589934592}"
    "${MODEL_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${ROLLOUT_ARGS[@]}"
    "${PERF_ARGS[@]}"
    "${GRPO_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    "${SGLANG_ARGS[@]}"
    "${METRICS_ARGS[@]}"
    "$@"
)

if [ "${DRY_RUN:-0}" = 1 ]; then
    printf '%q ' python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
    printf '\n'
    exit 0
fi

if [ -z "${RELAX_ENTRYPOINT_MODE:-}" ]; then
    source "${RELAX_ROOT}/scripts/entrypoint/ray-job.sh"
fi

# Also clear inherited allocator settings in the driver and rollout workers.
unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF
RUNTIME_ENV_JSON=$(python3 - <<'PY'
import json
import os
runtime = json.loads(os.environ['RUNTIME_ENV_JSON'])
runtime.setdefault('env_vars', {}).update({
    'PYTORCH_ALLOC_CONF': '',
    'PYTORCH_CUDA_ALLOC_CONF': '',
    'TORCHINDUCTOR_COMPILE_THREADS': '1',
    'NVIDIA_TF32_OVERRIDE': os.environ.get('NVIDIA_TF32_OVERRIDE', '1'),
    # Explicitly enable bounded model-save staging for this RL recipe.
    'MEGATRON_SYNC_SAVE_BOUNDED_STAGING': os.environ.get('MEGATRON_SYNC_SAVE_BOUNDED_STAGING', '1'),
    'MEGATRON_SYNC_SAVE_STAGE_BYTES': os.environ.get('MEGATRON_SYNC_SAVE_STAGE_BYTES', '1073741824'),
    # Initial full sync exceeds Serve's user-event-loop probe timeout.
    # Keep probes responsive while synchronous service methods wait on Ray.
    'RAY_SERVE_RUN_SYNC_IN_THREADPOOL': '1',
})
env = runtime['env_vars']
propagate = env.get('RELAX_PROPAGATE_ENV_VARS', '').split(',')
env['RELAX_PROPAGATE_ENV_VARS'] = ','.join(dict.fromkeys(
    name for name in [*propagate, 'NVIDIA_TF32_OVERRIDE', 'MEGATRON_SYNC_SAVE_BOUNDED_STAGING', 'MEGATRON_SYNC_SAVE_STAGE_BYTES'] if name
))
print(json.dumps(runtime))
PY
)
export RUNTIME_ENV_JSON

mkdir -p "${RELAX_ROOT}/log"
RAY_SUBMIT_ARGS=()
if [ "${RAY_NO_WAIT}" = "1" ]; then
    RAY_SUBMIT_ARGS+=(--no-wait)
fi
ray job submit "${RAY_SUBMIT_ARGS[@]}" \
    --address="${RAY_DASHBOARD_ADDRESS:-http://127.0.0.1:8265}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}" \
    2>&1 | tee "${RELAX_ROOT}/log/${EXP_NAME}-${now}.log"
