#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Full 45-layer GLM-5.3-Flash BF16 multimodal OpenR1MM Colocate GRPO with R3
# on 8x8 H800 / H800Z (64 GPUs), 6k response context (reasoning_effort=low):
#   - Dataset & Eval: OpenR1MM {train,eval}.parquet (non-streaming,
#     rollout-seed 42, seed 1234, holdout eval every 10 steps at temp=0)
#   - Context & Thinking: prompt=2048, response=6144, context=8192,
#     reasoning_effort=low, short <answer> system prompt, strict final-answer RM
#   - R3 & Alignment: --use-rollout-routing-replay, no --moe-router-fusion,
#     no --use-tis, --true-on-policy-mode (inline log_probs), --get-mismatch-metrics
#   - Rollout SGLang: 4x16-GPU pure TP16/DP1/EP16 (moe_a2a=none, no DeepEP/DeepGEMM),
#     mem_fraction=0.80, mamba_full_memory_ratio=0.9, cache_aware, Shard P2P
set -eo pipefail
export RAY_NO_WAIT="${RAY_NO_WAIT-}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"

: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to the GLM-5.3-Flash BF16 HF checkpoint directory}"
: "${SPLIT_DIR:?Set SPLIT_DIR to the OpenR1MM split directory containing train.parquet and eval.parquet}"

if [[ ! -s "${HF_CHECKPOINT}/config.json" ]]; then
    echo "Missing checkpoint config: ${HF_CHECKPOINT}/config.json" >&2
    exit 1
fi

RAY_JOBS_ADDRESS="${RAY_JOBS_ADDRESS:-http://127.0.0.1:8265}"
PROJECT_NAME="${PROJECT_NAME:-Relax/rl/openr1mm-h800-r3}"
EXP_NAME="${EXP_NAME:-glm53-flash-openr1mm-64xgpu-colocate-r3-6k-think-low}"
NUM_ROLLOUT="${NUM_ROLLOUT:-200}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-64}"
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-8}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-$((ROLLOUT_BATCH_SIZE * SAMPLES_PER_PROMPT))}"
MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-2048}"
MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-6144}"
MAX_CONTEXT_LEN="${MAX_CONTEXT_LEN:-$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))}"
SGLANG_CONTEXT_LEN="${SGLANG_CONTEXT_LEN:-${MAX_CONTEXT_LEN}}"
SAVE_INTERVAL="${SAVE_INTERVAL:-40}"
MAX_ACTOR_CKPT_TO_KEEP="${MAX_ACTOR_CKPT_TO_KEEP:-2}"
EVAL_INTERVAL="${EVAL_INTERVAL:-10}"
now=$(date "+%Y%m%d-%H%M%S")

source "${RELAX_ROOT}/scripts/models/glm5.3-flash-320B-A18B.sh"

# DSA-aligned VPP layout for Megatron Bridge: TP4 / PP4 / VP2 / EP16 / CP1.
# PP0=11L (3 dense + 8 MoE + vision/embed), PP1=12L, PP2=12L, PP3=10L (+ lm_head).
pattern="K-K-K-DEKEKEKE|DEKEKEKEDEKEKEKE|DEKEKEKEDEKEKEKE|DEKEKEKE|DEKEKEKE|DEKEKEKE|DEKEKEKE|DEKEKEKEDEKE"
if [[ "${flash_hybrid_pattern}" != "${pattern//|/}" || "${flash_experts}" != 288 ]]; then
    echo "Expected the 45-layer GLM-5.3 Flash layout with 288 routed experts" >&2
    exit 1
fi

TRAIN_ENV_VARS=$(cat <<ENVEOF
{
    "CUDA_MODULE_LOADING": "EAGER",
    "TORCHINDUCTOR_COMPILE_THREADS": "1",
    "OMP_NUM_THREADS": "8",
    "MKL_NUM_THREADS": "8",
    "RELAX_QWEN38_FLA_CONV_CACHE_REUSE": "1",
    "RELAX_GLM53_DSA_SELECTION_REUSE": "${RELAX_GLM53_DSA_SELECTION_REUSE:-1}",
    "RELAX_GLM53_DSA_SELECTOR_BACKEND": "${RELAX_GLM53_DSA_SELECTOR_BACKEND:-native}",
    "RELAX_GLM53_TP_WEIGHT_GATHER": "${RELAX_GLM53_TP_WEIGHT_GATHER:-0}",
    "RELAX_GLM53_KDA_OVERLAP": "${RELAX_GLM53_KDA_OVERLAP:-0}",
    "RELAX_GLM53_RETAIN_ACTIVATIONS": "${RELAX_GLM53_RETAIN_ACTIVATIONS:-0}",
    "RELAX_GLM53_MOE_REUSE": "${RELAX_GLM53_MOE_REUSE:-0}",
    "RELAX_GLM53_P2P_SHAPES": "${RELAX_GLM53_P2P_SHAPES-plan}",
    "RELAX_GLM53_PIPELINE_ADAM": "${RELAX_GLM53_PIPELINE_ADAM:-0}",
    "NVSHMEM_IB_GID_INDEX": "${NVSHMEM_IB_GID_INDEX:-${NCCL_IB_GID_INDEX:-3}}",
    "NVSHMEM_IB_TRAFFIC_CLASS": "${NVSHMEM_IB_TRAFFIC_CLASS:-${NCCL_IB_TC:-136}}",
    "NVSHMEM_IB_SL": "${NVSHMEM_IB_SL:-${NCCL_IB_SL:-5}}",
    "NVSHMEM_IB_ADDR_FAMILY": "${NVSHMEM_IB_ADDR_FAMILY:-AF_INET6}"
}
ENVEOF
)

CKPT_ARGS=(
    --hf-checkpoint "${HF_CHECKPOINT}"
    --megatron-to-hf-mode bridge
    --ckpt-format torch_dist
    --trust-remote-code
)
if [[ -n "${SAVE_DIR:-}" && "${SAVE_INTERVAL}" -gt 0 ]]; then
    RUN_DIR="${RUN_DIR:-${SAVE_DIR}/${EXP_NAME}}"
    CKPT_ARGS+=(
        --save "${RUN_DIR}/checkpoints"
        --save-interval "${SAVE_INTERVAL}"
        --max-actor-ckpt-to-keep "${MAX_ACTOR_CKPT_TO_KEEP}"
    )
fi

SYSTEM_PROMPT="Solve the problem and put your final answer inside <answer> </answer> tags."

ROLLOUT_ARGS=(
    --prompt-data "${SPLIT_DIR}/train.parquet"
    --input-key prompt
    --label-key label
    --multimodal-keys '{"image":"image"}'
    --apply-chat-template
    --apply-chat-template-kwargs '{"reasoning_effort":"low"}'
    --system-prompt "${SYSTEM_PROMPT}"
    --rollout-shuffle
    --rollout-seed 42
    --custom-rm-path examples.models.deepseek-v41.rewards.openr1mm.reward_func
    --num-rollout "${NUM_ROLLOUT}"
    --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
    --n-samples-per-prompt "${SAMPLES_PER_PROMPT}"
    --global-batch-size "${GLOBAL_BATCH_SIZE}"
    --num-steps-per-rollout 1
    --num-iters-per-train-update 1
    --rollout-max-prompt-len "${MAX_PROMPT_LEN}"
    --rollout-max-response-len "${MAX_RESPONSE_LEN}"
    --rollout-max-context-len "${MAX_CONTEXT_LEN}"
    --rollout-temperature 1.0
    --image-max-token-num 1024
    --balance-data
    --use-rollout-routing-replay
    --seed "${SEED:-1234}"
)

EVAL_ARGS=()
if [[ "${EVAL_INTERVAL}" -gt 0 ]]; then
    EVAL_ARGS+=(
        --eval-prompt-data openr1_holdout "${SPLIT_DIR}/eval.parquet"
        --eval-interval "${EVAL_INTERVAL}"
        --eval-max-prompt-len "${MAX_PROMPT_LEN}"
        --n-samples-per-eval-prompt 1
        --eval-temperature 0
    )
    if [[ "${SKIP_EVAL_BEFORE_TRAIN:-0}" == 1 ]]; then
        EVAL_ARGS+=(--skip-eval-before-train)
    fi
fi

# NOTE: --moe-router-fusion is intentionally omitted when --use-rollout-routing-replay
# is active so TopKRouter always routes through Relax's get_routing_replay_compute_topk hook.
PERF_ARGS=(
    --train-env-vars "${TRAIN_ENV_VARS}"
    --distributed-timeout-minutes 120
    --bf16
    --tensor-model-parallel-size 4
    --sequence-parallel
    --pipeline-model-parallel-size 4
    --hybrid-layer-pattern "${pattern}"
    --context-parallel-size 1
    --cp-comm-type allgather
    --linear-cp-mode headwise
    --expert-model-parallel-size 16
    --expert-tensor-parallel-size 1
    --moe-token-dispatcher-type flex
    --moe-flex-dispatcher-backend deepep
    --overlap-dispatch-backward-with-experts-wgrad
    --moe-flex-dispatcher-num-sms "${DISPATCHER_SMS:-24}"
    --moe-shared-expert-overlap
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 4
    --freeze-vision-model
    --freeze-vision-projection
    --vision-dp-when-tp
    --mtp-num-layers 0
    --qkv-format thd
    --use-dynamic-batch-size
    --data-pad-size-multiplier 128
    --seq-length "${MAX_CONTEXT_LEN}"
    --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-12288}"
    --log-probs-max-tokens-per-gpu "${LOG_PROBS_MAX_TOKENS_PER_GPU:-12288}"
    --log-probs-chunk-size 1024
    --attention-backend flash
    --attention-softmax-in-fp32
    --dsa-kernel-backend tilelang
    --attention-dropout 0
    --hidden-dropout 0
    --manual-gc
    --manual-gc-interval 10
)

GRPO_ARGS=(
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
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-6
    --min-lr 0
    --lr-decay-style constant
    --lr-warmup-iters 0
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --adam-eps 1e-8
    --clip-grad 1.0
    --optimizer-cpu-offload
    --optimizer-offload-fraction 1.0
    --overlap-cpu-optimizer-d2h-h2d
    --use-precision-aware-optimizer
    --main-grads-dtype fp32
    --accumulate-allreduce-grads-in-fp32
)

# 4x16-GPU pure TP16 / EP16 (no DP-Attn, no SGLang DeepEP/DeepGEMM) + Shard P2P.
SGLANG_ARGS=(
    --use-shard-p2p-weight-sync
    --rollout-num-gpus-per-engine 16
    --sglang-pp-size 1
    --sglang-dp-size 1
    --sglang-attn-dp-size 1
    --sglang-ep-size "${SGLANG_EP_SIZE:-16}"
    --sglang-moe-a2a-backend none
    --sglang-router-policy "${SGLANG_ROUTER_POLICY:-cache_aware}"
    --sglang-load-format dummy
    --sglang-dtype bfloat16
    --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC:-0.80}"
    --sglang-mamba-full-memory-ratio "${SGLANG_MAMBA_FULL_MEMORY_RATIO:-0.9}"
    --sglang-attention-backend dsa
    --sglang-dsa-prefill-backend tilelang
    --sglang-dsa-decode-backend tilelang
    --sglang-kv-cache-dtype bfloat16
    --sglang-page-size 64
    --sglang-image-processor-backend pil
    --sglang-context-length "${SGLANG_CONTEXT_LEN}"
    --sglang-chunked-prefill-size "${SGLANG_CHUNKED_PREFILL_SIZE:-4096}"
    --sglang-max-running-requests "${SGLANG_MAX_RUNNING_REQUESTS:-64}"
    --sglang-server-concurrency "${SGLANG_SERVER_CONCURRENCY:-64}"
    --sglang-disable-prefill-cuda-graph
    --sglang-dist-timeout 1800
    --sglang-watchdog-timeout 3600
)
if [[ "${SGLANG_DISABLE_DECODE_CUDA_GRAPH:-0}" == 1 ]]; then
    SGLANG_ARGS+=(--sglang-disable-decode-cuda-graph)
else
    SGLANG_ARGS+=(--sglang-cuda-graph-max-bs-decode "${SGLANG_CUDA_GRAPH_MAX_BS_DECODE:-32}")
fi
if [[ "${CHECK_SHARD_P2P:-0}" == 1 ]]; then
    SGLANG_ARGS+=(--check-shard-p2p-weight-consistency)
fi

TRACKING_ARGS=(
    --log-interval 1
)
if [[ "${USE_CLEARML:-0}" == 1 ]]; then
    TRACKING_ARGS+=(
        --use-clearml
        --use-metrics-service
        --tb-project-name "${PROJECT_NAME}"
        --tb-experiment-name "${EXP_NAME}-${now}"
    )
fi

TRAIN_CMD=(
    python3 -m relax.entrypoints.train
    --resource '{"actor":[1,64],"rollout":[1,64]}'
    --num-gpus-per-node 8
    --colocate
    --max-staleness 0
    --num-data-storage-units 4
    "${MODEL_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${ROLLOUT_ARGS[@]}"
    "${EVAL_ARGS[@]}"
    "${PERF_ARGS[@]}"
    "${GRPO_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    "${SGLANG_ARGS[@]}"
    "${TRACKING_ARGS[@]}"
    "$@"
)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${TRAIN_CMD[@]}"
    printf '\n'
    exit 0
fi

if [[ ! -s "${SPLIT_DIR}/train.parquet" ]]; then
    echo "Missing OpenR1MM train split file: ${SPLIT_DIR}/train.parquet" >&2
    exit 1
fi
if [[ "${EVAL_INTERVAL}" -gt 0 && ! -s "${SPLIT_DIR}/eval.parquet" ]]; then
    echo "Missing OpenR1MM eval split file: ${SPLIT_DIR}/eval.parquet" >&2
    exit 1
fi

# Ensure CUDA 13 image library paths (NVSHMEM / PyTorch / cuDNN) and 8-thread CPU caps.
SITE_PKGS="/opt/sglang/lib/python3.12/site-packages"
export NVSHMEM_LIB_PATH="${NVSHMEM_LIB_PATH:-${SITE_PKGS}/nvidia/nvshmem/lib}"
export TORCH_LIB_PATH="${TORCH_LIB_PATH:-${SITE_PKGS}/torch/lib}"
CUDNN_LIB_PATH="${SITE_PKGS}/nvidia/cudnn/lib"
export LD_LIBRARY_PATH="${CUDNN_LIB_PATH}:${NVSHMEM_LIB_PATH}:${TORCH_LIB_PATH}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export RAY_JOBS_ADDRESS

if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    # Prepend CUDA/SGLang bins only before ray-job.sh so its ray-bin wrapper
    # remains first on PATH on re-entry and enforces SUCCEEDED job status.
    export PATH="/usr/local/cuda/bin:/opt/sglang/bin:${PATH}"
    export RELAX_SKIP_CLUSTER_CLEANUP="${RELAX_SKIP_CLUSTER_CLEANUP:-0}"
    exec bash "${RELAX_ROOT}/scripts/entrypoint/ray-job.sh" "${BASH_SOURCE[0]}" "$@"
fi

SUBMISSION_ID="${SUBMISSION_ID:-${EXP_NAME}-${now}}"
SUBMIT_CMD=(
    ray job submit
    ${RAY_NO_WAIT:+--no-wait}
    --submission-id "${SUBMISSION_ID}"
    --address="${RAY_JOBS_ADDRESS}"
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"}
    --runtime-env-json="${RUNTIME_ENV_JSON}"
    -- "${TRAIN_CMD[@]}"
)
if [[ -n "${RUN_DIR:-}" ]]; then
    mkdir -p "${RUN_DIR}"
    "${SUBMIT_CMD[@]}" 2>&1 | tee "${RUN_DIR}/train.log"
else
    "${SUBMIT_CMD[@]}"
fi
