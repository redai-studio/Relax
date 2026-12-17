#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Full 40-layer Qwen4 + full vision/PLE/embedding/head; native GRPO.
# Eight colocated GPUs: training EP8, two rollout engines with TP4/EP1.
set -euo pipefail

RELAX=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
: "${RUN_DIR:?Set RUN_DIR}" "${RAY_ADDRESS:?Set the isolated Ray GCS address}"
: "${MODEL_PATH:?Set the full Qwen4 checkpoint path}" "${TRAIN_DATA:?Set the multimodal parquet path}"
source "$RELAX/scripts/models/qwen4-35B-A3B.sh"

mkdir -p "$RUN_DIR"
RUN_DIR=$(cd "$RUN_DIR" && pwd)
# Keep the original combined diagnostic recipe as the default. The three
# comparison arms measure mismatch, but only the TIS arm changes the loss.
ARM=${QWEN4_ARM:-diagnostic}
# Pass the arm through the existing Ray handoff, which does not inherit the submitter's environment.
if [[ ${1:-} == --effect-arm ]]; then
    ARM=${2:?Expected native, tis or bitwise}
    [[ $ARM != diagnostic ]] || exit 2
    shift 2
    export RELAX_GROUP_SAMPLING_SEEDS=1
fi
case "$ARM" in
    diagnostic|bitwise) BITWISE=1 ;;
    native|tis) BITWISE=0 ;;
    *) echo "Unknown QWEN4_ARM: $ARM" >&2; exit 2 ;;
esac
export PATH="/opt/sglang/bin:$PATH"
export PYTHONPATH="$RELAX:$RELAX/examples/models/qwen4/observation:${PYTHONPATH:-}"
# CUDA 13 requires the image's forward-compatibility libcuda before the host driver.
export LD_LIBRARY_PATH="/usr/local/cuda/compat:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_MAX_CONNECTIONS=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
# The large n-gram table is frozen/offloaded; PLE projections remain trainable.
export QWEN38_PLE_CPU_OFFLOAD=1
# Stage decoder checkpoint boundaries in CPU memory; preserve BF16 values and full token budgets.
export RELAX_QWEN38_CHECKPOINT_CPU_OFFLOAD=1
# The eight-rank expert group stays inside one NVLink domain.
export EP_DISABLE_GIN=1
# Match training cuMem for NCCL IPC weight transfer; mixed 1/0 fails.
# Bound MM input IPC storage; a full pool falls back to CPU transport.
# Temporary workaround: vision outputs must not survive a visual weight update.
export RELAX_ROLLOUT_EXTRA_ENV_VARS="NCCL_CUMEM_ENABLE=1,SGLANG_MM_FEATURE_CACHE_MB=256,SGLANG_VLM_CACHE_SIZE_MB=0"
if [[ ${RELAX_GROUP_SAMPLING_SEEDS:-0} == 1 ]]; then
    export RELAX_ROLLOUT_EXTRA_ENV_VARS+=",RELAX_GROUP_SAMPLING_SEEDS=1"
fi
if (( BITWISE )); then
    export QWEN4_STAGE_EVIDENCE_DIR="$RUN_DIR/stage-evidence"
    export RELAX_QSA_FIXED_KERNEL_CONFIG=1 RELAX_QWEN38_FP32_ROUTER=1
    export SGLANG_QSA_DETERMINISTIC_TOPK=1
    export RELAX_QWEN38_QSA_COMMUNITY_BACKEND=mixed MCORE_QSA_SPARSE_BACKEND=id_sparse
else
    # Native CP2 uses local queries. The mixed long-query path requires Blackwell.
    unset QWEN4_STAGE_EVIDENCE_DIR RELAX_QSA_FIXED_KERNEL_CONFIG SGLANG_QSA_DETERMINISTIC_TOPK
    unset RELAX_QWEN38_FP32_ROUTER RELAX_QWEN38_QSA_COMMUNITY_BACKEND
    export MCORE_QSA_SPARSE_BACKEND=flex
fi
export RELAX_QWEN38_QSA_FUSED_SELECTOR=0 RELAX_QWEN38_QSA_FUSED_ATTENTION=0
export RELAX_QWEN38_QSA_SPARSE_BLOCKMASK=1 RELAX_QWEN38_QSA_LOCAL_QUERY=1
export RELAX_QWEN38_QSA_RECOMPUTE_REPLAY=1 RELAX_QWEN38_FLA_CONV_CACHE_REUSE=1
export RELAX_QWEN38_PLE_STREAMED=0
export RELAX_REPLAY_CAPTURE=1 RELAX_REPLAY_CAPTURE_DIR="$RUN_DIR/native-replay"
# This filter only limits redundant engine payloads. Actor capture must cover every step.
export RELAX_REPLAY_CAPTURE_ROLLOUTS=0,1,2
unset RELAX_REPLAY_CAPTURE_STEPS
propagate=(LD_LIBRARY_PATH HF_HUB_OFFLINE TOKENIZERS_PARALLELISM CUDA_DEVICE_MAX_CONNECTIONS
           RELAX_ROLLOUT_EXTRA_ENV_VARS RELAX_GROUP_SAMPLING_SEEDS QWEN4_STAGE_EVIDENCE_DIR
           OMP_NUM_THREADS OPENBLAS_NUM_THREADS QWEN38_PLE_CPU_OFFLOAD EP_DISABLE_GIN
           RELAX_QSA_FIXED_KERNEL_CONFIG SGLANG_QSA_DETERMINISTIC_TOPK MCORE_QSA_SPARSE_BACKEND
           RELAX_REPLAY_CAPTURE RELAX_REPLAY_CAPTURE_DIR RELAX_REPLAY_CAPTURE_ROLLOUTS
           "${!RELAX_QWEN38_@}")
export RELAX_PROPAGATE_ENV_VARS="$(IFS=,; echo "${propagate[*]}")"
unset APR_CONFIG SGLANG_PLUGINS

TRAIN_ARGS=(
    # DeepEP device windows need cuMem in fresh training workers.
    --train-env-vars '{"NCCL_CUMEM_ENABLE":"1"}'
    --resource '{"actor":[1,8],"rollout":[1,8]}' --colocate --no-enable-affinity
    --actor-num-nodes 1 --actor-num-gpus-per-node 8 --rollout-num-gpus 8
    --num-data-storage-units 1 --max-staleness 0 --update-weights-interval 1
    --tensor-model-parallel-size 1 --context-parallel-size 2 --linear-cp-mode headwise --pipeline-model-parallel-size 1
    --expert-model-parallel-size 8 --expert-tensor-parallel-size 1
    --bf16 --seq-length 65536 --max-position-embeddings 65536
    --moe-token-dispatcher-type flex --moe-flex-dispatcher-backend deepep --moe-grouped-gemm
    # Two layers per checkpoint balance retained HC boundaries and layer-internal peaks.
    --recompute-granularity full --recompute-method uniform --recompute-num-layers 2
    --use-dynamic-batch-size --max-tokens-per-gpu 16384 --log-probs-max-tokens-per-gpu 32768
    # CP2 targets 32K training packs. A 64K singleton stays intact.
    # Bound the FP32 score workspace independently of the packing budget.
    --log-probs-chunk-size 512
    # Release old-logprob workspace before grad-forward and optimizer communication.
    --empty-unused-memory-level 1
    --attention-backend flash --no-rope-fusion --attention-dropout 0 --hidden-dropout 0
    --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32
    --moe-router-load-balancing-type none --moe-aux-loss-coeff 0
    --qsa-indexer-loss-coeff 0 --freeze-params-name-list 'self_attention\.indexer\.'
)
GRPO_ARGS=(
    --advantage-estimator grpo --calculate-per-token-loss --kl-coef 0 --kl-loss-coef 0
    --eps-clip 0.2 --eps-clip-high 0.28 --entropy-coef 0
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1
    --adam-beta1 0.9 --adam-beta2 0.98 --clip-grad 1.0
    --optimizer-cpu-offload --use-precision-aware-optimizer --overlap-cpu-optimizer-d2h-h2d
)
if [[ $ARM == diagnostic || $ARM == tis ]]; then
    GRPO_ARGS+=(--use-tis)
fi
ROLLOUT_ARGS=(
    --prompt-data "$TRAIN_DATA" --input-key prompt --label-key label
    --multimodal-keys '{"image":"image"}' --image-min-token-num 64
    --system-prompt 'Solve the problem using the image. Put the final answer in <answer>...</answer>.'
    --apply-chat-template --rollout-shuffle --balance-data --rm-type openr1mm
    --num-rollout "${NUM_ROLLOUT:-200}" --rollout-batch-size 32 --n-samples-per-prompt 8 --global-batch-size 256
    --over-sampling-batch-size 32
    --rollout-max-context-len 65536 --rollout-max-prompt-len 65535
    --rollout-max-response-len 16384 --rollout-temperature 1
)
SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 4 --sglang-ep-size 1
    --sglang-load-format safetensors --sglang-ple-offload-embedding
    --sglang-router-policy round_robin --sglang-mem-fraction-static 0.965
    --sglang-max-total-tokens 65536
    --sglang-context-length 65536 --sglang-chunked-prefill-size 32768
    --sglang-max-running-requests 16 --sglang-max-mamba-cache-size 80
    --sglang-cuda-graph-backend-decode full --sglang-cuda-graph-max-bs-decode 64
    --sglang-mamba-radix-cache-strategy extra_buffer
    --sglang-linear-attn-prefill-backend triton
)
DEBUG_ARGS=(
    --get-mismatch-metrics
    --save-debug-rollout-data "$RUN_DIR/rollout-{rollout_id}.pt"
    --save-debug-train-data "$RUN_DIR/train-{rollout_id}-{rank}.pt"
)
if (( BITWISE )); then
    TRAIN_ARGS+=(--train-infer-bitwise)
    DEBUG_ARGS+=(
        --loss-type custom_loss --custom-loss-function-path qwen4_native_boundaries.policy_loss_guard
        --custom-megatron-before-train-step-hook-path qwen4_optimizer_memory.before_train_step
        --custom-megatron-before-log-prob-hook-path qwen4_optimizer_memory.before_log_prob
    )
fi
TRACKING_ARGS=(
    --use-metrics-service --use-clearml
    --tb-project-name "${PROJECT_NAME:-Relax/rl/qwen4-openr1mm-bitwise}"
    --tb-experiment-name "${EXP_NAME:-$(basename "$RUN_DIR")}"
)
CKPT_ARGS=(
    --hf-checkpoint "$MODEL_PATH" --trust-remote-code --megatron-to-hf-mode bridge --warm-hf-checkpoint-page-cache
    --update-weight-buffer-size 536870912
)
# This diagnostic run saves score evidence and dumps, with model checkpoint writes disabled.
cd "$RELAX"
cmd=(python -u -m relax.entrypoints.train "${MODEL_ARGS[@]}" "${TRAIN_ARGS[@]}" "${GRPO_ARGS[@]}"
     "${ROLLOUT_ARGS[@]}" "${SGLANG_ARGS[@]}" "${DEBUG_ARGS[@]}" "${CKPT_ARGS[@]}" "${TRACKING_ARGS[@]}" "$@")
printf '%q ' "${cmd[@]}" > "$RUN_DIR/command.txt"
printf '\n' >> "$RUN_DIR/command.txt"
if [[ ${DRY_RUN:-0} == 1 ]]; then
    cat "$RUN_DIR/command.txt"
    exit 0
fi
exec "${cmd[@]}"
