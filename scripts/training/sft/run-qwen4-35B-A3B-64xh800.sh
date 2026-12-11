#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen4 multimodal SFT on eight eight-GPU Ray workers (TP4/CP2/EP8).
# See docs/en/guide/qwen38-qsa.md for prerequisites and a one-line launch.
# Keep SAVE_DIR and EXP_NAME stable to resume only this dataset's native checkpoint.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
RELAX_ROOT=$(cd -- "${SCRIPT_DIR}/../../.." && pwd)
export RELAX="${RELAX_ROOT}"
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
export RELAX_SKIP_CLUSTER_CLEANUP=1

: "${MODEL_DIR:?Set MODEL_DIR to the initial HF checkpoint directory}"
: "${DATA_DIR:?Set DATA_DIR to the training JSONL or its containing directory}"
: "${SAVE_DIR:?Set SAVE_DIR to the shared save directory}"
: "${SCHEDULER_STEPS:?Set SCHEDULER_STEPS to the reference three-epoch schedule length}"
NUM_STEPS="${NUM_STEPS:-${SCHEDULER_STEPS}}"
if [[ ! "${NUM_STEPS}" =~ ^[1-9][0-9]*$ || ! "${SCHEDULER_STEPS}" =~ ^[1-9][0-9]*$ ]] ||
    (( NUM_STEPS > SCHEDULER_STEPS )); then
    echo "Expected positive NUM_STEPS <= SCHEDULER_STEPS" >&2
    exit 2
fi

DATA_PATH="${DATA_DIR}"
if [[ "${DATA_PATH}" != *.jsonl ]]; then
    DATA_PATH="${DATA_DIR}/train.jsonl"
fi
PROJECT_NAME="${PROJECT_NAME:-Relax/sft/qwen4}"
EXP_NAME="${EXP_NAME:-qwen4-35B-A3B-sft-64xh800}"
now=$(date +%Y%m%d-%H%M%S)
# The attempt ID changes on restart; checkpoint identity does not.
export SUBMISSION_ID="${SUBMISSION_ID:-${EXP_NAME}-${now}-$$}"
if [[ "${DRY_RUN:-0}" != 1 ]]; then
    # Ray prefers this variable over --address and a stale RAY_ADDRESS.
    export RAY_API_SERVER_ADDRESS="${RAY_JOBS_ADDRESS:?Set RAY_JOBS_ADDRESS to the Ray Jobs endpoint}"
fi
if [[ "${DRY_RUN:-0}" != 1 && -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    exec bash "${RELAX_ROOT}/scripts/entrypoint/ray-job.sh" "${BASH_SOURCE[0]}" "$@"
fi

# shellcheck source=../../models/qwen4-35B-A3B.sh
source "${RELAX_ROOT}/scripts/models/qwen4-35B-A3B.sh"

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_DIR}"
    --trust-remote-code
    --megatron-to-hf-mode bridge
    --load "${SAVE_DIR}/${EXP_NAME}/native"
    --save "${SAVE_DIR}/${EXP_NAME}/native"
    --save-interval "${SAVE_INTERVAL:-50}"
    --max-actor-ckpt-to-keep "${MAX_ACTOR_CKPT_TO_KEEP:-2}"
    --dist-ckpt-optim-fully-reshardable
)

SFT_ARGS=(
    --loss-type sft
    --prompt-data "${DATA_PATH}"
    --num-epoch 3
    --num-rollout "${NUM_STEPS}"
    --eval-size 512
    --eval-interval "${EVAL_INTERVAL:-100}"
    --input-key messages
    --tool-key tools
    --apply-chat-template
    # The checkpoint-native Qwen4 encoder accepts these thinking controls.
    --apply-chat-template-kwargs '{"add_generation_prompt":false,"enable_thinking":false,"preserve_thinking":true}'
    --multimodal-keys '{"image":"images"}'
    --image-max-token-num 256
    --sft-invalid-multimodal-strategy error
    --sft-oversize-strategy skip
    --calculate-per-token-loss
    --rollout-max-context-len 32768
    --seq-length 32768
    --global-batch-size 512
    --micro-batch-size 1
    --use-dynamic-batch-size
    --max-tokens-per-gpu 32768
    --data-pad-size-multiplier 4096
    --per-rank-fetch
    --sft-prefetch-num-workers 16
    --sft-train-data-prefetch
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list 'self_attention\.indexer\.' '(^|\.)per_layer_embedding\.ple_embedding\.ngram_embedding\.weight$'
    --enable-mtp-training
    --mtp-num-layers 1
    --mtp-loss-scaling-factor 0.1
    --mtp-detach-paths none
)

# The logical pack budget is 32768 tokens per rank times two CP ranks.
# With PP1 the 40 decoder layers, MTP, and LM head live on the same stage.
PARALLEL_ARGS=(
    --resource '{"sft":[1,0],"actor":[1,64]}'
    --actor-num-nodes 8
    --actor-num-gpus-per-node 8
    --tensor-model-parallel-size 4
    --pipeline-model-parallel-size 1
    --context-parallel-size 2
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --sequence-parallel
    --qkv-format thd
    --linear-cp-mode headwise
    --moe-token-dispatcher-type flex
    --moe-flex-dispatcher-backend deepep
    --moe-grouped-gemm
    --colocate
    --no-offload-train
    --sft-chunked-logits
    --sft-logits-chunk-size 1024
    # Periodic PPL materializes logits; also bound its normalization workspace.
    --log-probs-chunk-size 1024
    # Recompute bounded head/CE chunks instead of retaining their logits
    # while decoder recomputation reaches the full-width PLE branch.
    --recompute-loss-function
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --no-rope-fusion
    --attention-backend flash
)

# Relax derives the weight-decay horizon from each segment length. Weight
# decay stays constant; the explicit LR horizon and restored sample count
# keep LR continuous when resuming a longer segment.
OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-5
    --min-lr 1e-6
    --lr-decay-style cosine
    --lr-decay-iters "${SCHEDULER_STEPS}"
    --lr-warmup-fraction 0.05
    --override-opt-param-scheduler
    --weight-decay 0.1
    --weight-decay-incr-style constant
    --adam-beta1 0.9
    --adam-beta2 0.98
    --clip-grad 1.0
    --chunked-optimizer-state-offload
    --optimizer-state-offload-fraction 1.0
    --optimizer-state-offload-chunk-size-mb 512
    --overlap-grad-reduce
    --use-precision-aware-optimizer
    --use-distributed-optimizer
    --no-store-param-remainders
    --moe-router-load-balancing-type global_aux_loss
    --moe-aux-loss-coeff 1e-6
)
TRAINING_ENV=(
    TOKENIZERS_PARALLELISM=false
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8
    NCCL_NVLS_ENABLE=0
    NVTE_USE_CUTLASS_GROUPED_GEMM=1
    INDEXER_ROPE_NEOX_STYLE=0
    QWEN38_PLE_CPU_OFFLOAD=1
    # Keep the table frozen while training PLE projections/norms/conv. Process
    # HC streams separately to bound the FP32 PLE norm temporary under CP2.
    RELAX_QWEN38_PLE_SHARDED=1
    RELAX_QWEN38_PLE_STREAMED=0
    QWEN38_PLE_INPUT_HALO_CP=0
    RELAX_QWEN38_PLE_FUSED_CONV=1
    # Qwen4's width-8192 mix uses generic Dynamo guards. Keep native HC math.
    RELAX_QWEN38_HC_FUSED_MIX=0
    RELAX_QWEN38_HC_FUSED_COMBINE=1
    RELAX_QWEN38_FLA_CONV_CACHE_REUSE=1
    MCORE_QSA_SPARSE_BACKEND=flex
    # Keep the bitset selector and local-query CP path together.
    RELAX_QWEN38_QSA_COMMUNITY_BACKEND=
    RELAX_QWEN38_QSA_CP=0
    RELAX_QWEN38_QSA_FUSED_ATTENTION=triton_v2
    RELAX_QWEN38_QSA_FUSED_SELECTOR=1
    RELAX_QWEN38_QSA_SELECTOR_TILE_MIB=384
    RELAX_QWEN38_QSA_LOCAL_QUERY=1
    RELAX_QWEN38_QSA_RECOMPUTE_REPLAY=1
    RELAX_QWEN38_RETAIN_QSA_ATTENTION=0
    RELAX_SFT_FUSED_LINEAR_CE=0
    RELAX_SFT_SELECTIVE_LOGITS=1
    RELAX_SFT_SELECTIVE_MULTIMODAL_LOGITS=1
    RELAX_SFT_ASSISTANT_MEDIA_TAGS_AS_TEXT=1
    RELAX_LOGPROB_CE_IMPL=te
    RELAX_MTP_CE_IMPL=te
    # The backend scopes strict ATen and disabled memory fill to F/B; no explicit MoE warmup.
    RELAX_MEGATRON_SCOPED_ATEN_NO_FILL=1
    NCCL_ALGO=Ring
    CUBLAS_WORKSPACE_CONFIG=:4096:8
    NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
    TRITON_CACHE_AUTOTUNING=1
    FLA_CACHE_RESULTS=1
    RELAX_QWEN38_RECORD_FUNCTION_TAGS=0
    "TENSORBOARD_DIR=${SAVE_DIR}/${EXP_NAME}/tensorboard"
)
TRAIN_ENV_JSON=$(python3 - "${TRAINING_ENV[@]}" <<'PY'
import json
import sys

print(json.dumps(dict(item.split("=", 1) for item in sys.argv[1:])))
PY
)
RUNTIME_ENV_JSON=$(python3 - "${RUNTIME_ENV_JSON:-}" "${TRAIN_ENV_JSON}" <<'PY'
import json
import sys

runtime = json.loads(sys.argv[1] or "{}")
env = runtime.setdefault("env_vars", {})
training = json.loads(sys.argv[2])
env.update(training)
forwarded = env.get("RELAX_PROPAGATE_ENV_VARS", "").split(",")
env["RELAX_PROPAGATE_ENV_VARS"] = ",".join(name for name in dict.fromkeys([*forwarded, *training]) if name)
print(json.dumps(runtime))
PY
)

TRAIN_ARGS=(
    "${MODEL_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${SFT_ARGS[@]}"
    "${PARALLEL_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    --sft-max-in-flight-steps 2
    --num-data-storage-units 2
    --use-metrics-service
    --use-tensorboard
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${EXP_NAME}-${now}"
    --seed 1234
    --bf16
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --train-env-vars "${TRAIN_ENV_JSON}"
)
if [[ "${USE_CLEARML:-1}" == 1 ]]; then
    TRAIN_ARGS+=(--use-clearml)
fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    python3 - "${RUNTIME_ENV_JSON}" python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}" "$@" <<'PY'
import json
import sys

print(json.dumps({"runtime_env": json.loads(sys.argv[1]), "argv": sys.argv[2:]}, indent=2))
PY
    exit 0
fi

cd "${RELAX_ROOT}"
mkdir -p "${SAVE_DIR}/${EXP_NAME}/logs"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address "${RAY_JOBS_ADDRESS:?Set RAY_JOBS_ADDRESS to the Jobs HTTP URL of the existing cluster}" \
    --submission-id "${SUBMISSION_ID:-${EXP_NAME}-${now}}" \
    --runtime-env-json "${RUNTIME_ENV_JSON}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    -- python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}" "$@" \
    2>&1 | tee "${SAVE_DIR}/${EXP_NAME}/logs/${EXP_NAME}-${now}.log"
