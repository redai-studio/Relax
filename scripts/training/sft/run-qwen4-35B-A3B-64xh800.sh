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
export RELAX_QWEN38_PLE_SHARDED="${RELAX_QWEN38_PLE_SHARDED:-1}"
export QWEN4_SFT_GATE_MATH_ENV="${QWEN4_SFT_GATE_MATH_ENV:-1}"
export QWEN4_SFT_GATE_WARM_MOE="${QWEN4_SFT_GATE_WARM_MOE:-1}"
export QWEN4_SFT_GATE_ATEN_DETERMINISTIC="${QWEN4_SFT_GATE_ATEN_DETERMINISTIC:-1}"
export QWEN4_SFT_GATE_DISABLE_UNINITIALIZED_FILL="${QWEN4_SFT_GATE_DISABLE_UNINITIALIZED_FILL:-1}"
export QWEN4_SFT_GATE_AUDIT_ROLLOUTS="${QWEN4_SFT_GATE_AUDIT_ROLLOUTS-1}"
export QWEN4_SFT_GATE_WARMUP_DIR="${QWEN4_SFT_GATE_WARMUP_DIR:-${SAVE_DIR}/${EXP_NAME}/logs/${SUBMISSION_ID}/moe-warmup}"
export RELAX_AUTOTUNE_LOG_DIR="${RELAX_AUTOTUNE_LOG_DIR:-${SAVE_DIR}/${EXP_NAME}/logs/${SUBMISSION_ID}/autotune}"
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
)
# Diagnostic probes can load a training checkpoint without scheduling a save.
if [[ "${QWEN4_SFT_GATE_NO_SAVE:-0}" == 1 && -n "${QWEN4_SFT_GATE_ROUNDTRIP_SAVE_DIR:-}" ]]; then
    echo "QWEN4_SFT_GATE_NO_SAVE cannot be combined with a roundtrip checkpoint probe" >&2
    exit 2
fi
if [[ "${QWEN4_SFT_GATE_NO_SAVE:-0}" != 1 ]]; then
    CKPT_ARGS+=(
        --save "${SAVE_DIR}/${EXP_NAME}/native"
        --save-interval "${SAVE_INTERVAL:-50}"
    )
fi
CKPT_ARGS+=(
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
if [[ -z "${QWEN4_SFT_GATE_AUDIT_ROLLOUTS:-}" &&
      "${QWEN4_SFT_GATE_MATH_ENV:-0}" != 1 && "${QWEN4_SFT_GATE_WARM_MOE:-0}" != 1 ]]; then
    OPTIMIZER_ARGS+=(--overlap-param-gather)
fi

TRAINING_ENV=(
    TOKENIZERS_PARALLELISM=false
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8
    NCCL_NVLS_ENABLE=0
    NVTE_USE_CUTLASS_GROUPED_GEMM=1
    INDEXER_ROPE_NEOX_STYLE=0
    QWEN38_PLE_CPU_OFFLOAD=1
    # Keep the table frozen while training PLE projections/norms/conv. Process
    # HC streams separately to bound the FP32 PLE norm temporary under CP2.
    RELAX_QWEN38_PLE_STREAMED=1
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
    "TENSORBOARD_DIR=${SAVE_DIR}/${EXP_NAME}/tensorboard"
)
if [[ "${RELAX_QWEN38_PLE_SHARDED:-0}" == 1 ]]; then
    # The sharded path replaces streamed PLE and needs its matching Megatron patch.
    TRAINING_ENV+=(
        RELAX_QWEN38_PLE_SHARDED=1
        RELAX_QWEN38_PLE_STREAMED=0
        QWEN38_PLE_INPUT_HALO_CP=0
    )
fi
if [[ "${QWEN4_SFT_GATE_MATH_ENV:-0}" == 1 ]]; then
    # Bound supported library choices without enabling GDN's unsupported
    # deterministic_mode for packed THD. Custom kernels need separate traces.
    TRAINING_ENV+=(
        NCCL_ALGO=Ring
        CUBLAS_WORKSPACE_CONFIG=:4096:8
        NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
        TRITON_CACHE_AUTOTUNING=1
        TRITON_PRINT_AUTOTUNING=1
        FLA_CACHE_RESULTS=1
    )
fi
if [[ "${QWEN4_SFT_GATE_ATEN_DETERMINISTIC:-0}" == 1 ]]; then
    if [[ "${QWEN4_SFT_GATE_MATH_ENV:-0}" != 1 ]]; then
        echo "QWEN4_SFT_GATE_ATEN_DETERMINISTIC requires QWEN4_SFT_GATE_MATH_ENV=1" >&2
        exit 2
    fi
    TRAINING_ENV+=(QWEN4_SFT_GATE_ATEN_DETERMINISTIC=1)
fi
if [[ "${QWEN4_SFT_GATE_DISABLE_UNINITIALIZED_FILL:-0}" == 1 ]]; then
    if [[ "${QWEN4_SFT_GATE_ATEN_DETERMINISTIC:-0}" != 1 ]]; then
        echo "QWEN4_SFT_GATE_DISABLE_UNINITIALIZED_FILL requires QWEN4_SFT_GATE_ATEN_DETERMINISTIC=1" >&2
        exit 2
    fi
    TRAINING_ENV+=(QWEN4_SFT_GATE_DISABLE_UNINITIALIZED_FILL=1)
fi
if [[ -n "${QWEN4_SFT_GATE_AUDIT_ROLLOUTS:-}" ]]; then
    TRAINING_ENV+=("QWEN4_SFT_GATE_AUDIT_ROLLOUTS=${QWEN4_SFT_GATE_AUDIT_ROLLOUTS}")
fi
if [[ "${QWEN4_SFT_GATE_COUNT_QSA:-0}" == 1 ]]; then
    if [[ "${QWEN4_SFT_GATE_NO_SAVE:-0}" != 1 ||
          ! "${QWEN4_SFT_GATE_AUDIT_ROLLOUTS:-}" =~ (^|,)[[:space:]]*3[[:space:]]*(,|$) ]]; then
        echo "QWEN4_SFT_GATE_COUNT_QSA requires QWEN4_SFT_GATE_NO_SAVE=1 and rollout 3 in QWEN4_SFT_GATE_AUDIT_ROLLOUTS" >&2
        exit 2
    fi
    TRAINING_ENV+=(QWEN4_SFT_GATE_COUNT_QSA=1)
fi
if [[ "${QWEN4_SFT_GATE_WARM_MOE:-0}" == 1 ]]; then
    if [[ "${QWEN4_SFT_GATE_MATH_ENV:-0}" != 1 ]]; then
        echo "QWEN4_SFT_GATE_WARM_MOE requires QWEN4_SFT_GATE_MATH_ENV=1" >&2
        exit 2
    fi
    : "${QWEN4_SFT_GATE_WARMUP_DIR:?Set a fresh absolute directory for per-rank warmup receipts}"
    TRAINING_ENV+=(
        QWEN4_SFT_GATE_WARM_MOE=1
        "QWEN4_SFT_GATE_WARMUP_DIR=${QWEN4_SFT_GATE_WARMUP_DIR}"
    )
fi
if [[ -n "${QWEN4_SFT_GATE_TRACE_DIR:-}" ]]; then
    if [[ ! "${QWEN4_SFT_GATE_AUDIT_ROLLOUTS:-}" =~ (^|,)[[:space:]]*3[[:space:]]*(,|$) ]]; then
        echo "QWEN4_SFT_GATE_TRACE_DIR requires rollout 3 in QWEN4_SFT_GATE_AUDIT_ROLLOUTS" >&2
        exit 2
    fi
    TRAINING_ENV+=("QWEN4_SFT_GATE_TRACE_DIR=${QWEN4_SFT_GATE_TRACE_DIR}")
fi
if [[ "${QWEN4_SFT_GATE_TRACE_ALL_INPUTS:-0}" == 1 ]]; then
    if [[ -z "${QWEN4_SFT_GATE_TRACE_DIR:-}" || "${QWEN4_SFT_GATE_COUNT_QSA:-0}" == 1 ||
          ! "${QWEN4_SFT_GATE_AUDIT_ROLLOUTS:-}" =~ (^|,)[[:space:]]*3[[:space:]]*(,|$) ]]; then
        echo "QWEN4_SFT_GATE_TRACE_ALL_INPUTS requires TRACE_DIR, audit rollout 3, and COUNT_QSA disabled" >&2
        exit 2
    fi
    TRAINING_ENV+=(QWEN4_SFT_GATE_TRACE_ALL_INPUTS=1)
fi
if [[ -n "${QWEN4_SFT_GATE_ROUTER_GRAD_DIR:-}" ]]; then
    if [[ "${QWEN4_SFT_GATE_COUNT_QSA:-0}" == 1 ||
          ! "${QWEN4_SFT_GATE_AUDIT_ROLLOUTS:-}" =~ (^|,)[[:space:]]*3[[:space:]]*(,|$) ]]; then
        echo "QWEN4_SFT_GATE_ROUTER_GRAD_DIR requires audit rollout 3 with QSA counting disabled" >&2
        exit 2
    fi
    TRAINING_ENV+=("QWEN4_SFT_GATE_ROUTER_GRAD_DIR=${QWEN4_SFT_GATE_ROUTER_GRAD_DIR}")
fi
if [[ -n "${RELAX_AUTOTUNE_LOG_DIR:-}" ]]; then
    TRAINING_ENV+=("RELAX_AUTOTUNE_LOG_DIR=${RELAX_AUTOTUNE_LOG_DIR}")
fi
if [[ -n "${QWEN4_SFT_GATE_ROUNDTRIP_SAVE_DIR:-}" ]]; then
    if [[ ! "${QWEN4_SFT_GATE_AUDIT_ROLLOUTS:-}" =~ (^|,)[[:space:]]*3[[:space:]]*(,|$) ]]; then
        echo "QWEN4_SFT_GATE_ROUNDTRIP_SAVE_DIR requires rollout 3 in QWEN4_SFT_GATE_AUDIT_ROLLOUTS" >&2
        exit 2
    fi
    TRAINING_ENV+=("QWEN4_SFT_GATE_ROUNDTRIP_SAVE_DIR=${QWEN4_SFT_GATE_ROUNDTRIP_SAVE_DIR}")
fi
if [[ "${QWEN4_SFT_PROFILE:-0}" == 1 ]]; then
    if [[ "${QWEN4_SFT_PROFILE_DIR:-}" != /* ]]; then
        echo "QWEN4_SFT_PROFILE=1 requires an absolute QWEN4_SFT_PROFILE_DIR" >&2
        exit 2
    fi
    PROFILE_STEP="${QWEN4_SFT_PROFILE_STEP-2}"
    PROFILE_WITH_STACK="${QWEN4_SFT_PROFILE_WITH_STACK-0}"
    if [[ ! "${PROFILE_STEP}" =~ ^[0-9]+$ ]]; then
        echo "QWEN4_SFT_PROFILE_STEP must be a nonnegative integer" >&2
        exit 2
    fi
    if [[ "${PROFILE_WITH_STACK}" != 0 && "${PROFILE_WITH_STACK}" != 1 ]]; then
        echo "QWEN4_SFT_PROFILE_WITH_STACK must be 0 or 1" >&2
        exit 2
    fi
    # Profiler step indices start at zero for each job.
    PROFILE_ARGS=(
        --use-pytorch-profiler
        --profile-target train_overall
        --profile-step-start "${PROFILE_STEP}"
        --profile-step-end "${PROFILE_STEP}"
        --profile-ranks 0 8
        --profile-output-dir "${QWEN4_SFT_PROFILE_DIR}"
        # Synchronous Python-stack trace export can exceed the 30-minute collective timeout.
        --distributed-timeout-minutes 120
    )
    if [[ "${PROFILE_WITH_STACK}" == 1 ]]; then
        PROFILE_ARGS+=(--profile-with-stack)
    fi
    TRAINING_ENV+=(
        RELAX_PROFILE_GZIP_LEVEL=1
        RELAX_QWEN38_RECORD_FUNCTION_TAGS=1
    )
else
    TRAINING_ENV+=(RELAX_QWEN38_RECORD_FUNCTION_TAGS=0)
fi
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
if [[ -n "${QWEN4_SFT_GATE_AUDIT_ROLLOUTS:-}" || "${QWEN4_SFT_GATE_WARM_MOE:-0}" == 1 ||
      "${QWEN4_SFT_GATE_ATEN_DETERMINISTIC:-0}" == 1 ]]; then
    TRAIN_ARGS+=(
        --custom-megatron-before-train-step-hook-path scripts.training.sft.qwen4_sft_gate_audit.before_train_step
    )
fi
if [[ "${QWEN4_SFT_PROFILE:-0}" == 1 ]]; then
    TRAIN_ARGS+=("${PROFILE_ARGS[@]}")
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
