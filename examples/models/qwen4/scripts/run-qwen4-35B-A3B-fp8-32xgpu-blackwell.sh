#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen4-35B-A3B image-text SFT on 4 x 8 Blackwell GPUs (SM103). DDP, MTP1, default EP8.
# Example: CONTEXT_LENGTH=1m CP=8 MAX_TOKENS_PER_GPU=131072 GBS=512 bash "$script"
# FP8 HYBRID for GDN projections, QSA projections and MoK routed experts. Shared experts stay in BF16.
# Use the CUDA 13 Blackwell image with MoK and matching TE 2.18 and Megatron patches on all workers.
# Set MODEL_DIR, DATA_DIR, SAVE_DIR and MEGATRON to shared paths. Set RAY_JOBS_ADDRESS for submission.
# Run with DRY_RUN=1 to preview the command, or pass --check to verify local prerequisites without Ray.
# PROFILE=1 captures PROFILE_UPDATE (the last update by default).
set -euo pipefail

if [[ -v PRECISION || -v PARAM_STORAGE ]]; then
    echo "This recipe has a fixed precision policy. Unset PRECISION and PARAM_STORAGE." >&2
    exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RELAX="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
: "${MODEL_DIR:?Set MODEL_DIR to the BF16 HF checkpoint}"
: "${DATA_DIR:?Set DATA_DIR to the SFT messages dataset}"
: "${SAVE_DIR:?Set SAVE_DIR to the persistent checkpoint root}"
: "${MEGATRON:?Set MEGATRON to the patched Megatron root}"
export RAY_NO_WAIT="${RAY_NO_WAIT:-0}"
export RELAX_SKIP_CLUSTER_CLEANUP=1

if (( $# > 1 )) || [[ $# == 1 && "${1:-}" != --check ]]; then
    echo "Usage: $0 [--check]" >&2
    exit 2
fi

# Context sets the sequence limit only. Set the parallelism and token budget independently.
CONTEXT_LENGTH="${CONTEXT_LENGTH:-128k}"
CP="${CP:-1}"
EP="${EP:-8}"
GBS="${GBS:-512}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-131072}"
MAX_PADDED_ROWS="${MAX_PADDED_ROWS:-0}"
ENABLE_LPT="${ENABLE_LPT:-0}"
ENABLE_SELECTIVE_LOGITS="${ENABLE_SELECTIVE_LOGITS:-0}"

# Accept a token count or a binary K/M suffix. Normalize equivalent lengths for checkpoint names.
if [[ ! "${CONTEXT_LENGTH,,}" =~ ^([1-9][0-9]*)([km]?)$ ]]; then
    echo "Expected CONTEXT_LENGTH in tokens or with a K/M suffix." >&2
    exit 2
fi
SEQ_LENGTH="${BASH_REMATCH[1]}"
case "${BASH_REMATCH[2]}" in
    k) SEQ_LENGTH=$((SEQ_LENGTH * 1024)) ;;
    m) SEQ_LENGTH=$((SEQ_LENGTH * 1024 * 1024)) ;;
esac
if (( SEQ_LENGTH % 1024 == 0 )); then CONTEXT_LENGTH="$((SEQ_LENGTH / 1024))k"; fi
if [[ ! "$CP" =~ ^(1|2|4|8)$ || ! "$EP" =~ ^[1-9][0-9]*$ || ! "$GBS" =~ ^[1-9][0-9]*$ ||
      ! "$MAX_TOKENS_PER_GPU" =~ ^[1-9][0-9]*$ || ! "$MAX_PADDED_ROWS" =~ ^(0|[1-9][0-9]*)$ ||
      ! "$ENABLE_LPT" =~ ^[01]$ || ! "$ENABLE_SELECTIVE_LOGITS" =~ ^[01]$ ]]; then
    echo "Expected CP=1/2/4/8, positive EP, GBS and MAX_TOKENS_PER_GPU, nonnegative MAX_PADDED_ROWS and 0/1 switches." >&2
    exit 2
fi
DP=$((32 / CP))
if (( GBS % DP != 0 )); then
    echo "GBS must be divisible by DP=$DP." >&2
    exit 2
fi
# TP1 FP8 attention needs eight local rows per document when Bridge splits across CP.
min_rows=$SEQ_LENGTH
if (( CP > 1 )); then
    alignment=$((8 * CP))
    min_rows=$(((SEQ_LENGTH + alignment - 1) / alignment * alignment))
fi
if (( MAX_PADDED_ROWS > 0 && MAX_PADDED_ROWS < min_rows )); then
    echo "MAX_PADDED_ROWS must be 0 or at least $min_rows for $SEQ_LENGTH tokens with CP=$CP." >&2
    exit 2
fi
if (( MAX_TOKENS_PER_GPU % 4096 != 0 || MAX_TOKENS_PER_GPU * CP < SEQ_LENGTH )); then
    echo "MAX_TOKENS_PER_GPU must be a multiple of 4096 and cover $SEQ_LENGTH tokens across CP=$CP." >&2
    exit 2
fi
DP_BALANCE=kk
if (( ENABLE_LPT )); then DP_BALANCE=lpt; fi

PROJECT_NAME="${PROJECT_NAME:-Relax/sft/qwen4-${CONTEXT_LENGTH}-fp8}"
default_name="qwen4-35b-a3b-${CONTEXT_LENGTH}-ddp-fp8-32gpu"
if [[ "$CP" != 1 || "$GBS" != 512 ]]; then
    default_name+="-cp${CP}-gbs${GBS}"
fi
if [[ "$EP" != 8 ]]; then default_name+="-ep${EP}"; fi
export EXP_NAME="${EXP_NAME:-$default_name}"
TRAIN_STEPS="${TRAIN_STEPS:-${NUM_STEPS:-10}}"
# Keep checkpoint I/O out of the short benchmark. Choose a positive interval for resumable training.
SAVE_INTERVAL="${SAVE_INTERVAL:-0}"
if [[ "$SAVE_INTERVAL" == none ]]; then SAVE_INTERVAL=0; fi
EVAL_SIZE="${EVAL_SIZE:-none}"
CLEARML="${CLEARML:-${USE_CLEARML:-1}}"
PROFILE="${PROFILE:-0}"
PROFILE_UPDATE="${PROFILE_UPDATE:-$TRAIN_STEPS}"
DRY_RUN="${DRY_RUN:-0}"

if [[ ! "$EXP_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ||
      ! "$TRAIN_STEPS" =~ ^[1-9][0-9]*$ || ! "$SAVE_INTERVAL" =~ ^(0|[1-9][0-9]*)$ ||
      ! "$EVAL_SIZE" =~ ^(none|[1-9][0-9]*)$ || ! "$RAY_NO_WAIT" =~ ^[01]$ ||
      ! "$DRY_RUN" =~ ^[01]$ || ! "$PROFILE" =~ ^[01]$ || ! "$CLEARML" =~ ^[01]$ ]]; then
    echo "Expected a stable EXP_NAME, positive TRAIN_STEPS, SAVE_INTERVAL>=0, EVAL_SIZE=none or a positive count, and 0/1 switches." >&2
    exit 2
fi

ckpt_dir="${SAVE_DIR}/${EXP_NAME}/checkpoints"
# The tracker stores the last zero-based rollout ID. PROFILE_UPDATE is a one-based global update.
completed_updates=0
resume_args=()
tracker="${ckpt_dir}/latest_checkpointed_iteration.txt"
if [[ -f "$tracker" ]]; then
    iteration=$(<"$tracker")
    if [[ "$iteration" == release ]]; then
        # Release checkpoints contain weights only. Start with the first batch.
        resume_args=(--start-rollout-id 0)
    elif [[ "$iteration" =~ ^[0-9]+$ ]]; then
        completed_updates=$((10#$iteration + 1))
        if (( completed_updates >= TRAIN_STEPS )); then
            echo "Already completed $completed_updates updates. Increase TRAIN_STEPS or use a new EXP_NAME." >&2
            exit 2
        fi
        # Extending TRAIN_STEPS changes the inferred weight-decay horizon. Keep the saved schedule.
        resume_args=(--use-checkpoint-opt_param-scheduler)
    else
        echo "Invalid checkpoint iteration in $tracker." >&2
        exit 2
    fi
fi
if [[ "$PROFILE" == 1 ]]; then
    if [[ ! "$PROFILE_UPDATE" =~ ^[1-9][0-9]*$ ]] ||
        (( PROFILE_UPDATE <= completed_updates || PROFILE_UPDATE > TRAIN_STEPS )); then
        echo "Expected $completed_updates < PROFILE_UPDATE <= $TRAIN_STEPS (global update)." >&2
        exit 2
    fi
fi
for path in "$MODEL_DIR" "$DATA_DIR" "$SAVE_DIR" "$MEGATRON"; do
    [[ "$path" == /* ]] || { echo "Data, model, checkpoint and Megatron paths must be absolute." >&2; exit 2; }
done
if [[ "${1:-}" == --check ]]; then DRY_RUN=0; fi
if [[ "$DRY_RUN" == 0 ]]; then
    [[ -f "$MODEL_DIR/config.json" && -e "$DATA_DIR" &&
       -d "$MEGATRON/megatron/core" && -d "$MEGATRON/megatron/bridge" ]] || {
        echo "Check MODEL_DIR/config.json, DATA_DIR and MEGATRON/megatron/{core,bridge} before submitting." >&2
        exit 2
    }
    if (( $# == 0 )); then
        : "${RAY_JOBS_ADDRESS:?Set RAY_JOBS_ADDRESS to the Ray Jobs HTTP endpoint}"
        if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
            exec bash "${RELAX}/scripts/entrypoint/ray-job.sh" "${BASH_SOURCE[0]}"
        fi
    fi
fi

now=$(date "+%Y%m%d-%H%M%S")
run_dir="${SAVE_DIR}/${EXP_NAME}/${now}-$$"
source "${RELAX}/scripts/models/qwen4-35B-A3B.sh"
# Override the two router defaults once, before expanding MODEL_ARGS.
for index in "${!MODEL_ARGS[@]}"; do
    case "${MODEL_ARGS[index]}" in
        --moe-aux-loss-coeff) MODEL_ARGS[index+1]=0 ;;
        --moe-router-load-balancing-type) MODEL_ARGS[index+1]=aux_loss ;;
    esac
done

# Keep the driver settings supplied by ray-job.sh and apply the recipe on every actor.
ENV_ARGS=(
    "RELAX=${RELAX}"
    "MEGATRON=${MEGATRON}"
    "PYTHONPATH=${RELAX}:${MEGATRON}${QWEN38_EXTRA_PYTHONPATH:+:${QWEN38_EXTRA_PYTHONPATH}}${TE_SOURCE:+:${TE_SOURCE}}"
    "MODEL_DIR=${MODEL_DIR}"
    "DATA_DIR=${DATA_DIR}"
    "SAVE_DIR=${SAVE_DIR}"
    "TENSORBOARD_DIR=${run_dir}/tensorboard"
    "CLEARML_CACHE_DIR=${run_dir}/clearml"
    "QWEN38_WORKSPACE=${RELAX}"

    # CUDA, communication and compilation
    "CUDA_DEVICE_MAX_CONNECTIONS=${QWEN38_CUDA_DEVICE_MAX_CONNECTIONS:-32}"
    MKL_NUM_THREADS=24
    NCCL_NVLS_ENABLE=0
    NVLINK_DOMAIN_SIZE=8
    NVSHMEM_DISABLE_NCCL=1
    NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK=1
    NVTE_USE_CUTLASS_GROUPED_GEMM=0
    OMP_NUM_THREADS=1
    OPENBLAS_NUM_THREADS=24
    PYTHONDONTWRITEBYTECODE=1
    PYTHONNOUSERSITE=1
    PYTHONUNBUFFERED=1
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8
    RAY_OVERRIDE_JOB_RUNTIME_ENV=1
    TOKENIZERS_PARALLELISM=false
    TORCHINDUCTOR_AUTOTUNE_LOCAL_CACHE=1
    TORCHINDUCTOR_COMPILE_THREADS=1
    TORCHINDUCTOR_FX_GRAPH_CACHE=1
    TRITON_CACHE_AUTOTUNING=1
    USE_MNNVL=0

    # GDN, hyper-connections and PLE
    FLA_CACHE_RESULTS=1
    QWEN38_PLE_CPU_OFFLOAD=1
    "QWEN38_PLE_INPUT_HALO_CP=${QWEN38_PLE_INPUT_HALO_CP:-0}"
    QWEN38_PLE_INPUT_HALO_TRANSPORT=halo
    RELAX_CP4_FLASH_QLA=1
    RELAX_FLA_CONV_NB_MODE=none
    RELAX_QWEN38_FLA_CONV_CACHE_REUSE=1
    RELAX_QWEN38_GDN_CP_PREBUILD_ROUTE=0
    RELAX_QWEN38_GDN_OUTPUT_SAFE_CONFIG=1
    RELAX_QWEN38_HC_FUSED_COMBINE=1
    RELAX_QWEN38_HC_FUSED_MIX=1
    RELAX_QWEN38_HC_HEAD_RECOMPUTE=1
    RELAX_QWEN38_HC_TRITON_MIX=1
    RELAX_QWEN38_PLE_CP_FUSED_CONV=0
    RELAX_QWEN38_PLE_FUSED_CONV=1
    "RELAX_QWEN38_PLE_POINTWISE_CHUNK_ROWS=${RELAX_QWEN38_PLE_POINTWISE_CHUNK_ROWS:-0}"
    RELAX_QWEN38_PLE_STREAMED=0

    # Sparse attention and DoSA
    MCORE_QSA_SPARSE_BACKEND=id_sparse
    'QWEN38_DOSA_INTERVAL_CONFIG={"coarse_rows":128,"coarse_keys":128,"chunk_rows":1024,"compact_tile":1024,"refine_tile":64,"capacity":256,"half_scores":true,"boundary_reuse_topk":true}'
    QWEN38_DOSA_VARIANT=boundary
    RELAX_QSA_EXACT_FRESH_MODE=ordinal-full
    RELAX_QWEN38_QSA_COMMUNITY_BACKEND=mixed
    "RELAX_QWEN38_QSA_CP=$((CP > 1))"
    RELAX_QWEN38_QSA_CPU_LAYOUT=1
    RELAX_QWEN38_QSA_CP_TP_SELECTOR=0
    RELAX_QWEN38_QSA_FIXED_POOL=0
    RELAX_QWEN38_QSA_FLEX_SPARSE_MASK=1
    RELAX_QWEN38_QSA_FUSED_ATTENTION=0
    RELAX_QWEN38_QSA_FUSED_SELECTOR=0
    RELAX_QWEN38_QSA_GROUPED_BACKWARD_BLOCK_K=32
    RELAX_QWEN38_QSA_GROUPED_BACKWARD_STAGES=3
    RELAX_QWEN38_QSA_GROUPED_BACKWARD_WARPS=4
    RELAX_QWEN38_QSA_LOCAL_QUERY=1
    RELAX_QWEN38_QSA_MIXED_FLEX_MAX_LEN=0
    RELAX_QWEN38_QSA_MIXED_LONG_BACKEND=cute
    RELAX_QWEN38_QSA_RECOMPUTE_REPLAY=1
    RELAX_QWEN38_QSA_ROUTED_QKV=1
    RELAX_QWEN38_QSA_SELECTOR_BACKEND=dosa
    RELAX_QWEN38_QSA_SELECTOR_COMPILE=1
    RELAX_QWEN38_QSA_SPARSE_BLOCKMASK=1
    RELAX_QWEN38_QSA_TP_SELECTOR=1
    RELAX_QWEN38_RETAIN_QSA_ATTENTION=0

    # Router and SFT
    "CLEARML_OFFLINE_MODE=${CLEARML_OFFLINE_MODE:-0}"
    HF_HUB_OFFLINE=1
    LCE_BWD_VOCAB_SPLIT_SIZE=16384
    RELAX_QWEN38_CHECKPOINT_ASYNC_D2H=0
    RELAX_QWEN38_CHECKPOINT_CHUNK_BYTES=1073741824
    RELAX_QWEN38_CHECKPOINT_CPU_OFFLOAD=0
    RELAX_QWEN38_CHECKPOINT_H2D_PREFETCH=0
    RELAX_QWEN38_ROUTER_SORTED_REPLAY=1
    RELAX_SFT_FUSED_LINEAR_CE=1
    RELAX_SFT_MTP_ACCEPTANCE_METRICS=0
    RELAX_SFT_RESIDENT_PARAM_OVERLAP=0
    "RELAX_SFT_SELECTIVE_LOGITS=${RELAX_SFT_SELECTIVE_LOGITS:-1}"
    "RELAX_SFT_SELECTIVE_MULTIMODAL_LOGITS=$ENABLE_SELECTIVE_LOGITS"
    "RELAX_SFT_MAX_SAMPLE_TOKENS=$SEQ_LENGTH"
    "RELAX_SFT_MAX_PADDED_ROWS=$MAX_PADDED_ROWS"
    RELAX_SKIP_NONFINITE_GRAD=0
)
for key in TE_SOURCE FLASHINFER_CUBIN_DIR GLOO_SOCKET_IFNAME NCCL_SOCKET_IFNAME NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME; do
    if [[ -n "${!key:-}" ]]; then ENV_ARGS+=("${key}=${!key}"); fi
done
if [[ "$PROFILE" == 1 ]]; then
    ENV_ARGS+=(
        "RELAX_PROFILE_DIR=${run_dir}/traces"
        "RELAX_AUTOTUNE_LOG_DIR=${run_dir}/autotune"
        RELAX_QWEN38_RECORD_FUNCTION_TAGS=1
        RELAX_PROFILE_GZIP_LEVEL=1
        RELAX_PROFILE_RANKS=0,8,16,24
    )
fi

runtime_json=$(python -B - "${RUNTIME_ENV_JSON:-}" "$DRY_RUN" "${ENV_ARGS[@]}" <<'PY'
import json
import os
import site
import sys
from pathlib import Path

base, dry_run, *settings = sys.argv[1:]
runtime = json.loads(base or "{}")
env = runtime.setdefault("env_vars", {})
env.pop("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", None)
worker = dict(entry.split("=", 1) for entry in settings)
worker["LD_LIBRARY_PATH"] = env.get("LD_LIBRARY_PATH", os.environ.get("LD_LIBRARY_PATH", ""))

# Use the image's NCCL, torch and NVSHMEM libraries on the driver and actors.
libraries = []
for name in ("nvidia/nccl/lib", "torch/lib", "nvidia/nvshmem/lib"):
    directory = next((Path(p) / name for p in site.getsitepackages() if (Path(p) / name).is_dir()), None)
    if directory:
        libraries.append(str(directory))
libraries.extend(filter(None, worker["LD_LIBRARY_PATH"].split(os.pathsep)))
worker["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(libraries))

if dry_run == "0" and "TE_SOURCE" in worker:
    te = Path(worker["TE_SOURCE"])
    if not te.is_absolute() or not (te / "transformer_engine/__init__.py").is_file():
        raise ValueError("TE_SOURCE must point to the patched transformer_engine package root")

propagate = set(filter(None, env.get("RELAX_PROPAGATE_ENV_VARS", "").split(",")))
worker["RELAX_PROPAGATE_ENV_VARS"] = ",".join(sorted(propagate.union(worker)))
env.update(worker)
# Only the training actors use 32 CUDA connections.
env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
print(json.dumps(runtime))
print(json.dumps(worker))
PY
)
RUNTIME_ENV_JSON=${runtime_json%%$'\n'*}
TRAIN_ENV_JSON=${runtime_json#*$'\n'}

# Keep the shared experts in BF16 and enable FP8 only for projections and routed experts.
PRECISION_ARGS=(
    --bf16
    --fp8-format hybrid
    --fp8-recipe tensorwise
    --fp8-target-modules attention routed-experts
    --mok-fp8-transport both
    --mok-fp8-direct
    --mok-fp8-fuse-fc1
    --mok-fp8-overlap-dx-dw
)

PARALLEL_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 1
    --context-parallel-size "$CP"
    --linear-cp-mode headwise
    --expert-model-parallel-size "$EP"
    --expert-tensor-parallel-size 1
    --pipeline-model-parallel-layout 'Et*40mL'
    --moe-token-dispatcher-type alltoall
    --moe-grouped-gemm
    --colocate
    --no-rope-fusion
    --sft-chunked-logits
    --sft-logits-chunk-size "${SFT_LOGITS_CHUNK_SIZE:-32768}"
    --recompute-granularity full
    --recompute-method "${RECOMPUTE_METHOD:-uniform}"
    --recompute-num-layers "${RECOMPUTE_NUM_LAYERS:-2}"
    --no-offload-train
    --empty-unused-memory-level 0
    --moe-router-fusion
    --moe-megakernel-backend mok
    --moe-megakernel-backend-config "{\"shared_expert_mode\":\"native\",\"fixed_num_local_tokens\":$MAX_TOKENS_PER_GPU}"
)

CKPT_ARGS=(
    --ckpt-format torch_dist
    --trust-remote-code
    --hf-checkpoint "${MODEL_DIR}"
    --ref-load "${MODEL_DIR}"
    --megatron-to-hf-mode bridge
    --load "${ckpt_dir}"
    --num-rollout "${TRAIN_STEPS}"
    "${resume_args[@]}"
)
if [[ "$SAVE_INTERVAL" != 0 ]]; then
    CKPT_ARGS+=(
        --save "${ckpt_dir}"
        --save-interval "${SAVE_INTERVAL}"
        --max-actor-ckpt-to-keep "${MAX_ACTOR_CKPT_TO_KEEP:-2}"
    )
fi

SFT_ARGS=(
    --loss-type sft
    --prompt-data "${DATA_DIR}"
    --input-key messages
    --tool-key tools
    --apply-chat-template
    --apply-chat-template-kwargs '{"add_generation_prompt":false,"preserve_thinking":true}'
    --sft-invalid-multimodal-strategy skip
    --sft-oversize-strategy skip
    --calculate-per-token-loss
    --rollout-max-context-len "$SEQ_LENGTH"
    --global-batch-size "$GBS"
    --rollout-batch-size "$GBS"
    --n-samples-per-prompt 1
    --micro-batch-size 1
    --seq-length "$SEQ_LENGTH"
    --use-dynamic-batch-size
    --max-tokens-per-gpu "$MAX_TOKENS_PER_GPU"
    --data-pad-size-multiplier 4096
    --per-rank-fetch
    --sft-prefetch-num-workers "${SFT_PREFETCH_NUM_WORKERS:-16}"
    --sft-train-data-prefetch
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list '(^|\.)per_layer_embedding\.|self_attention\.indexer\.' 'ple[.]ple_embedding[.]weight$'
    --enable-mtp-training
    --mtp-num-layers 1
    --mtp-loss-scaling-factor "${MTP_LOSS_SCALING_FACTOR:-0.1}"
    --mtp-detach-paths none
    --multimodal-keys '{"image":"images"}'
    --image-max-token-num "${IMAGE_MAX_TOKEN_NUM:-128}"
    --sft-packing-strategy binpack
    --sft-dp-balance-strategy "$DP_BALANCE"
)
if [[ "$EVAL_SIZE" != none ]]; then
    SFT_ARGS+=(
        --eval-size "$EVAL_SIZE"
        --eval-interval "${EVAL_INTERVAL:-100}"
    )
fi

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr "${LR:-2e-5}"
    --lr-decay-style cosine
    --lr-decay-iters "${LR_DECAY_ITERS:-200}"
    --min-lr "${MIN_LR:-2e-6}"
    --lr-warmup-fraction "${LR_WARMUP_FRACTION:-0.05}"
    --lr-warmup-init 0
    --weight-decay "${WEIGHT_DECAY:-0.1}"
    --adam-beta1 0.9
    --adam-beta2 0.98
    --adam-eps 1e-8
    --clip-grad 1.0
    --use-distributed-optimizer
    --use-precision-aware-optimizer
    --no-store-param-remainders
)

MISC_ARGS=(
    --seed "${SEED:-9714}"
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --attention-softmax-in-fp32
    --attention-backend flash
    --accumulate-allreduce-grads-in-fp32
    --train-env-vars "${TRAIN_ENV_JSON}"
    --overlap-grad-reduce
    --overlap-param-gather
    --use-health-check
    --max-global-restart 0
)

METRICS_ARGS=(
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${EXP_NAME}-${now}"
)
if [[ "$CLEARML" == 1 ]]; then METRICS_ARGS+=(--use-clearml); fi
if [[ "$PROFILE" == 1 ]]; then
    # PyTorch counts steps from zero in each training process.
    step=$((PROFILE_UPDATE - completed_updates - 1))
    METRICS_ARGS+=(
        --use-pytorch-profiler
        --profile-target train_overall
        --profile-step-start "$step"
        --profile-step-end "$step"
        --profile-ranks 0 8 16 24
        --profile-output-dir "${run_dir}/traces"
    )
fi

RESOURCE_ARGS=(
    --resource '{"sft":[1,0],"actor":[1,32]}'
    --actor-num-nodes 4
    --actor-num-gpus-per-node 8
    --sft-max-in-flight-steps 4
    --sft-tq-timeout-minutes 120
    --num-data-storage-units 2
)

TRAIN_CMD=(
    python -m relax.entrypoints.train
    "${RESOURCE_ARGS[@]}"
    "${MODEL_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${SFT_ARGS[@]}"
    "${PARALLEL_ARGS[@]}"
    "${PRECISION_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    "${MISC_ARGS[@]}"
    "${METRICS_ARGS[@]}"
)

if [[ "$DRY_RUN" == 1 ]]; then
    python - "${RUNTIME_ENV_JSON}" "${TRAIN_CMD[@]}" <<'PY'
import json
import sys

print(json.dumps({"runtime_env": json.loads(sys.argv[1]), "argv": sys.argv[2:]}, indent=2))
PY
    exit 0
fi

cd "${RELAX}"
if [[ "${1:-}" == --check ]]; then
    env "${ENV_ARGS[@]}" python -B - <<'PY'
from importlib.machinery import PathFinder
from importlib.util import find_spec

required = ("megatron.core", "megatron.bridge", "transformer_engine")
missing = [name for name in required if find_spec(name) is None]
# Check the training modules without importing MoK's CUDA extension.
mok = find_spec("mok")
paths = mok.submodule_search_locations if mok else None
for name in ("mok.functional", "mok.ops"):
    if not paths or PathFinder.find_spec(name, paths) is None:
        missing.append(name)
if missing:
    raise SystemExit("Missing local training packages: " + ", ".join(missing))
PY
    echo "Validated local paths and package discovery. No Ray job submitted."
    exit 0
fi

mkdir -p "${SAVE_DIR}/${EXP_NAME}"
mkdir "$run_dir"
echo "Run directory: $run_dir"
ray_args=()
if [[ "$RAY_NO_WAIT" == 1 ]]; then ray_args+=(--no-wait); fi
ray job submit "${ray_args[@]}" \
    --address="${RAY_JOBS_ADDRESS}" \
    --submission-id "${EXP_NAME}-${now}-$$" \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    -- "${TRAIN_CMD[@]}" \
    2>&1 | tee "${run_dir}/driver.log"
