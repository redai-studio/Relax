#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# MoK BF16/FSDP 128K–1M SFT on 32 GPUs; native supports legacy checkpoints.
# Use the image built with the long-context prerequisites and PLE optimization.
# Required paths must be accessible on every node. DRY_RUN=1 never submits a job.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
export RELAX="${RELAX_ROOT}"
source "${RELAX_ROOT}/scripts/models/qwen38-flash-next.sh"
# Checkpoint paths must agree with the recipe's saved configuration.
for arg in "$@"; do
    case "${arg}" in
        --load|--load=*|--save|--save=*)
            echo 'Use SAVE_DIR, EXP_NAME and SAVE_INTERVAL instead of --load/--save' >&2
            exit 2 ;;
    esac
done
export QWEN38_BACKEND_PROFILE="${QWEN38_BACKEND_PROFILE:-mok-fsdp-bf16}"
case "${QWEN38_BACKEND_PROFILE}" in
    native|mok-fsdp-bf16) ;;
    *) echo 'QWEN38_BACKEND_PROFILE must be native or mok-fsdp-bf16' >&2; exit 2 ;;
esac
if [[ "${QWEN38_BACKEND_PROFILE}" == mok-fsdp-bf16 && "${RELAX_SKIP_NONFINITE_GRAD:-0}" == 1 ]]; then
    echo 'RELAX_SKIP_NONFINITE_GRAD=1 is incompatible with MoK/FSDP' >&2; exit 2
fi
export CONTEXT_LENGTH="${CONTEXT_LENGTH:-512k}"
case "${CONTEXT_LENGTH}" in
    128k) SEQ_LENGTH=131072; CP_SIZE=8; budget=16384; transport=halo ;;
    256k) SEQ_LENGTH=262144; CP_SIZE=8; budget=32768; transport=halo ;;
    512k) SEQ_LENGTH=524288; CP_SIZE=8; budget=65536; transport=full ;;
    1m) SEQ_LENGTH=1048576; CP_SIZE=16; budget=32768; transport=adaptive ;;
    *) echo 'CONTEXT_LENGTH must be 128k, 256k, 512k or 1m' >&2; exit 2 ;;
esac
PP_SIZE=2
DEFAULT_LAYOUT='Et*24|t*24mL'
TOKEN_DISPATCHER=flex
CKPT_FORMAT=torch_dist
if [[ "${QWEN38_BACKEND_PROFILE}" == mok-fsdp-bf16 ]]; then
    PP_SIZE=1; CP_SIZE=8; budget=$((SEQ_LENGTH / CP_SIZE)); transport=halo
    DEFAULT_LAYOUT='Et*48mL'; TOKEN_DISPATCHER=alltoall; CKPT_FORMAT=fsdp_dtensor
    export QWEN38_CUDA_DEVICE_MAX_CONNECTIONS="${QWEN38_CUDA_DEVICE_MAX_CONNECTIONS:-32}"
    default_pointwise=0; default_offload=0
    if (( SEQ_LENGTH >= 524288 )); then default_pointwise=32768; default_offload=1; fi
elif [[ "${CONTEXT_LENGTH}" != 512k && "${CONTEXT_LENGTH}" != 1m ]]; then
    echo '128k/256k require QWEN38_BACKEND_PROFILE=mok-fsdp-bf16' >&2; exit 2
fi
export SEQ_LENGTH CP_SIZE
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-${budget}}"
export QWEN38_PLE_INPUT_HALO_TRANSPORT="${QWEN38_PLE_INPUT_HALO_TRANSPORT:-${transport}}"
case "${RESUME:-0}" in
    0|1) ;;
    *) echo 'RESUME must be 0 or 1' >&2; exit 2 ;;
esac
if [[ "${RESUME:-0}" == 1 ]]; then
    : "${EXP_NAME:?Set EXP_NAME to the original experiment name for resume}"
fi
: "${MODEL_DIR:?Set MODEL_DIR to the HF model directory}"
: "${DATA_DIR:?Set DATA_DIR to the prompt-data directory or file}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
: "${MEGATRON:?Set MEGATRON to the installed Megatron-LM repository}"
export MEGATRON
# Use the unified image's installed Bridge, Python dependencies and HybridEP.
# The image supplies this revision for worker package validation, not feature selection.
if [[ "${QWEN38_BACKEND_PROFILE}" == native ]]; then
    : "${RELAX_HYBRID_EP_COMMIT:?Use the unified Blackwell image with HybridEP installed}"
fi
# Resolve shared libraries from the active Python environment without importing CUDA.
# Explicit library directories and inherited loader paths remain available.
LD_LIBRARY_PATH=$(python3 - <<'PYLIB'
import os
import site
from pathlib import Path

paths = []
for variable, relative in (("TORCH_LIB_PATH", "torch/lib"), ("NVSHMEM_LIB_PATH", "nvidia/nvshmem/lib")):
    directory = os.environ.get(variable)
    if not directory:
        directory = next((str(Path(root) / relative) for root in site.getsitepackages()
                          if (Path(root) / relative).is_dir()), None)
    if directory:
        paths.append(directory)
paths.extend(filter(None, os.environ.get("LD_LIBRARY_PATH", "").split(":")))
print(":".join(dict.fromkeys(paths)))
PYLIB
)
export LD_LIBRARY_PATH
if [[ ! "${SEQ_LENGTH}" =~ ^[1-9][0-9]*$ || ! "${MAX_TOKENS_PER_GPU}" =~ ^[1-9][0-9]*$ ]] ||
    (( MAX_TOKENS_PER_GPU * CP_SIZE > SEQ_LENGTH )); then
    echo "Require positive MAX_TOKENS_PER_GPU * CP_SIZE <= SEQ_LENGTH for the SFT sample limit" >&2
    exit 2
fi
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
export RELAX_SKIP_CLUSTER_CLEANUP="${RELAX_SKIP_CLUSTER_CLEANUP:-1}"
export EXP_NAME="${EXP_NAME:-qwen38-${CONTEXT_LENGTH}-32gpu}"
export PROJECT_NAME="${PROJECT_NAME:-Relax/sft/qwen38-long-context}"
export LOAD_DIR="${LOAD_DIR:-${SAVE_DIR}/${EXP_NAME}}"
if [[ "${RESUME:-0}" != 1 && "${LOAD_DIR}" != "${SAVE_DIR}/${EXP_NAME}" ]]; then
    echo 'A separate LOAD_DIR requires RESUME=1' >&2; exit 2
fi
now=$(date "+%Y%m%d-%H%M%S")
export SUBMISSION_ID="${SUBMISSION_ID:-${EXP_NAME}-${now}-$$}"

# RAY_API_SERVER_ADDRESS is shared by Ray node discovery and job submission.

# Use an exclusive Ray cluster; the operator must prevent concurrent training.
if [[ "${DRY_RUN:-0}" != 1 && -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    exec bash "${RELAX}/scripts/entrypoint/ray-job.sh" "${BASH_SOURCE[0]}" "$@"
fi

# Explicit driver/actor settings override entrypoint defaults (notably connections=1).
ENV_ARGS=(
    "QWEN48_PP_PAYLOAD_UNBATCHED=${QWEN48_PP_PAYLOAD_UNBATCHED:-1}"
    "QWEN38_PLE_INPUT_HALO_CP=${QWEN38_PLE_INPUT_HALO_CP:-1}"
    "QWEN38_PLE_INPUT_HALO_TRANSPORT=${QWEN38_PLE_INPUT_HALO_TRANSPORT:-full}"
    RELAX_QWEN38_QSA_CP=1
    RELAX_QWEN38_QSA_MIXED_LONG_BACKEND=cute
    "RELAX_QWEN38_GDN_CP_PREBUILD_ROUTE=${RELAX_QWEN38_GDN_CP_PREBUILD_ROUTE:-0}"
    RELAX_QWEN38_PLE_CP_FUSED_CONV=0
    RELAX_QWEN38_QSA_CP_TP_SELECTOR=0
    "RELAX_SKIP_NONFINITE_GRAD=${RELAX_SKIP_NONFINITE_GRAD:-0}"
    MCORE_QSA_SPARSE_BACKEND=id_sparse
    TORCHINDUCTOR_COMPILE_THREADS=1
    QWEN38_PLE_CPU_OFFLOAD=1
    "RELAX_HYBRID_EP_COMMIT=${RELAX_HYBRID_EP_COMMIT}"
    "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"
    RELAX_PROPAGATE_ENV_VARS=QWEN38_WORKSPACE,SAVE_DIR,RELAX_PROFILE_DIR,TENSORBOARD_DIR,CLEARML_CACHE_DIR,CLEARML_OFFLINE_MODE,PYTHONDONTWRITEBYTECODE,RELAX_HYBRID_EP_COMMIT,LD_LIBRARY_PATH,NVLINK_DOMAIN_SIZE,USE_MNNVL,CUDA_DEVICE_MAX_CONNECTIONS,QWEN38_RUN_DIR,RELAX_SKIP_NONFINITE_GRAD
    NCCL_NVLS_ENABLE=0
    "PYTHONPATH=${RELAX}:${MEGATRON}${QWEN38_EXTRA_PYTHONPATH:+:${QWEN38_EXTRA_PYTHONPATH}}"
    "MEGATRON=${MEGATRON}"
    "RELAX=${RELAX}"
    PYTHONNOUSERSITE=1
    "CUDA_DEVICE_MAX_CONNECTIONS=${QWEN38_CUDA_DEVICE_MAX_CONNECTIONS:-1}"
    RELAX_FLA_CONV_NB_MODE=none
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8
    TOKENIZERS_PARALLELISM=false
    RELAX_QWEN38_QSA_FUSED_ATTENTION=0
    RELAX_QWEN38_RETAIN_QSA_ATTENTION=0
    RELAX_QWEN38_QSA_FIXED_POOL=0
    RELAX_QWEN38_QSA_SPARSE_BLOCKMASK=1
    RELAX_QWEN38_RECORD_FUNCTION_TAGS=1
    RELAX_QWEN38_QSA_LOCAL_QUERY=1
    RELAX_QWEN38_ROUTER_SORTED_REPLAY=1
    RELAX_QWEN38_QSA_ROUTED_QKV=1
    RELAX_QWEN38_QSA_RECOMPUTE_REPLAY=1
    RELAX_QWEN38_QSA_CPU_LAYOUT=1
    RELAX_QWEN38_PLE_STREAMED=0
    RELAX_QWEN38_GDN_OUTPUT_SAFE_CONFIG=1
    RELAX_QWEN38_FLA_CONV_CACHE_REUSE=1
    RELAX_QWEN38_QSA_COMMUNITY_BACKEND=mixed
    "QWEN38_WORKSPACE=${RELAX}"
    "SAVE_DIR=${SAVE_DIR}"
    RELAX_SFT_RESIDENT_PARAM_OVERLAP=0
    RAY_OVERRIDE_JOB_RUNTIME_ENV=1
    "TENSORBOARD_DIR=${SAVE_DIR}/tensorboard"
    "CLEARML_CACHE_DIR=${SAVE_DIR}/clearml"
    "RELAX_PROFILE_DIR=${SAVE_DIR}/traces"
    PYTHONDONTWRITEBYTECODE=1
    RELAX_PROFILE_RANKS=0,8,16,24
    RELAX_PROFILE_GZIP_LEVEL=1
    FLA_CACHE_RESULTS=1
    TRITON_CACHE_AUTOTUNING=1
    TORCHINDUCTOR_FX_GRAPH_CACHE=1
    TORCHINDUCTOR_AUTOTUNE_LOCAL_CACHE=1
    "RELAX_AUTOTUNE_LOG_DIR=${SAVE_DIR}/autotune"
    RELAX_QWEN38_HC_FUSED_MIX=1
    # Recompute HC intermediates for long inputs and output heads.
    "RELAX_QWEN38_HC_RECOMPUTE=${RELAX_QWEN38_HC_RECOMPUTE:-1}"
    "RELAX_QWEN38_HC_OUTER_BYPASS_MAX_LOCAL_ROWS=${RELAX_QWEN38_HC_OUTER_BYPASS_MAX_LOCAL_ROWS:-65536}"
    RELAX_QWEN38_QSA_TP_SELECTOR=1
    RELAX_QWEN38_QSA_FUSED_SELECTOR=0
    RELAX_QWEN38_QSA_GROUPED_BACKWARD_WARPS=4
    RELAX_QWEN38_QSA_FLEX_SPARSE_MASK=1
    NVLINK_DOMAIN_SIZE=8
    USE_MNNVL=0
    RELAX_QWEN38_HC_FUSED_COMBINE=1
    RELAX_QWEN38_PLE_FUSED_CONV=1
    "QWEN38_RUN_DIR=${SAVE_DIR}"
    RELAX_QWEN38_QSA_MIXED_FLEX_MAX_LEN=0
    RELAX_QWEN38_QSA_GROUPED_BACKWARD_STAGES=3
    RELAX_SFT_MTP_ACCEPTANCE_METRICS=0
    RELAX_QWEN38_QSA_GROUPED_BACKWARD_BLOCK_K=32
    RELAX_QWEN38_QSA_SELECTOR_COMPILE=1
)
if [[ "${QWEN38_BACKEND_PROFILE}" == mok-fsdp-bf16 ]]; then
    filtered_env=()
    for entry in "${ENV_ARGS[@]}"; do
        case "${entry%%=*}" in
            QWEN48_PP_PAYLOAD_UNBATCHED|RELAX_HYBRID_EP_COMMIT|RELAX_QWEN38_HC_RECOMPUTE|RELAX_QWEN38_HC_OUTER_BYPASS_MAX_LOCAL_ROWS|RELAX_FLA_CONV_NB_MODE) continue ;;
            RELAX_PROPAGATE_ENV_VARS) entry="${entry//,RELAX_HYBRID_EP_COMMIT/}" ;;
        esac
        filtered_env+=("${entry}")
    done
    ENV_ARGS=("${filtered_env[@]}"
        PYTHONUNBUFFERED=1
        "OMP_NUM_THREADS=${OMP_NUM_THREADS:-24}"
        "MKL_NUM_THREADS=${MKL_NUM_THREADS:-24}"
        "OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-24}"
        "CLEARML_OFFLINE_MODE=${CLEARML_OFFLINE_MODE:-0}"
        "NVSHMEM_DISABLE_NCCL=${NVSHMEM_DISABLE_NCCL:-1}"
        "NVTE_USE_CUTLASS_GROUPED_GEMM=${NVTE_USE_CUTLASS_GROUPED_GEMM:-0}"
        "NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK=${NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK:-1}"
        RELAX_QWEN38_HC_TRITON_MIX=1
        RELAX_QSA_EXACT_FRESH_MODE=ordinal-full
        "RELAX_QWEN38_QSA_SELECTOR_BACKEND=${RELAX_QWEN38_QSA_SELECTOR_BACKEND:-dosa}"
        "RELAX_QWEN38_HC_HEAD_RECOMPUTE=${RELAX_QWEN38_HC_HEAD_RECOMPUTE:-1}"
        "RELAX_QWEN38_PLE_POINTWISE_CHUNK_ROWS=${RELAX_QWEN38_PLE_POINTWISE_CHUNK_ROWS:-${default_pointwise}}"
        "RELAX_QWEN38_CHECKPOINT_CPU_OFFLOAD=${RELAX_QWEN38_CHECKPOINT_CPU_OFFLOAD:-${default_offload}}"
        "RELAX_QWEN38_CHECKPOINT_ASYNC_D2H=${RELAX_QWEN38_CHECKPOINT_ASYNC_D2H:-${default_offload}}"
        "RELAX_QWEN38_CHECKPOINT_H2D_PREFETCH=${RELAX_QWEN38_CHECKPOINT_H2D_PREFETCH:-${default_offload}}"
        "RELAX_QWEN38_CHECKPOINT_CHUNK_BYTES=${RELAX_QWEN38_CHECKPOINT_CHUNK_BYTES:-1073741824}"
    )
    if [[ -n "${NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME:-}" ]]; then
        ENV_ARGS+=("NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=${NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME}")
    fi
fi
unset NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN
export "${ENV_ARGS[@]}"
BASE_RUNTIME_ENV_JSON="${RUNTIME_ENV_JSON:-"{}"}"
TRAIN_ENV_JSON=$(python3 - "${BASE_RUNTIME_ENV_JSON}" "${ENV_ARGS[@]}" <<'PYENV'
import json
import os
import sys

base_env = json.loads(sys.argv[1]).get("env_vars", {})
train_env = dict(item.split("=", 1) for item in sys.argv[2:])
# Explicit shell overrides take priority over inherited Ray settings.
for key, default in (
    ("RELAX_QWEN38_QSA_SELECTOR_BACKEND", "torch"),
    ("QWEN38_DOSA_VARIANT", ""),
    ("QWEN38_DOSA_INTERVAL_CONFIG", "{}"),
):
    train_env[key] = os.environ.get(key, base_env.get(key)) or default
print(json.dumps(train_env))
PYENV
)
RUNTIME_ENV_JSON=$(python3 - "${BASE_RUNTIME_ENV_JSON}" "${TRAIN_ENV_JSON}" <<'PYRUNTIME'
import json
import sys
runtime = json.loads(sys.argv[1])
runtime.setdefault("env_vars", {}).pop("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", None)
runtime["env_vars"].update(json.loads(sys.argv[2]))
print(json.dumps(runtime))
PYRUNTIME
)

# Native splits 48 decoder layers across PP2; MoK/FSDP keeps them on PP1.
PARALLEL_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size "${PP_SIZE}"
    --context-parallel-size "${CP_SIZE}"
    --linear-cp-mode headwise
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --pipeline-model-parallel-layout "${PIPELINE_LAYOUT:-${DEFAULT_LAYOUT}}"
    --moe-token-dispatcher-type "${TOKEN_DISPATCHER}"
    --moe-grouped-gemm
    --colocate
    --no-rope-fusion
    --sft-chunked-logits
    --sft-logits-chunk-size 2048
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 2
    --no-offload-train
    --empty-unused-memory-level 0
)

if [[ "${QWEN38_BACKEND_PROFILE}" == native ]]; then
    PARALLEL_ARGS+=(--moe-flex-dispatcher-backend hybridep)
else
    MOK_CONFIG="{\"fsdp_bf16\":true,\"shared_expert_mode\":\"native\",\"fixed_num_local_tokens\":$((SEQ_LENGTH / CP_SIZE)),\"macrobatch_size\":131072,\"fwd_num_comm_sms\":48,\"bwd_num_comm_sms\":56}"
    PARALLEL_ARGS+=(
        --use-megatron-fsdp --data-parallel-sharding-strategy optim_grads_params
        --megatron-fsdp-main-grads-dtype fp32 --megatron-fsdp-grad-comm-dtype bf16
        --no-gradient-accumulation-fusion
        --moe-megakernel-backend mok --moe-megakernel-backend-config "${MOK_CONFIG}"
        --custom-megatron-init-path relax.backends.megatron.fused_linear_ce.enable_mfsdp_persistent_head
    )
fi

# Relax takes an integer interval and always saves on the final step.
SAVE_INTERVAL="${SAVE_INTERVAL:-none}"
SAVE_ARGS=()
if [[ "${SAVE_INTERVAL}" != none ]]; then
    SAVE_ARGS=(--save "${SAVE_DIR}/${EXP_NAME}" --save-interval "${SAVE_INTERVAL}")
fi
EVAL_ARGS=()
if [[ "${EVAL_SIZE:-none}" != none ]]; then
    EVAL_ARGS=(--eval-size "${EVAL_SIZE}")
fi

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_DIR}"
    --ref-load "${MODEL_DIR}"
    --megatron-to-hf-mode bridge
    --num-rollout "${NUM_STEPS:-200}"
    --load "${LOAD_DIR}"
    "${SAVE_ARGS[@]}"
    --ckpt-format "${CKPT_FORMAT}"
    --max-actor-ckpt-to-keep 2
)

SFT_ARGS=(
    --loss-type sft
    --prompt-data "${DATA_DIR}"
    "${EVAL_ARGS[@]}"
    --input-key messages
    --tool-key tools
    --apply-chat-template
    --apply-chat-template-kwargs '{"add_generation_prompt":false,"preserve_thinking":true,"add_non_thinking_prefix":false}'
    --sft-invalid-multimodal-strategy error
    --sft-oversize-strategy custom
    --sft-oversize-custom-function-path relax.engine.sft.dataset.oversize.keep_within_sequence_limit
    --calculate-per-token-loss
    # The hook reads --seq-length after multimodal expansion. Do not set
    # rollout-max-context-len: this recipe deliberately permits long singletons.
    --global-batch-size "${GBS:-32}"
    --rollout-batch-size "${GBS:-32}"
    --n-samples-per-prompt 1
    --micro-batch-size 1
    --seq-length "${SEQ_LENGTH}"
    --use-dynamic-batch-size
    --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
    --data-pad-size-multiplier 4096
    --per-rank-fetch
    --sft-prefetch-num-workers 16
    --sft-train-data-prefetch
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list '(^|\.)per_layer_embedding\.|self_attention\.indexer\.'
    --enable-mtp-training
    --mtp-num-layers 1
    --mtp-loss-scaling-factor 0.1
    --mtp-detach-paths none
    --multimodal-keys '{"image":"images"}'
    --image-max-token-num "${IMAGE_MAX_TOKENS:-128}"
    --sft-image-preprocess-on-rank
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr "${LR:-2e-5}"
    --lr-decay-style cosine
    --lr-decay-iters 200
    --min-lr "${MIN_LR:-2e-6}"
    --lr-warmup-fraction 0.05
    --lr-warmup-init 0
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --adam-eps 1e-8
    --clip-grad 1.0
    --use-distributed-optimizer
    --use-precision-aware-optimizer
    --no-store-param-remainders
    --moe-aux-loss-coeff 0
    --moe-router-load-balancing-type aux_loss
)

MISC_ARGS=(
    --seed "${SEED:-9714}"
    --bf16
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --attention-softmax-in-fp32
    --attention-backend flash
    --accumulate-allreduce-grads-in-fp32
    --use-health-check
    --max-global-restart 0
    --train-env-vars "${TRAIN_ENV_JSON}"
    --overlap-grad-reduce
    --overlap-param-gather
)

if [[ "${QWEN38_BACKEND_PROFILE}" == native ]]; then
    OPTIMIZER_ARGS+=(--chunked-optimizer-state-offload --optimizer-state-offload-fraction 1.0 --optimizer-state-offload-chunk-size-mb 0)
    MISC_ARGS+=(--moe-flex-dispatcher-num-sms 80 --moe-hybridep-pad-variable-tokens --moe-shared-expert-overlap)
fi

METRICS_ARGS=(
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${EXP_NAME}-${now}"
)

if [[ "${USE_CLEARML:-0}" == 1 ]]; then METRICS_ARGS+=(--use-clearml); fi
if [[ "${RESUME:-0}" == 1 ]]; then CKPT_ARGS+=(--use-checkpoint-opt_param-scheduler); fi

TRAIN_ARGS=(
    --resource '{"sft":[1,0],"actor":[1,32]}'
    --actor-num-nodes 4
    --actor-num-gpus-per-node 8
    --sft-max-in-flight-steps 4
    # The first 512k step can exceed the default 30-minute queue timeout.
    --sft-tq-timeout-minutes 120
    --num-data-storage-units 2
    "${MODEL_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${SFT_ARGS[@]}"
    "${PARALLEL_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    "${MISC_ARGS[@]}"
    "${METRICS_ARGS[@]}"
    "$@"
)

# The MoK/FSDP profile records its semantic argv and selected feature flags.
# Output locations and the requested checkpoint step may differ on resume.
export QWEN38_PROFILE_IDENTITY_JSON='{}'
if [[ "${QWEN38_BACKEND_PROFILE}" == mok-fsdp-bf16 ]]; then
    QWEN38_PROFILE_IDENTITY_JSON=$(python3 - "${TRAIN_ENV_JSON}" "${TRAIN_ARGS[@]}" <<'PYPROFILE'
import json
import sys

skip_values = {"--load", "--save", "--save-interval", "--ckpt-step", "--tb-project-name",
               "--tb-experiment-name", "--train-env-vars", "--cross-entropy-backend"}
skip_flags = {"--use-checkpoint-opt_param-scheduler", "--use-clearml",
              "--sft-selective-logits", "--no-sft-selective-logits"}
args = iter(sys.argv[2:])
semantic = []
for arg in args:
    key, separator, _ = arg.partition("=")
    if key in skip_values:
        if not separator:
            next(args)
    elif key not in skip_flags:
        semantic.append(arg)
env = json.loads(sys.argv[1])
features = {k: v for k, v in env.items() if k.startswith(("RELAX_QWEN38_", "RELAX_SFT_", "QWEN38_PLE_", "QWEN38_DOSA_"))
            or k in {"RELAX_QSA_EXACT_FRESH_MODE", "MCORE_QSA_SPARSE_BACKEND"}}
print(json.dumps({"backend_profile": "mok-fsdp-bf16", "argv": semantic, "features": features}))
PYPROFILE
)
    export QWEN38_PROFILE_IDENTITY_JSON
fi

# Keep data semantics and parallel/optimizer settings consistent on resume.
# This is a recipe check; checkpoint loading and data-position recovery remain native.
RECIPE_CLI_DEFAULTS=$(RUNTIME_ENV_JSON="${RUNTIME_ENV_JSON}" python3 - "${SAVE_DIR}/${EXP_NAME}" "${RESUME:-0}" "${DRY_RUN:-0}" \
    "${CONTEXT_LENGTH}" "${MODEL_DIR}" "${DATA_DIR}" "${SEQ_LENGTH}" "${CP_SIZE}" \
    "${MAX_TOKENS_PER_GPU}" "${GBS:-32}" "${SEED:-9714}" \
    "${QWEN38_PLE_INPUT_HALO_TRANSPORT}" "${LR:-2e-5}" "${MIN_LR:-2e-6}" \
    "${PIPELINE_LAYOUT:-${DEFAULT_LAYOUT}}" "$@" <<'PYIDENTITY'
import json
import os
import sys
from pathlib import Path

from relax.utils.env import EnvProperty

selective_options = {"--sft-selective-logits": True, "--no-sft-selective-logits": False}
legacy_env = "RELAX_SFT_SELECTIVE_LOGITS"
legacy_ce_env = ("RELAX_SFT_FUSED_LINEAR_CE", "RELAX_LOGPROB_CE_IMPL", "RELAX_MTP_CE_IMPL")


def selective_logits_override(argv):
    return next((selective_options[arg] for arg in reversed(argv) if arg in selective_options), None)


def remove_ce_backend(argv):
    kept = []
    backend = None
    args = iter(argv)
    for arg in args:
        option, equals, value = arg.partition("=")
        if option == "--cross-entropy-backend":
            backend = value if equals else next(args)
        else:
            kept.append(arg)
    return kept, backend


def reject_legacy_keys(env, source):
    if legacy_env in env:
        raise SystemExit(f"Remove {legacy_env} from {source} and use a selective logits CLI switch")
    for key in legacy_ce_env:
        if key in env:
            raise SystemExit(f"Remove {key} from {source} and use --cross-entropy-backend")


def normalize_worker_overrides(argv, *, legacy=False):
    normalized = []
    last_settings = {}
    args = iter(argv)
    for arg in args:
        option, equals, value = arg.partition("=")
        if option != "--train-env-vars":
            normalized.append(arg)
            continue
        worker_env = json.loads(value if equals else next(args))
        if not legacy:
            reject_legacy_keys(worker_env, "--train-env-vars")
        last_settings = {key: worker_env.pop(key) for key in (legacy_env, *legacy_ce_env) if key in worker_env}
        # Keep an empty override: the last --train-env-vars replaces the built-in one.
        normalized.extend((option, json.dumps(worker_env, sort_keys=True)))
    return normalized, last_settings


def saved_effective_config(root):
    try:
        return json.loads((root / "logs/effective-config.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        # An older run may have been interrupted while writing its effective config.
        return {}


def legacy_ce_backend(env):
    fused_key, logprob_key, mtp_key = legacy_ce_env
    # The original recipe enabled fused LM head + CE. A worker override may
    # disable it and select independent CE implementations for main and MTP.
    fused = EnvProperty(fused_key, bool, False).parse(env.get(fused_key, "1"))
    logprob = EnvProperty(logprob_key, str, "native").parse(env.get(logprob_key))
    mtp = EnvProperty(mtp_key, str, "native").parse(env.get(mtp_key))
    if fused and (not (logprob_key in env or mtp_key in env) or logprob == mtp == "te"):
        return "fused_linear_ce"
    if not fused and logprob == mtp and logprob in ("native", "te"):
        return logprob
    raise SystemExit(
        "Saved main and MTP CE settings cannot be reproduced by one --cross-entropy-backend. "
        "Resume this checkpoint with the original Relax revision."
    )


root, resume, dry = Path(sys.argv[1]), sys.argv[2] == "1", sys.argv[3] == "1"
keys = ("context_length", "model", "data", "seq_length", "cp", "packing_budget", "gbs", "seed",
        "ple_transport", "lr", "min_lr", "pipeline_layout")
identity = dict(zip(keys, sys.argv[4:16], strict=True))
extra = iter(sys.argv[16:])
identity["extra_args"] = []
for arg in extra:
    if arg == "--ckpt-step":
        next(extra)
    elif not arg.startswith("--ckpt-step=") and arg != "--use-checkpoint-opt_param-scheduler":
        identity["extra_args"].append(arg)
requested = selective_logits_override(identity["extra_args"])
identity["extra_args"] = [arg for arg in identity["extra_args"] if arg not in selective_options]
identity["extra_args"], requested_backend = remove_ce_backend(identity["extra_args"])
identity["extra_args"], _ = normalize_worker_overrides(identity["extra_args"])
reject_legacy_keys(os.environ, "the launcher environment")
reject_legacy_keys(json.loads(os.environ["RUNTIME_ENV_JSON"]).get("env_vars", {}), "RUNTIME_ENV_JSON")

profile = json.loads(os.environ["QWEN38_PROFILE_IDENTITY_JSON"])
if profile:
    identity["profile"] = profile


def resume_extra_args(argv):
    result = []
    extra = iter(argv)
    for arg in extra:
        key, separator, _ = arg.partition("=")
        if key == "--save-interval":
            if not separator:
                next(extra)
        else:
            result.append(arg)
    return result


if profile:
    identity["extra_args"] = resume_extra_args(identity["extra_args"])
source = Path(os.environ["LOAD_DIR"])
same_output = root.resolve() == source.resolve()
tracker = source / "latest_checkpointed_iteration.txt"
manifest = source / "recipe-config.json"
saved = None
saved_backend = "fused_linear_ce"
if resume:
    if not tracker.is_file() or not manifest.is_file():
        raise SystemExit("Resume requires the original checkpoint tracker and recipe-config.json")
    saved = json.loads(manifest.read_text())
    migrate = "sft_selective_logits" not in saved
    saved["extra_args"], saved_extra_backend = remove_ce_backend(saved["extra_args"])
    saved["extra_args"], saved_worker = normalize_worker_overrides(saved["extra_args"], legacy=migrate)
    saved_profile = saved.get("profile")
    legacy_profile_env = {}
    if profile and saved_profile:
        saved["extra_args"] = resume_extra_args(saved["extra_args"])
        if migrate:
            features = saved_profile["features"]
            legacy_profile_env = {key: features.pop(key) for key in (legacy_env, *legacy_ce_env) if key in features}
    saved_backend_record = saved_profile if saved_profile else saved
    saved_backend = saved_backend_record.get("cross_entropy_backend", saved_extra_backend or saved_backend)
    if migrate:
        effective = saved_effective_config(source)
        effective_argv = effective.get("argv", [])
        _, effective_worker = normalize_worker_overrides(effective_argv, legacy=True)
        legacy_settings = {**legacy_profile_env, **effective.get("env_vars", {}), **effective_worker, **saved_worker}
        enabled = selective_logits_override(effective_argv)
        if enabled is None:
            enabled = selective_logits_override(saved["extra_args"])
        if enabled is None and legacy_settings.get(legacy_env) is not None:
            enabled = EnvProperty(legacy_env, bool, False).parse(legacy_settings[legacy_env])
        if enabled is None:
            if requested is None:
                raise SystemExit("Cannot determine the saved selective logits setting. Confirm the original setting with --sft-selective-logits or --no-sft-selective-logits")
            enabled = requested
        saved["sft_selective_logits"] = enabled
        saved["extra_args"] = [arg for arg in saved["extra_args"] if arg not in selective_options]
        _, effective_backend = remove_ce_backend(effective_argv)
        # An old manifest's explicit worker setting is authoritative even when
        # a newer launch has overwritten the effective-config log.
        if saved_worker.keys() & legacy_ce_env:
            saved_backend = legacy_ce_backend(legacy_settings)
        else:
            saved_backend = effective_backend or saved_extra_backend or legacy_ce_backend(legacy_settings)
    saved_backend_record["cross_entropy_backend"] = saved_backend
elif (root / "latest_checkpointed_iteration.txt").exists():
    raise SystemExit("Checkpoint already exists: use RESUME=1 or choose a new EXP_NAME")
enabled = True if saved is None else saved["sft_selective_logits"]
if requested is not None:
    enabled = requested
identity["sft_selective_logits"] = enabled
backend = requested_backend or saved_backend
backend_record = profile if profile else identity
backend_record["cross_entropy_backend"] = backend
if saved is not None and (type(saved["sft_selective_logits"]) is not bool or saved != identity):
    raise SystemExit("Resume recipe differs from the saved configuration; keep context length, data and training settings unchanged")
if resume and not same_output and (root / "latest_checkpointed_iteration.txt").exists():
    raise SystemExit("Resume output already has checkpoints; choose a fresh EXP_NAME")
if not dry and (not resume or not same_output):
    root.mkdir(parents=True, exist_ok=True)
    (root / "recipe-config.json").write_text(json.dumps(identity, indent=2) + "\n")
inherited_args = []
if requested_backend is None:
    inherited_args.extend(("--cross-entropy-backend", backend))
if requested is None:
    inherited_args.append("--sft-selective-logits" if enabled else "--no-sft-selective-logits")
print(" ".join(inherited_args))
PYIDENTITY
)
read -r -a RECIPE_DEFAULT_ARGS <<< "${RECIPE_CLI_DEFAULTS}"
TRAIN_ARGS+=("${RECIPE_DEFAULT_ARGS[@]}")

# Record the effective argv and worker environment for reproducibility.
if [[ "${DRY_RUN:-0}" != 1 ]]; then
    mkdir -p "${SAVE_DIR}/${EXP_NAME}/logs"
    python3 - "${SAVE_DIR}/${EXP_NAME}/logs/effective-config.json" "${RUNTIME_ENV_JSON}" "${TRAIN_ARGS[@]}" <<'PYCONFIG'
import json
import sys
from pathlib import Path

runtime = json.loads(sys.argv[2])
# Only record explicitly selected training settings, not inherited credentials.
selected = {key: value for key, value in runtime.get("env_vars", {}).items()
            if key.startswith(("RELAX_QWEN38_", "RELAX_SFT_", "QWEN38_PLE_", "QWEN38_DOSA_")) or key in
            ("MCORE_QSA_SPARSE_BACKEND", "CUDA_DEVICE_MAX_CONNECTIONS", "RELAX_HYBRID_EP_COMMIT", "RELAX_QSA_EXACT_FRESH_MODE")}
Path(sys.argv[1]).write_text(json.dumps({"argv": sys.argv[3:], "env_vars": selected}, indent=2) + "\n")
PYCONFIG
fi

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    python3 - "${RUNTIME_ENV_JSON}" python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}" <<'PYDRY'
import json
import sys
print(json.dumps({"runtime_env": json.loads(sys.argv[1]), "argv": sys.argv[2:]}, indent=2))
PYDRY
    exit 0
fi

cd "${RELAX}"
if [[ "${QWEN38_BACKEND_PROFILE}" == mok-fsdp-bf16 ]]; then
    timeout 90 python3 "${RELAX_ROOT}/scripts/tools/validate_mok_architecture.py"
fi

mkdir -p "${SAVE_DIR}/${EXP_NAME}/logs"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --submission-id "${SUBMISSION_ID}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}" \
    2>&1 | tee "${SAVE_DIR}/${EXP_NAME}/logs/${SUBMISSION_ID}.log"
