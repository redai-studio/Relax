#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen3.8 and Qwen4 SFT on 32 GPUs with length-specific MoK recipes.
# Use the image built with the long-context prerequisites and PLE optimization.
# QWEN_LONG_CONTEXT_MODEL=qwen4 QWEN4_FP8_HYBRID=1 selects the 128k recipe
# with FP8 attention projections and MoK routed experts. DDP is the default.
# Required paths must be accessible on every node. DRY_RUN=1 never submits a job.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RELAX_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
export RELAX="${RELAX_ROOT}"
# Training choices are independent of the sequence-length preset.
export MTP_NUM_LAYERS="${MTP_NUM_LAYERS:-1}"
export OPTIMIZER="${OPTIMIZER:-adam}"
export USE_MXFP8="${USE_MXFP8:-0}"
QWEN4_FP8_HYBRID="${QWEN4_FP8_HYBRID:-0}"
case "${QWEN4_FP8_HYBRID}" in 0|1) ;; *) echo 'QWEN4_FP8_HYBRID must be 0 or 1' >&2; exit 2 ;; esac
export FP8_PARAM_GATHER="${FP8_PARAM_GATHER:-0}"
case "${MTP_NUM_LAYERS}" in 0|1) ;; *) echo 'MTP_NUM_LAYERS must be 0 or 1' >&2; exit 2 ;; esac
case "${OPTIMIZER}" in adam|muon) ;; *) echo 'OPTIMIZER must be adam or muon' >&2; exit 2 ;; esac
case "${USE_MXFP8}:${FP8_PARAM_GATHER}" in
    0:0|1:0|1:1) ;;
    *) echo 'USE_MXFP8 and FP8_PARAM_GATHER must be 0 or 1; FP8 gather requires MXFP8' >&2; exit 2 ;;
esac
export QWEN_LONG_CONTEXT_MODEL="${QWEN_LONG_CONTEXT_MODEL:-qwen38}"
case "${QWEN_LONG_CONTEXT_MODEL}" in
    qwen38) source "${RELAX_ROOT}/scripts/models/qwen38-flash-next.sh" ;;
    qwen4) source "${RELAX_ROOT}/scripts/models/qwen4-35B-A3B.sh" ;;
    *) echo 'QWEN_LONG_CONTEXT_MODEL must be qwen38 or qwen4' >&2; exit 2 ;;
esac
# Checkpoint paths must agree with the recipe's saved configuration.
for arg in "$@"; do
    case "${arg}" in
        --load|--load=*|--save|--save=*)
            echo 'Use SAVE_DIR, EXP_NAME and SAVE_INTERVAL instead of --load/--save' >&2
            exit 2 ;;
    esac
done
default_backend_profile=qwen38-length
if [[ "${QWEN_LONG_CONTEXT_MODEL}" == qwen4 ]]; then
    CONTEXT_LENGTH="${CONTEXT_LENGTH:-128k}"
    default_backend_profile=mok-bf16-ddp
    if [[ "${QWEN4_FP8_HYBRID}" == 1 && "${TRAIN_BACKEND:-ddp}" == fsdp ]]; then
        default_backend_profile=mok-fsdp-bf16
    fi
fi
if [[ "${QWEN4_FP8_HYBRID}" == 1 &&
      ( "${QWEN_LONG_CONTEXT_MODEL}" != qwen4 || "${CONTEXT_LENGTH:-}" != 128k || "${USE_MXFP8}" != 0 ) ]]; then
    echo 'QWEN4_FP8_HYBRID requires Qwen4 128k and USE_MXFP8=0' >&2
    exit 2
fi
if [[ -z "${QWEN38_BACKEND_PROFILE:-}" && "${RESUME:-0}" == 1 &&
      -n "${SAVE_DIR:-}" && -n "${EXP_NAME:-}" ]]; then
    resume_manifest="${LOAD_DIR:-${SAVE_DIR}/${EXP_NAME}}/recipe-config.json"
    if [[ -f "${resume_manifest}" ]]; then
        default_backend_profile=$(python3 -c \
            'import json, sys; print(json.load(sys.stdin).get("profile", {}).get("backend_profile", "native"))' < "${resume_manifest}")
    fi
fi
export QWEN38_BACKEND_PROFILE="${QWEN38_BACKEND_PROFILE:-${default_backend_profile}}"
case "${QWEN38_BACKEND_PROFILE}" in
    native)
        [[ "${QWEN_LONG_CONTEXT_MODEL}" != qwen4 ]] || { echo 'Qwen4 requires a MoK BF16 profile' >&2; exit 2; }
        ;;
    qwen38-length)
        [[ "${QWEN_LONG_CONTEXT_MODEL}" == qwen38 ]] || { echo 'qwen38-length requires Qwen3.8' >&2; exit 2; }
        if [[ "${CONTEXT_LENGTH:-}" == 32k ]]; then
            if [[ "${TRAIN_BACKEND:-ddp}" != ddp ]]; then
                echo 'The 32k entry uses TRAIN_BACKEND=ddp' >&2; exit 2
            fi
            if [[ "${RESUME:-0}" == 1 || -n "${LOAD_DIR:-}" ]]; then
                echo 'The 32k entry uses its original SAVE_DIR/EXP_NAME checkpoint directory' >&2; exit 2
            fi
            export RELAX_QWEN38_QSA_SELECTOR_BACKEND="${RELAX_QWEN38_QSA_SELECTOR_BACKEND:-radix}"
            export RELAX_QWEN38_RECORD_FUNCTION_TAGS="${RELAX_QWEN38_RECORD_FUNCTION_TAGS:-1}"
            export QWEN38_DOSA_INTERVAL_CONFIG=${QWEN38_DOSA_INTERVAL_CONFIG:-'{}'}
            export USE_CLEARML="${USE_CLEARML:-0}"
            export NUM_STEPS="${NUM_STEPS:-200}"
            exec bash "${RELAX_ROOT}/examples/models/qwen3.8-flash-next/scripts/run-qwen38-32k-mok-muon.sh" \
                --moe-megakernel-backend-config '{"shared_expert_mode":"native","fixed_num_local_tokens":32768,"fwd_num_comm_sms":48,"bwd_num_comm_sms":56,"minibatch_size":8192}' "$@"
        fi
        ;;
    mok-fsdp-bf16) ;;
    mok-bf16-ddp)
        [[ "${QWEN_LONG_CONTEXT_MODEL}" == qwen4 ]] || { echo 'mok-bf16-ddp is a Qwen4 profile' >&2; exit 2; }
        ;;
    *) echo 'QWEN38_BACKEND_PROFILE must be qwen38-length, native, mok-fsdp-bf16 or mok-bf16-ddp' >&2; exit 2 ;;
esac
export CONTEXT_LENGTH="${CONTEXT_LENGTH:-512k}"
case "${CONTEXT_LENGTH}" in
    32k)
        [[ "${QWEN38_BACKEND_PROFILE}" == mok-bf16-ddp ]] || { echo '32k requires the Qwen4 MoK BF16/DDP profile' >&2; exit 2; }
        SEQ_LENGTH=32768; CP_SIZE=1; budget=32768; transport=halo
        ;;
    128k) SEQ_LENGTH=131072; CP_SIZE=8; budget=16384; transport=halo ;;
    256k) SEQ_LENGTH=262144; CP_SIZE=8; budget=32768; transport=halo ;;
    512k) SEQ_LENGTH=524288; CP_SIZE=8; budget=65536; transport=full ;;
    1m) SEQ_LENGTH=1048576; CP_SIZE=16; budget=32768; transport=adaptive ;;
    *) echo 'CONTEXT_LENGTH must be 32k, 128k, 256k, 512k or 1m' >&2; exit 2 ;;
esac
TP_SIZE=1
PP_SIZE=2
DEFAULT_LAYOUT='Et*24|t*24mL'
TOKEN_DISPATCHER=flex
CKPT_FORMAT=torch_dist
default_gbs=32; default_omp_threads=24; logits_chunk_size=2048
prefetch_args=(--sft-prefetch-num-workers 16)
max_in_flight_steps=4
default_blas_threads=24
if [[ "${QWEN_LONG_CONTEXT_MODEL}:${QWEN38_BACKEND_PROFILE}:${CONTEXT_LENGTH}" == qwen4:mok-bf16-ddp:256k ]]; then
    prefetch_workers=64; prefetch_buffer=128; prefetch_chunk=64; max_in_flight_steps=8
    if [[ "${RESUME:-0}" == 1 ]]; then
        # Resume with the defaults recorded by the original recipe.
        prefetch_defaults=$(python3 - "${LOAD_DIR:-${SAVE_DIR}/${EXP_NAME}}/recipe-config.json" "${RELAX_ROOT}" <<'PYPREFETCH'
import json
import sys

sys.path.insert(0, sys.argv[2])
from scripts.tools.qwen38_recipe_identity import build_profile_identity

saved = json.load(open(sys.argv[1]))
argv = saved["profile"]["argv"]
extra = build_profile_identity({}, saved.get("extra_args", []))["argv"]
if extra and argv[-len(extra):] == extra:
    argv = argv[:-len(extra)]
options = ("num-workers", "buffer-size", "chunk-size")
values = [argv[argv.index(f"--sft-prefetch-{key}") + 1] if f"--sft-prefetch-{key}" in argv else "-" for key in options]
values.append(argv[argv.index("--sft-max-in-flight-steps") + 1])
print(" ".join(values))
PYPREFETCH
        )
        read -r prefetch_workers prefetch_buffer prefetch_chunk max_in_flight_steps <<< "${prefetch_defaults}"
    fi
    prefetch_args=(--sft-prefetch-num-workers "${prefetch_workers}")
    if [[ "${prefetch_buffer}" != - ]]; then prefetch_args+=(--sft-prefetch-buffer-size "${prefetch_buffer}"); fi
    if [[ "${prefetch_chunk}" != - ]]; then prefetch_args+=(--sft-prefetch-chunk-size "${prefetch_chunk}"); fi
    default_blas_threads=1
fi
if [[ "${QWEN38_BACKEND_PROFILE}" != native ]]; then
    PP_SIZE=1; CP_SIZE=8; budget=$((SEQ_LENGTH / CP_SIZE)); transport=halo
    DEFAULT_LAYOUT='Et*48mL'; TOKEN_DISPATCHER=alltoall
    if [[ "${QWEN38_BACKEND_PROFILE}" != mok-bf16-ddp ]]; then CKPT_FORMAT=fsdp_dtensor; fi
    if [[ "${QWEN_LONG_CONTEXT_MODEL}" == qwen4 ]]; then
        case "${CONTEXT_LENGTH}" in
            128k) CP_SIZE=1 ;; 256k) CP_SIZE=2 ;; 512k) CP_SIZE=4 ;; 1m) CP_SIZE=8 ;;
        esac
        if [[ "${QWEN38_BACKEND_PROFILE}" == mok-bf16-ddp ]]; then
            case "${CONTEXT_LENGTH}" in
                32k) CP_SIZE=1; default_gbs=128 ;;
                128k) default_gbs=512 ;;
                256k) CP_SIZE=4 ;;
            esac
            default_omp_threads=1; logits_chunk_size=32768
        fi
        budget=$((SEQ_LENGTH / CP_SIZE)); DEFAULT_LAYOUT='Et*40mL'
        export QWEN38_DOSA_VARIANT="${QWEN38_DOSA_VARIANT:-boundary}"
        dosa_interval_default='{"coarse_rows":128,"coarse_keys":128,"chunk_rows":1024,"compact_tile":1024,"refine_tile":64,"capacity":256,"half_scores":true,"boundary_reuse_topk":true}'
        export QWEN38_DOSA_INTERVAL_CONFIG="${QWEN38_DOSA_INTERVAL_CONFIG:-${dosa_interval_default}}"
    fi
    export QWEN38_CUDA_DEVICE_MAX_CONNECTIONS="${QWEN38_CUDA_DEVICE_MAX_CONNECTIONS:-32}"
    default_pointwise=0; default_offload=0
    if (( SEQ_LENGTH >= 524288 )); then default_pointwise=32768; default_offload=1; fi
    if [[ "${QWEN38_BACKEND_PROFILE}" == mok-bf16-ddp && "${CONTEXT_LENGTH}" == 1m ]]; then default_offload=0; fi
elif [[ "${CONTEXT_LENGTH}" != 512k && "${CONTEXT_LENGTH}" != 1m ]]; then
    echo '128k/256k require QWEN38_BACKEND_PROFILE=mok-fsdp-bf16' >&2; exit 2
fi
mok_macro=131072
pad_multiple=4096
default_eval=none
default_seed=9714
lr_decay_iters=200
default_head_recompute=1
linear_cp_mode=headwise
queue_timeout=120
default_project="Relax/sft/${QWEN_LONG_CONTEXT_MODEL}-long-context"
default_straggler=0
router_balance=aux_loss
if [[ "${QWEN38_BACKEND_PROFILE}" == qwen38-length ]]; then
    export QWEN38_DOSA_VARIANT="${QWEN38_DOSA_VARIANT:-boundary}"
    dosa_interval_default='{"boundary_bins":0,"half_scores":true,"boundary_reuse_topk":true,"coarse_rows":128,"coarse_keys":128,"chunk_rows":1024,"compact_tile":1024,"refine_tile":64,"capacity":256}'
    case "${CONTEXT_LENGTH}" in
        128k)
            TP_SIZE=2; PP_SIZE=2; CP_SIZE=1; budget=131072; default_gbs=1024
            DEFAULT_LAYOUT='Et*26|t*22mL'; TOKEN_DISPATCHER=flex; logits_chunk_size=8192
            pad_multiple=16384; default_eval=512; default_seed=1234; lr_decay_iters=2023
            linear_cp_mode=chunkwise; queue_timeout=30; default_project=Relax/sft/qwen38-qsa; default_straggler=1
            router_balance=global_aux_loss; default_head_recompute=0
            dosa_interval_default='{"boundary_bins":1024,"capacity":128}'
            ;;
        256k) TP_SIZE=2; CP_SIZE=1; budget=262144; mok_macro=262144; transport=adaptive ;;
        512k) ;; # CP8, local pack and MoK capacity are both 65536.
        1m) budget=65536; mok_macro=262144; transport=adaptive; default_offload=0; default_pointwise=0; default_straggler=1 ;;
    esac
    export QWEN38_DOSA_INTERVAL_CONFIG="${QWEN38_DOSA_INTERVAL_CONFIG:-${dosa_interval_default}}"
fi
# Backend compatibility is separate from length/packing selection.
default_train_backend=ddp
if [[ "${CKPT_FORMAT}" == fsdp_dtensor ]]; then default_train_backend=fsdp; fi
TRAIN_BACKEND="${TRAIN_BACKEND:-${default_train_backend}}"
case "${TRAIN_BACKEND}" in ddp|fsdp) ;; *) echo 'TRAIN_BACKEND must be ddp or fsdp' >&2; exit 2 ;; esac
if [[ "${TRAIN_BACKEND}" == fsdp && "${RELAX_SKIP_NONFINITE_GRAD:-0}" == 1 ]]; then
    echo 'RELAX_SKIP_NONFINITE_GRAD=1 is incompatible with FSDP' >&2; exit 2
fi
if [[ "${QWEN38_BACKEND_PROFILE}" != qwen38-length && "${TRAIN_BACKEND}" != "${default_train_backend}" ]]; then
    echo 'Select qwen38-length to override TRAIN_BACKEND' >&2; exit 2
fi
if [[ "${TRAIN_BACKEND}" == fsdp ]]; then
    if [[ "${OPTIMIZER}" == muon || "${FP8_PARAM_GATHER}" == 1 ||
          ( "${USE_MXFP8}" == 1 && "${TOKEN_DISPATCHER}" != flex ) ]]; then
        echo 'Muon and MoK MXFP8/FP8 parameter gather require TRAIN_BACKEND=ddp' >&2; exit 2
    fi
    CKPT_FORMAT=fsdp_dtensor
else
    CKPT_FORMAT=torch_dist
fi
if [[ "${FP8_PARAM_GATHER}" == 1 && "${OPTIMIZER}" == muon && "${TOKEN_DISPATCHER}" == flex ]]; then
    echo 'Muon FP8 parameter gather requires the MoK backend' >&2; exit 2
fi
if [[ "${MTP_NUM_LAYERS}" == 0 ]]; then DEFAULT_LAYOUT="${DEFAULT_LAYOUT//m/}"; fi
export SEQ_LENGTH CP_SIZE
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-${budget}}"
GBS="${GBS:-${default_gbs}}"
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
default_name="${QWEN_LONG_CONTEXT_MODEL}-${CONTEXT_LENGTH}-32gpu"
if [[ "${QWEN4_FP8_HYBRID}" == 1 ]]; then
    default_name+="-fp8-hybrid-${TRAIN_BACKEND}"
fi
export EXP_NAME="${EXP_NAME:-${default_name}}"
export PROJECT_NAME="${PROJECT_NAME:-${default_project}}"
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
    "QWEN38_PLE_INPUT_HALO_CP=${QWEN38_PLE_INPUT_HALO_CP:-$((CP_SIZE > 1))}"
    "QWEN38_PLE_INPUT_HALO_TRANSPORT=${QWEN38_PLE_INPUT_HALO_TRANSPORT:-full}"
    "RELAX_QWEN38_QSA_CP=$((CP_SIZE > 1))"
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
    "RELAX_SFT_SELECTIVE_LOGITS=${RELAX_SFT_SELECTIVE_LOGITS:-1}"
    RELAX_QWEN38_QSA_TP_SELECTOR=1
    RELAX_QWEN38_QSA_FUSED_SELECTOR=0
    RELAX_QWEN38_QSA_GROUPED_BACKWARD_WARPS=4
    RELAX_QWEN38_QSA_FLEX_SPARSE_MASK=1
    NVLINK_DOMAIN_SIZE=8
    USE_MNNVL=0
    RELAX_QWEN38_HC_FUSED_COMBINE=1
    RELAX_QWEN38_PLE_FUSED_CONV=1
    RELAX_SFT_FUSED_LINEAR_CE=1
    "QWEN38_RUN_DIR=${SAVE_DIR}"
    RELAX_QWEN38_QSA_MIXED_FLEX_MAX_LEN=0
    RELAX_QWEN38_QSA_GROUPED_BACKWARD_STAGES=3
    RELAX_SFT_MTP_ACCEPTANCE_METRICS=0
    RELAX_QWEN38_QSA_GROUPED_BACKWARD_BLOCK_K=32
    RELAX_QWEN38_QSA_SELECTOR_COMPILE=1
)
if [[ "${QWEN38_BACKEND_PROFILE}" != native ]]; then
    filtered_env=()
    for entry in "${ENV_ARGS[@]}"; do
        case "${entry%%=*}" in
            QWEN48_PP_PAYLOAD_UNBATCHED|RELAX_HYBRID_EP_COMMIT|RELAX_QWEN38_HC_RECOMPUTE|RELAX_QWEN38_HC_OUTER_BYPASS_MAX_LOCAL_ROWS|RELAX_FLA_CONV_NB_MODE) continue ;;
            RELAX_PROPAGATE_ENV_VARS) entry="${entry//,RELAX_HYBRID_EP_COMMIT/}" ;;
        esac
        filtered_env+=("${entry}")
    done
    hc_selector_env=()
    if [[ "${QWEN38_BACKEND_PROFILE}" != qwen38-length ]]; then
        hc_selector_env=(RELAX_QWEN38_HC_TRITON_MIX=1 RELAX_QSA_EXACT_FRESH_MODE=ordinal-full)
    fi
    ENV_ARGS=("${filtered_env[@]}"
        PYTHONUNBUFFERED=1
        "OMP_NUM_THREADS=${OMP_NUM_THREADS:-${default_omp_threads}}"
        "MKL_NUM_THREADS=${MKL_NUM_THREADS:-${default_blas_threads}}"
        "OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-${default_blas_threads}}"
        "CLEARML_OFFLINE_MODE=${CLEARML_OFFLINE_MODE:-0}"
        "NVSHMEM_DISABLE_NCCL=${NVSHMEM_DISABLE_NCCL:-1}"
        "NVTE_USE_CUTLASS_GROUPED_GEMM=${NVTE_USE_CUTLASS_GROUPED_GEMM:-0}"
        "NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK=${NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK:-1}"
        "${hc_selector_env[@]}"
        "RELAX_QWEN38_QSA_SELECTOR_BACKEND=${RELAX_QWEN38_QSA_SELECTOR_BACKEND:-dosa}"
        "RELAX_QWEN38_HC_HEAD_RECOMPUTE=${RELAX_QWEN38_HC_HEAD_RECOMPUTE:-${default_head_recompute}}"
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
if [[ "${QWEN38_BACKEND_PROFILE}" == mok-bf16-ddp ]]; then
    ENV_ARGS+=(
        "RELAX_CP4_FLASH_QLA=${RELAX_CP4_FLASH_QLA:-1}"
        RELAX_FLA_CONV_NB_MODE=none
        "RELAX_QWEN38_RECORD_FUNCTION_TAGS=${RELAX_QWEN38_RECORD_FUNCTION_TAGS:-0}"
        "LCE_BWD_VOCAB_SPLIT_SIZE=${LCE_BWD_VOCAB_SPLIT_SIZE:-16384}"
    )
fi
if [[ "${QWEN38_BACKEND_PROFILE}" == qwen38-length ]]; then
    # The historical HC path compiled the residual mix at every length.
    ENV_ARGS+=("RELAX_QWEN38_HC_TRITON_MIX=${RELAX_QWEN38_HC_TRITON_MIX:-0}"
        "RELAX_STRAGGLER_PROFILER=${RELAX_STRAGGLER_PROFILER:-${default_straggler}}"
        "RELAX_STRAGGLER_LEVEL=${RELAX_STRAGGLER_LEVEL:-2}"
        "RELAX_STRAGGLER_REPORT_INTERVAL=${RELAX_STRAGGLER_REPORT_INTERVAL:-2}"
        "RELAX_STRAGGLER_TRACE_DIR=${RELAX_STRAGGLER_TRACE_DIR:-${SAVE_DIR}/${EXP_NAME}/straggler}")
    if (( CP_SIZE > 1 )); then ENV_ARGS+=(RELAX_QSA_EXACT_FRESH_MODE=ordinal-full); fi
    if [[ "${CONTEXT_LENGTH}" == 128k ]]; then
        ENV_ARGS+=(EP_DISABLE_GIN=1 NCCL_CUMEM_ENABLE=1 DEEPEP_V2_MAX_TOKENS_PER_RANK=65536
            NVTE_GROUPED_LINEAR_USE_FUSED_GROUPED_GEMM=0 RELAX_QWEN38_QSA_MIXED_FLASH_MAX_LEN=-1
            RELAX_QWEN38_QSA_NV_MAX_PACK_TOKENS=0 RELAX_QWEN38_QSA_CPU_LAYOUT=0 RELAX_QWEN38_HC_RECOMPUTE=0
            RELAX_QWEN38_HC_OUTER_BYPASS_MAX_LOCAL_ROWS=0)
    else
        ENV_ARGS+=(RELAX_FLA_CONV_NB_MODE=none RELAX_QWEN38_HC_RECOMPUTE=1 RELAX_QWEN38_HC_OUTER_BYPASS_MAX_LOCAL_ROWS=131072
            "RELAX_QWEN38_HC_RECOMPUTE_ACTIVATIONS=${RELAX_QWEN38_HC_RECOMPUTE_ACTIVATIONS:-1}"
            "RELAX_QWEN38_QSA_CACHE_CUTE_METADATA=${RELAX_QWEN38_QSA_CACHE_CUTE_METADATA:-0}")
    fi
fi
unset NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN
if [[ -n "${RELAX_QWEN38_CP_QUAD_ZIGZAG:-}" ]]; then
    ENV_ARGS+=("RELAX_QWEN38_CP_QUAD_ZIGZAG=${RELAX_QWEN38_CP_QUAD_ZIGZAG}")
fi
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
import os
import sys
runtime = json.loads(sys.argv[1])
runtime.setdefault("env_vars", {}).pop("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", None)
runtime["env_vars"].update(json.loads(sys.argv[2]))
if "RELAX_SFT_DATA_NODE_IP" in os.environ:
    runtime["env_vars"]["RELAX_SFT_DATA_NODE_IP"] = os.environ["RELAX_SFT_DATA_NODE_IP"]
if os.environ["QWEN38_BACKEND_PROFILE"] == "mok-bf16-ddp":
    # Training actors receive their connection count through --train-env-vars.
    runtime["env_vars"]["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
print(json.dumps(runtime))
PYRUNTIME
)

# Native splits 48 decoder layers across PP2. MoK uses PP1.
PARALLEL_ARGS=(
    --tensor-model-parallel-size "${TP_SIZE}"
    --pipeline-model-parallel-size "${PP_SIZE}"
    --context-parallel-size "${CP_SIZE}"
    --linear-cp-mode "${linear_cp_mode}"
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --pipeline-model-parallel-layout "${PIPELINE_LAYOUT:-${DEFAULT_LAYOUT}}"
    --moe-token-dispatcher-type "${TOKEN_DISPATCHER}"
    --moe-grouped-gemm
    --colocate
    --no-rope-fusion
    --sft-chunked-logits
    --sft-logits-chunk-size "${logits_chunk_size}"
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 2
    --no-offload-train
    --empty-unused-memory-level 0
)

if (( TP_SIZE > 1 )); then PARALLEL_ARGS+=(--sequence-parallel); fi
if [[ "${QWEN38_BACKEND_PROFILE}" == native ]]; then
    PARALLEL_ARGS+=(--moe-flex-dispatcher-backend hybridep)
elif [[ "${TRAIN_BACKEND}" == fsdp ]]; then
    MOK_CONFIG="{\"fsdp_bf16\":true,\"shared_expert_mode\":\"native\",\"fixed_num_local_tokens\":$((SEQ_LENGTH / CP_SIZE / TP_SIZE)),\"macrobatch_size\":${mok_macro},\"fwd_num_comm_sms\":48,\"bwd_num_comm_sms\":56}"
    PARALLEL_ARGS+=(
        --use-megatron-fsdp --data-parallel-sharding-strategy optim_grads_params
        --megatron-fsdp-main-grads-dtype fp32 --megatron-fsdp-grad-comm-dtype bf16
        --no-gradient-accumulation-fusion
    )
    if [[ "${QWEN38_BACKEND_PROFILE}" == qwen38-length ]]; then
        PARALLEL_ARGS+=(--moe-flex-dispatcher-backend deepepv2 --moe-flex-dispatcher-num-sms 80
            --moe-hybridep-pad-variable-tokens)
    fi
    if [[ "${TOKEN_DISPATCHER}" == flex ]]; then
        PARALLEL_ARGS+=(--moe-router-fusion --moe-shared-expert-overlap)
    else
        PARALLEL_ARGS+=(--moe-megakernel-backend mok --moe-megakernel-backend-config "${MOK_CONFIG}")
    fi
    PARALLEL_ARGS+=(--custom-megatron-init-path relax.backends.megatron.fused_linear_ce.enable_mfsdp_persistent_head)
elif [[ "${TOKEN_DISPATCHER}" == flex ]]; then
    PARALLEL_ARGS+=(--moe-flex-dispatcher-backend deepepv2 --moe-flex-dispatcher-num-sms 80
        --moe-hybridep-pad-variable-tokens --moe-router-fusion --moe-shared-expert-overlap)
else
    mok_fwd_sms=48
    if [[ "${QWEN38_BACKEND_PROFILE}" == mok-bf16-ddp ]]; then mok_fwd_sms=64; fi
    MOK_CONFIG="{\"shared_expert_mode\":\"native\",\"fixed_num_local_tokens\":$((SEQ_LENGTH / CP_SIZE / TP_SIZE)),\"macrobatch_size\":${mok_macro},\"fwd_num_comm_sms\":${mok_fwd_sms},\"bwd_num_comm_sms\":56}"
    PARALLEL_ARGS+=(--moe-router-fusion --moe-megakernel-backend mok --moe-megakernel-backend-config "${MOK_CONFIG}")
fi

# Relax takes an integer interval and always saves on the final step.
SAVE_INTERVAL="${SAVE_INTERVAL:-none}"
SAVE_ARGS=()
if [[ "${SAVE_INTERVAL}" != none ]]; then
    SAVE_ARGS=(--save "${SAVE_DIR}/${EXP_NAME}" --save-interval "${SAVE_INTERVAL}")
fi
EVAL_ARGS=()
EVAL_SIZE="${EVAL_SIZE:-${default_eval}}"
if [[ "${EVAL_SIZE}" != none ]]; then
    EVAL_ARGS=(--eval-size "${EVAL_SIZE}")
    if [[ "${QWEN38_BACKEND_PROFILE}" == qwen38-length && "${CONTEXT_LENGTH}" == 128k ]]; then
        EVAL_ARGS+=(--eval-interval 100)
    fi
fi

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_DIR}"
    --ref-load "${MODEL_DIR}"
    --megatron-to-hf-mode bridge
    --num-rollout "${NUM_STEPS:-200}"
    --load "${LOAD_DIR}"
    "${SAVE_ARGS[@]}"
    --ckpt-format "${CKPT_FORMAT}"
)
if [[ "${QWEN38_BACKEND_PROFILE}" != qwen38-length || "${CONTEXT_LENGTH}" != 128k ]]; then
    CKPT_ARGS+=(--max-actor-ckpt-to-keep 2)
fi

if [[ "${QWEN_LONG_CONTEXT_MODEL}" == qwen4 ]]; then CKPT_ARGS+=(--trust-remote-code); fi
chat_template_kwargs='{"add_generation_prompt":false,"preserve_thinking":true,"add_non_thinking_prefix":false}'
if [[ "${QWEN_LONG_CONTEXT_MODEL}" == qwen4 || ( "${QWEN38_BACKEND_PROFILE}" == qwen38-length && "${CONTEXT_LENGTH}" == 128k ) ]]; then
    chat_template_kwargs='{"add_generation_prompt":false,"preserve_thinking":true}'
fi
if [[ "${QWEN38_BACKEND_PROFILE}" == qwen38-length && "${CONTEXT_LENGTH}" == 128k ]]; then
    filter_args=(--sft-invalid-multimodal-strategy skip --sft-oversize-strategy skip
        --rollout-max-context-len "${SEQ_LENGTH}" --sft-packing-strategy binpack)
    media_args=()
else
    filter_args=(
        --sft-invalid-multimodal-strategy error
        --sft-oversize-strategy custom
        --sft-oversize-custom-function-path relax.engine.sft.dataset.oversize.keep_within_sequence_limit
    )
    media_args=(
        --multimodal-keys '{"image":"images"}'
        --image-max-token-num "${IMAGE_MAX_TOKENS:-128}"
        --sft-image-preprocess-on-rank
    )
fi
MTP_ARGS=(--mtp-num-layers "${MTP_NUM_LAYERS}")
if [[ "${MTP_NUM_LAYERS}" == 1 ]]; then
    MTP_ARGS=(
        --enable-mtp-training
        --mtp-num-layers "${MTP_NUM_LAYERS}"
        --mtp-loss-scaling-factor 0.1
        --mtp-detach-paths none
    )
fi
SFT_ARGS=(
    --loss-type sft
    --prompt-data "${DATA_DIR}"
    "${EVAL_ARGS[@]}"
    --input-key messages
    --tool-key tools
    --apply-chat-template
    --apply-chat-template-kwargs "${chat_template_kwargs}"
    "${filter_args[@]}"
    --calculate-per-token-loss
    # The hook reads --seq-length after multimodal expansion. Do not set
    # rollout-max-context-len: this recipe deliberately permits long singletons.
    --global-batch-size "${GBS}"
    --rollout-batch-size "${GBS}"
    --n-samples-per-prompt 1
    --micro-batch-size 1
    --seq-length "${SEQ_LENGTH}"
    --use-dynamic-batch-size
    --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
    --data-pad-size-multiplier "${pad_multiple}"
    --per-rank-fetch
    "${prefetch_args[@]}"
    --sft-train-data-prefetch
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list '(^|\.)per_layer_embedding\.|self_attention\.indexer\.' 'ple[.]ple_embedding[.]weight$'
    "${MTP_ARGS[@]}"
    "${media_args[@]}"
)


if [[ "${OPTIMIZER}" == muon ]]; then
    OPTIMIZER_OPTIONS=(
        --muon-momentum 0.95
        --muon-nesterov
        --muon-coefficient-type polar_express
        --muon-num-ns-steps 8
        --muon-scale-mode spectral
        --muon-extra-scale-factor 0.2
        --muon-tp-mode duplicated
        --no-use-precision-aware-optimizer
    )
else
    OPTIMIZER_OPTIONS=(
        --use-precision-aware-optimizer
        --no-store-param-remainders
    )
fi

OPTIMIZER_ARGS=(
    --optimizer "${OPTIMIZER}"
    --lr "${LR:-2e-5}"
    --lr-decay-style cosine
    --lr-decay-iters "${lr_decay_iters}"
    --min-lr "${MIN_LR:-2e-6}"
    --lr-warmup-fraction 0.05
    --lr-warmup-init 0
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --adam-eps 1e-8
    --clip-grad 1.0
    --use-distributed-optimizer
    "${OPTIMIZER_OPTIONS[@]}"
    --moe-aux-loss-coeff 0
    --moe-router-load-balancing-type "${router_balance}"
)

MISC_ARGS=(
    --seed "${SEED:-${default_seed}}"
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
)

if [[ "${QWEN4_FP8_HYBRID}" == 1 ]]; then
    MISC_ARGS+=(
        --fp8-format hybrid
        --fp8-recipe tensorwise
        --fp8-target-modules attention routed-experts
        --mok-fp8-transport both
        --mok-fp8-direct
        --mok-fp8-fuse-fc1
        --mok-fp8-overlap-dx-dw
    )
elif [[ "${USE_MXFP8}" == 1 ]]; then
    MISC_ARGS+=(
        --fp8-format e4m3
        --fp8-recipe mxfp8
    )
fi
if [[ "${FP8_PARAM_GATHER}" == 1 ]]; then
    MISC_ARGS+=(
        --fp8-param-gather
        --reuse-grad-buf-for-mxfp8-param-ag
    )
fi
# Primary FP8 Adam weights require synchronous parameter gathering.
if [[ "${FP8_PARAM_GATHER}" == 0 || "${OPTIMIZER}" == muon ]]; then
    MISC_ARGS+=(--overlap-param-gather)
fi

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
    --sft-max-in-flight-steps "${max_in_flight_steps}"
    # The first 512k step can exceed the default 30-minute queue timeout.
    --sft-tq-timeout-minutes "${queue_timeout}"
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

# MoK profiles record their semantic argv and selected feature flags.
# Output locations and the requested checkpoint step may differ on resume.
export QWEN38_PROFILE_IDENTITY_JSON='{}'
if [[ "${QWEN38_BACKEND_PROFILE}" != native || "${MTP_NUM_LAYERS}" != 1 ||
      "${OPTIMIZER}" != adam || "${USE_MXFP8}" != 0 || "${FP8_PARAM_GATHER}" != 0 ]]; then
    QWEN38_PROFILE_IDENTITY_JSON=$(python3 - "${TRAIN_ENV_JSON}" "${TRAIN_ARGS[@]}" <<'PYPROFILE'
import json
import os
import sys

from scripts.tools.qwen38_recipe_identity import build_profile_identity

profile = build_profile_identity(json.loads(sys.argv[1]), sys.argv[2:])
profile["backend_profile"] = os.environ["QWEN38_BACKEND_PROFILE"]
print(json.dumps(profile))
PYPROFILE
    )
    export QWEN38_PROFILE_IDENTITY_JSON
fi

# Keep data semantics and parallel/optimizer settings consistent on resume.
# This is a recipe check; checkpoint loading and data-position recovery remain native.
python3 "${RELAX_ROOT}/scripts/tools/qwen38_recipe_identity.py" check "${SAVE_DIR}/${EXP_NAME}" "${RESUME:-0}" "${DRY_RUN:-0}" \
    "${CONTEXT_LENGTH}" "${MODEL_DIR}" "${DATA_DIR}" "${SEQ_LENGTH}" "${CP_SIZE}" \
    "${MAX_TOKENS_PER_GPU}" "${GBS}" "${SEED:-${default_seed}}" \
    "${QWEN38_PLE_INPUT_HALO_TRANSPORT}" "${LR:-2e-5}" "${MIN_LR:-2e-6}" \
    "${PIPELINE_LAYOUT:-${DEFAULT_LAYOUT}}" "$@"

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
if [[ "${QWEN38_BACKEND_PROFILE}" != native && "${TOKEN_DISPATCHER}" != flex ]]; then
    timeout 90 python3 "${RELAX_ROOT}/scripts/tools/validate_mok_architecture.py"
fi

RAY_NODE_ARGS=()
if [[ -n "${RELAX_SFT_DATA_NODE_IP:-}" ]]; then
    DATA_NODE_RESOURCES=$(python3 -c 'import json, sys; print(json.dumps({"node:" + sys.argv[1]: 0.001}))' \
        "${RELAX_SFT_DATA_NODE_IP}")
    RAY_NODE_ARGS+=(--entrypoint-resources "${DATA_NODE_RESOURCES}")
fi
mkdir -p "${SAVE_DIR}/${EXP_NAME}/logs"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    "${RAY_NODE_ARGS[@]}" \
    --submission-id "${SUBMISSION_ID}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}" \
    2>&1 | tee "${SAVE_DIR}/${EXP_NAME}/logs/${SUBMISSION_ID}.log"
