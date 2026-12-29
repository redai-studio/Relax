#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen3.8 128K text or image-text SFT on 4 x 8 Blackwell GPUs (SM103). MFSDP, TP2, PP2, EP8, GBS1024.
# The default layout is 26 + 22 decoder layers with MTP1. Use Q38_MTP=0 for the 24 + 24 base model.
# NVFP4 MoK routed experts, FP8 HYBRID GDN and QSA projections, BF16 shared experts.
# Use the CUDA 13 Blackwell image with MoK and matching TE 2.18 and Megatron patches on all workers.
# Set MODEL_DIR, DATA_DIR, SAVE_DIR and MEGATRON to shared paths. Set RAY_JOBS_ADDRESS for submission.
# Set QWEN38_ADAPTER_DIR and QWEN38_CUBLAS_LIB_DIR to the shared adapter and cuBLAS 13.4.3.11 directories.
# For image-text SFT, set QWEN38_SFT_MODALITY=multimodal and point DATA_DIR at the messages dataset.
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
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
export RELAX_SKIP_CLUSTER_CLEANUP=1

if (( $# > 1 )) || [[ $# == 1 && "${1:-}" != --check ]]; then
    echo "Usage: $0 [--check]" >&2
    exit 2
fi

PROJECT_NAME="${PROJECT_NAME:-Relax/sft/qwen38-nvfp4-128k-opt}"
export Q38_MTP="${Q38_MTP:-1}"
export EXP_NAME="${EXP_NAME:-q38-128k-mok-nvfp4-mtp${Q38_MTP}}"
TRAIN_STEPS="${TRAIN_STEPS:-30}"
# Keep checkpoint I/O out of the short benchmark. Choose a positive interval for resumable training.
SAVE_INTERVAL="${SAVE_INTERVAL:-0}"
CLEARML="${CLEARML:-1}"
PROFILE="${PROFILE:-0}"
PROFILE_UPDATE="${PROFILE_UPDATE:-$TRAIN_STEPS}"
DRY_RUN="${DRY_RUN:-0}"

if [[ ! "$EXP_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ||
      ! "$TRAIN_STEPS" =~ ^[1-9][0-9]*$ || ! "$SAVE_INTERVAL" =~ ^(0|[1-9][0-9]*)$ ||
      ! "$DRY_RUN" =~ ^[01]$ || ! "$PROFILE" =~ ^[01]$ || ! "$CLEARML" =~ ^[01]$ ]]; then
    echo "Expected a stable EXP_NAME, positive TRAIN_STEPS, SAVE_INTERVAL>=0 and 0/1 switches." >&2
    exit 2
fi

if [[ ! "$Q38_MTP" =~ ^[01]$ || ! "${Q38_MTP_MIX_FP8:-0}" =~ ^[01]$ ||
      ! "${Q38_TE_FP8_CACHE_X:-0}" =~ ^[01]$ || ( "$Q38_MTP" == 0 && "${Q38_MTP_MIX_FP8:-0}" == 1 ) ]]; then
    echo "Expected 0/1 switches. Q38_MTP_MIX_FP8=1 requires Q38_MTP=1." >&2
    exit 2
fi
if [[ "$Q38_MTP" == 1 ]]; then
    first="${Q38_PP0_LAYERS:-26}"
    suffix=mL
else
    first="${Q38_PP0_LAYERS:-24}"
    suffix=L
fi
if [[ ! "$first" =~ ^(24|25|26|27)$ ]]; then
    echo "Q38_PP0_LAYERS must be 24, 25, 26 or 27." >&2
    exit 2
fi
layout="Et*${first}|t*$((48 - first))${suffix}"

ckpt_dir="${SAVE_DIR}/${EXP_NAME}/checkpoints"
# The tracker stores the last zero-based rollout ID. PROFILE_UPDATE is a one-based global update.
completed_updates=0
resume_scheduler=0
tracker="${ckpt_dir}/latest_checkpointed_iteration.txt"
if [[ -f "$tracker" ]]; then
    iteration=$(<"$tracker")
    if [[ "$iteration" == release ]]; then
        completed_updates=1  # Megatron loads weights only and returns iteration 0.
    elif [[ "$iteration" =~ ^[0-9]+$ ]]; then
        completed_updates=$((10#$iteration + 1))
        resume_scheduler=1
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
    : "${QWEN38_ADAPTER_DIR:?Set QWEN38_ADAPTER_DIR to the shared NVFP4 adapter build}"
    : "${QWEN38_CUBLAS_LIB_DIR:?Set QWEN38_CUBLAS_LIB_DIR to the cuBLAS 13.4.3.11 directory}"
    [[ -f "$MODEL_DIR/config.json" && -e "$DATA_DIR" && -d "$MEGATRON/megatron" ]] || {
        echo "Check MODEL_DIR, DATA_DIR and MEGATRON before submitting." >&2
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
source "${RELAX}/scripts/models/qwen38-flash-next.sh"
# Keep a single value for the router's auxiliary loss.
for index in "${!MODEL_ARGS[@]}"; do
    if [[ "${MODEL_ARGS[index]}" == --moe-aux-loss-coeff ]]; then
        MODEL_ARGS[index+1]=0
    fi
done

# Keep the driver settings supplied by ray-job.sh and apply the recipe on every actor.
ENV_ARGS=(
    "RELAX=${RELAX}"
    "MEGATRON=${MEGATRON}"
    "PYTHONPATH=${RELAX}:${MEGATRON}${QWEN38_EXTRA_PYTHONPATH:+:${QWEN38_EXTRA_PYTHONPATH}}${TE_SOURCE:+:${TE_SOURCE}}"
    "MODEL_DIR=${MODEL_DIR}"
    "DATA_DIR=${DATA_DIR}"
    "SAVE_DIR=${SAVE_DIR}"
    "QWEN38_RUN_DIR=${run_dir}"
    "TENSORBOARD_DIR=${run_dir}/tensorboard"
    "CLEARML_CACHE_DIR=${run_dir}/clearml"
    "RELAX_PROFILE_DIR=${run_dir}/traces"
    "RELAX_AUTOTUNE_LOG_DIR=${run_dir}/autotune"
    "EXP_NAME=${EXP_NAME}"

    # CUDA, communication and compilation
    CUDA_DEVICE_MAX_CONNECTIONS=32
    DEEPEP_V2_MAX_TOKENS_PER_RANK=65536
    EP_DISABLE_GIN=1
    RELAX_HYBRID_EP_COMMIT=eb9cee7de5a24193bf09500668d3a619d3d3f3fb
    NCCL_CUMEM_ENABLE=1
    NCCL_DEBUG=WARN
    NCCL_NVLS_ENABLE=0
    NVLINK_DOMAIN_SIZE=8
    NVSHMEM_DISABLE_NCCL=1
    NVTE_CUTEDSL_FUSED_GROUPED_MLP=0
    NVTE_NVFP4_DISABLE_RHT=0
    NVTE_NVFP4_ROW_SCALED_ACTIVATION=0
    NVTE_USE_CUTLASS_GROUPED_GEMM=0
    NVTE_USE_FAST_MATH=0
    OMP_NUM_THREADS=2
    PYTHONDONTWRITEBYTECODE=1
    PYTHONNOUSERSITE=1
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
    QWEN38_PLE_INPUT_HALO_CP=0
    QWEN38_PLE_INPUT_HALO_TRANSPORT=adaptive
    RELAX_QWEN38_FLA_CONV_CACHE_REUSE=1
    RELAX_QWEN38_GDN_CP_PREBUILD_ROUTE=0
    RELAX_QWEN38_GDN_OUTPUT_SAFE_CONFIG=1
    RELAX_QWEN38_HC_FUSED_COMBINE=1
    RELAX_QWEN38_HC_FUSED_MIX=1
    RELAX_QWEN38_HC_OUTER_BYPASS_MAX_LOCAL_ROWS=0
    RELAX_QWEN38_HC_RECOMPUTE=0
    RELAX_QWEN38_HC_TRITON_MIX=1
    RELAX_QWEN38_PLE_CP_FUSED_CONV=0
    RELAX_QWEN38_PLE_FUSED_CONV=1
    RELAX_QWEN38_PLE_STREAMED=0

    # Sparse attention and DoSA
    MCORE_QSA_SPARSE_BACKEND=id_sparse
    'QWEN38_DOSA_INTERVAL_CONFIG={"boundary_bins":1024,"capacity":128}'
    QWEN38_DOSA_VARIANT=boundary
    RELAX_QWEN38_QSA_COMMUNITY_BACKEND=mixed
    RELAX_QWEN38_QSA_CP=0
    RELAX_QWEN38_QSA_CPU_LAYOUT=0
    RELAX_QWEN38_QSA_CP_TP_SELECTOR=0
    RELAX_QWEN38_QSA_FIXED_POOL=0
    RELAX_QWEN38_QSA_FLEX_SPARSE_MASK=1
    RELAX_QWEN38_QSA_FUSED_ATTENTION=0
    RELAX_QWEN38_QSA_FUSED_SELECTOR=0
    RELAX_QWEN38_QSA_GROUPED_BACKWARD_BLOCK_K=32
    RELAX_QWEN38_QSA_GROUPED_BACKWARD_STAGES=3
    RELAX_QWEN38_QSA_GROUPED_BACKWARD_WARPS=4
    RELAX_QWEN38_QSA_LOCAL_QUERY=1
    RELAX_QWEN38_QSA_MIXED_FLASH_MAX_LEN=-1
    RELAX_QWEN38_QSA_MIXED_FLEX_MAX_LEN=0
    RELAX_QWEN38_QSA_MIXED_LONG_BACKEND=cute
    RELAX_QWEN38_QSA_NV_MAX_PACK_TOKENS=0
    RELAX_QWEN38_QSA_RECOMPUTE_REPLAY=1
    RELAX_QWEN38_QSA_ROUTED_QKV=1
    RELAX_QWEN38_QSA_SELECTOR_BACKEND=dosa
    RELAX_QWEN38_QSA_SELECTOR_COMPILE=1
    RELAX_QWEN38_QSA_SPARSE_BLOCKMASK=1
    RELAX_QWEN38_QSA_TE_INDEXER_REPLAY=1
    RELAX_QWEN38_QSA_TP_SELECTOR=1
    RELAX_QWEN38_RETAIN_QSA_ATTENTION=0

    # Precision, router and SFT
    HF_DATASETS_OFFLINE=1
    HF_HUB_OFFLINE=1
    RELAX_QWEN38_NVFP4_QKVO=0
    RELAX_QWEN38_NVFP4_QKVO_BF16_EVAL=0
    RELAX_QWEN38_NVFP4_SHARED_EXPERT=0
    RELAX_QWEN38_ROUTER_SORTED_REPLAY=1
    RELAX_SFT_AUDIT_OPTIMIZER_STEP=1
    RELAX_SFT_FUSED_LINEAR_CE=1
    RELAX_SFT_MTP_ACCEPTANCE_METRICS=0
    RELAX_SFT_RESIDENT_PARAM_OVERLAP=0
    RELAX_SFT_SELECTIVE_LOGITS=1
    RELAX_SKIP_CLUSTER_CLEANUP=1
    RELAX_SKIP_NONFINITE_GRAD=0
    TRANSFORMERS_OFFLINE=1
    "Q38_MTP_MIX_FP8=${Q38_MTP_MIX_FP8:-0}"
    "Q38_TE_FP8_CACHE_X=${Q38_TE_FP8_CACHE_X:-0}"
)
# Two backward vocabulary tiles per TP shard with MTP. Let non-MTP runs use the kernel default.
if [[ "$Q38_MTP" == 1 ]]; then LCE_BWD_VOCAB_SPLIT_SIZE="${LCE_BWD_VOCAB_SPLIT_SIZE:-62208}"; fi
if [[ -n "${LCE_BWD_VOCAB_SPLIT_SIZE:-}" ]]; then
    if [[ ! "$LCE_BWD_VOCAB_SPLIT_SIZE" =~ ^[1-9][0-9]{0,5}$ ]] ||
        (( LCE_BWD_VOCAB_SPLIT_SIZE > 124160 || LCE_BWD_VOCAB_SPLIT_SIZE % 256 != 0 )); then
        echo "LCE_BWD_VOCAB_SPLIT_SIZE must be a positive multiple of 256 up to 124160." >&2
        exit 2
    fi
    ENV_ARGS+=("LCE_BWD_VOCAB_SPLIT_SIZE=${LCE_BWD_VOCAB_SPLIT_SIZE}")
fi
for key in MASTER_ADDR QWEN38_ADAPTER_DIR QWEN38_CUBLAS_LIB_DIR TE_SOURCE FLASHINFER_CUBIN_DIR \
    GLOO_SOCKET_IFNAME NCCL_SOCKET_IFNAME NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME; do
    if [[ -n "${!key:-}" ]]; then ENV_ARGS+=("${key}=${!key}"); fi
done
if [[ "$PROFILE" == 1 ]]; then
    ENV_ARGS+=(
        RELAX_QWEN38_RECORD_FUNCTION_TAGS=1
        RELAX_PROFILE_GZIP_LEVEL=1
        RELAX_PROFILE_RANKS=0,8,16,24
    )
fi

runtime_json=$(python -B - "${RUNTIME_ENV_JSON:-}" "$DRY_RUN" "${ENV_ARGS[@]}" <<'PY'
import json
import os
import sys
import tempfile
from importlib import metadata, util
from pathlib import Path

base, dry_run, *settings = sys.argv[1:]
runtime = json.loads(base or "{}")
env = runtime.setdefault("env_vars", {})
env.pop("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", None)
worker = dict(entry.split("=", 1) for entry in settings)
worker["LD_LIBRARY_PATH"] = env.get("LD_LIBRARY_PATH", os.environ.get("LD_LIBRARY_PATH", ""))

sys.path.insert(0, str(Path(worker["RELAX"]) / "relax/backends/megatron/mok_nvfp4"))
from native.build import LIBRARY, validate

if "QWEN38_ADAPTER_DIR" in worker and "QWEN38_CUBLAS_LIB_DIR" in worker:
    build = Path(worker["QWEN38_ADAPTER_DIR"])
    cublas = Path(worker["QWEN38_CUBLAS_LIB_DIR"])
    preloads = (build / LIBRARY, cublas / "libcublasLt.so.13", cublas / "libcublas.so.13")
    if dry_run == "0":
        for library in preloads:
            if not library.is_absolute() or not library.is_file():
                raise FileNotFoundError(library)
        validate(build)
    worker["LD_PRELOAD"] = os.pathsep.join(map(str, preloads))

if dry_run == "0" and "TE_SOURCE" in worker:
    te = Path(worker["TE_SOURCE"])
    if not te.is_absolute() or not (te / "transformer_engine/__init__.py").is_file():
        raise ValueError("TE_SOURCE must point to the patched transformer_engine package root")

# Check the MFSDP and TE interfaces without loading CUDA on the submission host.
if dry_run == "0":
    sys.path[:0] = worker["PYTHONPATH"].split(os.pathsep)
    core = Path(worker["MEGATRON"]) / "megatron"
    required = {
        "core/distributed/fsdp/src/megatron_fsdp/megatron_fsdp.py": "_unshard_for_compute",
        "core/transformer/moe/megakernel/mok/backend.py": "_relax_routed_forward",
        "core/transformer/attention.py": "_relax_fp8_projection",
        "core/ssm/gated_delta_net/gdn.py": "_relax_fp8_projection",
        "bridge/models/qwen_vl/modelling_qwen3_vl/transformer_block.py": "_relax_checkpoint_wrapper",
    }
    if os.environ["Q38_MTP"] == "1":
        required["core/recompute.py"] = "_relax_checkpoint_wrapper"
    for filename, feature in required.items():
        if feature not in (core / filename).read_text():
            raise ValueError(f"Missing {feature} in {filename}. Use this checkout's Blackwell Megatron patch.")
    spec = util.find_spec("transformer_engine")
    if not spec or not spec.origin:
        raise ValueError("Install the Relax CUDA 13 build of Transformer Engine 2.18.0")
    pytorch = Path(spec.origin).parent / "pytorch"
    if not (pytorch / "tensor/nvfp4_tensor.py").is_file():
        raise ValueError(f"Missing Transformer Engine NVFP4 support in {pytorch}")
    for filename, feature in (("module/linear.py", "all_gather_gemm"), ("cpp_extensions/gemm.py", "sm_margin")):
        if feature not in (pytorch / filename).read_text():
            raise ValueError(f"Missing {feature} in {filename}. Check the patched image or TE_SOURCE.")
    mok = util.find_spec("mok")
    if not mok or not mok.origin or not list(Path(mok.origin).parent.glob("_C*.so")):
        raise ValueError("Install the Blackwell MoK extension on the submission host and all workers")
    for name, supported in (
        ("transformer_engine", ("2.18.0",)),
        ("nvidia-cutlass-dsl", ("4.6.2", "4.8.0")),
        ("nvidia-cudnn-frontend", ("1.30.0",)),
        ("flashinfer-python", ("0.6.18",)),
    ):
        version = metadata.version(name)
        if version not in supported:
            raise ValueError(f"{name} requires {' or '.join(supported)}, found {version}")

cache = Path(os.environ.get("QWEN38_LOCAL_CACHE", Path(tempfile.gettempdir()) / "qwen38-128k"))
if not cache.is_absolute():
    raise ValueError("QWEN38_LOCAL_CACHE must be an absolute path")
worker["RELAX_KERNEL_CACHE_LOCAL_DIR"] = str(cache)
for key, name in (
    ("HF_HOME", "hf"),
    ("XDG_CACHE_HOME", "xdg"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("TRITON_CACHE_DIR", "triton"),
    ("TILELANG_CACHE_DIR", "tilelang"),
    ("CUDA_CACHE_PATH", "cuda"),
    ("TORCH_EXTENSIONS_DIR", "extensions"),
    ("CUTE_DSL_CACHE_DIR", "cute"),
):
    worker[key] = str(cache / name)

propagate = set(filter(None, env.get("RELAX_PROPAGATE_ENV_VARS", "").split(",")))
worker["RELAX_PROPAGATE_ENV_VARS"] = ",".join(sorted(propagate.union(worker)))
env.update(worker)
print(json.dumps(runtime))
print(json.dumps(worker))
PY
)
RUNTIME_ENV_JSON=${runtime_json%%$'\n'*}
TRAIN_ENV_JSON=${runtime_json#*$'\n'}

# The MFSDP hooks bind FP8 attention projections and reuse the owner's NVFP4
# expert weights across microbatches. Shared experts and the indexer stay BF16.
PRECISION_ARGS=(
    --bf16
    --fp4-format e2m1
    --fp4-recipe nvfp4
    --custom-megatron-init-path relax.models.qwen3_8.mok.precision.initialize
    --custom-megatron-before-train-step-hook-path relax.models.qwen3_8.mok.training.before_step
    --custom-megatron-before-log-prob-hook-path relax.backends.megatron.mok_nvfp4.fsdp.bootstrap.before_eval
)

PARALLEL_ARGS=(
    --tensor-model-parallel-size 2
    --pipeline-model-parallel-size 2
    --context-parallel-size 1
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --pipeline-model-parallel-layout "$layout"
    --sequence-parallel
    --moe-token-dispatcher-type alltoall
    --moe-megakernel-backend mok
    --moe-megakernel-backend-config '{"fsdp_nvfp4_compute":true,"shared_expert_mode":"native","fixed_num_local_tokens":65536,"fwd_num_comm_sms":48,"bwd_num_comm_sms":56}'
    --moe-grouped-gemm
    --colocate
    --no-rope-fusion
    --sft-chunked-logits
    --sft-logits-chunk-size 8192
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --no-offload-train
    --use-megatron-fsdp
    --data-parallel-sharding-strategy optim_grads_params
    --ckpt-format fsdp_dtensor
    --megatron-fsdp-main-grads-dtype fp32
    --megatron-fsdp-grad-comm-dtype bf16
    --no-gradient-accumulation-fusion
    --moe-router-fusion
)

CKPT_ARGS=(
    --hf-checkpoint "${MODEL_DIR}"
    --ref-load "${MODEL_DIR}"
    --megatron-to-hf-mode bridge
    --load "${ckpt_dir}"
    --num-rollout "${TRAIN_STEPS}"
)
# Extending TRAIN_STEPS changes the inferred weight-decay horizon. Keep the saved schedule.
if (( resume_scheduler )); then CKPT_ARGS+=(--use-checkpoint-opt_param-scheduler); fi
if [[ "$SAVE_INTERVAL" != 0 ]]; then
    CKPT_ARGS+=(
        --save "${ckpt_dir}"
        --save-interval "${SAVE_INTERVAL}"
        --max-actor-ckpt-to-keep 2
    )
fi

SFT_ARGS=(
    --loss-type sft
    --prompt-data "${DATA_DIR}"
    --eval-size 512
    --input-key messages
    --tool-key tools
    --apply-chat-template
    --apply-chat-template-kwargs '{"add_generation_prompt":false,"preserve_thinking":true}'
    --sft-invalid-multimodal-strategy skip
    --sft-oversize-strategy skip
    --calculate-per-token-loss
    --rollout-max-context-len 131072
    --global-batch-size 1024
    --micro-batch-size 1
    --seq-length 131072
    --use-dynamic-batch-size
    --max-tokens-per-gpu 131072
    --data-pad-size-multiplier 16384
    --per-rank-fetch
    --sft-prefetch-num-workers 16
    --sft-train-data-prefetch
    --freeze-vision-model
    --freeze-vision-projection
    --freeze-params-name-list '(^|\.)per_layer_embedding\.|self_attention\.indexer\.'
    --mtp-num-layers "$Q38_MTP"
    --mtp-loss-scaling-factor 0.1
    --mtp-detach-paths none
    --sft-packing-strategy binpack
    --eval-interval 100
)

if [[ "$Q38_MTP" == 1 ]]; then SFT_ARGS+=(--enable-mtp-training); fi
case "${QWEN38_SFT_MODALITY:-text}" in
    text) ;;
    multimodal)
        SFT_ARGS+=(
            --multimodal-keys '{"image":"images"}'
            --image-max-token-num 128
        )
        ;;
    *) echo "Expected QWEN38_SFT_MODALITY=text or multimodal." >&2; exit 2 ;;
esac

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 2e-5
    --lr-decay-style cosine
    --lr-decay-iters 2023
    --min-lr 2e-6
    --lr-warmup-fraction 0.05
    --lr-warmup-init 0
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --clip-grad 1.0
    --use-distributed-optimizer
    --use-precision-aware-optimizer
    --no-store-param-remainders
)

MISC_ARGS=(
    --seed 1234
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

TRAIN_CMD=(
    python -m relax.entrypoints.train
    --resource '{"sft":[1,0],"actor":[1,32]}'
    --actor-num-nodes 4
    --actor-num-gpus-per-node 8
    --sft-max-in-flight-steps 4
    --num-data-storage-units 2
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

if [[ "${1:-}" == --check ]]; then
    echo "Validated local inputs and runtime. No Ray job submitted."
    exit 0
fi

cd "${RELAX}"
mkdir -p "${SAVE_DIR}/${EXP_NAME}"
mkdir "$run_dir"
echo "Run directory: $run_dir"
ray job submit \
    ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_JOBS_ADDRESS}" \
    --submission-id "${EXP_NAME}-${now}-$$" \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    -- "${TRAIN_CMD[@]}" \
    2>&1 | tee "${run_dir}/driver.log"
