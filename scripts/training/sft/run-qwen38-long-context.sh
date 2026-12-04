#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Native SFT 512k/1m recipes on 32 GPUs: TP1/PP2/EP8, CP8 or CP16.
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
export CONTEXT_LENGTH="${CONTEXT_LENGTH:-512k}"
case "${CONTEXT_LENGTH}" in
    512k) SEQ_LENGTH=524288; CP_SIZE=8; budget=65536; transport=full ;;
    1m) SEQ_LENGTH=1048576; CP_SIZE=16; budget=32768; transport=adaptive ;;
    *) echo 'CONTEXT_LENGTH must be 512k or 1m' >&2; exit 2 ;;
esac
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
: "${RELAX_HYBRID_EP_COMMIT:?Use the unified Blackwell image with HybridEP installed}"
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

# PLE and vision stay on PP0; both stages hold 24 decoder layers.
PARALLEL_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 2
    --context-parallel-size "${CP_SIZE}"
    --linear-cp-mode headwise
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --pipeline-model-parallel-layout "${PIPELINE_LAYOUT:-Et*24|t*24mL}"
    --moe-token-dispatcher-type flex
    --moe-flex-dispatcher-backend hybridep
    --moe-grouped-gemm
    --colocate
    --no-rope-fusion
    --cross-entropy-backend fused_linear_ce
    --sft-chunked-logits
    --sft-logits-chunk-size 2048
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 2
    --no-offload-train
    --empty-unused-memory-level 0
)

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
    --load "${SAVE_DIR}/${EXP_NAME}"
    "${SAVE_ARGS[@]}"
    --ckpt-format torch_dist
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
    # Offload optimizer state between updates; requires the patched Megatron image.
    --chunked-optimizer-state-offload
    --optimizer-state-offload-fraction 1.0
    --optimizer-state-offload-chunk-size-mb 0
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
    --moe-flex-dispatcher-num-sms 80
    --moe-hybridep-pad-variable-tokens
    --moe-shared-expert-overlap
    --overlap-grad-reduce
    --overlap-param-gather
)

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

# Keep data semantics and parallel/optimizer settings consistent on resume.
# This is a recipe check; checkpoint loading and data-position recovery remain native.
SELECTIVE_LOGITS_ARG=$(python3 - "${SAVE_DIR}/${EXP_NAME}" "${RESUME:-0}" "${DRY_RUN:-0}" \
    "${CONTEXT_LENGTH}" "${MODEL_DIR}" "${DATA_DIR}" "${SEQ_LENGTH}" "${CP_SIZE}" \
    "${MAX_TOKENS_PER_GPU}" "${GBS:-32}" "${SEED:-9714}" \
    "${QWEN38_PLE_INPUT_HALO_TRANSPORT}" "${LR:-2e-5}" "${MIN_LR:-2e-6}" \
    "${PIPELINE_LAYOUT:-Et*24|t*24mL}" "$@" <<'PYIDENTITY'
import json
import sys
from pathlib import Path

selective_options = {"--sft-selective-logits": True, "--no-sft-selective-logits": False}
legacy_env = "RELAX_SFT_SELECTIVE_LOGITS"


def selective_logits_override(argv):
    return next((selective_options[arg] for arg in reversed(argv) if arg in selective_options), None)


def normalize_worker_overrides(argv, *, legacy=False):
    normalized = []
    last_value = None
    args = iter(argv)
    for arg in args:
        option, equals, value = arg.partition("=")
        if option != "--train-env-vars":
            normalized.append(arg)
            continue
        worker_env = json.loads(value if equals else next(args))
        if legacy_env in worker_env and not legacy:
            raise SystemExit(f"Remove {legacy_env} from --train-env-vars and use a selective logits CLI switch")
        last_value = worker_env.pop(legacy_env, None)
        # Keep an empty override: the last --train-env-vars replaces the built-in one.
        normalized.extend((option, json.dumps(worker_env, sort_keys=True)))
    return normalized, last_value


def saved_selective_logits(root, extra_args, worker_value):
    effective_path = root / "logs/effective-config.json"
    try:
        effective = json.loads(effective_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        # An older run may have been interrupted while writing its effective config.
        effective = {}
    effective_argv = effective.get("argv", [])
    requested = selective_logits_override(effective_argv)
    if requested is not None:
        return requested  # A prior resume may have replaced the legacy runtime record.
    requested = selective_logits_override(extra_args)
    if requested is not None:
        return requested
    if worker_value is None:
        _, worker_value = normalize_worker_overrides(effective_argv, legacy=True)
        if worker_value is None:
            worker_value = effective.get("env_vars", {}).get(legacy_env)
    if worker_value is None:
        return None
    from relax.utils.env import EnvProperty

    return EnvProperty(legacy_env, bool, False).parse(worker_value)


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
identity["extra_args"], _ = normalize_worker_overrides(identity["extra_args"])
tracker = root / "latest_checkpointed_iteration.txt"
manifest = root / "recipe-config.json"
saved = None
if resume:
    if not tracker.is_file() or not manifest.is_file():
        raise SystemExit("Resume requires the original checkpoint tracker and recipe-config.json")
    saved = json.loads(manifest.read_text())
    migrate = "sft_selective_logits" not in saved
    saved["extra_args"], worker_value = normalize_worker_overrides(saved["extra_args"], legacy=migrate)
    if migrate:
        enabled = saved_selective_logits(root, saved["extra_args"], worker_value)
        if enabled is None:
            if requested is None:
                raise SystemExit("Cannot determine the saved selective logits setting. Confirm the original setting with --sft-selective-logits or --no-sft-selective-logits")
            enabled = requested
        saved["sft_selective_logits"] = enabled
        saved["extra_args"] = [arg for arg in saved["extra_args"] if arg not in selective_options]
elif tracker.exists():
    raise SystemExit("Checkpoint already exists: use RESUME=1 or choose a new EXP_NAME")
enabled = True if saved is None else saved["sft_selective_logits"]
if requested is not None:
    enabled = requested
identity["sft_selective_logits"] = enabled
if saved is not None and (type(saved["sft_selective_logits"]) is not bool or saved != identity):
    raise SystemExit("Resume recipe differs from the saved configuration; keep context length, data and training settings unchanged")
if not dry and not resume:
    root.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(identity, indent=2) + "\n")
if requested is None:
    print("--sft-selective-logits" if enabled else "--no-sft-selective-logits")
PYIDENTITY
)
if [[ -n "${SELECTIVE_LOGITS_ARG}" ]]; then TRAIN_ARGS+=("${SELECTIVE_LOGITS_ARG}"); fi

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
            ("MCORE_QSA_SPARSE_BACKEND", "CUDA_DEVICE_MAX_CONNECTIONS", "RELAX_HYBRID_EP_COMMIT")}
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
mkdir -p "${SAVE_DIR}/${EXP_NAME}/logs"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --submission-id "${SUBMISSION_ID}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}" \
    2>&1 | tee "${SAVE_DIR}/${EXP_NAME}/logs/${SUBMISSION_ID}.log"
