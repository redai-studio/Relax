#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Reduced-layer full-recompute profile: 32 GPUs, TP1/PP1/CP8/EP8, MoK BF16 MoE.
# Run from the existing training cluster with MODEL_DIR (HF model directory),
# DATA_DIR (JSONL directory), SAVE_DIR (shared output root), and MEGATRON set.
# Requires the baseline MoK runtime supporting fsdp_bf16_study; expose its
# Python overlay through the existing QWEN38_EXTRA_PYTHONPATH when needed.
# Example (all paths must be shared across the four GPU nodes):
# MODEL_DIR=/shared/models/Qwen3.8-Flash-Next DATA_DIR=/shared/datasets \
# SAVE_DIR=/shared/profile-runs MEGATRON=/shared/Megatron-LM \
#   bash scripts/training/sft/run-qwen38-recompute-profile-32xgpu.sh
# NUM_LAYERS=12 by default; 10 steps, rank 0 profiles step 8 (zero-based).
# Pass 1m (default) or 256k for a smaller host-memory check with the same replay policy.
# This is a fresh diagnostic baseline, not the private v7/48-layer reproduction.
# Frozen PLE weights remain on CPU. Default: full recompute, activation offload disabled.
# BENCHMARK_MODE=qsa or all_non_moe enables the paired offload diagnosis.
# Compare qsa with RESIDENT_LAYERS=2 and 4 before increasing the transfer scope.
# PROFILE=0 disables tracing for subsequent throughput validation.
set -eo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RELAX="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
: "${MODEL_DIR:?Set MODEL_DIR to the HF directory containing config.json}"
: "${DATA_DIR:?Set DATA_DIR to the dataset directory}"
: "${SAVE_DIR:?Set SAVE_DIR to persistent experiment output}"
: "${MEGATRON:?Set MEGATRON to the pinned baseline runtime}"
if [[ ! -f "${MODEL_DIR}/config.json" || ! -f "${DATA_DIR}/mixed1m_repeat2_43fa07d5.jsonl" ]]; then
    echo 'Missing HF config.json or mixed1m_repeat2_43fa07d5.jsonl; check MODEL_DIR and DATA_DIR' >&2
    exit 2
fi
export RELAX_SKIP_CLUSTER_CLEANUP=1
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
export NUM_STEPS=10
export NUM_LAYERS="${NUM_LAYERS:-12}"
if [[ ! "${NUM_LAYERS}" =~ ^[1-9][0-9]*$ ]] || (( NUM_LAYERS > 48 || NUM_LAYERS % 4 != 0 )); then
    echo 'NUM_LAYERS must be a multiple of 4 in [4, 48], preserving complete GDN/QSA groups' >&2
    exit 2
fi
context=${1:-1m}
if (( $# > 1 )) || [[ "$context" != 1m && "$context" != 256k ]]; then
    echo "Usage: bash ${0##*/} [1m|256k]" >&2
    exit 2
fi
seq_length=1048576
if [[ "$context" == 256k ]]; then
    seq_length=262144
fi
local_tokens=$((seq_length / 8))
export BENCHMARK_MODE="${BENCHMARK_MODE:-recompute}"
export RESIDENT_LAYERS="${RESIDENT_LAYERS:-2}"
export PROFILE="${PROFILE:-1}"
case "${BENCHMARK_MODE}" in
    recompute) export RELAX_QWEN38_ACTIVATION_OFFLOAD=0 ;;
    qsa|all_non_moe) export RELAX_QWEN38_ACTIVATION_OFFLOAD=1 ;;
    *) echo 'BENCHMARK_MODE must be recompute, qsa or all_non_moe' >&2; exit 2 ;;
esac
if [[ ! "${RESIDENT_LAYERS}" =~ ^[1-9][0-9]*$ ]] ||
    (( RESIDENT_LAYERS < 2 || RESIDENT_LAYERS >= NUM_LAYERS )); then
    echo 'Require 2 <= RESIDENT_LAYERS < NUM_LAYERS' >&2
    exit 2
fi
case "${PROFILE}" in
    0|1) ;;
    *) echo 'PROFILE must be 0 or 1' >&2; exit 2 ;;
esac
export EXP_NAME="${EXP_NAME:-qwen38-${NUM_LAYERS}l-${context}-${BENCHMARK_MODE}-r${RESIDENT_LAYERS}-profile${PROFILE}}"
export PROJECT_NAME="${PROJECT_NAME:-Relax/sft/qwen38-offload}"
now=$(date +%Y%m%d-%H%M%S)
export SUBMISSION_ID="${SUBMISSION_ID:-${EXP_NAME}-${now}}"
# Existing 32-GPU Ray cluster; use the repository entrypoint for its runtime setup.
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    exec bash "${RELAX}/scripts/entrypoint/ray-job.sh" "${BASH_SOURCE[0]}" "$@"
fi
source "${RELAX}/scripts/models/qwen38-flash-next.sh"
export PYTHONPATH="${RELAX}:${MEGATRON}${QWEN38_EXTRA_PYTHONPATH:+:${QWEN38_EXTRA_PYTHONPATH}}"
export QWEN38_RUN_DIR="${SAVE_DIR}/${EXP_NAME}"
mkdir -p "${QWEN38_RUN_DIR}/logs"
# Never edit the source config or duplicate the 360 GB weight files. A fresh
# view for this invocation also prevents another job changing our layer shape.
python3 - "${MODEL_DIR}" "${QWEN38_RUN_DIR}/model-views/${SUBMISSION_ID}" "${NUM_LAYERS}" <<'PYMODEL'
import json
import sys
from pathlib import Path

source, target = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
layers = int(sys.argv[3])
config = json.loads((source / "config.json").read_text())
text = config.get("text_config", config)
if layers > text["num_hidden_layers"]:
    raise SystemExit("Requested more layers than the source model contains")
pattern = text["layer_types"]
if len(pattern) != text["num_hidden_layers"]:
    raise SystemExit("Source layer_types must match num_hidden_layers")
text["num_hidden_layers"] = layers
text["layer_types"] = pattern[:layers]
target.mkdir(parents=True, exist_ok=False)
for entry in source.iterdir():
    if entry.name != "config.json":
        (target / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
(target / "config.json").write_text(json.dumps(config, indent=2) + "\n")
PYMODEL
ENV_ARGS=(
    QWEN48_PP_PAYLOAD_UNBATCHED=1
    QWEN38_PLE_INPUT_HALO_CP=1
    QWEN38_PLE_POINTWISE_CHUNK_ROWS=8192
    QWEN38_PLE_INPUT_HALO_TRANSPORT=adaptive
    RELAX_QWEN38_QSA_CP=1
    RELAX_QWEN38_QSA_MIXED_LONG_BACKEND=cute
    RELAX_QWEN38_QSA_SELECTOR_BACKEND=dosa
    RELAX_QSA_EXACT_FRESH_MODE=ordinal-full
    RELAX_QWEN38_GDN_CP_PREBUILD_ROUTE=0
    RELAX_QWEN38_PLE_CP_FUSED_CONV=0
    RELAX_QWEN38_QSA_CP_TP_SELECTOR=0
    RELAX_SKIP_NONFINITE_GRAD=0
    MCORE_QSA_SPARSE_BACKEND=id_sparse
    TORCHINDUCTOR_COMPILE_THREADS=1
    QWEN38_PLE_CPU_OFFLOAD=1
    NCCL_NVLS_ENABLE=0
    PYTHONNOUSERSITE=1
    CUDA_DEVICE_MAX_CONNECTIONS=32
    RELAX_FLA_CONV_NB_MODE=none
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8,pinned_use_cuda_host_register:True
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
    RELAX_SFT_RESIDENT_PARAM_OVERLAP=0
    RAY_OVERRIDE_JOB_RUNTIME_ENV=1
    PYTHONDONTWRITEBYTECODE=1
    RELAX_PROFILE_RANKS=0
    RELAX_PROFILE_GZIP_LEVEL=1
    FLA_CACHE_RESULTS=1
    TRITON_CACHE_AUTOTUNING=1
    TORCHINDUCTOR_FX_GRAPH_CACHE=1
    TORCHINDUCTOR_AUTOTUNE_LOCAL_CACHE=1
    RELAX_QWEN38_HC_FUSED_MIX=1
    RELAX_QWEN38_HC_RECOMPUTE=1
    RELAX_QWEN38_HC_OUTER_BYPASS_MAX_LOCAL_ROWS=131072
    RELAX_SFT_SELECTIVE_LOGITS=1
    RELAX_QWEN38_QSA_TP_SELECTOR=1
    RELAX_QWEN38_QSA_FUSED_SELECTOR=0
    RELAX_QWEN38_QSA_GROUPED_BACKWARD_WARPS=4
    RELAX_QWEN38_QSA_FLEX_SPARSE_MASK=1
    NVLINK_DOMAIN_SIZE=8
    USE_MNNVL=0
    RELAX_QWEN38_HC_FUSED_COMBINE=1
    RELAX_QWEN38_PLE_FUSED_CONV=1
    RELAX_SFT_FUSED_LINEAR_CE=1
    RELAX_QWEN38_QSA_MIXED_FLEX_MAX_LEN=0
    RELAX_QWEN38_QSA_GROUPED_BACKWARD_STAGES=3
    RELAX_SFT_MTP_ACCEPTANCE_METRICS=0
    RELAX_QWEN38_QSA_GROUPED_BACKWARD_BLOCK_K=32
    RELAX_QWEN38_QSA_SELECTOR_COMPILE=1
    QWEN38_DOSA_VARIANT=boundary
    'QWEN38_DOSA_INTERVAL_CONFIG={"boundary_bins":0,"half_scores":true,"boundary_reuse_topk":true,"coarse_rows":128,"coarse_keys":128,"chunk_rows":1024,"compact_tile":1024,"refine_tile":64,"capacity":256}'
    RELAX_GDN_PERMUTATION_BACKWARD=1
    "PATH=${PATH}"
    "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"
    "RELAX_QWEN38_ACTIVATION_OFFLOAD_TRACE=${PROFILE}"
    "RELAX_QWEN38_ACTIVATION_OFFLOAD_SCOPE=${BENCHMARK_MODE/recompute/qsa}"
    "RELAX_QWEN38_ACTIVATION_OFFLOAD_RESIDENT_LAYERS=${RESIDENT_LAYERS}"
    NVTE_CPU_OFFLOAD_V1=0
    "PYTHONPATH=${PYTHONPATH}"
    "MEGATRON=${MEGATRON}"
    "RELAX=${RELAX}"
    "RELAX_QWEN38_ACTIVATION_OFFLOAD=${RELAX_QWEN38_ACTIVATION_OFFLOAD}"
    "SAVE_DIR=${SAVE_DIR}"
    "QWEN38_WORKSPACE=${RELAX}"
    "QWEN38_RUN_DIR=${QWEN38_RUN_DIR}"
    "TENSORBOARD_DIR=${QWEN38_RUN_DIR}/tensorboard"
    "CLEARML_CACHE_DIR=${QWEN38_RUN_DIR}/clearml"
    "RELAX_PROFILE_DIR=${QWEN38_RUN_DIR}/profile"
    "RELAX_AUTOTUNE_LOG_DIR=${QWEN38_RUN_DIR}/autotune"
)
export "${ENV_ARGS[@]}"
TRAIN_ENV_JSON=$(python3 - "${ENV_ARGS[@]}" <<'PYENV'
import json,sys
print(json.dumps(dict(v.split("=",1) for v in sys.argv[1:])))
PYENV
)
RUNTIME_ENV_JSON=$(python3 - "${RUNTIME_ENV_JSON:-"{}"}" "${TRAIN_ENV_JSON}" <<'PYENV'
import json,sys
x=json.loads(sys.argv[1]); x.setdefault("env_vars",{}).update(json.loads(sys.argv[2]));print(json.dumps(x))
PYENV
)
TRAIN_ARGS=(
    --resource '{"sft":[1,0],"actor":[1,32]}'
    --actor-num-nodes 4
    --actor-num-gpus-per-node 8
    --sft-max-in-flight-steps 4
    --sft-tq-timeout-minutes 120
    --num-data-storage-units 2
    "${MODEL_ARGS[@]}"
    --num-layers "${NUM_LAYERS}"
    --hf-checkpoint "${QWEN38_RUN_DIR}/model-views/${SUBMISSION_ID}"
    --ref-load "${QWEN38_RUN_DIR}/model-views/${SUBMISSION_ID}"
    --megatron-to-hf-mode bridge
    --num-rollout "${NUM_STEPS}"
    --max-actor-ckpt-to-keep 2
    --ckpt-format fsdp_dtensor
    --loss-type sft
    --prompt-data "${DATA_DIR}/mixed1m_repeat2_43fa07d5.jsonl"
    --input-key messages
    --tool-key tools
    --apply-chat-template
    --apply-chat-template-kwargs '{"add_generation_prompt":false,"preserve_thinking":true,"add_non_thinking_prefix":false}'
    --sft-oversize-strategy custom
    --sft-oversize-custom-function-path relax.engine.sft.dataset.oversize.keep_within_sequence_limit
    --calculate-per-token-loss
    --global-batch-size 32
    --rollout-batch-size 32
    --n-samples-per-prompt 1
    --micro-batch-size 1
    --seq-length "${seq_length}"
    --use-dynamic-batch-size
    --max-tokens-per-gpu "${local_tokens}"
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
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 1
    --context-parallel-size 8
    --linear-cp-mode headwise
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --pipeline-model-parallel-layout "Et*${NUM_LAYERS}mL"
    --moe-grouped-gemm
    --colocate
    --no-rope-fusion
    --sft-chunked-logits
    --sft-logits-chunk-size 2048
    # MFSDP needs this hook for fused CE to avoid retaining each chunk's full-vocabulary softmax.
    --custom-megatron-init-path relax.backends.megatron.fused_linear_ce.enable_mfsdp_persistent_head
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 2
    --no-offload-train
    --empty-unused-memory-level 0
    --moe-token-dispatcher-type alltoall
    --moe-megakernel-backend mok
    --moe-megakernel-backend-config "{\"shared_expert_mode\":\"native\",\"fixed_num_local_tokens\":${local_tokens},\"macrobatch_size\":131072,\"fwd_num_comm_sms\":48,\"bwd_num_comm_sms\":56,\"fsdp_bf16_study\":true}"
    --optimizer adam
    --lr 2e-5
    --lr-decay-style cosine
    --lr-decay-iters 200
    --min-lr 2e-6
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
    --use-megatron-fsdp
    --data-parallel-sharding-strategy optim_grads_params
    --megatron-fsdp-main-grads-dtype fp32
    --megatron-fsdp-grad-comm-dtype bf16
    --seed 9714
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
    --no-gradient-accumulation-fusion
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${SUBMISSION_ID}"
    --use-clearml
)
# Exactly one active profile step after warmup; stack traces help locate host waits.
if [[ "${PROFILE}" == 1 ]]; then
TRAIN_ARGS+=(
    --use-pytorch-profiler
    --profile-target train_overall
    --profile-ranks 0
    --profile-step-start 8
    --profile-step-end 8
    --profile-with-stack
    --profile-output-dir "${QWEN38_RUN_DIR}/profile"
)
fi
# Intentionally no --load/--save: fresh HF initialization and no final checkpoint
# I/O for this ten-step diagnostic. This script is not a resumable training run.
python3 - "${QWEN38_RUN_DIR}/logs/${SUBMISSION_ID}-effective-config.json" "${TRAIN_ENV_JSON}" "${TRAIN_ARGS[@]}" <<'PYCONFIG'
import json,sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps(dict(argv=sys.argv[3:],env_vars=json.loads(sys.argv[2])),indent=2)+"\n")
PYCONFIG
cd "${RELAX}"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --submission-id "${SUBMISSION_ID}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}" \
    2>&1 | tee "${QWEN38_RUN_DIR}/logs/${SUBMISSION_ID}.log"
