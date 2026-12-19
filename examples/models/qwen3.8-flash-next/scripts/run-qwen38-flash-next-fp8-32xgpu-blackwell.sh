#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Qwen3.8 128K text SFT on 4 x 8 Blackwell GPUs (SM103). TP2, PP2, EP8, MFSDP and full layer-wise recompute.
# Default PP layout: 26 + 22 decoder layers and one MTP layer. Profile update 11 of 11.
# FP8 HYBRID covers GDN, QSA and MoK routed experts. Use ROUTED_PRECISION=bf16 for projection-only FP8.
# See scripts/training/sft/qwen38_fp8/README.md for the patched image and input paths.
# DRY_RUN=1 prints Ray and train actor settings. PRECISION=bf16 selects the matched control.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RELAX="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
: "${MODEL_DIR:?Set MODEL_DIR to the BF16 HF checkpoint}"
: "${DATA_DIR:?Set DATA_DIR to the SFT messages dataset}"
: "${SAVE_DIR:?Set SAVE_DIR to the persistent checkpoint root}"
: "${MEGATRON:?Set MEGATRON to the patched Megatron root}"
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
export RELAX_SKIP_CLUSTER_CLEANUP=1

RECIPE_DIR="${RELAX}/scripts/training/sft/qwen38_fp8"
PROJECT_NAME="${PROJECT_NAME:-Relax/sft/qwen38-fp8-128k}"
PRECISION="${PRECISION:-fp8}"
EXPERT_BACKEND="${EXPERT_BACKEND:-mok}"
Q38_MTP="${Q38_MTP:-1}"
MTP_ARGS=(--mtp-num-layers "$Q38_MTP" --mtp-loss-scaling-factor 0.1 --mtp-detach-paths none)
if [[ "$Q38_MTP" == 1 ]]; then
    MTP_ARGS+=(--enable-mtp-training)
    layout='Et*26|t*22mL'
    TRAIN_STEPS="${TRAIN_STEPS:-11}"
else
    layout='Et*24|t*24L'
    TRAIN_STEPS="${TRAIN_STEPS:-20}"
fi
# Keep checkpoint I/O out of the short benchmark. Choose a positive interval for resumable training.
SAVE_INTERVAL="${SAVE_INTERVAL:-0}"
CLEARML="${CLEARML:-1}"
PROFILE="${PROFILE:-$Q38_MTP}"
PROFILE_UPDATE="${PROFILE_UPDATE:-$TRAIN_STEPS}"
DRY_RUN="${DRY_RUN:-0}"
if [[ "$PRECISION" == fp8 && "$EXPERT_BACKEND" == mok ]]; then
    ROUTED_PRECISION="${ROUTED_PRECISION:-hybrid}"
else
    ROUTED_PRECISION="${ROUTED_PRECISION:-bf16}"
fi
case "$ROUTED_PRECISION" in
    hybrid)
        if [[ "$PRECISION" != fp8 || "$EXPERT_BACKEND" != mok ]]; then
            echo "ROUTED_PRECISION=hybrid requires PRECISION=fp8 and EXPERT_BACKEND=mok." >&2
            exit 2
        fi
        export EXP_NAME="${EXP_NAME:-q38-128k-mok-hybrid-mtp${Q38_MTP}}"
        ;;
    bf16) export EXP_NAME="${EXP_NAME:-q38-128k-${EXPERT_BACKEND}-proj-${PRECISION}-mtp${Q38_MTP}}" ;;
    *) echo "ROUTED_PRECISION must be hybrid or bf16." >&2; exit 2 ;;
esac

if [[ "$#" != 0 || ! "$PRECISION" =~ ^(fp8|bf16)$ || ! "$EXPERT_BACKEND" =~ ^(mok|deepepv2)$ ||
      ! "$EXP_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ||
      ! "$TRAIN_STEPS" =~ ^[1-9][0-9]*$ || ! "$SAVE_INTERVAL" =~ ^(0|[1-9][0-9]*)$ ||
      ! "$Q38_MTP" =~ ^[01]$ || ! "$DRY_RUN" =~ ^[01]$ || ! "$PROFILE" =~ ^[01]$ || ! "$CLEARML" =~ ^[01]$ ]]; then
    echo "Expected PRECISION=fp8|bf16, EXPERT_BACKEND=mok|deepepv2, a stable EXP_NAME, positive steps, SAVE_INTERVAL>=0 and 0/1 switches." >&2
    exit 2
fi
if [[ "$PROFILE" == 1 ]] && { [[ ! "$PROFILE_UPDATE" =~ ^[1-9][0-9]*$ ]] || (( PROFILE_UPDATE > TRAIN_STEPS )); }; then
    echo "PROFILE_UPDATE must be between 1 and TRAIN_STEPS." >&2
    exit 2
fi
for path in "$MODEL_DIR" "$DATA_DIR" "$SAVE_DIR" "$MEGATRON"; do
    [[ "$path" == /* ]] || { echo "Data, model, checkpoint and Megatron paths must be absolute." >&2; exit 2; }
done
if [[ "$DRY_RUN" == 0 ]]; then
    : "${RAY_JOBS_ADDRESS:?Set RAY_JOBS_ADDRESS to the Ray Jobs HTTP endpoint}"
    [[ -f "$MODEL_DIR/config.json" && -e "$DATA_DIR" && -d "$MEGATRON/megatron" ]] || {
        echo "Check MODEL_DIR, DATA_DIR and MEGATRON before submitting." >&2
        exit 2
    }
    if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
        exec bash "${RELAX}/scripts/entrypoint/ray-job.sh" "${BASH_SOURCE[0]}"
    fi
fi

now=$(date "+%Y%m%d-%H%M%S")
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
    "PYTHONPATH=${RELAX}:${MEGATRON}"
    "SAVE_DIR=${SAVE_DIR}"
    "CLEARML_CACHE_DIR=${SAVE_DIR}/clearml"
    "TENSORBOARD_DIR=${SAVE_DIR}/tensorboard"
)
for key in GLOO_SOCKET_IFNAME NCCL_SOCKET_IFNAME NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME; do
    if [[ -n "${!key:-}" ]]; then ENV_ARGS+=("${key}=${!key}"); fi
done
if [[ "$Q38_MTP" == 1 ]]; then
    # Two backward vocabulary tiles per TP shard (124,160 columns) for the two prediction heads.
    ENV_ARGS+=(LCE_BWD_VOCAB_SPLIT_SIZE=62208)
fi
if [[ "$PROFILE" == 1 ]]; then
    ENV_ARGS+=(RELAX_QWEN38_RECORD_FUNCTION_TAGS=1 RELAX_PROFILE_GZIP_LEVEL=1 RELAX_PROFILE_RANKS=0,8,16,24)
fi

# MFSDP v1 consumes per-expert BF16 weights in native MoK. A global MXFP8 recipe would
# also change expert storage requirements, so use the per-projection policy below.
if [[ "$EXPERT_BACKEND" == mok ]]; then
    ENV_ARGS+=(NVSHMEM_DISABLE_NCCL=1 NVTE_CUTEDSL_FUSED_GROUPED_MLP=0)
    EXPERT_ARGS=(
        --moe-token-dispatcher-type alltoall
        --moe-megakernel-backend mok
        --moe-megakernel-backend-config '{"fsdp_bf16":true,"shared_expert_mode":"native","fixed_num_local_tokens":65536,"fwd_num_comm_sms":48,"bwd_num_comm_sms":56,"minibatch_size":8192}'
    )
else
    ENV_ARGS+=(EP_DISABLE_GIN=1 DEEPEP_V2_MAX_TOKENS_PER_RANK=65536)
    EXPERT_ARGS=(
        --moe-token-dispatcher-type flex
        --moe-flex-dispatcher-backend deepepv2
        --moe-flex-dispatcher-num-sms 80
        --moe-shared-expert-overlap
        --create-all-gather-group
    )
fi

runtime_json=$(python - "${RECIPE_DIR}/environment.json" "${RUNTIME_ENV_JSON:-}" "${ENV_ARGS[@]}" <<'PY'
import json
import os
import sys
from pathlib import Path

settings, base, *overrides = sys.argv[1:]
runtime = json.loads(base or "{}")
env = runtime.setdefault("env_vars", {})
env.pop("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", None)
worker = json.loads(Path(settings).read_text())
worker.update(entry.split("=", 1) for entry in overrides)
worker["LD_LIBRARY_PATH"] = env.get("LD_LIBRARY_PATH", os.environ.get("LD_LIBRARY_PATH", ""))
env.update(worker)
worker["NCCL_CUMEM_ENABLE"] = "1"
print(json.dumps(runtime))
print(json.dumps(worker))
PY
)
RUNTIME_ENV_JSON=${runtime_json%%$'\n'*}
TRAIN_ENV_JSON=${runtime_json#*$'\n'}

PRECISION_ARGS=()
if [[ "$ROUTED_PRECISION" == hybrid ]]; then
    PRECISION_ARGS+=(--custom-config-path "${RECIPE_DIR}/mok-hybrid.yaml")
elif [[ "$PRECISION" == fp8 ]]; then
    PRECISION_ARGS+=(--custom-config-path "${RECIPE_DIR}/policy.yaml")
fi

PARALLEL_ARGS=(
    --tensor-model-parallel-size 2
    --pipeline-model-parallel-size 2
    --context-parallel-size 1
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --pipeline-model-parallel-layout "$layout"
    --sequence-parallel
    "${EXPERT_ARGS[@]}"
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
    --custom-megatron-init-path relax.backends.megatron.fused_linear_ce.enable_mfsdp_persistent_head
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
    --load "${SAVE_DIR}/${EXP_NAME}"
    --num-rollout "${TRAIN_STEPS}"
)
if [[ "$SAVE_INTERVAL" != 0 ]]; then
    CKPT_ARGS+=(
        --save "${SAVE_DIR}/${EXP_NAME}"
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
    "${MTP_ARGS[@]}"
    --sft-packing-strategy binpack
    --eval-interval 100
)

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
    --bf16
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
    # PyTorch schedules use zero-based steps. PROFILE_UPDATE is one-based.
    step=$((PROFILE_UPDATE - 1))
    METRICS_ARGS+=(
        --use-pytorch-profiler
        --profile-target train_overall
        --profile-step-start "$step"
        --profile-step-end "$step"
        --profile-ranks 0 8 16 24
        --profile-output-dir "${SAVE_DIR}/${EXP_NAME}/traces/${now}"
    )
fi

TRAIN_ARGS=(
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
    python - "${RUNTIME_ENV_JSON}" python -m relax.entrypoints.train "${TRAIN_ARGS[@]}" <<'PY'
import json
import sys

print(json.dumps({"runtime_env": json.loads(sys.argv[1]), "argv": sys.argv[2:]}, indent=2))
PY
    exit 0
fi

cd "${RELAX}"
mkdir -p "${SCRIPT_DIR}/log"
ray job submit \
    ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_JOBS_ADDRESS}" \
    --submission-id "${EXP_NAME}-${now}-$$" \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    -- python -m relax.entrypoints.train \
    "${TRAIN_ARGS[@]}" \
    2>&1 | tee "${SCRIPT_DIR}/log/${EXP_NAME}-${now}.log"
