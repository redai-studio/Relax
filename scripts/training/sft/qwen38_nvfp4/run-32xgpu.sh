#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# 32 SM103 GPUs, 128K, MoK NVFP4, native BF16 shared experts and BF16 DoSA.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RELAX="$(cd "${HERE}/../../../.." && pwd)"
: "${MEGATRON:?Set MEGATRON to the Blackwell build of the Megatron root}"
: "${QWEN38_ADAPTER_DIR:?Set QWEN38_ADAPTER_DIR to the adapter build directory}"
: "${QWEN38_CUBLAS_LIB_DIR:?Set the cuBLAS 13.4.3.11 directory}"
: "${MODEL_DIR:?Set the initial HF checkpoint}"
: "${DATA_DIR:?Set the prepared SFT dataset}"
: "${SAVE_DIR:?Set a shared output root}"
export RELAX_SKIP_CLUSTER_CLEANUP=1
export RAY_NO_WAIT="${RAY_NO_WAIT-}"
export EXP_NAME="${EXP_NAME:-q38-128k-mok-nvfp4-shared-bf16}"
PROJECT_NAME="${PROJECT_NAME:-Relax/sft/qwen38-nvfp4-128k-opt}"
TRAIN_STEPS="${TRAIN_STEPS:-30}"
PROFILE="${PROFILE:-1}"
PROFILE_UPDATE="${PROFILE_UPDATE:-4}"
CLEARML="${CLEARML:-1}"
Q38_MTP="${Q38_MTP:-0}"
first="${Q38_PP0_LAYERS:-24}"
if [[ ! "$first" =~ ^(24|25|26|27)$ ]]; then
    echo "Q38_PP0_LAYERS must be 24, 25, 26 or 27" >&2
    exit 2
fi
layout="Et*${first}|t*$((48 - first))"
case "$Q38_MTP" in
    0) layout+='L' ;;
    1) layout+='mL' ;;
    *) echo "Q38_MTP must be 0 or 1" >&2; exit 2 ;;
esac
if [[ ! "${EXP_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ || ! "${TRAIN_STEPS}" =~ ^[1-9][0-9]*$ ||
      ! "${PROFILE}" =~ ^[01]$ || ! "${CLEARML}" =~ ^[01]$ ]]; then
    echo "Check EXP_NAME, TRAIN_STEPS, PROFILE and CLEARML" >&2
    exit 2
fi
if [[ "$PROFILE" == 1 ]]; then
    if [[ ! "$PROFILE_UPDATE" =~ ^[1-9][0-9]*$ ]] || (( PROFILE_UPDATE > TRAIN_STEPS )); then
        echo "PROFILE_UPDATE must be between 1 and TRAIN_STEPS" >&2
        exit 2
    fi
    # PyTorch starts its schedule at zero, before the first optimizer update.
    profile_step=$((PROFILE_UPDATE - 1))
fi
if (( $# > 1 )) || [[ -n "${1:-}" && "${1:-}" != --check ]]; then
    echo "Usage $0 [--check]" >&2
    exit 2
fi
mode="${1:-submit}"
if [[ "$mode" == submit ]]; then
    : "${RAY_JOBS_ADDRESS:?Set the verified Ray Jobs HTTP endpoint}"
    export RAY_API_SERVER_ADDRESS="${RAY_JOBS_ADDRESS}"
    if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
        source "${RELAX}/scripts/entrypoint/ray-job.sh"
    fi
fi
now="$(date +%Y%m%d-%H%M%S)"
export QWEN38_RUN_DIR="${SAVE_DIR}/${EXP_NAME}/${now}"
source "${RELAX}/scripts/models/qwen38-flash-next.sh"
# Use the published geometry, with the measured zero auxiliary loss.
for index in "${!MODEL_ARGS[@]}"; do
    if [[ "${MODEL_ARGS[index]}" == --moe-aux-loss-coeff ]]; then
        MODEL_ARGS[index+1]=0
    fi
done
RUNTIME_ENV_JSON="$(python -B "${HERE}/environment.py")"
TRAIN_ENV_JSON="$(python -c 'import json,sys; sys.stdout.write(json.dumps(json.load(sys.stdin)["env_vars"]))' <<< "$RUNTIME_ENV_JSON")"
TRAIN_ARGS=(
    --resource '{"sft":[1,0],"actor":[1,32]}'
    --actor-num-nodes 4
    --actor-num-gpus-per-node 8
    --sft-max-in-flight-steps 4
    --num-data-storage-units 2
    --hf-checkpoint "${MODEL_DIR}"
    --ref-load "${MODEL_DIR}"
    --megatron-to-hf-mode bridge
    --num-rollout "${TRAIN_STEPS}"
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
    --eval-interval 100
    --tensor-model-parallel-size 2
    --pipeline-model-parallel-size 2
    --context-parallel-size 1
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --pipeline-model-parallel-layout "$layout"
    --sequence-parallel
    --moe-token-dispatcher-type alltoall
    --moe-grouped-gemm
    --colocate
    --no-rope-fusion
    --sft-chunked-logits
    --sft-logits-chunk-size 8192
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --no-offload-train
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
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${EXP_NAME}-${now}"
    --use-megatron-fsdp
    --data-parallel-sharding-strategy optim_grads_params
    --ckpt-format fsdp_dtensor
    --megatron-fsdp-main-grads-dtype fp32
    --megatron-fsdp-grad-comm-dtype bf16
    --no-gradient-accumulation-fusion
    --sft-packing-strategy binpack
    --moe-router-fusion
    --max-global-restart 0
    --fp4-format e2m1
    --fp4-recipe nvfp4
    --moe-megakernel-backend mok
    --moe-megakernel-backend-config '{"fsdp_nvfp4_compute":true,"shared_expert_mode":"native","fixed_num_local_tokens":65536,"fwd_num_comm_sms":48,"bwd_num_comm_sms":56}'
    --custom-megatron-init-path relax.models.qwen3_8.mok.precision.initialize
    --custom-megatron-before-train-step-hook-path relax.models.qwen3_8.mok.training.before_step
    --custom-megatron-before-log-prob-hook-path relax.backends.megatron.mok_nvfp4.fsdp.bootstrap.before_eval
    --no-save-optim
    --no-save-rng
    --max-actor-ckpt-to-keep 1
    --load "${QWEN38_RUN_DIR}/checkpoint"
)
case "${QWEN38_SFT_MODALITY:-text}" in
    text) ;;
    multimodal)
        TRAIN_ARGS+=(
            --multimodal-keys '{"image":"images"}'
            --image-max-token-num 128
        )
        ;;
    *) echo "Expected QWEN38_SFT_MODALITY=text or multimodal." >&2; exit 2 ;;
esac
if [[ "$Q38_MTP" == 1 ]]; then
    TRAIN_ARGS+=(--enable-mtp-training)
fi
if [[ "$CLEARML" == 1 ]]; then
    TRAIN_ARGS+=(--use-clearml)
fi
if [[ "$PROFILE" == 1 ]]; then
    TRAIN_ARGS+=(
        --use-pytorch-profiler
        --profile-target train_overall
        --profile-step-start "${profile_step}"
        --profile-step-end "${profile_step}"
        --profile-ranks 0 8 16 24
        --profile-output-dir "${QWEN38_RUN_DIR}/traces"
    )
fi
if [[ "$mode" == --check ]]; then
    printf 'Validated shared inputs and runtime. No Ray job submitted.\n'
    printf '%q ' python "${RELAX}/relax/entrypoints/train.py" "${MODEL_ARGS[@]}" "${TRAIN_ARGS[@]}"
    printf '\n'
    exit 0
fi

mkdir -p "$(dirname "${QWEN38_RUN_DIR}")"
mkdir "${QWEN38_RUN_DIR}"
printf '%s\n' "${RUNTIME_ENV_JSON}" > "${QWEN38_RUN_DIR}/runtime-env.json"
cd "${RELAX}"
ray job submit \
    --address "${RAY_JOBS_ADDRESS}" \
    --submission-id "${EXP_NAME}-${now}" \
    ${RAY_NO_WAIT:+--no-wait} \
    --runtime-env-json "${RUNTIME_ENV_JSON}" \
    -- python "${RELAX}/relax/entrypoints/train.py" \
    "${MODEL_ARGS[@]}" "${TRAIN_ARGS[@]}" \
    2>&1 | tee "${QWEN38_RUN_DIR}/driver.log"
