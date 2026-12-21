#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# GLM-5.3 Flash BF16 full language-model SFT with frozen vision and the HF chat template.
# Samples exceeding the 32K packed-token budget are skipped.
# Run from a shared Relax checkout on an existing 8 x 8 GPU Ray cluster with
# the matching Megatron patch and DeepEP. Submit from the same CUDA 13 image
# as the workers. Its Linux Ray CLI uses shlex.join to quote the pipeline '|'
# separators. Ray 2.55.1 uses Windows quoting and breaks this argument.
# Set ULTRAEP=1 with the UltraEP extension installed to balance experts within each NVLink domain.
# Reuse EXP_NAME to resume from a native checkpoint. Use a new name for a new run.
#   MODEL_DIR=/shared/hf DATA_DIR=/shared/data SAVE_DIR=/shared/output \
#     RAY_JOBS_ADDRESS=http://ray-head:8265 \
#     bash scripts/training/sft/run-glm5.3-flash-320B-A18B-full-64xgpu.sh

set -eo pipefail
export RAY_NO_WAIT="${RAY_NO_WAIT-}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${MODEL_DIR:?Set MODEL_DIR to the HF checkpoint directory or its parent when using MODEL_NAME}"
: "${DATA_DIR:?Set DATA_DIR to the dataset root containing messages, tools and images}"
: "${SAVE_DIR:?Set SAVE_DIR to a persistent checkpoint root}"
: "${RAY_JOBS_ADDRESS:?Set RAY_JOBS_ADDRESS to the Ray Jobs HTTP URL}"
HF_CHECKPOINT="${MODEL_DIR}${MODEL_NAME:+/${MODEL_NAME}}"
TRAIN_FILE="${TRAIN_FILE:-train.jsonl}"
PROJECT_NAME="${PROJECT_NAME:-Relax/sft/glm5.3-flash}"
now=$(date "+%Y%m%d-%H%M%S")

if [[ ! -f "${DATA_DIR}/${TRAIN_FILE}" ]]; then
    echo "Missing training data: ${DATA_DIR}/${TRAIN_FILE}" >&2
    exit 1
fi
if [[ -z "${RELAX_ENTRYPOINT_MODE:-}" ]]; then
    export RELAX_SKIP_CLUSTER_CLEANUP="${RELAX_SKIP_CLUSTER_CLEANUP:-1}"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
    export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
    exec bash "${SCRIPT_DIR}/../../entrypoint/ray-job.sh" "${BASH_SOURCE[0]}" "$@"
fi

source "${SCRIPT_DIR}/../../models/glm5.3-flash-320B-A18B.sh"
run_name=glm5.3-flash-320B-A18B-full-64xgpu-32k
if [[ "${ULTRAEP:-0}" == 1 ]]; then
    # UltraEP replays the original placement with non-interleaved PP and one attention/FFN pair per checkpoint.
    run_name+=-ultraep
    # Keep GPU memory available for expert replicas and the smaller recomputation groups.
    offload_fraction=1.0
    pattern="K-K-K-DEKEKEKEDEKEKEKEDE|KEKEKEDEKEKEKEDEKEKEKE|DEKEKEKEDEKEKEKEDEKEKE|KEDEKEKEKEDEKEKEKEDEKE"
    MOE_ARGS=(--moe-enable-ultraep --moe-num-redundant-experts-per-rank 2 --recompute-num-layers 2)
    RELAX_GLM53_COMBINE_REUSE="${RELAX_GLM53_COMBINE_REUSE:-0}"
    RELAX_GLM53_PIPELINE_ADAM="${RELAX_GLM53_PIPELINE_ADAM:-0}"
else
    offload_fraction=0.66
    # Two virtual chunks per pipeline rank. Each pair is attention followed by FFN.
    pattern="K-K-K-DEKEKE|KEDEKEKE|KEDEKEKEKEDE|KEKEKEDEKEKEKE|DEKEKEKEDEKE|KEKEDEKEKEKEDE|KEKEKEDEKE|KEKEDEKE"
    MOE_ARGS=(--overlap-dispatch-backward-with-experts-wgrad --recompute-num-layers 4)
fi
EXP_NAME="${EXP_NAME:-${run_name}}"
if [[ "${flash_hybrid_pattern}" != "${pattern//|/}" || "${flash_experts}" != 288 ]]; then
    echo "Expected the 45-layer GLM-5.3 Flash layout with 288 routed experts" >&2
    exit 1
fi

# Opt in on training actors only. Set individual flags to 0 to use the native path.
# At TP4, cuDNN backward needs the 64-head DSA split. Without cuDNN, attention reuse covers only KDA.
# P2P_SHAPES accepts plan, check (compare with native exchange), or an empty value to disable.
TRAIN_ENV_VARS=$(cat <<EOF
{
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "CUDA_MODULE_LOADING": "EAGER",
    "TORCHINDUCTOR_COMPILE_THREADS": "1",
    "RELAX_QWEN38_FLA_CONV_CACHE_REUSE": "1",
    "RELAX_GLM53_DSA_SELECTION_REUSE": "${RELAX_GLM53_DSA_SELECTION_REUSE:-1}",
    "RELAX_GLM53_DSA_TP_SPLIT": "${RELAX_GLM53_DSA_TP_SPLIT:-1}",
    "RELAX_GLM53_DSA_CUDNN_BWD": "${RELAX_GLM53_DSA_CUDNN_BWD:-1}",
    "RELAX_GLM53_KDA_OVERLAP": "${RELAX_GLM53_KDA_OVERLAP:-1}",
    "RELAX_GLM53_ATTENTION_REUSE": "${RELAX_GLM53_ATTENTION_REUSE:-1}",
    "RELAX_GLM53_MHC_POST": "${RELAX_GLM53_MHC_POST:-1}",
    "RELAX_GLM53_MHC_PROJECTION": "${RELAX_GLM53_MHC_PROJECTION:-1}",
    "RELAX_GLM53_SHARED_WEIGHT_GATHER": "${RELAX_GLM53_SHARED_WEIGHT_GATHER:-1}",
    "RELAX_GLM53_COMBINE_REUSE": "${RELAX_GLM53_COMBINE_REUSE:-1}",
    "RELAX_GLM53_SKIP_REPLAY_FC2": "${RELAX_GLM53_SKIP_REPLAY_FC2:-${RELAX_GLM53_COMBINE_REUSE:-1}}",
    "RELAX_GLM53_P2P_SHAPES": "${RELAX_GLM53_P2P_SHAPES-plan}",
    "RELAX_GLM53_RETAIN_PP_OUTPUTS": "${RELAX_GLM53_RETAIN_PP_OUTPUTS:-1}",
    "RELAX_GLM53_PIPELINE_ADAM": "${RELAX_GLM53_PIPELINE_ADAM:-1}"
}
EOF
)

CKPT_ARGS=(
    --hf-checkpoint "${HF_CHECKPOINT}"
    --megatron-to-hf-mode bridge
    --ckpt-format torch_dist
    --load "${SAVE_DIR}/${EXP_NAME}/native"
    --save "${SAVE_DIR}/${EXP_NAME}/native"
    --save-interval "${SAVE_INTERVAL:-100}"
    --max-actor-ckpt-to-keep 2
    --save-hf "${SAVE_DIR}/${EXP_NAME}/hf"
    --save-hf-dtype bf16
)

SFT_ARGS=(
    --loss-type sft
    --num-rollout "${NUM_ROLLOUT:-100}"
    --freeze-vision-model
    --freeze-vision-projection
    --vision-dp-when-tp
    --prompt-data "${DATA_DIR}/${TRAIN_FILE}"
    --input-key messages
    --tool-key tools
    --apply-chat-template-kwargs '{"reasoning_effort":"high"}'
    --multimodal-keys '{"image":"images"}'
    --image-max-token-num 1024
    --sft-oversize-strategy skip
    --rollout-batch-size 128
    --global-batch-size 128
    --seq-length 32768
    --use-dynamic-batch-size
    --max-tokens-per-gpu 32768
    --qkv-format thd
    --data-pad-size-multiplier 128
    --balance-data
    --sft-max-in-flight-steps 2
    --sft-prefetch-num-workers 16
    --sft-prefetch-buffer-size 256
    --sft-tq-timeout-minutes 120
    --sft-chunked-logits
    --sft-logits-chunk-size 1024
    --calculate-per-token-loss
    --seed 42
)

PERF_ARGS=(
    --train-env-vars "${TRAIN_ENV_VARS}"
    --distributed-timeout-minutes 120
    --bf16
    --tensor-model-parallel-size 4
    --sequence-parallel
    --pipeline-model-parallel-size 4
    --hybrid-layer-pattern "${pattern}"
    --context-parallel-size 1
    --cp-comm-type allgather
    --linear-cp-mode headwise
    --expert-model-parallel-size 16
    --expert-tensor-parallel-size 1
    --moe-router-fusion
    --moe-token-dispatcher-type flex
    --moe-flex-dispatcher-backend deepep
    "${MOE_ARGS[@]}"
    --moe-flex-dispatcher-num-sms 24
    --moe-shared-expert-overlap
    --recompute-granularity full
    --recompute-method uniform
    --disable-weights-backuper
    --no-offload-train
    --attention-backend flash
    --attention-softmax-in-fp32
    --dsa-kernel-backend tilelang
    --attention-dropout 0
    --hidden-dropout 0
    --manual-gc
    --manual-gc-interval 10
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-5
    --min-lr 0
    --lr-decay-style constant
    --lr-warmup-iters 0
    --weight-decay 0.01
    --adam-beta1 0.9
    --adam-beta2 0.999
    --adam-eps 1e-8
    --clip-grad 1.0
    --chunked-optimizer-state-offload
    --optimizer-state-offload-fraction "${offload_fraction}"
    --optimizer-state-offload-chunk-size-mb 192
    --use-precision-aware-optimizer
    --main-grads-dtype fp32
    --accumulate-allreduce-grads-in-fp32
)

METRICS_ARGS=(
    --use-clearml
    --use-tensorboard
    --use-metrics-service
    --tb-project-name "${PROJECT_NAME}"
    --tb-experiment-name "${EXP_NAME}-${now}"
)

mkdir -p "${SCRIPT_DIR}/log"
ray job submit ${RAY_NO_WAIT:+--no-wait} \
    --address="${RAY_JOBS_ADDRESS}" \
    ${WORKING_DIR:+--working-dir "${WORKING_DIR}"} \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 -m relax.entrypoints.train \
    --resource '{"actor":[1,64],"sft":[1,0]}' \
    --num-gpus-per-node 8 \
    --num-data-storage-units 1 \
    "${MODEL_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${SFT_ARGS[@]}" \
    "${PERF_ARGS[@]}" \
    "${OPTIMIZER_ARGS[@]}" \
    "${METRICS_ARGS[@]}" 2>&1 | tee "${SCRIPT_DIR}/log/${EXP_NAME}-${now}.log"
