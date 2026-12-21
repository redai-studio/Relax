#!/bin/bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# GLM-5.3 Flash BF16 full language-model SFT, frozen vision, OpenSearch-VL 32K.
# Run from a shared Relax checkout on an existing 8 x 8 GPU Ray cluster with
# the matching Megatron patch and DeepEP. Submit from the same CUDA 13 image
# as the workers. Its Linux Ray CLI uses shlex.join to quote the pipeline '|'
# separators. Ray 2.55.1 uses Windows quoting and breaks this argument.
# Use a fresh EXP_NAME for each run.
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
PROJECT_NAME="${PROJECT_NAME:-Relax/sft/opensearch-vl}"
EXP_NAME="${EXP_NAME:-glm5.3-flash-320B-A18B-full-64xgpu-32k}"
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
# Two virtual chunks per pipeline rank. Each pair is attention followed by FFN.
pattern="K-K-K-DEKEKE|KEDEKEKE|KEDEKEKEKEDE|KEKEKEDEKEKEKE|DEKEKEKEDEKE|KEKEDEKEKEKEDE|KEKEKEDEKE|KEKEDEKE"
if [[ "${flash_hybrid_pattern}" != "${pattern//|/}" || "${flash_experts}" != 288 ]]; then
    echo "Expected the 45-layer GLM-5.3 Flash layout with 288 routed experts" >&2
    exit 1
fi

# The measured dataset uses JSON tool calls and preserves assistant reasoning.
ASSETS="${SCRIPT_DIR}/glm5.3-flash-32k"
CHAT_KWARGS=$(jq -cn --rawfile template "${ASSETS}/chat_template.jinja" '{
    chat_template: $template, reasoning_effort: "high", clear_thinking: false, enable_thinking: true
}')

# The EP16 placement maps each physical expert slot to a logical ID per MoE layer.
# Pass the preset only to this job's training actors.
TRAIN_ENV_VARS=$(jq -cn --arg layout "${ASSETS}/expert_layout_ep16.json" '{
    PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True",
    CUDA_MODULE_LOADING: "EAGER",
    TORCHINDUCTOR_COMPILE_THREADS: "1",
    RELAX_PROFILE_GZIP_LEVEL: "1",
    RELAX_LOGPROB_CE_IMPL: "te",
    RELAX_SFT_SELECTIVE_LOGITS: "0",
    RELAX_SFT_FUSED_LINEAR_CE: "0",
    RELAX_QWEN38_FLA_CONV_CACHE_REUSE: "1",
    RELAX_GLM53_DSA_SELECTION_REUSE: "1",
    RELAX_GLM53_DSA_TP_SPLIT: "1",
    RELAX_GLM53_DSA_CUDNN_BWD: "1",
    RELAX_GLM53_DSA_HEAD_EXCHANGE: "1",
    RELAX_GLM53_ATTENTION_REUSE: "1",
    RELAX_GLM53_MHC_POST: "1",
    RELAX_GLM53_MHC_PROJECTION: "1",
    RELAX_GLM53_KDA_GATHER: "1",
    RELAX_GLM53_KDA_OVERLAP: "1",
    RELAX_GLM53_SHARED_WEIGHT_GATHER: "1",
    RELAX_GLM53_EXPERT_LAYOUT: $layout,
    RELAX_GLM53_COMBINE_REUSE: "1",
    RELAX_GLM53_SKIP_REPLAY_FC2: "1",
    RELAX_GLM53_P2P_SHAPES: "plan",
    RELAX_GLM53_RETAIN_PP_OUTPUTS: "1",
    RELAX_GLM53_PIPELINE_ADAM: "1"
}')

# Static expert placement supports HF initialization and synchronous weight
# exports only. To start from exported weights, point MODEL_DIR at the HF export.
CKPT_ARGS=(
    --hf-checkpoint "${HF_CHECKPOINT}"
    --megatron-to-hf-mode bridge
    --ckpt-format torch_dist
    --save "${SAVE_DIR}/${EXP_NAME}/native"
    --save-interval "${SAVE_INTERVAL:-100}"
    --max-actor-ckpt-to-keep 2
    --no-save-optim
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
    --apply-chat-template-kwargs "${CHAT_KWARGS}"
    --sft-ignore-empty-think
    --multimodal-keys '{"image":"images"}'
    --image-max-token-num 1024
    --sft-invalid-multimodal-strategy skip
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
    --overlap-dispatch-backward-with-experts-wgrad
    --moe-flex-dispatcher-num-sms 24
    --moe-shared-expert-overlap
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 4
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
    --optimizer-state-offload-fraction 0.66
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
