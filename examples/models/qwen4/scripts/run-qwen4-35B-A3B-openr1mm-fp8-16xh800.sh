#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Run on the head of an existing 2 x 8 Hopper cluster with a shared checkout.
# MODEL_DIR and PROMPT_SET must point to the BF16 HF checkpoint and OpenR1MM parquet.
set -euo pipefail

: "${MODEL_DIR:?Set MODEL_DIR to the Qwen4-35B-A3B checkpoint}"
: "${PROMPT_SET:?Set PROMPT_SET to the OpenR1MM parquet}"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
source "$ROOT/scripts/models/qwen4-35B-A3B.sh"
export PYTHONPATH="$ROOT${MEGATRON:+:$MEGATRON}${PYTHONPATH:+:$PYTHONPATH}"
export RAY_ADDRESS="${RAY_ADDRESS:-auto}"

# TE reads the scale policy at import time, including in the Ray workers.
export NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1 NVTE_USE_CUTLASS_GROUPED_GEMM=1
export NVTE_FLASH_ATTN_V2=1 NVTE_FLASH_ATTN_V3=0 NVTE_FLASH_ATTN_V4=0
export QWEN38_PLE_CPU_OFFLOAD=1 RELAX_QWEN38_PLE_STREAMED=0 RELAX_QWEN38_FP32_ROUTER=1
export RELAX_QWEN38_QSA_SPARSE_BLOCKMASK=1 RELAX_QWEN38_QSA_LOCAL_QUERY=1
export RELAX_QWEN38_QSA_RECOMPUTE_REPLAY=1 RELAX_QWEN38_QSA_FUSED_SELECTOR=1
export RELAX_QWEN38_QSA_FUSED_ATTENTION=triton_v2 RELAX_QWEN38_QSA_SELECTOR_BACKEND=torch
export RELAX_QWEN38_QSA_CP=0 MCORE_QSA_SPARSE_BACKEND=flex INDEXER_ROPE_NEOX_STYLE=0
export RELAX_QWEN38_FLA_CONV_CACHE_REUSE=1 RELAX_QWEN38_HC_FUSED_COMBINE=1 RELAX_QWEN38_PLE_FUSED_CONV=1
for name in "${!NVTE_@}" "${!RELAX_QWEN38_@}" QWEN38_PLE_CPU_OFFLOAD MCORE_QSA_SPARSE_BACKEND INDEXER_ROPE_NEOX_STYLE; do
    RELAX_PROPAGATE_ENV_VARS="${RELAX_PROPAGATE_ENV_VARS:+$RELAX_PROPAGATE_ENV_VARS,}$name"
done
export RELAX_PROPAGATE_ENV_VARS

REFIT_ARGS=()
if [[ ${VERIFY_REFIT:-1} == 1 ]]; then
    REFIT_ARGS=(--sglang-external-model-package relax.backends.sglang.qwen4.verify_refit)
fi
override='{"quantization_config":{
    "quant_method":"fp8","fmt":"e4m3","activation_scheme":"dynamic",
    "weight_block_size":[128,128],"routed_experts_only":true,
    "modules_to_not_convert":[
        "visual","vision_model","lm_head","embed_tokens","self_attn","linear_attn","indexer","ple",
        "mlp.gate","mlp.shared_expert","mlp.shared_expert_gate",
        "attn_hyper_connection","mlp_hyper_connection","hyper_connection_mixer","mtp"
    ]
}}'

RESOURCE_ARGS=(
    --resource '{"actor":[1,16],"rollout":[1,16]}'
    --colocate
    --max-staleness 0
    --actor-num-nodes 2
    --actor-num-gpus-per-node 8
    --num-gpus-per-node 8
    --num-data-storage-units 2
    --rollout-num-gpus 16
)

CKPT_ARGS=(
    --hf-checkpoint "$MODEL_DIR"
    --load "$MODEL_DIR"
    --trust-remote-code
    --megatron-to-hf-mode bridge
    # One IPC bucket holds 4 x (1024 MiB of FP8 weights + 0.25 MiB of FP32 scales).
    --update-weight-buffer-size "$((4097 * 1024 * 1024))"
    --selective-offload
    --keep-train-process-groups

    --freeze-vision-model
    --freeze-vision-projection
    --mtp-num-layers 0
    --freeze-params-name-list 'self_attention\.indexer\.' '(^|\.)per_layer_embedding\.'
)

DATA_ARGS=(
    --prompt-data "$PROMPT_SET"
    --input-key prompt
    --label-key label
    --rm-type openr1mm
    --multimodal-keys '{"image":"image"}'
    --system-prompt 'Solve the problem using the image. Put the final answer in <answer>...</answer>.'
    --apply-chat-template
    --apply-chat-template-kwargs '{"enable_thinking":true}'
)

ROLLOUT_ARGS=(
    --rollout-shuffle
    --seed 1234
    --rollout-seed 1234
    --skip-eval-before-train
    --num-rollout "${NUM_ROLLOUT:-2}"
    --num-steps-per-rollout 1
    --rollout-batch-size 128
    --n-samples-per-prompt 8
    --global-batch-size 1024
    --balance-data
    --rollout-max-context-len 32768
    --rollout-max-prompt-len 10240
    --rollout-max-response-len 22528
    --rollout-temperature 0.8
    --rollout-top-p 1.0
    --rollout-top-k -1
    --use-rollout-routing-replay
)

PERF_ARGS=(
    --tensor-model-parallel-size 2
    --sequence-parallel
    --pipeline-model-parallel-size 2
    --context-parallel-size 4
    --qkv-format thd
    --linear-cp-mode headwise
    --qsa-indexer-loss-coeff 0
    --no-rope-fusion
    --seq-length 32768
    --max-position-embeddings 32768

    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --moe-token-dispatcher-type flex
    --moe-flex-dispatcher-backend deepep
    --moe-grouped-gemm
    --moe-router-load-balancing-type none
    --moe-aux-loss-coeff 0
    --moe-shared-expert-overlap
    --overlap-grad-reduce
    --overlap-param-gather

    --use-dynamic-batch-size
    --max-tokens-per-gpu 12288
    --log-probs-max-tokens-per-gpu 12288
    --log-probs-chunk-size 1024
    --micro-batch-size 1
    --recompute-loss-function
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
)

PRECISION_ARGS=(
    --bf16
    --attention-backend flash
    --attention-dropout 0
    --hidden-dropout 0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32

    --fp8-format e4m3
    --fp8-recipe blockwise
    --disable-parameter-transpose-cache
)

GRPO_ARGS=(
    --advantage-estimator grpo
    --eps-clip 0.2
    --eps-clip-high 0.28
    --entropy-coef 0
    --kl-coef 0
    --kl-loss-coef 0
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-6
    --lr-decay-style constant
    --lr-warmup-iters 0
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --adam-eps 1e-8
    --clip-grad 1
    --use-precision-aware-optimizer

    --optimizer-cpu-offload
    --no-pin-cpu-params
    --overlap-cpu-optimizer-d2h-h2d
    --main-params-dtype fp32
)

SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 2
    --sglang-ep-size 2
    --sglang-load-format dummy
    --sglang-ple-offload-embedding
    --qwen-ple-skip-frozen-sync
    --sglang-qwen4-preload-ple
    "${REFIT_ARGS[@]}"

    --sglang-quantization fp8
    --sglang-json-model-override-args "$override"
    --sglang-moe-runner-backend triton
    --sglang-moe-a2a-backend none
    --sglang-disable-shared-experts-fusion
    --sglang-kv-cache-dtype bfloat16
    --sglang-context-length 32768
    --sglang-router-policy round_robin

    --sglang-cuda-graph-backend-decode full
    --sglang-cuda-graph-max-bs-decode 64
    --sglang-cuda-graph-backend-prefill disabled
    --sglang-max-running-requests 64
    --sglang-max-mamba-cache-size 320
    --sglang-mem-fraction-static 0.55
    --sglang-chunked-prefill-size 8192
    --sglang-log-level-http warning
)

TRAIN_ARGS=(
    "${RESOURCE_ARGS[@]}"
    "${MODEL_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${DATA_ARGS[@]}"
    "${ROLLOUT_ARGS[@]}"
    "${PERF_ARGS[@]}"
    "${PRECISION_ARGS[@]}"
    "${GRPO_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    "${SGLANG_ARGS[@]}"
    "$@"
)

if [[ ${DRY_RUN:-0} == 1 ]]; then
    printf '%q ' python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
    printf '\n'
    exit 0
fi
cd "$ROOT"
exec python3 -m relax.entrypoints.train "${TRAIN_ARGS[@]}"
