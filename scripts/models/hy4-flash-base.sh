# Copyright (c) 2026 Relax Authors. All Rights Reserved.

MODEL_ARGS=(
    --num-layers 42
    --hidden-size 3072
    --ffn-hidden-size 13824
    --num-attention-heads 32
    --vocab-size 120832
    --position-embedding-type none
    --no-rope-fusion
    --normalization RMSNorm
    --norm-epsilon 1e-5
    --disable-bias-linear
    --swiglu
    --untie-embeddings-and-output-weights
    --num-experts 512
    --moe-layer-freq '[0]+[1]*41'
    --moe-ffn-hidden-size 1536
    --moe-router-topk 16
    --moe-router-score-function sigmoid
    --moe-router-dtype fp32
    --moe-router-load-balancing-type none
    --moe-aux-loss-coeff 0
)

# Consume options that also determine token budgets and recomputation policy.
hy4_training_args() {
    default_cp="$1"
    shift
    cp_size="$default_cp"
    image_budget=256
    hy4_granularity=full
    EXTRA_ARGS=()
    while (( $# )); do
        case "$1" in
            --context-parallel-size|--image-max-token-num|--recompute-granularity)
                set -- "$1=${2:?Missing option value}" "${@:3}"
                ;;
        esac
        case "$1" in
            --context-parallel-size=*) cp_size="${1#*=}" ;;
            --image-max-token-num=*) image_budget="${1#*=}" ;;
            --recompute-granularity=*) hy4_granularity="${1#*=}" ;;
            *) EXTRA_ARGS+=("$1") ;;
        esac
        shift
    done
    [[ "$image_budget" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid image token budget" >&2; return 2; }
    PERF_ARGS=(
        --megatron-to-hf-mode bridge
        --tensor-model-parallel-size 1
        --pipeline-model-parallel-size 2
        --context-parallel-size "$cp_size"
        --expert-model-parallel-size 8
        --expert-tensor-parallel-size 1
        --use-distributed-optimizer
        --accumulate-allreduce-grads-in-fp32
        --attention-softmax-in-fp32
        --attention-dropout 0
        --hidden-dropout 0
        --use-dynamic-batch-size
        --calculate-per-token-loss
        --balance-data
        --colocate
        --recompute-granularity "$hy4_granularity"
    )
    case "$hy4_granularity" in
        full) PERF_ARGS+=(--recompute-method uniform --recompute-num-layers 1) ;;
        selective) PERF_ARGS+=(--recompute-modules core_attn) ;;
        *) echo "Expected full or selective recomputation" >&2; return 2 ;;
    esac
}
