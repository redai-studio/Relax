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
