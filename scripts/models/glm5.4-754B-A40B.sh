# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# GLM-5.4 BF16. The 28 recurrent layers share weights across both passes.
MODEL_ARGS=(
    --moe-layer-freq '[0]*3+[1]*75'
    --num-experts 256
    --moe-shared-expert-intermediate-size 2048
    --moe-router-topk 8
    --moe-grouped-gemm
    --moe-permute-fusion
    --moe-ffn-hidden-size 2048
    --moe-router-score-function sigmoid
    --moe-router-pre-softmax
    --moe-router-enable-expert-bias
    --moe-router-bias-update-rate 0
    --moe-router-load-balancing-type none
    --moe-router-topk-scaling-factor 2.5
    --moe-aux-loss-coeff 0
    --moe-router-dtype fp32
    --make-vocab-size-divisible-by 16
    --num-layers 78
    --hidden-size 6144
    --ffn-hidden-size 12288
    --num-attention-heads 64
    --disable-bias-linear
    --swiglu
    --untie-embeddings-and-output-weights
    --position-embedding-type rope
    --no-rope-fusion
    --norm-epsilon 1e-5
    --normalization RMSNorm
    --qk-layernorm
    --multi-latent-attention
    --q-lora-rank 2048
    --kv-lora-rank 512
    --qk-head-dim 192
    --v-head-dim 256
    --kv-channels 192
    --qk-pos-emb-head-dim 64
    --vocab-size 154880
    --rotary-base 8000000
    --enable-experimental

    --dsa-indexer-loss-coeff 0.001
    --dsa-indexer-use-sparse-loss
    --dsa-kernel-backend tilelang
)
