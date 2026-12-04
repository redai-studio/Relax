# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# Qwen4-35B-A3B decoder. The VL Bridge reads GDN, QSA, PLE and vision shapes from HF.
MODEL_ARGS=(
    --num-layers 40
    --hidden-size 2048
    --ffn-hidden-size 512
    --num-attention-heads 16
    --group-query-attention
    --num-query-groups 2
    --kv-channels 256
    --normalization RMSNorm
    --norm-epsilon 1e-6
    --apply-layernorm-1p
    --position-embedding-type rope
    --rotary-percent 0.25
    --rotary-base 10000000
    --disable-bias-linear
    --qk-layernorm
    --swiglu
    --untie-embeddings-and-output-weights
    --vocab-size 248320
    --num-experts 256
    --moe-ffn-hidden-size 512
    --moe-router-topk 8
    --moe-router-load-balancing-type global_aux_loss
    --moe-aux-loss-coeff 0.001
    --moe-router-dtype fp32
    --moe-permute-fusion
    --moe-shared-expert-intermediate-size 512
)
