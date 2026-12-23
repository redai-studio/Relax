# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# meta-models/Muse-Glimmer-1.5-30B (29.6B dense multimodal: 27.8B 52L decoder + 1.8B 50L ViT-G/14).
# Bridge owns Muse-specific hybrid 3:1 SWA(2048)/Global(NoPE), gated attention,
# parameter-free QK-Norm, zero-centered RMSNorm, post-norm eps, output_multiplier,
# logit softcapping, and vision 1.5 config (use_ij_pos_encoding, video_compression_ratio).
# Note: num-query-groups is 2, so keep TP <= 2 (e.g. TP=2 with PP=2/4 or CP=2/4).

MODEL_ARGS=(
    --num-layers 52
    --hidden-size 6656
    --ffn-hidden-size 19968
    --num-attention-heads 32
    --group-query-attention
    --num-query-groups 2
    --kv-channels 128
    --vocab-size 202048

    --normalization RMSNorm
    --norm-epsilon 1e-5
    --position-embedding-type rope
    --rotary-base 500000
    --disable-bias-linear
    --qk-layernorm
    --swiglu
    --untie-embeddings-and-output-weights

    --no-rope-fusion
)
