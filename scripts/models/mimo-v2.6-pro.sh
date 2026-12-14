# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# Both Pro SFT recipes use the dimensions of the BF16 checkpoint.
read -r layers hidden ffn q_heads kv_heads qk v rotary rope epsilon vocab experts moe_ffn topk moe_freq < <(
    "${PYTHON:-python3}" - "$HF_CHECKPOINT/config.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    c = json.load(stream)
keys = (
    "num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads",
    "head_dim", "v_head_dim", "partial_rotary_factor", "rope_theta", "layernorm_epsilon", "vocab_size",
    "n_routed_experts", "moe_intermediate_size", "num_experts_per_tok",
)
print(*(c[k] for k in keys), json.dumps(c["moe_layer_freq"], separators=(",", ":")))
PY
)

MODEL_ARGS=(
    --num-layers "$layers"
    --hidden-size "$hidden"
    --ffn-hidden-size "$ffn"
    --num-attention-heads "$q_heads"
    --group-query-attention
    --num-query-groups "$kv_heads"
    --kv-channels "$qk"
    --v-head-dim "$v"
    --position-embedding-type rope
    --rotary-percent "$rotary"
    --rotary-base "$rope"
    --no-rope-fusion
    --normalization RMSNorm
    --norm-epsilon "$epsilon"
    --swiglu
    --disable-bias-linear
    --untie-embeddings-and-output-weights
    --vocab-size "$vocab"
    --num-experts "$experts"
    --moe-layer-freq "$moe_freq"
    --moe-ffn-hidden-size "$moe_ffn"
    --moe-router-topk "$topk"
    --moe-router-score-function sigmoid
    --moe-router-enable-expert-bias
    --moe-router-bias-update-rate 0
    --moe-router-load-balancing-type none
    --moe-aux-loss-coeff 0
    --moe-router-dtype fp32
    --moe-grouped-gemm
    --hidden-dropout 0
    --attention-dropout 0
)
