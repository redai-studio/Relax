# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Decoder-backbone + LM-head FLOPs estimator for Muse Glimmer 1.0/1.5."""

from __future__ import annotations

from typing import Any


def estimate_muse_glimmer_flops(
    config: Any,
    tokens_sum: int,
    batch_seqlens: list[int],
    delta_time: float,
    *,
    forward_only: bool = False,
    lm_head_tokens: int | None = None,
    freeze_language_model: bool = False,
    **kwargs: Any,
) -> float:
    """Estimate decoder-backbone + LM-head TFLOPS/s for Muse Glimmer.

    Accounts for 3:1 hybrid SWA + global NoPE attention, gated attention output
    projection, selective LM-head token counts (``lm_head_tokens``), and frozen
    language-model training (forward-only 2x multiplier).
    """
    text_cfg = getattr(config, "text_config", config)
    hidden_size = int(text_cfg.hidden_size)
    intermediate_size = int(text_cfg.intermediate_size)
    num_layers = int(text_cfg.num_hidden_layers)
    num_q_heads = int(text_cfg.num_attention_heads)
    num_kv_heads = int(text_cfg.num_key_value_heads)
    head_dim = int(getattr(text_cfg, "head_dim", None) or (hidden_size // num_q_heads))
    vocab_size = int(text_cfg.vocab_size)
    sliding_window = int(getattr(text_cfg, "sliding_window", 2048) or 2048)
    layer_types = list(getattr(text_cfg, "layer_types", ()) or ())
    if len(layer_types) == num_layers:
        num_swa_layers = sum(1 for t in layer_types if t == "sliding_attention")
        num_full_layers = num_layers - num_swa_layers
    else:
        num_swa_layers = 0
        num_full_layers = num_layers

    mult = 2 if (forward_only or freeze_language_model) else 6
    head_tokens = int(lm_head_tokens) if lm_head_tokens is not None else int(tokens_sum)
    q_dim = num_q_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    # Gated attention projects Q, gate (same size as Q), K, V, and O.
    attn_proj_params = hidden_size * (2 * q_dim + 2 * kv_dim + q_dim)
    mlp_params = 3 * hidden_size * intermediate_size
    backbone_flops = mult * int(tokens_sum) * num_layers * (attn_proj_params + mlp_params)
    lm_head_flops = mult * head_tokens * hidden_size * vocab_size

    full_attn_pairs = 0
    swa_attn_pairs = 0
    for seq_len in batch_seqlens:
        s = int(seq_len)
        full_attn_pairs += s * s
        w = min(s, sliding_window)
        swa_attn_pairs += w * w + max(0, s - w) * 2 * w

    attn_flops = mult * q_dim * (num_full_layers * full_attn_pairs + num_swa_layers * swa_attn_pairs)

    total_flops = float(backbone_flops + lm_head_flops + attn_flops)
    return total_flops / delta_time / 1e12 if delta_time > 0 else 0.0


__all__ = ["estimate_muse_glimmer_flops"]
