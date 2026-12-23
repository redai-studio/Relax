# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Full-model (decoder + LM head + vision tower/adapter) FLOPs estimator for Muse Glimmer 1.0/1.5."""

from __future__ import annotations

from collections.abc import Sequence
from math import prod
from typing import Any


def _muse_vision_flops(
    config: Any,
    hidden_size: int,
    patch_counts: Sequence[int],
    *,
    tower_backward: bool,
    projector_backward: bool,
) -> int:
    vision = getattr(config, "vision_config", None) or getattr(config, "vision", None)
    if vision is None:
        return 0
    width = int(vision.hidden_size)
    intermediate = int(vision.intermediate_size)
    v_layers = int(vision.num_hidden_layers)
    patch_size = int(getattr(vision, "patch_size", 14))
    patch_temporal = int(getattr(vision, "patch_temporal", getattr(vision, "temporal_patch_size", 1)))
    num_channels = int(getattr(vision, "num_channels", 3))
    merge_size = int(getattr(vision, "merge_size", getattr(vision, "spatial_merge_size", 2)))
    merge_area = merge_size * merge_size
    projector_width = int(getattr(config, "projector_hidden_size", hidden_size))

    patches = sum(int(c) for c in patch_counts)
    merged_patches = sum(int(c) // merge_area for c in patch_counts)

    # Patch embedding Conv/Linear + 2-linear GELU MLP + QKV/O projections.
    patch_embedding = 2 * patches * num_channels * patch_temporal * (patch_size**2) * width
    tower_linears = 2 * patches * v_layers * (4 * width * width + 2 * width * intermediate)

    v_layer_types = list(getattr(vision, "layer_types", ()) or ())
    if len(v_layer_types) == v_layers:
        v_window_layers = sum(1 for t in v_layer_types if t == "window_attention")
        v_full_layers = v_layers - v_window_layers
    else:
        v_window_layers = 0
        v_full_layers = v_layers
    window_tokens = int(getattr(vision, "window_size", 14)) ** 2
    full_pairs = sum(int(c) * int(c) for c in patch_counts)
    win_pairs = sum(int(c) * min(int(c), window_tokens) for c in patch_counts)
    tower_attention = 4 * width * (v_full_layers * full_pairs + v_window_layers * win_pairs)

    tower = (
        (1 + int(tower_backward)) * patch_embedding
        + (1 + 2 * int(tower_backward)) * tower_linears
        + (3 if tower_backward else 1) * tower_attention
    )

    # SpatialMergeAdapter (2-layer MLP on merged patches) + vision_projection -> decoder hidden_size.
    adapter_in_dim = width * merge_area
    projector_input = 2 * merged_patches * adapter_in_dim * projector_width
    projector_rest = 2 * merged_patches * (projector_width * projector_width + projector_width * hidden_size)
    return (
        tower
        + (1 + int(tower_backward) + int(projector_backward)) * projector_input
        + (1 + int(tower_backward or projector_backward) + int(projector_backward)) * projector_rest
    )


def estimate_muse_glimmer_flops(
    config: Any,
    tokens_sum: int,
    batch_seqlens: Sequence[int],
    delta_time: float,
    *,
    forward_only: bool = False,
    lm_head_tokens: int | None = None,
    freeze_language_model: bool = False,
    freeze_vision_model: bool = False,
    freeze_vision_projection: bool = False,
    image_grid_thw: Sequence[Sequence[int]] | None = None,
    images_seqlens: Sequence[int] | None = None,
    **_kwargs: Any,
) -> float:
    """Estimate useful TFLOPS/s for Muse Glimmer 1.0/1.5.

    Accounts for 3:1 hybrid SWA + global NoPE gated attention, selective LM-head
    token counts (lm_head_tokens), ViT + spatial-merge adapter FLOPs from
    image_grid_thw / images_seqlens, and input-gradient backward passes
    through a frozen decoder when vision or projector weights remain trainable.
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

    image_patch_counts = (
        [prod(int(d) for d in grid) for grid in image_grid_thw] if image_grid_thw else (images_seqlens or ())
    )
    has_vision = bool(image_patch_counts) and (
        getattr(config, "vision_config", None) is not None or getattr(config, "vision", None) is not None
    )
    vision_training = has_vision and not forward_only
    tower_backward = vision_training and not freeze_vision_model
    projector_backward = vision_training and not freeze_vision_projection
    language_training = not forward_only and not freeze_language_model
    language_backward = language_training or tower_backward or projector_backward

    linear_passes = 1 + int(language_backward) + int(language_training)
    attention_passes = 3 if language_backward else 1
    head_tokens = int(tokens_sum) if (forward_only or lm_head_tokens is None) else int(lm_head_tokens)

    q_dim = num_q_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    # Gated attention projects Q, gate (same size as Q), K, V, and O.
    attn_proj_params = hidden_size * (2 * q_dim + 2 * kv_dim + q_dim)
    mlp_params = 3 * hidden_size * intermediate_size
    backbone_flops = linear_passes * 2 * int(tokens_sum) * num_layers * (attn_proj_params + mlp_params)
    lm_head_flops = linear_passes * 2 * head_tokens * hidden_size * vocab_size

    full_attn_pairs = 0
    swa_attn_pairs = 0
    for seq_len in batch_seqlens:
        s = int(seq_len)
        full_attn_pairs += s * s
        w = min(s, sliding_window)
        swa_attn_pairs += w * w + max(0, s - w) * 2 * w

    attn_flops = attention_passes * 2 * q_dim * (num_full_layers * full_attn_pairs + num_swa_layers * swa_attn_pairs)
    vision_flops = (
        _muse_vision_flops(
            config,
            hidden_size,
            image_patch_counts,
            tower_backward=tower_backward,
            projector_backward=projector_backward,
        )
        if has_vision
        else 0
    )

    total_flops = float(backbone_flops + lm_head_flops + attn_flops + vision_flops)
    return total_flops / delta_time / 1e12 if delta_time > 0 else 0.0


__all__ = ["estimate_muse_glimmer_flops"]
