# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Useful MiMo V2 model FLOPs, excluding padding, recomputation, parallel
replicas, embedding lookups and pointwise operations.

Count a multiply-add as two FLOPs and attention only over unmasked query/key
pairs.
"""

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any


UNSUPPORTED_WARNING = (
    "MiMo V2 FLOPs/MFU omitted: expected full language training, per-layer attention and MoE patterns, "
    "and per-frame patch counts for image inputs. Audio, MTP and adapters are unsupported."
)


def _text_forward_flops(config: Any, lengths: Sequence[int], head_rows: int | float) -> float:
    layers = config.num_hidden_layers
    pattern = config.hybrid_layer_pattern
    moe = config.moe_layer_freq
    if len(pattern) != layers or len(moe) != layers or any(x not in (0, 1) for x in (*pattern, *moe)):
        raise ValueError("Expected one attention and MoE flag per decoder layer")

    # The bridge shares Q and head dimensions across layers. Both K and V
    # use the layer's own KV head count. The output projection consumes V.
    hidden = config.hidden_size
    heads = config.num_attention_heads
    width = config.head_dim + config.v_head_dim
    local = sum(pattern)
    full = layers - local
    kv_heads = full * config.num_key_value_heads + local * config.swa_num_key_value_heads
    weights = hidden * (heads * layers + kv_heads) * width
    routed = sum(moe)
    weights += (layers - routed) * 3 * hidden * config.intermediate_size
    if routed:
        # Every token scores every expert, but only the selected SwiGLUs run.
        weights += (
            routed * hidden * (config.n_routed_experts + 3 * config.num_experts_per_tok * config.moe_intermediate_size)
        )

    # The sliding window includes the query itself and up to W earlier keys.
    pairs = 0
    for length in lengths:
        span = min(length, config.sliding_window_size + 1)
        pairs += full * length * (length + 1) // 2 + local * span * (2 * length - span + 1) // 2
    return 2 * (sum(lengths) * weights + pairs * heads * width + head_rows * hidden * config.vocab_size)


def _vision_flops(vision: Any, frames: Sequence[int], *, train_encoder: bool, train_merger: bool) -> int:
    """MiMoVisionTransformer attends independently within each frame."""
    if isinstance(vision, Mapping):
        vision = SimpleNamespace(**vision)
    hidden = vision.hidden_size
    heads = vision.num_heads
    kv_heads = getattr(vision, "num_key_value_heads", heads)
    # MiMoVisionAttention defaults to 64, not hidden_size / num_heads.
    dim = getattr(vision, "qk_channels", 64)
    merge = getattr(vision, "spatial_merge_size", 2) ** 2
    if any(n <= 0 or n % merge for n in frames):
        raise ValueError("Invalid frame size for patch merging")

    tokens = sum(frames)
    channels = getattr(vision, "in_channels", None) or getattr(vision, "in_chans", 3)
    patch = 2 * tokens * hidden * channels * vision.temporal_patch_size * vision.patch_size**2
    linear = 2 * hidden * (heads + kv_heads) * dim + 3 * hidden * vision.intermediate_size
    full = len(getattr(vision, "fullatt_block_indexes", ()))
    window = getattr(vision, "visual_token_window_size", -1)
    pairs = 0
    for n in frames:
        # Bidirectional band. Row/column reordering preserves its size.
        radius = min(window, n - 1) if window > 0 else n - 1
        band = n * (2 * radius + 1) - radius * (radius + 1)
        pairs += full * n * n + (vision.depth - full) * band
    blocks = 2 * tokens * vision.depth * linear + 4 * heads * dim * pairs
    merged = merge * hidden
    merger = 2 * (tokens // merge) * merged * (merged + vision.out_hidden_size)

    # Pixels never need dX. Both merger projections need dX if either the
    # encoder or the merger's input LayerNorm is trainable.
    return (
        patch * (1 + train_encoder)
        + blocks * (3 if train_encoder else 1)
        + merger * (1 + (train_encoder or train_merger) + train_merger)
    )


def estimate_flops(
    config: Any,
    tokens_sum: int,
    batch_seqlens: Sequence[int],
    delta_time: float,
    *,
    forward_only: bool = False,
    image_grid_thw: Sequence[Sequence[int]] | None = None,
    images_seqlens: Sequence[int] | None = None,
    **kwargs: Any,
) -> float:
    """Return global TFLOP/s for the decoder and optional vision tower."""
    if (
        kwargs.get("freeze_language_model")
        or kwargs.get("lora_rank")
        or kwargs.get("freeze_params_name_list")
        or kwargs.get("only_train_params_name_list")
        or kwargs.get("enable_mtp_training")
        or kwargs.get("mtp_num_layers")
        or kwargs.get("mtp_only_training")
        or (kwargs.get("audio_seqlens") is not None and len(kwargs["audio_seqlens"]) > 0)
        or getattr(config, "n_shared_experts", None)
        or not math.isfinite(delta_time)
        or delta_time <= 0
    ):
        return math.nan

    try:
        head_rows = kwargs.get("lm_head_tokens", tokens_sum)
        if not math.isfinite(head_rows) or head_rows < 0 or any(length < 0 for length in batch_seqlens):
            return math.nan
        text = _text_forward_flops(config, batch_seqlens, head_rows)
        total = text if forward_only else 3 * text
        frames = images_seqlens
        if image_grid_thw is not None and len(image_grid_thw):
            frames = [h * w for t, h, w in image_grid_thw for _ in range(t)]
        if frames is not None and len(frames):
            total += _vision_flops(
                config.vision_config,
                frames,
                train_encoder=not forward_only and not kwargs.get("freeze_vision_model", False),
                train_merger=not forward_only and not kwargs.get("freeze_vision_projection", False),
            )
        elif kwargs.get("has_image_inputs"):
            return math.nan
    except (AttributeError, TypeError, ValueError):
        return math.nan
    return total / delta_time / 1e12
