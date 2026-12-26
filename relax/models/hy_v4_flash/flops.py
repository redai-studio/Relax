# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""HY4 useful model FLOPs.

Count multiply-adds twice, with no padding, recomputation, lookup,
communication, sorting or pointwise operations.
"""

import math
from collections.abc import Sequence
from typing import Any

from relax.utils.training.packing_metrics import causal_pairs


UNSUPPORTED_WARNING = (
    "HY4 MFU requires valid document lengths, full decoder SFT with the standard frozen "
    "indexer and vision tower, and per-image patch counts for multimodal batches."
)


def _indexed_work(cfg: Any, lengths: Sequence[int]) -> tuple[int, int]:
    """Return attended pairs and frozen indexer MACs for one sparse layer."""
    group, limit = cfg.compressed_indexer_compress_ratio, cfg.compressed_indexer_group_topk
    if min(group, limit) <= 0:
        raise ValueError("Invalid compressed indexer")
    h, d, heads = cfg.hidden_size, cfg.index_head_dim, cfg.index_n_heads
    pairs = frozen = 0
    for n in lengths:
        dense = min(n, group * limit)
        pairs += causal_pairs(dense)
        if n <= dense:
            continue
        # The current group consumes one slot. Only its causal prefix is visible.
        blocks, tail = divmod(n - dense, group)
        pairs += (n - dense) * (limit - 1) * group + blocks * causal_pairs(group) + causal_pairs(tail)
        # Pool complete groups, then score only previous groups. The decoder
        # bypasses the frozen indexer entirely when the whole document fits.
        full, rem = divmod(n, group)
        # The first limit groups keep every closed group without scoring.
        closed = group * (full * (full - 1) - limit * (limit - 1)) // 2 + rem * full
        frozen += full * group * (h * d + 2 * d * d)
        frozen += n * heads * (cfg.q_lora_rank * d + h) + closed * heads * (d + 1)
    return pairs, frozen


def _decoder(cfg: Any, lengths: Sequence[int], tokens: int, rows: float, forward_only: bool) -> float:
    h, q, kv = cfg.hidden_size, cfg.q_lora_rank, cfg.kv_lora_rank
    layers = cfg.num_hidden_layers
    if len(cfg.layer_types) != layers or len(cfg.mlp_layer_types) != layers:
        raise ValueError("Incomplete layer metadata")
    windowed = cfg.layer_types.count("sliding_attention")
    indexed = cfg.layer_types.count("deepseek_sparse_attention") + cfg.layer_types.count("indexed_attention")
    dense = cfg.mlp_layer_types.count("dense")
    sparse = cfg.mlp_layer_types.count("sparse")
    if windowed + indexed != layers or dense + sparse != layers:
        raise ValueError("Unsupported HY4 layer type")
    # Both HC branches project all streams to pre/post weights. The final
    # collapse projects to one weight per stream.
    linear = (4 * layers + 1) * cfg.hc_mult**2 * h
    if cfg.engram_layer_ids:
        width = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_embed_per_ngram
        linear += len(cfg.engram_layer_ids) * (cfg.hc_mult + 1) * width * h
    linear += dense * 3 * h * cfg.intermediate_size
    if sparse:
        latent, inner = cfg.routed_expert_hidden_size, cfg.moe_intermediate_size
        linear += sparse * (
            h * cfg.n_routed_experts
            + 2 * h * latent
            + 3 * inner * (h * cfg.n_shared_experts + latent * cfg.num_experts_per_tok)
        )
    attn = frozen = 0
    for count, prefix in ((windowed, "swa_"), (indexed, "")):
        if not count:
            continue
        heads = getattr(cfg, prefix + "num_attention_heads")
        plain = getattr(cfg, prefix + "qk_nope_head_dim")
        rope = getattr(cfg, prefix + "qk_rope_head_dim")
        v = getattr(cfg, prefix + "v_head_dim")
        # MLA query and shared KV down/up projections, output gate and output projection.
        linear += count * (h * (q + kv + rope) + heads * (q * (plain + rope) + kv * (plain + v) + 2 * h * v))
        if prefix:
            if cfg.sliding_window <= 0:
                raise ValueError("Invalid sliding window")
            pairs = sum(causal_pairs(n, cfg.sliding_window) for n in lengths)
        else:
            pairs, index_macs = _indexed_work(cfg, lengths)
            frozen += count * index_macs
        attn += count * heads * (plain + rope + v) * pairs
    trainable = tokens * linear + attn + rows * h * cfg.vocab_size
    return (2 if forward_only else 6) * trainable + 2 * frozen


def _vision(cfg: Any, patches: Sequence[int]) -> int:
    """Frozen ViT, including bidirectional attention and both merger
    convolutions."""
    if any(n <= 0 or n % 4 for n in patches) or cfg.spatial_merge_size != 2:
        raise ValueError("HY4 expects 2x2 patch merging")
    d, depth = cfg.hidden_size, cfg.num_hidden_layers
    per_patch = 3 * cfg.patch_size**2 * d + depth * (4 * d * d + 2 * d * cfg.intermediate_size)
    per_merged = 4 * d * (4 * d + cfg.out_hidden_size)
    total = sum(patches)
    return 2 * (total * per_patch + total // 4 * per_merged + 2 * depth * d * sum(n * n for n in patches))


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
    """Return global TFLOP/s for the HY4 training bridge."""
    try:
        if (
            not math.isfinite(delta_time)
            or delta_time <= 0
            or tokens_sum <= 0
            or any(n <= 0 for n in batch_seqlens)
            or kwargs.get("freeze_language_model")
            or kwargs.get("lora_rank")
            or kwargs.get("freeze_params_name_list")
            or kwargs.get("only_train_params_name_list")
            or kwargs.get("enable_mtp_training")
            or kwargs.get("mtp_only_training")
            or kwargs.get("audio_seqlens")
        ):
            return math.nan
        rows = kwargs.get("lm_head_tokens", tokens_sum)
        if not math.isfinite(rows) or rows < 0:
            return math.nan
        text = getattr(config, "text_config", config)
        total = _decoder(text, batch_seqlens, tokens_sum, rows, forward_only)
        patches = images_seqlens
        if image_grid_thw:
            if any(t != 1 or min(h, w) <= 0 or h % 2 or w % 2 for t, h, w in image_grid_thw):
                return math.nan
            patches = [h * w for _, h, w in image_grid_thw]
        if patches:
            total += _vision(config.vision_config, patches)
        elif kwargs.get("has_image_inputs"):
            return math.nan
        return total / delta_time / 1e12
    except (AttributeError, TypeError, ValueError):
        return math.nan
