# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from collections.abc import Sequence
from math import prod
from typing import Any

from relax.utils.training.packing_metrics import causal_pairs


def _sparse_pairs(length: int, block_size: int, topk: int) -> int:
    full_blocks, tail = divmod(length, block_size)
    ramp_blocks = min(full_blocks, topk)
    # The current block takes one top-k slot and contributes only its causal prefix.
    pairs_per_full_block = (topk - 1) * block_size**2 + causal_pairs(block_size)
    return (
        causal_pairs(ramp_blocks * block_size)
        + (full_blocks - ramp_blocks) * pairs_per_full_block
        + tail * min(full_blocks, topk - 1) * block_size
        + causal_pairs(tail)
    )


def _vision_flops(
    config: Any,
    hidden_size: int,
    patch_counts: Sequence[int],
    tower_backward: bool,
    projector_backward: bool,
) -> int:
    vision = config.vision_config
    compression = getattr(config, "img_token_compression_config", None) or {}
    temporal_patch = getattr(vision, "temporal_patch_size", compression.get("temporal_patch_size", 2))
    merge_size = getattr(vision, "spatial_merge_size", compression.get("spatial_merge_size", 2)) ** 2
    width = vision.hidden_size
    projector_width = getattr(config, "projector_hidden_size", hidden_size)
    patches = sum(patch_counts)
    merged_patches = sum(count // merge_size for count in patch_counts)

    patch_embedding = 2 * patches * vision.num_channels * temporal_patch * vision.patch_size**2 * width
    tower_linears = 2 * patches * vision.num_hidden_layers * (4 * width**2 + 2 * width * vision.intermediate_size)
    tower_attention = 4 * width * vision.num_hidden_layers * sum(count**2 for count in patch_counts)
    tower = (
        (1 + int(tower_backward)) * patch_embedding
        + (1 + 2 * int(tower_backward)) * tower_linears
        + (3 if tower_backward else 1) * tower_attention
    )

    # The first MLP acts on raw patches. The merge MLP acts on concatenated spatial groups.
    projector_input = 2 * patches * width * projector_width
    projector_rest = 2 * projector_width * hidden_size * (patches + merged_patches * (merge_size + 1))
    return (
        tower
        + (1 + int(tower_backward) + int(projector_backward)) * projector_input
        + (1 + int(tower_backward or projector_backward) + int(projector_backward)) * projector_rest
    )


def estimate_minimax_m3_flops(
    config: Any,
    tokens_sum: int,
    batch_seqlens: Sequence[int],
    delta_time: float,
    *,
    forward_only: bool = False,
    freeze_vision_model: bool = False,
    freeze_vision_projection: bool = False,
    freeze_language_model: bool = False,
    lora_rank: int = 0,
    lora_scope: str = "all",
    lora_target_modules: Sequence[str] | None = None,
    lm_head_tokens: int | None = None,
    image_grid_thw: Sequence[Sequence[int]] | None = None,
    images_seqlens: Sequence[int] | None = None,
    **_kwargs: Any,
) -> float:
    """Estimate useful TFLOPS for MiniMax-M3.1-Flash on Megatron.

    Counts logical matmuls, excluding padding, recomputation, communication and
    kernel tile overhead. LoRA counts the frozen base's work; adapter matmuls,
    custom trainability masks and optional MTP heads are outside this estimate.
    """
    text = getattr(config, "text_config", config)
    hidden = text.hidden_size
    layers = text.num_hidden_layers
    heads = text.num_attention_heads
    head_dim = text.head_dim
    kv_heads = text.num_key_value_heads
    moe_freq = getattr(text, "moe_layer_freq", None)
    moe_layers = (
        sum(bool(layer) for layer in moe_freq[:layers])
        if moe_freq is not None
        else sum(layer == "sparse" for layer in text.mlp_layer_types[:layers])
    )
    shared_width = getattr(text, "shared_intermediate_size", text.intermediate_size)
    shared_experts = getattr(text, "n_shared_experts", int(bool(shared_width)))
    active_expert_width = text.num_experts_per_tok * text.intermediate_size + shared_experts * shared_width

    linear_weights = (
        layers * 2 * hidden * (heads + kv_heads) * head_dim
        + (layers - moe_layers) * 3 * hidden * text.dense_intermediate_size
        + moe_layers * hidden * (text.num_local_experts + 3 * active_expert_width)
    )
    full_pairs = sum(causal_pairs(length) for length in batch_seqlens)
    attention_pairs = full_pairs
    indexer_flops = 0
    sparse = getattr(text, "sparse_attention_config", None) or {}
    sparse_freq = sparse.get("sparse_attention_freq")
    # Relax selects its MSA provider only when all decoder layers use sparse attention.
    if sparse_freq and all(sparse_freq):
        block_size = sparse["sparse_block_size"]
        topk = sparse["sparse_topk_blocks"]
        attention_pairs = sum(_sparse_pairs(length, block_size, topk) for length in batch_seqlens)
        index_heads = sparse["sparse_num_index_heads"]
        index_dim = sparse["sparse_index_dim"]
        # The frozen indexer has multi-head Q, one shared K and full causal scores.
        indexer_flops = 2 * layers * index_dim * (tokens_sum * hidden * (index_heads + 1) + full_pairs * index_heads)

    # The pinned Bridge runs attention separately for each image, even within a sample.
    image_patch_counts = [prod(grid) for grid in image_grid_thw] if image_grid_thw else images_seqlens or ()
    has_vision = bool(image_patch_counts) and getattr(config, "vision_config", None) is not None
    lora = lora_rank > 0
    if lora and not forward_only and lora_scope != "language":
        # Bridge freezes the base. Its vision modules have no Megatron linear_* targets.
        language_targets = {"linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"}
        if lora_scope == "vision" or not language_targets.issuperset(lora_target_modules or ()):
            return float("nan")
    vision_training = has_vision and not forward_only and not lora
    tower_backward = vision_training and not freeze_vision_model
    projector_backward = vision_training and not freeze_vision_projection
    # PEFT injects trainable language adapters after the provider freezes the base.
    language_training = not forward_only and (lora or not freeze_language_model)
    language_backward = language_training or tower_backward or projector_backward

    # Selective SFT projects only the retained rows. Inference still uses the full sequence.
    head_rows = tokens_sum if forward_only or lm_head_tokens is None else lm_head_tokens
    linear_passes = 1 + int(language_backward) + int(language_training and not lora)
    attention_passes = 3 if language_backward else 1
    flops = (
        linear_passes * 2 * (tokens_sum * linear_weights + head_rows * hidden * text.vocab_size)
        + attention_passes * 4 * layers * heads * head_dim * attention_pairs
        + indexer_flops
    )
    if has_vision:
        flops += _vision_flops(config, hidden, image_patch_counts, tower_backward, projector_backward)
    return flops / delta_time / 1e12
