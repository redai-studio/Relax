# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Build DeepSeek V4.1 Flash and compute multimodal SFT loss with native KV parallelism."""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from ..turbo_config_utils import V41_PAD_MULTIPLE as PAD_MULTIPLE


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def model_options(config: dict[str, Any], depth: int | None) -> dict[str, Any]:
    """Map the composite HF configuration to FSDPTurbo model arguments."""
    text, vision = config["text_config"], config["vision_config"]
    rope = text["rope_scaling"]
    if depth is None:
        depth = text["num_hidden_layers"]
    if depth <= 0 or depth > text["num_hidden_layers"]:
        raise ValueError(f"Invalid DeepSeek V4.1 decoder depth {depth}")
    engrams = {
        layer: rows
        for layer, rows in zip(text["engram_layer_ids"], text["engram_num_embeddings"], strict=True)
        if layer < depth
    }
    candidate = text["candidate_source_layer_id"]
    return dict(
        vocab_size=text["vocab_size"],
        dim=text["hidden_size"],
        moe_inter_dim=text["moe_intermediate_size"],
        n_layers=depth,
        n_mtp_layers=0,
        n_heads=text["num_attention_heads"],
        n_routed_experts=text["n_routed_experts"],
        n_shared_experts=text["n_shared_experts"],
        n_activated_experts=text["num_experts_per_tok"],
        score_func=text["scoring_func"],
        route_scale=text["routed_scaling_factor"],
        norm_topk_prob=text.get("norm_topk_prob", True),
        swiglu_limit=text["swiglu_limit"],
        q_lora_rank=text["q_lora_rank"],
        head_dim=text["head_dim"],
        rope_head_dim=text["qk_rope_head_dim"],
        norm_eps=text["rms_norm_eps"],
        o_groups=text["o_groups"],
        o_lora_rank=text["o_lora_rank"],
        window_size=text["sliding_window"],
        compress_ratios=tuple(text["compress_ratios"][:depth]),
        compress_rope_theta=text["compress_rope_theta"],
        kv_source_layers=tuple(i for i in text["kv_source_layer_ids"] if i < depth),
        index_source_layers=tuple(i for i in text["index_source_layer_ids"] if i < depth),
        original_seq_len=rope["original_max_position_embeddings"],
        rope_theta=text["rope_theta"],
        rope_factor=rope["factor"],
        beta_fast=rope["beta_fast"],
        beta_slow=rope["beta_slow"],
        index_n_heads=text["index_n_heads"],
        index_head_dim=text["index_head_dim"],
        index_topk=text["index_topk"],
        candidate_source_layer=candidate if candidate < depth else -1,
        candidate_topk_blocks=text["candidate_topk_blocks"],
        candidate_block_size=text["candidate_block_size"],
        hc_mult=text["hc_mult"],
        hc_sinkhorn_iters=text["hc_sinkhorn_iters"],
        hc_eps=text["hc_eps"],
        engram_layer_ids=tuple(engrams),
        engram_num_embeddings=tuple(engrams.values()),
        engram_vocab_size=text["engram_vocab_size"],
        engram_max_ngram_size=text["engram_max_ngram_size"],
        engram_pad_id=text["engram_pad_token_id"],
        engram_compressed_vocab_size=text["engram_compressed_vocab_size"],
        engram_n_heads=text["engram_n_heads"],
        engram_head_dim=text["engram_head_dim"],
        vision_n_layers=vision["num_hidden_layers"],
        vision_dim=vision["hidden_size"],
        vision_n_heads=vision["num_attention_heads"],
        vision_inter_dim=vision["intermediate_size"],
        vision_patch_size=vision["patch_size"],
        vision_rope_theta=vision["rope_theta"],
        vision_downsample_ratio=vision["downsample_ratio"],
        vision_max_n_token=vision["max_image_tokens"],
        vision_min_pixels=vision["min_pixels"],
        vision_max_wh_ratio=vision.get("max_wh_ratio"),
        image_token_id=config["image_token_id"],
    )


def _validate_layer_ids(text: dict[str, Any], layer_ids: list[int]) -> None:
    if (
        not isinstance(layer_ids, list)
        or not layer_ids
        or any(type(i) is not int or not 0 <= i < text["num_hidden_layers"] for i in layer_ids)
        or layer_ids != sorted(set(layer_ids))
    ):
        raise ValueError("model.layer_ids must be strictly increasing, zero-based decoder indices")

    # Attention reuses the most recent source. Skipping it can silently bind a different cache.
    candidate = text["candidate_source_layer_id"]
    for i in layer_ids:
        if not text["compress_ratios"][i]:
            continue
        for field in ("kv_source_layer_ids", "index_source_layer_ids"):
            source = max(j for j in text[field] if j <= i)
            if source not in layer_ids:
                raise ValueError(f"Layer {i} requires layer {source} from {field}")
        if 0 <= candidate < i and candidate not in layer_ids:
            raise ValueError(f"Layer {i} requires candidate source layer {candidate}")


def _select_layers(model: torch.nn.Module, layer_ids: list[int]) -> None:
    # Build with original IDs for Engram hashing. Keep the same HF keys when iterating the shorter stack.
    layers = model.model.layers
    model.model.layers = torch.nn.Sequential(OrderedDict((str(i), layers[i]) for i in layer_ids))

    # Runtime reporting and FLOP accounting use positions in the active stack.
    args = model.model_args
    positions = {layer: pos for pos, layer in enumerate(layer_ids)}

    def remap(ids: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(positions[i] for i in ids if i in positions)

    model.model_args = replace(
        args,
        n_layers=len(layer_ids),
        compress_ratios=tuple(args.compress_ratios[i] for i in layer_ids),
        kv_source_layers=remap(args.kv_source_layers),
        index_source_layers=remap(args.index_source_layers),
        candidate_source_layer=positions.get(args.candidate_source_layer, -1),
        engram_layer_ids=remap(args.engram_layer_ids),
        engram_num_embeddings=tuple(
            rows for i, rows in zip(args.engram_layer_ids, args.engram_num_embeddings, strict=True) if i in positions
        ),
    )


def build_model(checkpoint: str, tokenizer: Any, config: Any, dtype: torch.dtype) -> torch.nn.Module:
    from fsdp_turbo.models.deepseek.deepseek_v41 import build_deepseek_v41_model, prepare_deepseek_v41_model_for_fsdp
    from fsdp_turbo.models.deepseek.deepseek_v41.context_parallel import validate_sequence_length
    from fsdp_turbo.models.deepseek.deepseek_v41.model_args import ModelArgs

    raw = json.loads((Path(checkpoint) / "config.json").read_text())
    layer_ids = getattr(config.model, "layer_ids", None)
    if layer_ids is not None:
        _validate_layer_ids(raw["text_config"], layer_ids)
    options = model_options(raw, layer_ids[-1] + 1 if layer_ids is not None else config.model.num_hidden_layers)
    model_args = ModelArgs(
        **options,
        # Size the model's position buffers for the padded input, including the last partial block.
        max_seq_len=math.ceil(config.data.max_seq_length / PAD_MULTIPLE) * PAD_MULTIPLE,
        enable_long_sequence_chunking=True,
        long_sequence_chunking_plan=getattr(config.model, "long_sequence_chunking_plan", {}),
        enable_shared_expert_overlap=getattr(config.model, "enable_shared_expert_overlap", False),
    )
    kv_cp = config.distributed.kv_allgather_parallel_size
    if kv_cp > 1:
        # Every padded row is a multiple of this block. Check its local compression alignment once.
        validate_sequence_length(PAD_MULTIPLE, kv_cp, model_args)
    model = build_deepseek_v41_model(
        model_args=model_args,
        tokenizer=tokenizer,
        engram_storage_backend=config.model.engram_storage_backend,
        ops={name: value for name, value in asdict(config.ops).items() if value is not None},
        head_compute_dtype=config.model.head_compute_dtype,
        chunk_loss=config.memory.chunk_loss,
        chunk_loss_size=config.memory.chunk_loss_size,
    )
    if layer_ids is not None:
        _select_layers(model, layer_ids)
    return prepare_deepseek_v41_model_for_fsdp(
        model, device=torch.accelerator.current_accelerator(), parameter_dtype=dtype
    )


def _images(mm: Mapping[str, torch.Tensor], length: int, types: torch.Tensor, ratio: int) -> list[Any]:
    from fsdp_turbo.models.deepseek.deepseek_v41.image_processor import ImageInput, image_token_types

    pixels = mm["pixel_values"]
    images = []
    offset = 0
    # The processor validates placeholder IDs on CPU. Check the grid against that span without reading device IDs.
    for (start, count), (h, w) in zip(mm["image_spans"].tolist(), mm["image_grid_hws"].tolist(), strict=True):
        layout = image_token_types(math.ceil(h / ratio), math.ceil(w / ratio))
        if len(layout) != count or start < 0 or start + count > length:
            raise ValueError("DeepSeek V4.1 image grid and token span disagree")
        layout = layout.to(types.device)
        types[start : start + count] = layout
        patches = pixels[offset : offset + h * w].to(types.device)
        images.append(ImageInput(start, patches, h, w, layout))
        offset += h * w
    if offset != len(pixels):
        raise ValueError("DeepSeek V4.1 image grids do not cover all patches")
    return images


def forward_nll(
    model: torch.nn.Module, data: Mapping[str, Any], microbatch: Sequence[int], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover the microbatch NLL sum from the native CP token mean."""
    from relax.backends.fsdp_turbo.model_utils import _pad_batch

    args = model.model.model_args
    lengths = [int(data["total_lengths"][i]) for i in microbatch]
    tokens = [data["tokens"][i][:length] for i, length in zip(microbatch, lengths, strict=True)]
    ids, attention_mask = _pad_batch(tokens, device, args.engram_pad_id, pad_multiple=PAD_MULTIPLE)
    labels = torch.full_like(ids, -100)
    types = torch.full_like(ids, -1)
    inputs = data.get("multimodal_train_inputs")
    images = []
    for row, (index, length) in enumerate(zip(microbatch, lengths, strict=True)):
        mask = data["loss_masks"][index][:length].to(device=device, dtype=torch.bool)
        labels[row, :length] = ids[row, :length].masked_fill(~mask, -100)
        mm = inputs[index] if inputs else None
        images.append(_images(mm, length, types[row], args.vision_downsample_ratio) if mm else [])

    # Text-only ranks must also enter the adapter's dummy vision forward.
    result = model(input_ids=ids, labels=labels, attention_mask=attention_mask, token_types=types, images=images)
    count = labels[:, 1:].ne(-100).sum(dtype=torch.float32).reshape(1)
    return result.loss.float().reshape(1) * count, count
