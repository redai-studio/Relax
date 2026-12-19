# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""DeepSeek V4.1 Flash composite checkpoints and native FSDPTurbo SFT."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.distributed as dist


PAD_MULTIPLE = 128


def model_options(config: dict[str, Any], depth: int | None) -> dict[str, Any]:
    """Translate the composite HF configuration and retain a prefix of the
    decoder."""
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
        vision_max_wh_ratio=vision["max_wh_ratio"],
        image_token_id=config["image_token_id"],
    )


def build_model(checkpoint: str, tokenizer: Any, config: Any, dtype: torch.dtype) -> torch.nn.Module:
    from fsdp_turbo.models.deepseek.deepseek_v41 import build_deepseek_v41_model, prepare_deepseek_v41_model_for_fsdp
    from fsdp_turbo.models.deepseek.deepseek_v41.model_args import ModelArgs

    raw = json.loads((Path(checkpoint) / "config.json").read_text())
    options = model_options(raw, config.model.num_hidden_layers)
    model = build_deepseek_v41_model(
        model_args=ModelArgs(
            **options,
            max_seq_len=config.data.max_seq_length,
            enable_long_sequence_chunking=True,
            long_sequence_chunking_plan=getattr(config.model, "long_sequence_chunking_plan", {}),
        ),
        tokenizer=tokenizer,
        engram_storage_backend=config.model.engram_storage_backend,
        ops={k: v for k, v in asdict(config.ops).items() if v is not None},
        head_compute_dtype=config.model.head_compute_dtype,
        chunk_loss=config.memory.chunk_loss,
        chunk_loss_size=config.memory.chunk_loss_size,
    )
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


def _prediction_rows(
    masks: Sequence[torch.Tensor], lengths: Sequence[int], start: int, width: int, device: torch.device
) -> torch.Tensor:
    """Select local predictors on CPU.

    The target at a CP boundary belongs to the preceding rank.
    """
    rows = []
    for row, (mask, length) in enumerate(zip(masks, lengths, strict=True)):
        # Each sequence is shifted independently. Padding and the final predictor are ignored.
        targets = mask.reshape(-1)[start + 1 : min(length, start + width + 1)]
        rows.append(targets.nonzero(as_tuple=True)[0] + row * width)
    return torch.cat(rows).to(device=device, non_blocking=True)


def forward_nll(
    model: torch.nn.Module, data: Mapping[str, Any], microbatch: Sequence[int], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover the microbatch NLL sum from the native CP token mean."""
    from .model_utils import _pad_batch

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

    kwargs = {}
    cpu_masks = data.get("selective_loss_masks_cpu")
    if cpu_masks is not None and (group := model.model._kv_cp_group) is not None:
        width = ids.size(1) // dist.get_world_size(group)
        start = dist.get_rank(group) * width
        kwargs["selective_rows"] = _prediction_rows([cpu_masks[i] for i in microbatch], lengths, start, width, device)

    # Text-only ranks must also enter the adapter's dummy vision forward.
    result = model(
        input_ids=ids, labels=labels, attention_mask=attention_mask, token_types=types, images=images, **kwargs
    )
    count = labels[:, 1:].ne(-100).sum(dtype=torch.float32).reshape(1)
    return result.loss.float().reshape(1) * count, count
