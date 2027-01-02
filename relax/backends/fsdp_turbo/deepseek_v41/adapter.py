# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""DeepSeek V4.1 Flash multimodal SFT and policy scoring with native KV parallelism."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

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


def build_model(checkpoint: str, tokenizer: Any, config: Any, dtype: torch.dtype) -> torch.nn.Module:
    from fsdp_turbo.models.deepseek.deepseek_v41 import build_deepseek_v41_model, prepare_deepseek_v41_model_for_fsdp
    from fsdp_turbo.models.deepseek.deepseek_v41.context_parallel import validate_sequence_length
    from fsdp_turbo.models.deepseek.deepseek_v41.model_args import ModelArgs

    raw = json.loads((Path(checkpoint) / "config.json").read_text())
    options = model_options(raw, config.model.num_hidden_layers)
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


def _prepare_batch(
    model: torch.nn.Module, data: Mapping[str, Any], microbatch: Sequence[int], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[list[Any]]]:
    """Keep image spans and padding identical for SFT and policy scoring."""
    from relax.backends.fsdp_turbo.model_utils import _pad_batch

    args = model.model.model_args
    lengths = [int(data["total_lengths"][i]) for i in microbatch]
    tokens = [data["tokens"][i][:length] for i, length in zip(microbatch, lengths, strict=True)]
    ids, attention_mask = _pad_batch(tokens, device, args.engram_pad_id, pad_multiple=PAD_MULTIPLE)
    types = torch.full_like(ids, -1)
    inputs = data.get("multimodal_train_inputs")
    images = []
    for row, (index, length) in enumerate(zip(microbatch, lengths, strict=True)):
        mm = inputs[index] if inputs else None
        images.append(_images(mm, length, types[row], args.vision_downsample_ratio) if mm else [])
    return ids, attention_mask, types, images


def forward_nll(
    model: torch.nn.Module, data: Mapping[str, Any], microbatch: Sequence[int], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover the microbatch NLL sum from the native CP token mean."""
    ids, attention_mask, types, images = _prepare_batch(model, data, microbatch, device)
    labels = torch.full_like(ids, -100)
    for row, index in enumerate(microbatch):
        length = int(data["total_lengths"][index])
        mask = data["loss_masks"][index][:length].to(device=device, dtype=torch.bool)
        labels[row, :length] = ids[row, :length].masked_fill(~mask, -100)

    # Text-only ranks must also enter the adapter's dummy vision forward.
    result = model(input_ids=ids, labels=labels, attention_mask=attention_mask, token_types=types, images=images)
    count = labels[:, 1:].ne(-100).sum(dtype=torch.float32).reshape(1)
    return result.loss.float().reshape(1) * count, count


def _policy_token_log_probs(
    logits: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor, group: Any | None, temperature: float
) -> torch.Tensor:
    """Shift targets before KV partitioning and exchange only the scalar
    scores."""
    from relax.backends.fsdp_turbo.model_utils import _NLL_CHUNK_ROWS, _fp32_token_cross_entropy

    size = dist.get_world_size(group) if group is not None else 1
    rank = dist.get_rank(group) if group is not None else 0
    batch, width, vocab = logits.shape
    if ids.shape != (batch, size * width):
        raise ValueError("DeepSeek V4.1 logits must cover one contiguous KV shard of each padded sequence")
    start = rank * width
    targets = torch.nn.functional.pad(ids[:, 1:].masked_fill(~mask[:, 1:].bool(), -100), (0, 1), value=-100)
    local = targets[:, start : start + width].reshape(-1)
    scores = torch.cat(
        [
            -_fp32_token_cross_entropy(x, y, temperature)
            for x, y in zip(
                logits.reshape(-1, vocab).split(_NLL_CHUNK_ROWS), local.split(_NLL_CHUNK_ROWS), strict=True
            )
        ]
    ).reshape(batch, width)
    if size > 1:
        from fsdp_turbo.distributed.context_parallel.loss import cp_all_reduce_forward_backward

        # The policy loss is evaluated on the full response on every KV partner.
        # The native backward compensates for FSDP averaging those partners.
        scores = torch.nn.functional.pad(scores, (start, ids.shape[1] - start - width))
        scores = cp_all_reduce_forward_backward(scores, group)
    return scores[:, :-1]


def forward_policy_log_probs(
    model: torch.nn.Module,
    data: Mapping[str, Any],
    microbatch: Sequence[int],
    device: torch.device,
    temperature: float,
    routing_replay: Any | None,
    rollout_id: int | None,
    entropy_stash: dict | None,
) -> torch.Tensor:
    """Score full multimodal sequences with the native V4.1 adapter."""
    if entropy_stash is not None:
        raise ValueError("DeepSeek V4.1 policy scoring does not support --use-rollout-entropy")
    ids, mask, types, images = _prepare_batch(model, data, microbatch, device)
    group = model.model._kv_cp_group
    if routing_replay is not None:
        routing_replay.begin_padded(data, microbatch, ids.shape[1], device, rollout_id=rollout_id, kv_cp_group=group)
    result = model(input_ids=ids, attention_mask=mask, token_types=types, images=images)
    return _policy_token_log_probs(result.logits, ids, mask, group, temperature)


def install_policy_replay(model: torch.nn.Module, controller: Any) -> None:
    """Replay logical expert ids while keeping V4.1's FP32 gate weights
    differentiable."""
    from types import MethodType

    def replay_forward(
        gate: torch.nn.Module, x: torch.Tensor, image_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        indices = controller.get(gate._relax_layer_idx, x.shape[0])
        if indices is None:
            return gate._relax_original_forward(x, image_mask)
        # The text and image biases only choose experts. Once replay fixes the
        # ids, the dispatch weights are normalized from the original scores.
        scores = torch.nn.functional.linear(x.float(), gate.weight.float()) / gate.gate_temp
        weights = torch.nn.functional.softplus(scores.gather(1, indices)).sqrt()
        if gate.norm_topk_prob and gate.topk > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return weights * gate.route_scale, indices

    for layer_idx, block in enumerate(model.model.model.layers):
        gate = block.ffn.gate
        if gate.score_func != "sqrtsoftplus":
            raise ValueError(f"Unexpected V4.1 score function for routing replay: {gate.score_func}")
        controller.register(layer_idx, gate)
        gate._relax_layer_idx = layer_idx
        gate._relax_original_forward = gate.forward
        gate.forward = MethodType(replay_forward, gate)
