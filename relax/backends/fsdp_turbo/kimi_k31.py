# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Kimi K3.1 Pro multimodal SFT on native FSDPTurbo."""

from argparse import Namespace
from typing import Any

import torch
import torch.nn.functional as F


def is_kimi_k31(config: Any) -> bool:
    return getattr(config, "model_type", None) in ("kimi_k31", "kimi_k31_pro")


def compact_image_tokens(
    ids: torch.Tensor, grid: torch.Tensor, placeholder: int, merge: tuple[int, int]
) -> torch.Tensor:
    """Keep one marker per image, even for adjacent images without
    separators."""
    if grid.ndim != 2 or grid.shape[1] != 3 or grid.shape[0] == 0:
        raise ValueError("Kimi requires image_grid_thw with shape [images, 3]")
    # Temporal pooling precedes the spatial merger. Each row contributes H*W/(kh*kw) tokens.
    heights, widths = grid[:, 1], grid[:, 2]
    lengths = (heights // merge[0]) * (widths // merge[1])
    positions = torch.where(ids == placeholder)[0]
    starts = lengths.cumsum(0) - lengths
    valid = (heights % merge[0] == 0) & (widths % merge[1] == 0) & (heights > 0) & (widths > 0) & (grid[:, 0] == 1)
    if not valid.all() or lengths.sum() != positions.numel():
        raise ValueError("Kimi image grid/token mismatch")
    first = positions.index_select(0, starts.long())
    last = positions.index_select(0, (starts + lengths - 1).long())
    if not (last - first + 1 == lengths).all():
        raise ValueError("Non-contiguous Kimi image tokens")
    keep = ids != placeholder
    keep[first] = True
    return ids[keep]


def kimi_token_nll(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    multimodal: dict[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Run the compact HF forward, but score positions in Relax's expanded
    sequence."""
    if input_ids.size(0) != 1:
        raise ValueError("Kimi FSDPTurbo requires --micro-batch-size 1")
    inner = model.model
    config = inner.config
    ids = input_ids[0]
    pixels = multimodal.get("pixel_values")
    grid = multimodal.get("image_grid_thw")
    if (pixels is None) != (grid is None):
        raise ValueError("Kimi requires pixel_values and image_grid_thw together")
    if grid is not None:
        ids = compact_image_tokens(
            ids, grid, config.media_placeholder_token_id, config.vision_config.merge_kernel_size
        )
        pixels = pixels.to(device=device)
        grid = grid.to(device=device)
    elif (ids == config.media_placeholder_token_id).any():
        raise ValueError("Kimi image tokens without pixels")

    positions = torch.where(targets[0] != -100)[0]
    labels = targets[0].index_select(0, positions).to(device=device)
    positions = positions.to(device=device)

    def select_hidden(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor]:
        hidden = inputs[0]
        if hidden.shape[1] != input_ids.shape[1]:
            raise ValueError("Kimi visual feature expansion differs from the SFT token sequence")
        return (hidden.index_select(1, positions),)

    # Upstream projects every position to FP32 logits. Limit the projection itself, not just CE.
    handle = inner.language_model.lm_head.register_forward_pre_hook(select_hidden)
    try:
        compact = ids.unsqueeze(0).to(device=device)
        logits = model(
            input_ids=compact,
            attention_mask=torch.ones_like(compact),
            pixel_values=pixels,
            grid_thws=grid,
            use_cache=False,
            return_dict=True,
        ).logits
    finally:
        handle.remove()
    losses = F.cross_entropy(logits[0].float(), labels, reduction="none")
    return losses.new_zeros(targets.shape).index_copy(1, positions, losses.unsqueeze(0))


def build_kimi_turbo(args: Namespace, config: Any, dtype: torch.dtype) -> torch.nn.Module:
    from relax.engine.sft.runtime import is_sft_mode

    parallel = config.distributed
    if not is_sft_mode(args) or args.micro_batch_size != 1:
        raise ValueError("Kimi K3.1 Pro on FSDPTurbo requires SFT with --micro-batch-size 1")
    if parallel.ulysses_parallel_size != 1 or parallel.tensor_parallel_size != 1:
        raise ValueError("Kimi K3.1 Pro requires CP=TP=1")
    options = config.model
    if options.skip_weight_load or getattr(options, "mtp_num_layers", 0):
        raise ValueError("Kimi SFT requires pretrained weights and MTP disabled")

    efsdp = parallel.expert_fully_shard_parallel_size
    if efsdp < 1:
        raise ValueError("Kimi expert_fully_shard_parallel_size must be positive")
    if efsdp > 1 and parallel.expert_parallel_size <= 1:
        raise ValueError("Kimi Expert FSDP requires expert_parallel_size > 1")
    if not hasattr(config.ops, "chunk_kda"):
        raise ValueError(
            "Kimi requires the patched FSDPTurbo checkout described in configs/turbo_config/kimi_k31_pro.md"
        )

    from fsdp_turbo.fsdp_turbo import FSDPTurbo
    from fsdp_turbo.memory.recompute.recompute import register_replay_context
    from fsdp_turbo.models.kimi.kimi_k31_pro.adapter import (
        KimiK31ProTrainingModel,
        kimi_k31_pro_dsa_loss_replay_context,
    )
    from fsdp_turbo.models.kimi.kimi_k31_pro.configuration_kimi_k31_pro import KimiK31ProConfig
    from fsdp_turbo.models.kimi.kimi_k31_pro.modeling_kimi_k31_pro import get_1d_sincos_pos_embed
    from fsdp_turbo.ops import set_ops_backend_config
    from fsdp_turbo.utils.model import convert_model_dtype, set_attn_implementation

    from relax.backends.fsdp_turbo.kimi_k31_weights import load_kimi_shards
    from relax.backends.fsdp_turbo.model_utils import _apply_param_freeze
    from relax.utils.device import make_current_torch_device

    architecture = KimiK31ProConfig.from_pretrained(args.hf_checkpoint)
    text = architecture.text_config
    if not text.dsa_config or options.num_hidden_layers not in (None, text.num_hidden_layers):
        raise ValueError("Use a Kimi K3.1 Pro checkpoint with a matching KDA/DSA layer layout")
    # Native FSDP shards dimension 1 of both grouped expert matrices evenly.
    expert_width = getattr(text, "routed_expert_hidden_size", None) or text.hidden_size
    if efsdp > 1 and (expert_width % efsdp or text.moe_intermediate_size % efsdp):
        raise ValueError(f"Expert FSDP {efsdp} must divide both {expert_width} and {text.moe_intermediate_size}")
    for component in (architecture, text):
        component.__dict__.pop("quantization_config", None)
        component.use_cache = False
    set_attn_implementation(architecture, options.attn_implementation)
    text.dsa_config["implementation"] = options.dsa_implementation
    text.use_grouped_expert_matmul = getattr(options, "use_grouped_expert_matmul", True)
    text.skip_kda_recompute = getattr(options, "skip_kda_recompute", True)
    text.attn_res_implementation = getattr(options, "attn_res_implementation", "auto")
    set_ops_backend_config(config.ops)
    register_replay_context(kimi_k31_pro_dsa_loss_replay_context)
    with torch.device("meta"):
        model = KimiK31ProTrainingModel(architecture)
    model.tie_weights()
    convert_model_dtype(model, dtype)
    _apply_param_freeze(model, args)
    if any(p.requires_grad for name, p in model.named_parameters() if ".self_attn.indexer." in name):
        raise ValueError("Kimi CE-only SFT requires freezing the DSA indexer")
    turbo = FSDPTurbo(config=config, model=model)
    device = make_current_torch_device()
    turbo.model.to_empty(device="cpu" if parallel.fsdp_plan.cpu_offload else device)
    # to_empty discards this non-persistent vision buffer. It is not in the HF index.
    pos = turbo.model.vision_tower.patch_embed.pos_emb
    pos.time_weight = (
        torch.from_numpy(get_1d_sincos_pos_embed(pos.dim, pos.num_frames)).float().unsqueeze(1).to(device)
    )
    load_kimi_shards(turbo.model, args.hf_checkpoint)
    turbo.model._relax_kimi_sft = True
    return turbo
