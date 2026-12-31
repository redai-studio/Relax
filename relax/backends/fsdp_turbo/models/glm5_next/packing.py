# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""GLM-5.3-Flash (glm5_next) SFT document packing attention isolation."""

from typing import Any

import torch

from relax.backends.fsdp_turbo.packed_model import _bind, _decoder_layout


_CU_SEQLENS_CACHE: dict[tuple[tuple[int, ...], torch.device], torch.Tensor] = {}


def _cached_cu_seqlens(offsets: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Reuse per-pack ``cu_seqlens`` tensors across layers and recompute."""
    key = (offsets, device)
    cached = _CU_SEQLENS_CACHE.get(key)
    if cached is None:
        if len(_CU_SEQLENS_CACHE) >= 8:
            _CU_SEQLENS_CACHE.clear()
        cached = torch.tensor(offsets, dtype=torch.int64, device=device)
        _CU_SEQLENS_CACHE[key] = cached
    return cached


def _causal_conv1d_uses_ascendc() -> bool:
    try:
        from fsdp_turbo.ops.npu import causal_conv1d as npu_conv

        return getattr(npu_conv, "_CAUSAL_CONV1D_BACKEND", None) == "ascendc"
    except ImportError:
        return False


def _resolve_cu_seqlens_mode(model: Any) -> tuple[bool, bool]:
    """Return ``(cu_on_host, pass_cu_seqlens_cpu)`` for KDA varlen packing.

    When both AscendC causal_conv1d and AscendC chunk_kda are active, both
    consume host offsets directly so keeping ``cu_seqlens`` on CPU eliminates
    per-layer D2H synchronization. When only chunk_kda is AscendC, keep
    ``cu_seqlens`` on device and also pass a cached CPU copy for KDA.
    """
    kda_is_ascendc = getattr(model, "_relax_glm5_kda_backend", None) == "ascendc"
    conv_is_ascendc = _causal_conv1d_uses_ascendc()
    cu_on_host = kda_is_ascendc and conv_is_ascendc
    pass_cu_cpu = kda_is_ascendc and not cu_on_host
    return cu_on_host, pass_cu_cpu


def _glm5_linear_attn_forward(self, original, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    layout = kwargs.get("sft_packing_layout") or _decoder_layout.get()
    clean_kwargs = {k: v for k, v in kwargs.items() if not k.startswith("sft_")}
    if layout is None or len(layout.lengths) == 1:
        return original(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **clean_kwargs)
    clean_kwargs.pop("cu_seqlens", None)
    clean_kwargs.pop("cu_seqlens_cpu", None)
    if getattr(self, "_relax_glm5_varlen_kda", True) and cache_params is None:
        target_device = (
            torch.device("cpu") if getattr(self, "_relax_glm5_host_cu_seqlens", False) else hidden_states.device
        )
        cu_seqlens = _cached_cu_seqlens(layout.offsets, target_device)
        extra_kwargs: dict[str, Any] = {}
        if (
            getattr(self, "_relax_glm5_pass_cu_seqlens_cpu", False)
            and getattr(self, "causal_conv1d_implementation", None) == "triton"
        ):
            extra_kwargs["cu_seqlens_cpu"] = _cached_cu_seqlens(layout.offsets, torch.device("cpu"))
        return original(
            hidden_states,
            cache_params=None,
            attention_mask=attention_mask,
            cu_seqlens=cu_seqlens,
            **extra_kwargs,
            **clean_kwargs,
        )
    outputs = []
    for a, b in zip(layout.local_offsets[:-1], layout.local_offsets[1:]):
        outputs.append(
            original(
                hidden_states[:, a:b].contiguous(),
                cache_params=cache_params,
                attention_mask=None if attention_mask is None else attention_mask[:, a:b].contiguous(),
                **clean_kwargs,
            )
        )
    return torch.cat(outputs, dim=1)


def _slice_glm5_attention_mask(attention_mask: torch.Tensor | None, a: int, b: int) -> torch.Tensor | None:
    if attention_mask is None:
        return None
    if attention_mask.ndim == 2:
        return attention_mask[:, a:b].contiguous()
    if attention_mask.ndim == 4:
        return attention_mask[:, :, a:b, a:b].contiguous()
    raise ValueError(f"Unsupported GLM-5 attention_mask rank {attention_mask.ndim} for document packing")


def _glm5_dsa_forward(
    self, original, hidden_states, attention_mask=None, past_key_values=None, prev_topk_indices=None, **kwargs
):
    layout = kwargs.get("sft_packing_layout") or _decoder_layout.get()
    clean_kwargs = {k: v for k, v in kwargs.items() if not k.startswith("sft_")}
    if layout is None or len(layout.lengths) == 1:
        return original(
            hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            prev_topk_indices=prev_topk_indices,
            **clean_kwargs,
        )
    total_local = layout.local_offsets[-1]
    if prev_topk_indices is not None and prev_topk_indices.shape[1] != total_local:
        raise ValueError(
            f"GLM-5 packed prev_topk_indices length {prev_topk_indices.shape[1]} "
            f"does not match packed sequence length {total_local}"
        )
    outputs = []
    topks = []
    for a, b in zip(layout.local_offsets[:-1], layout.local_offsets[1:]):
        doc_kwargs = dict(clean_kwargs)
        pos = doc_kwargs.get("position_ids")
        if isinstance(pos, torch.Tensor) and pos.shape[-1] == total_local:
            doc_kwargs["position_ids"] = torch.arange(b - a, device=hidden_states.device, dtype=pos.dtype).unsqueeze(0)
        out, _, doc_topk = original(
            hidden_states[:, a:b].contiguous(),
            attention_mask=_slice_glm5_attention_mask(attention_mask, a, b),
            past_key_values=past_key_values,
            prev_topk_indices=None if prev_topk_indices is None else prev_topk_indices[:, a:b].contiguous(),
            **doc_kwargs,
        )
        outputs.append(out)
        if doc_topk is not None:
            topks.append(doc_topk)
    if topks and len(topks) != len(outputs):
        raise ValueError(
            f"Inconsistent GLM-5 DSA top-k outputs across packed documents: "
            f"got {len(topks)} tensors for {len(outputs)} documents"
        )
    return torch.cat(outputs, dim=1), None, (torch.cat(topks, dim=1) if topks else None)


def install_glm5_next_packing(turbo: Any, args: Any) -> None:
    """Install GLM-5.3-Flash KDA/DSA document isolation after FSDP wrapping."""
    from torch.distributed.fsdp import FSDPModule

    from relax.backends.fsdp_turbo.sft_options import get_sft_model_options
    from relax.engine.sft.runtime import is_sft_mode

    model = turbo.model
    config = turbo.config
    if not is_sft_mode(args):
        raise ValueError("GLM-5.3-Flash document packing currently supports SFT only")
    if args.micro_batch_size != 1 and not config.relax_performance.uses_global_sft_plan:
        raise ValueError("Local document packing requires MBS1; use length rounds for multiple packs per microbatch")
    if not args.calculate_per_token_loss or get_sft_model_options(model).packed_token_nll is None:
        raise ValueError("GLM-5.3-Flash SFT document packing requires per-token loss and packed supervised projection")
    raw_cli_cp = getattr(args, "context_parallel_size", 1)
    cli_cp = 1 if raw_cli_cp is None else int(raw_cli_cp)
    if (
        config.distributed.tensor_parallel_size != 1
        or config.distributed.ulysses_parallel_size != 1
        or getattr(config.distributed, "kv_allgather_parallel_size", 1) != 1
        or cli_cp != 1
    ):
        raise ValueError("GLM-5.3-Flash document packing currently requires TP=CP=1 (both Turbo config and CLI)")
    if not getattr(model, "_relax_packing_context_installed", False):
        raise RuntimeError("Packing context must be installed before activation checkpoint wrapping")

    layers = list(model.model.language_model.layers)
    for layer in layers:
        module = getattr(layer, "self_attn", None)
        if module is None:
            continue
        for child_name, child in module.named_modules():
            if child_name and isinstance(child, FSDPModule):
                raise ValueError(f"Packing cannot loop over nested FSDP boundary self_attn.{child_name}")

    cu_on_host, pass_cu_cpu = _resolve_cu_seqlens_mode(model)
    for layer in layers:
        module = getattr(layer, "self_attn", None)
        if module is None:
            continue
        block_type = getattr(layer, "block_type", None)
        if block_type == "linear_attention":
            module._relax_glm5_varlen_kda = True
            module._relax_glm5_host_cu_seqlens = cu_on_host
            module._relax_glm5_pass_cu_seqlens_cpu = pass_cu_cpu
            _bind(module, _glm5_linear_attn_forward)
        elif block_type == "deepseek_sparse_attention":
            _bind(module, _glm5_dsa_forward)
        else:
            raise ValueError(f"Unsupported GLM-5.3-Flash block_type for document packing: {block_type!r}")
