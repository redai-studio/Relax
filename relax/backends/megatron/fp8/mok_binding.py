# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Bind routed FP8 compute to native BF16 MoK layers before distributed wrapping."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from relax.utils.logging_utils import get_logger

from . import local_mtp_layer_count


if TYPE_CHECKING:
    from argparse import Namespace

    from megatron.core.transformer.moe.megakernel.mok.backend import MoKMegakernel
    from torch import Tensor
    from torch.nn import Module


logger = get_logger(__name__)


def _routed_forward(module: MoKMegakernel, x: Tensor, prob: Tensor, top: Tensor, *params: Tensor) -> Tensor:
    import torch

    from .mok_hybrid import CompactRoutedHybrid, RoutedHybrid

    # autograd.Function.forward itself always runs with grad disabled. Capture the
    # caller's mode to distinguish the checkpoint pass from its recomputation.
    saving = torch.is_grad_enabled()
    op = CompactRoutedHybrid if saving and module._hybrid_compact else RoutedHybrid
    return op.apply(module, x, prob, top, saving, *params)


def configure_mok(
    model: Module, args: Namespace, *, post_process: bool | None = None, allow_ddp: bool = False
) -> None:
    """Keep native routing, padding, shared experts and parameter ownership."""
    options = args.moe_megakernel_backend_config or {}
    fsdp = args.use_megatron_fsdp
    if not fsdp and not (
        allow_ddp
        and getattr(args, "gradient_accumulation_fusion", False)
        and getattr(args, "use_distributed_optimizer", False)
    ):
        raise ValueError(
            "FP8 MoK DDP requires a supported model, gradient accumulation fusion and distributed optimizer"
        )
    if not (
        args.bf16
        and args.moe_megakernel_backend == "mok"
        and options.get("fsdp_bf16", False) is fsdp
        and options.get("shared_expert_mode") == "native"
        and not getattr(args, "moe_enable_ultraep", False)
    ):
        raise ValueError("FP8 MoK requires matching BF16 parameter storage, native shared experts and no UltraEP")

    import torch
    from megatron.core.transformer.mlp import MLP
    from megatron.core.transformer.moe.megakernel.mok.backend import MoKMegakernel

    language = getattr(model, "language_model", model)
    # Check the global layout. A pipeline stage may legitimately own no routed layers.
    config = getattr(language, "config", None)
    frequency = getattr(config, "moe_layer_freq", 1)
    if (getattr(config, "num_moe_experts", None) or 0) <= 0 or (
        isinstance(frequency, Sequence) and not any(frequency)
    ):
        raise ValueError("--fp8-target-modules routed-experts requires at least one MoE layer in the model")

    decoder_layers = getattr(getattr(language, "decoder", None), "layers", None)
    if decoder_layers is None:
        raise ValueError("FP8 routed experts require a Bridge language model with decoder.layers")
    layers = list(decoder_layers)
    predictions = getattr(getattr(language, "mtp", None), "layers", ())
    expected = local_mtp_layer_count(args, language, post_process=post_process)
    if len(predictions) != expected:
        raise ValueError(f"Expected {expected} local MTP layers, found {len(predictions)}")
    for prediction in predictions:
        # The multimodal provider wraps the MTP transformer in a one-layer HybridStack.
        block = prediction.mtp_model_layer
        (layer,) = getattr(block, "layers", (block,))
        layers.append(layer)

    transport = getattr(args, "mok_fp8_transport", "bf16")
    if transport not in ("bf16", "dispatch", "combine", "both"):
        raise ValueError("Expected bf16, dispatch, combine, or both for MoK FP8 transport")
    direct = getattr(args, "mok_fp8_direct", False)
    fuse_fc1 = getattr(args, "mok_fp8_fuse_fc1", False)
    overlap = getattr(args, "mok_fp8_overlap_dx_dw", False)
    graph_enabled = (
        getattr(args, "cuda_graph_impl", "none") not in (None, "none")
        or getattr(args, "enable_cuda_graph", False)
        or getattr(args, "external_cuda_graph", False)
    )
    if getattr(args, "mok_fp8_optimized", False):
        transport, direct, fuse_fc1, overlap = "both", True, True, not graph_enabled
    if direct and transport not in ("dispatch", "both"):
        raise ValueError("Direct expert packing requires FP8 dispatch")
    if overlap and graph_enabled:
        raise ValueError("MoK dX and dW overlap requires eager execution")

    compact = not fsdp and direct and transport == "both"
    if compact and not hasattr(torch.autograd.Function, "clear_saved_tensors_on_access"):
        raise ValueError("Compact MoK activations require PyTorch clear_saved_tensors_on_access")

    targets = []
    for index, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        # An absent MoK backend alone does not identify a dense layer.
        is_moe = getattr(layer, "is_moe_layer", None)
        if is_moe is False or (is_moe is None and isinstance(mlp, MLP)):
            continue
        module = getattr(mlp, "megakernel_experts", None)
        if not (
            isinstance(module, MoKMegakernel)
            and module.fsdp_bf16 == fsdp
            and (fsdp or not module.native_single_grouped_weights)
            and module.ultra_ep is None
            and (not getattr(mlp, "use_shared_expert", False) or getattr(mlp, "shared_experts", None) is not None)
            and not mlp.megakernel_fuses_shared_expert
            and all(p.dtype == torch.bfloat16 for p in module.autograd_routed_parameters)
        ):
            raise ValueError(f"Expected split BF16 MoK with native shared experts at local layer {index}")
        if any(not p.requires_grad for p in module.autograd_routed_parameters):
            raise ValueError(f"FP8 MoK does not support frozen routed expert weights at local layer {index}")
        if module.hidden_size % 128 or module.intermediate_size % 128:
            raise ValueError("FP8 MoK requires hidden and expert widths divisible by 128")
        if module.swiglu_limit is not None or module.situ_beta is not None:
            raise ValueError("FP8 MoK only supports unclamped SwiGLU")
        if not hasattr(module, "_relax_routed_forward") or not hasattr(module, "fsdp_main_grad_views"):
            raise RuntimeError("FP8 MoK requires the Relax Blackwell Megatron routed-forward patch on every worker")
        if module._relax_routed_forward is not None:
            raise RuntimeError(f"MoK already has a routed forward override at local layer {index}")
        targets.append(module)

    # The MTP stack can reuse decoder layer numbers. Each layer needs its own cache.
    if len(set(targets)) != len(targets):
        raise ValueError("FP8 MoK requires one distinct routed module per MoE layer")
    for module in targets:
        module._hybrid_dispatch = transport in ("dispatch", "both")
        module._hybrid_combine = transport in ("combine", "both")
        module._hybrid_direct = direct
        module._hybrid_compact = compact
        module._hybrid_fuse_fc1 = fuse_fc1
        module._hybrid_overlap_dx_dw = overlap
        module._hybrid_dx_stream = None
        module._relax_routed_forward = _routed_forward
    model._relax_fp8_mok_count = len(targets)
    logger.info(
        "MoK HYBRID transport=%s direct=%s fuse_forward_fc1=%s overlap_dx_dw=%s", transport, direct, fuse_fc1, overlap
    )
    logger.info("FP8 HYBRID MoK on %d local MoE layers", len(targets))
