# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""FP8 attention projections.

Materialize the contiguous QKV or Q prefix for the next kernel. Combine dY and
E5M2 packing on the way back.
"""

from typing import Any

import torch
import triton
import triton.language as tl

from .fp8_grad_join import GDN, QSA, join_e5m2


@triton.jit
def _copy_prefix(X, Y, STRIDE: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    tl.static_assert(WIDTH % BLOCK == 0)
    tile = tl.program_id(0)
    row = tile // (WIDTH // BLOCK)
    col = tile % (WIDTH // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + row * WIDTH + col, tl.load(X + row * STRIDE + col))


class _ProjectionSplit(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, mixed: torch.Tensor, sizes: tuple, quantizer: Any, head2: bool) -> tuple:
        if mixed.ndim != 3 or mixed.size(1) != 1 or mixed.shape[-1] != sum(sizes):
            raise RuntimeError("Expected packed single-sample projection")
        if mixed.dtype != torch.bfloat16 or not mixed.is_contiguous() or not mixed.is_cuda:
            raise RuntimeError("Expected contiguous CUDA BF16 projection")
        ctx.numel = mixed.numel()
        ctx.sizes = sizes
        ctx.quantizer = quantizer
        if sizes == GDN:
            packed = mixed.transpose(0, 1)
        elif sizes == QSA:
            packed = mixed.view(mixed.size(0), 1, 1, mixed.size(-1))
        else:
            raise RuntimeError("Incompatible packed split")
        if head2:
            # The paired TE GEMM wrote two contiguous BF16 matrices to this storage.
            rows = mixed.size(0)
            first, rest = mixed.view(-1).split((rows * sizes[0], rows * sum(sizes[1:])))
            shape = packed.shape[:-1]
            return first.view(*shape, sizes[0]), *rest.view(*shape, sum(sizes[1:])).split(sizes[1:], dim=-1)
        first, *tail = packed.split(sizes, dim=-1)
        if first.is_contiguous() or mixed.numel() >= 2**31:
            return first.contiguous(), *tail
        # The FP8 GEMM returns BF16. Keep the tail as views of that buffer.
        prefix = torch.empty_like(first, memory_format=torch.contiguous_format)
        _copy_prefix[(prefix.numel() // 1024,)](mixed, prefix, mixed.size(-1), sizes[0], 1024, num_warps=2)
        return prefix, *tail

    @staticmethod
    def backward(ctx: Any, *parts: torch.Tensor) -> tuple:
        # TE differentiates the original logical GEMM. It consumes dY in logical
        # column order, even when the forward epilogue stored two physical planes.
        if not 0 < ctx.numel < 2**31 or not all(
            t.is_contiguous() and t.dtype == torch.bfloat16 and not t.requires_grad for t in parts
        ):
            # Preserve ordinary autograd when the measured split layout is not available.
            result = torch.cat(parts, dim=-1).reshape(-1, 1, sum(ctx.sizes))
            return result, None, None, None
        mats = tuple(t.view(-1, w) for t, w in zip(parts, ctx.sizes, strict=True))
        value = join_e5m2(mats, ctx.quantizer)
        return value, None, None, None


def _validate_split(parent: Any, layer: Any, is_gdn: bool) -> None:
    if not hasattr(parent, "_q38_projection_split") or not hasattr(layer, "_q38_fp8_prefix"):
        raise RuntimeError("Install the matching Relax Blackwell Megatron and TE 2.18.0 projection patches")
    if parent._q38_projection_split is not None or layer._q38_fp8_prefix is not None:
        raise RuntimeError("Projection split already installed")
    if (
        layer.parallel_mode != "column"
        or not layer.sequence_parallel
        or layer.use_bias
        or tuple(layer.weight.shape) != (sum(GDN if is_gdn else QSA), 2560)
    ):
        raise ValueError("Expected an ungathered, bias-free Qwen3.8 TP2 column projection")
    if not is_gdn and (
        parent.world_size != 2
        or parent.config.num_query_groups != 2
        or parent.num_query_groups_per_partition != 1
        or not parent.config.attention_output_gate
        or getattr(parent, "_qwen_qkv_fused", False)
    ):
        raise ValueError("Expected gated QSA with one KV group per rank and native split")
    if getattr(parent.config, "_relax_qwen35_optimized", False) or (
        is_gdn and getattr(parent.config, "gdn_pre_gated_delta_rule_fusion", False)
    ):
        raise ValueError("Fused preprocessing would bypass the FP8 projection split")


def _bind(parent: Any, layer: Any, layout: tuple[int, ...], quantizer: Any) -> None:
    def split(mixed: torch.Tensor, sizes: tuple[int, ...]) -> tuple:
        if tuple(sizes) != layout:
            raise RuntimeError("Qwen3.8 projection layout changed")
        # TE uses the two-plane layout only for a full training pack (65,536 rows per TP rank).
        head2 = layer.training and mixed.size(0) == 131072
        return _ProjectionSplit.apply(mixed, layout, quantizer, head2)

    parent._q38_projection_split = split
    layer._q38_fp8_prefix = layout[0]


def install(modules: dict[str, torch.nn.Module], targets: dict[str, torch.nn.Module]) -> None:
    """Pair the layout producer and consumer only after checking all
    projections."""
    from transformer_engine.common.recipe import Float8CurrentScaling, Format
    from transformer_engine.pytorch.quantization import get_fp8_te_dtype
    from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer

    recipe = Float8CurrentScaling(fp8_format=Format.HYBRID)
    if recipe.use_power_2_scales:
        raise RuntimeError("Qwen3.8 gradient packing requires FP32 current scales")
    quantizer = Float8CurrentScalingQuantizer(get_fp8_te_dtype(recipe, False), device=torch.device("cuda"))
    splits = []
    reuse = []
    for name, layer in targets.items():
        parent, key = name.rsplit(".", 1)
        if key in ("in_proj", "linear_qkv"):
            is_gdn = key == "in_proj"
            _validate_split(modules[parent], layer, is_gdn)
            splits.append((modules[parent], layer, GDN if is_gdn else QSA))
        elif key == "linear_proj":
            if not hasattr(layer, "save_original_input"):
                raise RuntimeError("QSA output projection requires TE quantized input reuse")
            reuse.append(layer)
    for parent, layer, layout in splits:
        _bind(parent, layer, layout, quantizer)
    for layer in reuse:
        # Retain the E4M3 input from recompute until dW instead of quantizing BF16 again.
        layer.save_original_input = False
