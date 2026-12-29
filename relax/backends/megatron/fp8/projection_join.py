# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""FP8 attention projections.

Materialize the contiguous QKV or Q prefix for the next kernel. Combine dY and
E5M2 packing on the way back.
"""

from collections.abc import Callable
from functools import partial
from typing import Any

import torch
import triton
import triton.language as tl

from .fp8_grad_join import join_e5m2
from .precision import ProjectionLayout


@triton.jit
def _copy_prefix(X, Y, STRIDE: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    tl.static_assert(WIDTH % BLOCK == 0)
    tile = tl.program_id(0)
    row = tile // (WIDTH // BLOCK)
    col = tile % (WIDTH // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + row * WIDTH + col, tl.load(X + row * STRIDE + col))


class _ProjectionSplit(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        mixed: torch.Tensor,
        sizes: tuple,
        quantizer: Any,
        two_planes: bool,
        kv_groups: int | None,
        stats: Any = None,
    ) -> tuple:
        groups = kv_groups or 1
        ctx.kv_groups = kv_groups
        if mixed.ndim != 3 or mixed.size(1) != 1 or mixed.shape[-1] != groups * sum(sizes):
            raise RuntimeError("Expected packed single-sample projection")
        if mixed.dtype != torch.bfloat16 or not mixed.is_contiguous() or not mixed.is_cuda:
            raise RuntimeError("Expected contiguous CUDA BF16 projection")
        ctx.set_materialize_grads(False)
        ctx.stats = stats
        ctx.numel = mixed.numel()
        ctx.sizes = sizes
        ctx.quantizer = quantizer
        ctx.width = mixed.size(-1)
        if kv_groups is None:
            packed = mixed.transpose(0, 1)
        else:
            packed = mixed.view(mixed.size(0), 1, groups, sum(sizes))
        if two_planes:
            if stats is not None:
                stats.split_gemms["GDN" if kv_groups is None else "QSA"] += 1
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
        _copy_prefix[(prefix.numel() // 1024,)](packed, prefix, packed.size(-1), sizes[0], 1024, num_warps=2)
        return prefix, *tail

    @staticmethod
    def backward(ctx: Any, *parts: torch.Tensor | None) -> tuple:
        no_grad = (None,) * (len(ctx.needs_input_grad) - 1)
        if any(t is None for t in parts):
            # Unused branches still occupy their original columns in the input gradient.
            ref = next((t for t in parts if t is not None), None)
            if ref is None:
                return None, *no_grad
            parts = tuple(
                t if t is not None else ref.new_zeros((*ref.shape[:-1], width))
                for t, width in zip(parts, ctx.sizes, strict=True)
            )
        # TE differentiates the original logical GEMM. It consumes dY in logical
        # column order, even when the forward epilogue stored two physical planes.
        if not 0 < ctx.numel < 2**31 or not all(
            t.is_contiguous() and t.dtype == torch.bfloat16 and not t.requires_grad for t in parts
        ):
            # Preserve ordinary autograd when the measured split layout is not available.
            result = torch.cat(parts, dim=-1).reshape(-1, 1, ctx.width)
            return result, *no_grad
        mats = tuple(t.view(-1, w) for t, w in zip(parts, ctx.sizes, strict=True))
        value = join_e5m2(mats, ctx.quantizer, groups=ctx.kv_groups or 1)
        if ctx.stats is not None:
            ctx.stats.completed["GDN" if ctx.kv_groups is None else "QSA"] += 1
        return value, *no_grad


def _validate_split(
    parent: Any, layer: Any, layout: ProjectionLayout, is_gdn: bool
) -> tuple[tuple[int, ...], int | None]:
    from transformer_engine.pytorch.module.linear import LinearFwdArgs

    if not hasattr(layer, "_relax_fp8_projection") or not hasattr(LinearFwdArgs, "all_gather_gemm"):
        raise RuntimeError("Install the matching Relax Blackwell Megatron and TE 2.18.0 projection patches")
    if layer._relax_fp8_projection is not None:
        raise RuntimeError("Projection split already installed")
    widths = layout.gdn if is_gdn else layout.qsa
    groups = 1 if is_gdn else layout.qsa_groups
    if widths[0] % 1024 or any(w <= 0 or w % 8 for w in widths) or groups < 1:
        raise ValueError("Packed gradients require an aligned prefix and four 8-aligned splits")
    shape = (groups * sum(widths), layout.hidden_size)
    if (
        layer.parallel_mode != "column"
        or layer.tp_size != layout.tp_size
        or layer.sequence_parallel != (layout.tp_size > 1)
        or layer.use_bias
        or tuple(layer.weight.shape) != shape
    ):
        raise ValueError(f"Expected an ungathered, bias-free column projection with shape {shape}")
    if not is_gdn and (
        parent.world_size != layout.tp_size
        or parent.config.num_query_groups != groups * layout.tp_size
        or parent.num_query_groups_per_partition != groups
        or not parent.config.attention_output_gate
        or getattr(parent, "_qwen_qkv_fused", False)
    ):
        raise ValueError(f"Expected gated QSA with {groups} KV groups per rank and native split")
    if getattr(parent.config, "_relax_qwen35_optimized", False) or (
        is_gdn and getattr(parent.config, "gdn_pre_gated_delta_rule_fusion", False)
    ):
        raise ValueError("Fused preprocessing would bypass the FP8 projection split")
    return widths, None if is_gdn else groups


def _prefix_gemm(
    prefix: int, args: Any, weight: Any, local: Any, gathered: Any, work: Any, split_acc: bool
) -> torch.Tensor:
    """Overlap TP2 input gathering with the local rows of the QKV or Q
    prefix."""
    from transformer_engine.pytorch.cpp_extensions import general_gemm
    from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer

    if args.activation_dtype != torch.bfloat16 or not all(
        isinstance(q, Float8CurrentScalingQuantizer) and q.dtype.name == "kFloat8E4M3"
        for q in (args.input_quantizer, args.weight_quantizer)
    ):
        raise RuntimeError("TP2 split projections require current-scaled E4M3 and BF16 output")

    width, hidden = args.weight.shape
    rank = torch.distributed.get_rank(group=args.tp_group)
    x = local._data.view(-1, hidden)
    rows = 2 * x.size(0)
    result = torch.empty((rows, width), device=x.device, dtype=torch.bfloat16)
    front, rest = result.view(-1).split((rows * prefix, rows * (width - prefix)))
    front = front.view(rows, prefix).chunk(2)
    rest = rest.view(rows, width - prefix)

    def view(quantizer: Any, parent: Any, data: torch.Tensor) -> Any:
        # A slice reuses the current scale of the entire parent tensor.
        operand = quantizer.create_tensor_from_data(data, fake_dtype=torch.bfloat16, internal=True)
        operand._scale_inv = parent._scale_inv
        return operand

    def matmul(w: Any, activation: Any, out: torch.Tensor) -> None:
        general_gemm(w, activation, out_dtype=torch.bfloat16, out=out, use_split_accumulator=split_acc)

    w_main = view(args.weight_quantizer, weight, weight._data[:prefix])
    w_rest = view(args.weight_quantizer, weight, weight._data[prefix:])
    matmul(w_main, view(args.input_quantizer, local, x), front[rank])
    work.wait()
    total = gathered._data.view(rows, hidden)
    remote = view(args.input_quantizer, gathered, total.chunk(2)[1 - rank])
    matmul(w_main, remote, front[1 - rank])
    matmul(w_rest, view(args.input_quantizer, gathered, total), rest)
    return result


def _project(
    layer: torch.nn.Module,
    x: torch.Tensor,
    *,
    widths: tuple[int, ...],
    kv_groups: int | None,
    quantizer: Any,
    stats: Any = None,
) -> tuple[torch.Tensor, Callable]:
    """Keep the output layout local to this invocation, including during
    recomputation."""
    two_planes = False

    def gemm(*args: Any) -> torch.Tensor:
        nonlocal two_planes
        result = _prefix_gemm(widths[0], *args)
        two_planes = True
        return result

    def split(mixed: torch.Tensor, sizes: tuple[int, ...]) -> tuple:
        if tuple(sizes) != widths:
            raise RuntimeError("Projection layout changed")
        return _ProjectionSplit.apply(mixed, widths, quantizer, two_planes, kv_groups, stats)

    # Limit the extra TP2 GEMM launches to the validated 128K training pack.
    if layer.tp_size == 2 and kv_groups in (None, 1) and layer.training and x.shape == (65536, 1, layer.in_features):
        mixed, _ = layer(x, all_gather_gemm=gemm)
    else:
        mixed, _ = layer(x)
    return mixed, split


def install(
    modules: dict[str, torch.nn.Module],
    targets: dict[str, torch.nn.Module],
    *,
    layout: ProjectionLayout,
    allow_layer_norm_linear: bool = False,
    stats: Any = None,
) -> None:
    """Pair the layout producer and consumer only after checking all
    projections."""
    from transformer_engine import pytorch as te
    from transformer_engine.common.recipe import Float8CurrentScaling, Format
    from transformer_engine.pytorch.quantization import get_fp8_te_dtype
    from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer

    recipe = Float8CurrentScaling(fp8_format=Format.HYBRID)
    if recipe.use_power_2_scales:
        raise RuntimeError("FP8 gradient packing requires FP32 current scales")
    quantizer = Float8CurrentScalingQuantizer(get_fp8_te_dtype(recipe, False), device=torch.device("cuda"))
    splits = []
    reuse = []
    for name, layer in targets.items():
        if not allow_layer_norm_linear and not isinstance(layer, te.Linear):
            raise TypeError("Packed FP8 projections require TE Linear")
        parent, key = name.rsplit(".", 1)
        if key in ("in_proj", "linear_qkv"):
            widths, groups = _validate_split(modules[parent], layer, layout, is_gdn=key == "in_proj")
            splits.append((layer, widths, groups))
        elif key == "linear_proj" and layout.reuse_qsa_output_proj_input:
            if not hasattr(layer, "save_original_input"):
                raise RuntimeError("QSA output projection requires TE quantized input reuse")
            reuse.append(layer)
    for layer, widths, kv_groups in splits:
        layer._relax_fp8_projection = partial(
            _project, widths=widths, kv_groups=kv_groups, quantizer=quantizer, stats=stats
        )
    for layer in reuse:
        # Retain the E4M3 input from recompute until dW instead of quantizing BF16 again.
        layer.save_original_input = False
