# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""FP8 attention projections.

Materialize the contiguous QKV or Q prefix for the next kernel. Combine dY and
E5M2 packing on the way back.
"""

import os
from collections import Counter
from typing import Any

import torch
import triton
import triton.language as tl

from .fp8_grad_join import join_e5m2


GDN = (5120, 3072, 24, 24)
QSA = (3072, 3072, 256, 256)


@triton.jit
def _copy_prefix(X, Y, STRIDE: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    tl.static_assert(WIDTH % BLOCK == 0)
    tile = tl.program_id(0)
    row = tile // (WIDTH // BLOCK)
    col = tile % (WIDTH // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + row * WIDTH + col, tl.load(X + row * STRIDE + col))


class ProjectionStats:
    def __init__(self, decoder_numbers: tuple[int, ...]) -> None:
        self.decoder_numbers = decoder_numbers
        self.gdn_indices = tuple(i for i, number in enumerate(decoder_numbers) if number % 4 != 0)
        self.attached = Counter()
        self.completed = Counter()
        self.split_gemms = Counter()
        self.mtp_calls = Counter()

    def observe_mtp(self, name: str, layer: Any) -> None:
        """Count TE's actual execution mode, independent of the requested
        recipe."""

        def record(module: Any, inputs: tuple, output: Any) -> None:
            mode = "fp8" if module.fp8 else "bf16"
            self.mtp_calls[f"{name}.{mode}"] += 1

        layer.register_forward_hook(record)

    def take_counts(self) -> dict:
        report = dict(attached=dict(self.attached), completed=dict(self.completed), split_gemms=dict(self.split_gemms))
        report["mtp_calls"] = dict(self.mtp_calls)
        self.mtp_calls.clear()
        self.completed.clear()
        self.split_gemms.clear()
        return report


class _ProjectionSplit(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, mixed: torch.Tensor, sizes: tuple, quantizer: Any, stats: ProjectionStats, head2: bool
    ) -> tuple:
        if mixed.ndim != 3 or mixed.size(1) != 1 or mixed.shape[-1] != sum(sizes):
            raise RuntimeError("Expected packed single-sample projection")
        if mixed.dtype != torch.bfloat16 or not mixed.is_contiguous() or not mixed.is_cuda:
            raise RuntimeError("Expected contiguous CUDA BF16 projection")
        ctx.stats = stats
        ctx.sizes = sizes
        ctx.quantizer = quantizer
        if sizes == GDN:
            packed = mixed.transpose(0, 1)
        elif sizes == QSA:
            packed = mixed.view(mixed.size(0), 1, 1, mixed.size(-1))
        else:
            raise RuntimeError("Incompatible packed split")
        if head2:
            stats.split_gemms["GDN" if sizes == GDN else "QSA"] += 1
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
        name = "GDN" if ctx.sizes == GDN else "QSA"
        if not all(t.is_contiguous() and t.dtype == torch.bfloat16 and not t.requires_grad for t in parts):
            # Preserve ordinary autograd when the measured split layout is not available.
            ctx.stats.completed[name + "_fallback"] += 1
            result = torch.cat(parts, dim=-1).reshape(-1, 1, sum(ctx.sizes))
            return result, None, None, None, None
        mats = tuple(t.view(-1, w) for t, w in zip(parts, ctx.sizes, strict=True))
        value = join_e5m2(mats, ctx.quantizer)
        ctx.stats.completed[name] += 1
        return value, None, None, None, None


def _bind(parent: Any, is_gdn: bool, quantizer: Any, stats: ProjectionStats) -> None:
    if not is_gdn and (
        parent.world_size != 2
        or parent.config.num_query_groups != 2
        or parent.num_query_groups_per_partition != 1
        or not parent.config.attention_output_gate
    ):
        raise RuntimeError("Expected TP2 and gated QSA with one KV group per rank")
    if parent.config.context_parallel_size != 1:
        raise RuntimeError("CP1 required")

    layer = parent.in_proj if is_gdn else parent.linear_qkv
    enabled = os.environ.get("Q38_TE_FP8_HEAD2", "1") == "1"
    if enabled:
        if not hasattr(layer, "_q38_head2"):
            raise RuntimeError("Qwen3.8 FP8 split projections require the Relax TE 2.18.0 patch on every worker")
        if getattr(parent, "_qwen_qkv_fused", False):
            raise RuntimeError("Q38 head2 requires the matching TE worker and native QSA split")
        if getattr(parent.config, "_relax_qwen35_optimized", False) or (
            is_gdn and getattr(parent.config, "gdn_pre_gated_delta_rule_fusion", False)
        ):
            raise RuntimeError("Q38 head2 requires the registered projection split")
        keep_x = os.environ.get("Q38_TE_FP8_CACHE_X") == "1"
        if keep_x:
            layer.save_original_input = False
        layer._q38_head2 = ((GDN if is_gdn else QSA)[0], keep_x)

    def split(mixed: torch.Tensor, sizes: tuple) -> tuple:
        if tuple(sizes) != (GDN if is_gdn else QSA):
            raise RuntimeError("Projection layout changed")
        head2 = enabled and layer.training and mixed.size(0) == 131072
        return _ProjectionSplit.apply(mixed, tuple(sizes), quantizer, stats, head2)

    # The pinned MCore split sites delegate to this instance alone.
    parent._q38_projection_split = split
    parent._q38_projection_stats = stats


def install(model: Any, plan: dict, decoder_numbers: tuple[int, ...], expected: dict[str, int]) -> None:
    from transformer_engine.common.recipe import Float8CurrentScaling, Format
    from transformer_engine.pytorch.quantization import get_fp8_te_dtype
    from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer

    recipe = Float8CurrentScaling(fp8_format=Format.HYBRID)
    if recipe.use_power_2_scales:
        raise RuntimeError("The measured tensorwise quantizer requires FP32 scales")
    quantizer = Float8CurrentScalingQuantizer(get_fp8_te_dtype(recipe, False), device=torch.device("cuda"))
    stats = ProjectionStats(decoder_numbers)
    modules = dict(model.named_modules())
    for name, precision in plan.items():
        if "mtp" in name.split(".") and name.rsplit(".", 1)[-1] in ("linear_qkv", "linear_proj", "h_proj", "e_proj"):
            stats.observe_mtp(name.rsplit(".", 1)[-1], modules[name])
        if precision != "fp8_tensorwise_hybrid":
            continue
        parent, key = name.rsplit(".", 1)
        layer = modules[name]
        if key == "linear_proj":
            if not layer.save_original_input:
                raise RuntimeError("Unexpected input reuse control")
            layer.save_original_input = False
            stats.attached[key] += 1
        if key in ("in_proj", "linear_qkv"):
            if layer.parallel_mode != "column" or not layer.sequence_parallel or layer.use_bias:
                raise RuntimeError("Expected bias-free SP column projection")
            _bind(modules[parent], key == "in_proj", quantizer, stats)
            stats.attached[key] += 1
    if stats.attached != {key: expected[key] for key in ("linear_proj", "in_proj", "linear_qkv")}:
        raise RuntimeError(f"Unexpected TP2 PP2 plan {stats.attached}")
