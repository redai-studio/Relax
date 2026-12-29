# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Single-GPU checks for packed Qwen3.8 projections and FP8 gradient order."""

from collections.abc import Iterator
from math import prod

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires one CUDA GPU with FP8 support")
@pytest.mark.parametrize(
    "sizes,axes,head2",
    [
        pytest.param((5120, 3072, 24, 24), (1, 32), False, id="gdn-prefix-copy"),
        pytest.param((5120, 3072, 24, 24), (1, 32), True, id="gdn-two-plane"),
        pytest.param((3072, 3072, 256, 256), (32, 1, 1), False, id="qsa-prefix-copy"),
        pytest.param((3072, 3072, 256, 256), (32, 1, 1), True, id="qsa-two-plane"),
        pytest.param((2048, 2048, 256, 256), (32, 1, 2), False, id="qwen4-qsa-two-kv-groups"),
    ],
)
def test_qwen38_fp8_projections_preserve_logical_order(
    sizes: tuple[int, ...], axes: tuple[int, ...], head2: bool
) -> None:
    from transformer_engine.common.recipe import Float8CurrentScaling, Format
    from transformer_engine.pytorch.quantization import get_fp8_te_dtype, is_fp8_available
    from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer, Float8Tensor

    from relax.backends.megatron.fp8.projection_join import _ProjectionSplit

    if not is_fp8_available():
        pytest.skip("Transformer Engine requires an FP8-capable GPU")

    recipe = Float8CurrentScaling(fp8_format=Format.HYBRID)
    dtype = get_fp8_te_dtype(recipe, fprop_tensor=False)
    logical = torch.arange(prod(axes) * sum(sizes), device="cuda").remainder(251).to(torch.bfloat16).view(32, 1, -1)
    quantizer = Float8CurrentScalingQuantizer(dtype, device=logical.device)
    expected = logical.view(*axes, -1).split(sizes, dim=-1)
    if head2:
        # The first plane holds every row of QKV (GDN) or Q (QSA) before the remaining columns.
        first, rest = logical[..., : sizes[0]], logical[..., sizes[0] :]
        mixed = torch.cat((first.flatten(), rest.flatten())).view_as(logical)
    else:
        mixed = logical.detach()
    mixed.requires_grad_()
    kv_groups = axes[-1] if len(axes) == 3 else None
    parts = _ProjectionSplit.apply(mixed, sizes, quantizer, head2, kv_groups)
    assert parts[0].is_contiguous()
    for actual, reference in zip(parts, expected, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    # The fourth branch sets the joint amax to 56, making the E5M2 scale exactly 1024.
    gradients = tuple(
        ((torch.arange(part.numel(), device="cuda") % 15 - 7) * (2**i)).to(torch.bfloat16).view_as(part)
        for i, part in enumerate(expected)
    )
    (actual_grad,) = torch.autograd.grad(parts, mixed, gradients)
    reference_grad = quantizer(torch.cat(gradients, dim=-1).reshape_as(logical))
    assert isinstance(actual_grad, Float8Tensor)
    torch.testing.assert_close(
        actual_grad.get_metadata()["fp8_scale_inv"].reshape(()),
        reference_grad.get_metadata()["fp8_scale_inv"].reshape(()),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(actual_grad.dequantize(), reference_grad.dequantize(), rtol=0, atol=0)

    # Omit an interior branch so a misplaced or missing zero block changes the following columns.
    partial = _ProjectionSplit.apply(mixed, sizes, quantizer, head2, kv_groups)
    (partial_grad,) = torch.autograd.grad((partial[0], *partial[2:]), mixed, (gradients[0], *gradients[2:]))
    expected_parts = (gradients[0], torch.zeros_like(gradients[1]), *gradients[2:])
    expected_grad = quantizer(torch.cat(expected_parts, dim=-1).reshape_as(logical))
    torch.testing.assert_close(partial_grad.dequantize(), expected_grad.dequantize(), rtol=0, atol=0)


@pytest.fixture
def model_parallel_rng(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    from megatron.core.tensor_parallel import random as tp_random

    # Isolate the whole tracker. Restoring empty states alone marks it initialized.
    monkeypatch.setattr(tp_random, "_CUDA_RNG_STATE_TRACKER", None)
    monkeypatch.setattr(tp_random, "_CUDA_RNG_STATE_TRACKER_INITIALIZED", False)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        tp_random.model_parallel_cuda_manual_seed(0, tp_rank=0, ep_rank=0, etp_rank=0)
        yield


@pytest.mark.usefixtures("model_parallel_rng")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires one CUDA GPU for Transformer Engine linears")
@pytest.mark.parametrize("last_chunk", ["tmL", "tm", "L"])
def test_fp8_attention_across_shared_virtual_pipeline_config(last_chunk: str) -> None:
    from argparse import Namespace

    from megatron.core.extensions.transformer_engine import TELinear
    from megatron.core.quantization.utils import get_quant_config_or_none
    from megatron.core.transformer.transformer_config import TransformerConfig
    from torch import nn

    from relax.backends.megatron.fp8.precision import configure_projections

    config = TransformerConfig(
        num_layers=4,
        hidden_size=128,
        num_attention_heads=4,
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.bfloat16,
        virtual_pipeline_model_parallel_size=2,
        params_dtype=torch.bfloat16,
        bf16=True,
    )

    def attention_layer(*names: str) -> nn.Module:
        layer = nn.Module()
        layer.self_attention = nn.Module()
        for name in names:
            projection = TELinear(
                128,
                128,
                parallel_mode=None,
                config=config,
                init_method=nn.init.normal_,
                bias=False,
                skip_bias_add=False,
                skip_weight_param_allocation=False,
            )
            layer.self_attention.add_module(name, projection)
        return layer

    args = Namespace(bf16=True, enable_mtp_training=True, mtp_num_layers=2, mtp_use_repeated_layer=True)
    pending = []
    first = nn.Module()
    first.config = config
    first.decoder = nn.Module()
    first.decoder.layers = nn.ModuleList([attention_layer("in_proj", "out_proj")])
    configure_projections(first, args, post_process=False, projection_chunks=pending)
    assert config.quant_recipe is None

    last = nn.Module()
    last.config = config
    last.decoder = nn.Module()
    last.decoder.layers = nn.ModuleList()
    # Keep the standard layout as coverage for providers without mtp_process.
    if last_chunk != "tmL":
        last.mtp_process = "m" in last_chunk
    if "t" in last_chunk:
        last.decoder.layers.append(attention_layer("linear_qkv", "linear_proj"))
        last.mtp = nn.Module()
        last.mtp.layers = nn.ModuleList([nn.Module()])
        last.mtp.layers[0].mtp_model_layer = attention_layer("linear_qkv", "linear_proj")
    configure_projections(last, args, post_process="L" in last_chunk, projection_chunks=pending)

    # Bridge finalizes each chunk against its own local names before MFSDP wrapping.
    for chunk in (first, last):
        for name, module in chunk.named_modules():
            if isinstance(module, TELinear):
                assert module.will_execute_quantized(False)
                module.finish_init(get_quant_config_or_none(name, config.quant_recipe))
                assert module.will_execute_quantized(False)
    assert get_quant_config_or_none("decoder.layers.0.mlp.linear_fc1", config.quant_recipe) is None
