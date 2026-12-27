# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""GPU regressions for Qwen3.8's selective projection precision."""

from argparse import Namespace

import pytest
import torch


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires an FP8-capable CUDA GPU")


@pytest.fixture
def recipe() -> str:
    return "mxfp8"


@pytest.fixture
def runtime(tmp_path, recipe):
    import torch.distributed as dist
    import transformer_engine.pytorch as te
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.transformer_config import TransformerConfig

    check = te.is_nvfp4_available if recipe == "nvfp4" else te.is_mxfp8_available
    available, reason = check(return_reason=True)
    if not available:
        pytest.skip(reason)
    dist.init_process_group("nccl", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1)
    parallel_state.initialize_model_parallel()
    model_parallel_cuda_manual_seed(1234)
    config = TransformerConfig(
        num_layers=1,
        hidden_size=2560,
        num_attention_heads=20,
        params_dtype=torch.bfloat16,
        bf16=True,
        fp8=None if recipe == "nvfp4" else "e4m3",
        fp8_recipe="mxfp8",
        fp4="e2m1" if recipe == "nvfp4" else None,
        gradient_accumulation_fusion=False,
        add_bias_linear=False,
    )
    yield config
    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

    FP8GlobalStateManager.reset()
    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()


def _args(primary_fp8=False, recipe="mxfp8") -> Namespace:
    return Namespace(
        fp8=None if recipe == "nvfp4" else "e4m3",
        fp8_recipe="mxfp8",
        fp4="e2m1" if recipe == "nvfp4" else None,
        fp4_recipe="nvfp4",
        bf16=True,
        fp8_param_gather=primary_fp8,
        use_distributed_optimizer=True,
        reuse_grad_buf_for_mxfp8_param_ag=primary_fp8,
    )


@pytest.fixture
def precision_context(runtime):
    from megatron.core.fp4_utils import get_fp4_context
    from megatron.core.fp8_utils import get_fp8_context

    return get_fp4_context(runtime) if runtime.fp4 else get_fp8_context(runtime)


def test_qwen38_nvfp4_fused_rejects_misscaled_4over6_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    from megatron.core.utils import get_te_version
    from transformer_engine.common import recipe

    from relax.models.qwen3_8.precision import configure_precision

    if get_te_version().release[:2] != (2, 18) or not hasattr(recipe.NVFP4BlockScaling, "nvfp4_4over6"):
        pytest.skip("Requires the TE 2.18 grouped NVFP4 4over6 implementation")
    import transformer_engine_torch as tex

    if tex.get_cublasLt_version() < 130400:
        pytest.skip("Fused NVFP4 grouped GEMM requires cuBLASLt 13.4+")
    # TE reads its recipe defaults at import time. Supply the real recipe constructed with the affected settings.
    scaling = recipe.NVFP4BlockScaling(nvfp4_4over6="weights", nvfp4_4over6_e4m3_use_256="weights")
    monkeypatch.setattr(recipe, "NVFP4BlockScaling", lambda: scaling)
    monkeypatch.setenv("NVTE_GROUPED_LINEAR_USE_FUSED_GROUPED_GEMM", "1")
    with pytest.raises(ValueError, match="NVTE_NVFP4_4OVER6_E4M3_USE_256"):
        configure_precision(torch.nn.Module(), _args(recipe="nvfp4"))


@pytest.mark.parametrize("recipe", ["mxfp8", "nvfp4"])
def test_qwen38_gdn_tp4_shard_preserves_forward_and_backward(runtime, recipe, precision_context):
    from megatron.bridge.models.model_provider import _finalize_model_quantization
    from megatron.core.extensions.transformer_engine import TELinear
    from megatron.core.quantization.quant_config import RecipeConfig

    from relax.models.qwen3_8.precision import configure_precision

    model = torch.nn.Module()
    model.in_proj = TELinear(
        2560,
        4120,  # Real Qwen3.8 GDN local output width with TP4.
        parallel_mode="column",
        config=runtime,
        init_method=torch.nn.init.normal_,
        bias=False,
        skip_bias_add=False,
        skip_weight_param_allocation=False,
        tp_group=torch.distributed.group.WORLD,
    )
    original = dict(model.named_parameters())
    plan = configure_precision(model, _args(recipe=recipe))
    _finalize_model_quantization(model)
    assert plan == {"in_proj": "bf16"}
    assert not model.in_proj.will_execute_quantized(True)
    assert all(parameter is original[name] for name, parameter in model.named_parameters())
    x = torch.randn(32, 2560, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    reference, _ = model.in_proj(x)
    grad = torch.randn_like(reference)
    expected = torch.autograd.grad(reference, (x, model.in_proj.weight), grad)
    with precision_context:
        actual, _ = model.in_proj(x)
    received = torch.autograd.grad(actual, (x, model.in_proj.weight), grad)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    for got, want in zip(received, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)

    # An explicitly supplied native recipe still resolves against the assembled path.
    runtime.quant_recipe = RecipeConfig(matchers=[], config_dict={})
    _finalize_model_quantization(model)
    assert model.in_proj.will_execute_quantized(True)


@pytest.mark.parametrize(
    "recipe,enable,bf16_eval",
    [("nvfp4", True, False), ("nvfp4", True, True), ("nvfp4", False, False), ("mxfp8", True, True)],
)
def test_qwen38_backbone_qkvo_precision_and_gradients(runtime, recipe, enable, bf16_eval, monkeypatch):
    from megatron.bridge.models.model_provider import _finalize_model_quantization
    from megatron.core.extensions.transformer_engine import TEColumnParallelLinear, TERowParallelLinear
    from megatron.core.fp4_utils import get_fp4_context
    from megatron.core.fp8_utils import get_fp8_context

    from relax.models.qwen3_8.precision import configure_precision

    monkeypatch.setenv("RELAX_QWEN38_NVFP4_QKVO", str(int(enable)))
    monkeypatch.setenv("RELAX_QWEN38_NVFP4_QKVO_BF16_EVAL", str(int(bf16_eval)))
    kwargs = dict(
        config=runtime,
        init_method=torch.nn.init.normal_,
        bias=False,
        skip_bias_add=False,
        is_expert=False,
        tp_group=torch.distributed.group.WORLD,
    )
    model = torch.nn.Module()
    model.decoder = torch.nn.Module()
    full, gdn = torch.nn.Module(), torch.nn.Module()
    model.decoder.layers = torch.nn.ModuleList([full, gdn])
    full.self_attention = torch.nn.Module()
    qkv = full.self_attention.linear_qkv = TEColumnParallelLinear(256, 512, gather_output=False, **kwargs)
    out = full.self_attention.linear_proj = TERowParallelLinear(256, 256, input_is_parallel=True, **kwargs)
    gdn.self_attention = torch.nn.Module()
    gdn.self_attention.out_proj = TERowParallelLinear(256, 256, input_is_parallel=True, **kwargs)
    model.mtp = torch.nn.Module()
    model.mtp.self_attention = torch.nn.Module()
    model.mtp.self_attention.linear_proj = TERowParallelLinear(256, 256, input_is_parallel=True, **kwargs)

    configure_precision(model, _args(recipe=recipe))
    _finalize_model_quantization(model)
    assert not gdn.self_attention.out_proj.will_execute_quantized(True)
    assert not model.mtp.self_attention.linear_proj.will_execute_quantized(True)
    quantized = recipe == "nvfp4" and enable
    context = get_fp4_context if recipe == "nvfp4" else get_fp8_context
    x = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    for layer in (qkv, out):
        assert layer.weight.dtype == torch.bfloat16
        reference, _ = layer(x)
        grad = torch.randn_like(reference)
        expected = torch.autograd.grad(reference, (x, layer.weight), grad)
        layer.is_first_microbatch = True
        with context(runtime):
            actual, _ = layer(x)
        received = torch.autograd.grad(actual, (x, layer.weight), grad)
        for got, want in zip((actual, *received), (reference, *expected), strict=True):
            if quantized:
                relative_error = (got.float() - want.float()).norm() / want.float().norm()
                assert 0 < relative_error < 0.25
            else:
                torch.testing.assert_close(got, want, rtol=0, atol=0)
        with torch.no_grad(), context(runtime):
            # Checkpointed training also runs its first forward without a gradient tape.
            train_output, _ = layer(x)
            layer.eval()
            eval_output, _ = layer(x)
        assert torch.equal(train_output, reference) == (not quantized)
        assert torch.equal(eval_output, reference) == (not quantized or bf16_eval)


@pytest.mark.parametrize("recipe", ["nvfp4"])
def test_qwen38_primary_fp4_preserves_bf16_tail_and_expert_gradients(runtime, recipe):
    from megatron.core.extensions.transformer_engine import TEColumnParallelGroupedLinear
    from megatron.core.fp4_utils import get_fp4_context
    from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Tensor

    from relax.models.qwen3_8.precision import configure_precision

    model = torch.nn.Module()
    model.decoder = torch.nn.Module()
    model.decoder.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    runtime.num_layers = 48
    runtime.first_last_layers_bf16 = True
    runtime.num_layers_at_start_in_bf16 = 0
    runtime.num_layers_at_end_in_bf16 = 1
    for number, layer in enumerate(model.decoder.layers, 47):
        layer.layer_number = number
        layer.mlp = torch.nn.Module()
        layer.mlp.experts = torch.nn.Module()
        for name in ("linear_fc1", "linear_fc2"):
            setattr(
                layer.mlp.experts,
                name,
                TEColumnParallelGroupedLinear(
                    2,
                    256,
                    128,
                    config=runtime,
                    init_method=torch.nn.init.normal_,
                    bias=False,
                    skip_bias_add=False,
                    is_expert=True,
                ),
            )
    args = _args(recipe=recipe)
    args.fp4_param_gather = True
    args.num_layers = runtime.num_layers
    args.first_last_layers_bf16 = True
    args.num_layers_at_start_in_bf16 = 0
    args.num_layers_at_end_in_bf16 = 1
    original = dict(model.named_parameters())
    configure_precision(model, args)
    for index, layer in enumerate(model.decoder.layers):
        expert = layer.mlp.experts.linear_fc1
        ref_weights = [original[f"decoder.layers.{index}.mlp.experts.linear_fc1.weight{i}"] for i in range(2)]
        params = list(expert.parameters())
        assert all(isinstance(p, NVFP4Tensor) == (index == 0) for p in params)
        for p, ref in zip(params, ref_weights, strict=True):
            if index == 0:
                assert p._rowwise_data.numel() * 2 == ref.numel() and p.allreduce == ref.allreduce
            else:
                assert p is ref
        x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        ref = torch.cat([h @ w.T for h, w in zip(x.split(128), ref_weights, strict=True)])
        with get_fp4_context(runtime, layer.layer_number - 1):
            y = expert(x, [128, 128])[0]
        dy = torch.randn_like(y)
        grads = torch.autograd.grad(y, (x, *params), dy)
        ref_grads = torch.autograd.grad(ref, (x, *ref_weights), dy)
        for actual, expected in zip((y, *grads), (ref, *ref_grads), strict=True):
            error = (actual.float() - expected.float()).norm() / expected.float().norm()
            assert error < (0.27 if index == 0 else 0.01)


@pytest.mark.parametrize("splits", [(32, 64), (0, 64)])
@pytest.mark.parametrize("recipe,primary_fp8", [("mxfp8", False), ("mxfp8", True), ("nvfp4", False)])
def test_qwen38_expert_gradients_with_empty_and_unequal_splits(
    runtime, splits, recipe, primary_fp8, precision_context, monkeypatch
):
    import os
    from unittest.mock import Mock

    from megatron.core.extensions.transformer_engine import TEGroupedLinear

    from relax.models.qwen3_8.precision import configure_precision

    if recipe == "nvfp4":
        splits = tuple(4 * count for count in splits)  # NVFP4's per-expert token alignment is 128.
    model = torch.nn.Module()
    model.mlp = torch.nn.Module()
    model.mlp.experts = torch.nn.Module()
    layer = TEGroupedLinear(
        2,
        2560,
        1280,
        parallel_mode="column",
        config=runtime,
        init_method=lambda weight: torch.nn.init.normal_(weight, std=0.02),
        bias=False,
        skip_bias_add=False,
        is_expert=True,
    )
    model.mlp.experts.linear_fc1 = layer
    plan = configure_precision(model, _args(primary_fp8, recipe))
    assert plan == {"mlp.experts.linear_fc1": recipe}
    assert layer.will_execute_quantized(True)
    x = torch.randn(sum(splits), 2560, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weights = tuple(layer.parameters())
    reference, _ = layer(x, list(splits))
    grad = torch.randn_like(reference)
    expected = torch.autograd.grad(reference, (x, *weights), grad)
    native_gemm = None
    if recipe == "nvfp4" and int(os.environ.get("NVTE_GROUPED_LINEAR_USE_FUSED_GROUPED_GEMM", "0")):
        from transformer_engine.pytorch.module import grouped_linear

        native_gemm = Mock(wraps=grouped_linear.general_grouped_gemm_for_grouped_tensor)
        monkeypatch.setattr(grouped_linear, "general_grouped_gemm_for_grouped_tensor", native_gemm)
    layer.is_first_microbatch = True
    with precision_context:
        actual, _ = layer(x, list(splits))
    received = torch.autograd.grad(actual, (x, *weights), grad)
    if native_gemm is not None:
        assert {call.kwargs["layout"] for call in native_gemm.call_args_list} == {"TN", "NN", "NT"}
    for got, want in zip((actual, *received), (reference, *expected), strict=True):
        assert torch.isfinite(got).all()
        relative_error = (got.float() - want.float()).norm() / want.float().norm().clamp_min(1e-6)
        assert relative_error < (0.25 if recipe == "nvfp4" else 0.15)
    if recipe == "nvfp4":
        # A missing precision context silently reproduces the BF16 reference in all three GEMMs.
        for got, want in zip((actual, received[0], received[-1]), (reference, expected[0], expected[-1]), strict=True):
            assert not torch.equal(got, want)
    assert all(weight.dtype == torch.bfloat16 and weight.requires_grad for weight in weights)


def test_qwen38_fp8_primary_keeps_module_boundary_and_parallel_metadata(runtime):
    from megatron.core.extensions.transformer_engine import TEColumnParallelLinear
    from megatron.core.fp8_utils import get_fp8_context
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor

    from relax.models.qwen3_8.precision import configure_fp8

    model = torch.nn.Module()
    for branch in ("decoder", "mtp", "vision_model"):
        block = torch.nn.Module()
        block.shared_experts = torch.nn.Module()
        block.shared_experts.linear_fc1 = TEColumnParallelLinear(
            256,
            128,
            config=runtime,
            init_method=lambda w: torch.nn.init.normal_(w, std=0.02),
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_group=torch.distributed.group.WORLD,
        )
        model.add_module(branch, block)
    original = dict(model.named_parameters())
    target = model.decoder.shared_experts.linear_fc1
    target.weight.allreduce = False
    target.weight.partition_dim = 0
    configure_fp8(model, _args(True))
    for name, parameter in model.named_parameters():
        if name.startswith("decoder."):
            assert isinstance(parameter, MXFP8Tensor)
            assert parameter is not original[name]
            assert parameter.allreduce is False
            assert parameter.partition_dim == 0
        else:
            assert parameter is original[name]
            assert not isinstance(parameter, MXFP8Tensor)
    x = torch.randn(32, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    base_weight = original["decoder.shared_experts.linear_fc1.weight"]
    expected_output = torch.nn.functional.linear(x, base_weight)
    with get_fp8_context(runtime):
        outputs = [block.shared_experts.linear_fc1(x)[0] for block in model.children()]
    grad = torch.randn_like(expected_output)
    expected_dx = torch.autograd.grad(expected_output, x, grad)[0]
    outputs[0].backward(grad)
    actual_dx = x.grad.detach()
    for actual, expected in ((outputs[0], expected_output), (actual_dx, expected_dx)):
        relative_error = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert relative_error < 0.15
    sum(y.float().square().mean() for y in outputs[1:]).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("branch", ["decoder", "mtp"])
def test_qwen38_fp8_grouped_checkpoint_roundtrip(runtime, tmp_path, branch):
    from megatron.core import dist_checkpointing
    from megatron.core.extensions.transformer_engine import TEColumnParallelGroupedLinear
    from megatron.core.fp8_utils import get_fp8_context

    from relax.models.qwen3_8.precision import configure_fp8

    def build():
        model = torch.nn.Module()
        block = torch.nn.Module()
        model.add_module(branch, block)
        block.experts = torch.nn.Module()
        layer = TEColumnParallelGroupedLinear(
            2,
            256,
            128,
            config=runtime,
            init_method=lambda weight: torch.nn.init.normal_(weight, std=0.02),
            bias=False,
            skip_bias_add=False,
            is_expert=True,
        )
        block.experts.linear_fc1 = layer
        configure_fp8(model, _args())
        return layer

    layer = build()
    x = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with get_fp8_context(runtime):
        reference, _ = layer(x, [32, 32])
    reference.float().square().mean().backward()
    assert layer.fp8 == (branch == "decoder")
    metadata = {"dp_cp_group": torch.distributed.group.WORLD}
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    dist_checkpointing.save(layer.sharded_state_dict(metadata=metadata), str(checkpoint))

    restored = build()
    restored.load_state_dict(
        dist_checkpointing.load(restored.sharded_state_dict(metadata=metadata), str(checkpoint)), strict=True
    )
    for got, want in zip(restored.parameters(), layer.parameters(), strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    with get_fp8_context(runtime):
        actual, _ = restored(x, [32, 32])
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    actual.float().square().mean().backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in restored.parameters()
    )
