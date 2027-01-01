# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""HC fusion parity, checkpoint, parameter-publication and fallback checks."""

import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from megatron.core import utils
from megatron.core.tensor_parallel import random as tp_random
from megatron.core.transformer import hyper_connection as hc
from megatron.core.transformer.transformer_config import TransformerConfig
from torch import _dynamo
from torch.utils.checkpoint import checkpoint

from relax.models.qwen3_8.ops import hc_fused_mix as patch


gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="HC compilation requires CUDA")


def test_hc_fusion_cpu_fallback_does_not_compile(monkeypatch):
    compiled = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: compiled.append(fn) or fn)
    assert not patch._supported(SimpleNamespace(n=4), torch.ones(2, 1, 8), None)
    assert not compiled


def test_helper_import_does_not_replace_methods():
    assert not hasattr(patch, "install")


@pytest.fixture
def runtime(monkeypatch):
    if not hasattr(hc, "GatedResidualHyperConnection"):
        pytest.skip("Requires the image-built Qwen38 MCore runtime")
    cls = hc.GatedResidualHyperConnection

    if "fused_mix" not in inspect.getsource(cls._mix):
        pytest.skip("Requires the image-built static HC dispatch")
    monkeypatch.setenv("RELAX_QWEN38_HC_FUSED_MIX", "1")
    monkeypatch.setenv("RELAX_QWEN38_HC_TRITON_MIX", "0")

    def original(model, x):
        with monkeypatch.context() as context:
            context.setenv("RELAX_QWEN38_HC_FUSED_MIX", "0")
            return cls._mix(model, x)

    def make(combine=True, dtype=torch.bfloat16, hidden_size=128, rank=32):
        config = TransformerConfig(
            num_layers=2,
            hidden_size=hidden_size,
            num_attention_heads=4,
            params_dtype=dtype,
            sequence_parallel=True,
            tensor_model_parallel_size=2,
            num_residual_streams=4,
            mhc_gated_residual_rank=rank,
        )
        model = cls(config, use_combine=combine).cuda()
        with torch.no_grad():
            model.hc_norm.weight.normal_(0, 0.1)
        return model

    return make, original


def _close(actual, expected):
    assert torch.isfinite(actual).all()
    # BF16 reduction order may differ; check aggregate error as well as outliers.
    a, b = actual.float(), expected.float()
    relative = (a - b).norm() / b.norm().clamp_min(1e-12)
    assert relative < 0.005, relative
    torch.testing.assert_close(a, b, atol=0.008, rtol=0.04)


@gpu
@pytest.mark.parametrize("combine", [False, True])
@pytest.mark.parametrize("reentrant", [None, False, True])
def test_hc_fusion_forward_backward_and_outer_checkpoint(runtime, combine, reentrant):
    make, original = runtime
    torch.manual_seed(17)
    model = make(combine)
    params = list(model.parameters())
    for p in params:
        p.main_grad = torch.zeros_like(p, dtype=torch.float32)
    identity = [(id(p), p.data_ptr(), id(p.main_grad), p.sequence_parallel) for p in params]
    schema = {name: (p.shape, p.dtype) for name, p in model.state_dict().items()}
    # Multiple lengths, batch > 1, and noncontiguous inputs use the same wrapper.
    for rows in (17, 31):
        x = torch.randn(rows * 2, 2, 512, device="cuda", dtype=torch.bfloat16)[::2].requires_grad_()
        upstream = torch.randn(rows, 2, 128, device="cuda", dtype=torch.bfloat16)
        post_grad = torch.randn(rows, 2, 4, device="cuda")

        def loss(fn, value):
            block, post = fn(model, value)
            result = (block * upstream).sum()
            return result if post is None else result + (post * post_grad).sum()

        expected = original(model, x)
        reference = torch.autograd.grad(loss(original, x), [x, *params])
        actual = model._mix(x)
        for a, b in zip(actual, expected):
            if b is None:
                assert a is None
            else:
                _close(a, b)
        fn = lambda value: loss(type(model)._mix, value)
        result = fn(x) if reentrant is None else checkpoint(fn, x, use_reentrant=reentrant)
        result.backward()
        for value, expected_grad in zip([x, *params], reference):
            _close(value.grad, expected_grad)
            value.grad = None
    assert identity == [(id(p), p.data_ptr(), id(p.main_grad), p.sequence_parallel) for p in params]
    assert schema == {name: (p.shape, p.dtype) for name, p in model.state_dict().items()}


@gpu
@pytest.mark.parametrize("recompute", [False, True])
@pytest.mark.parametrize("triton", [False, True])
def test_hc_fusion_publishes_params_and_preserves_hooks(runtime, monkeypatch, recompute, triton):
    make, original = runtime
    monkeypatch.setenv("RELAX_QWEN38_HC_RECOMPUTE", "1" if recompute else "0")
    monkeypatch.setenv("RELAX_QWEN38_HC_TRITON_MIX", "1" if triton else "0")
    if not hasattr(utils, "ensure_params_ready"):
        pytest.skip("MCore does not expose parameter publication")
    model = make()
    x = torch.randn(23, 1, 512, device="cuda", dtype=torch.bfloat16)
    calls = []

    def ready():
        calls.append("ready")

    for p in model.parameters():
        setattr(p, utils.PARAM_READY_CALLBACK_ATTR, ready)

    def ddp_hook(*args):
        raise AssertionError("Native DDP hook should be replaced by explicit publication")

    ddp_hook.__module__ = "megatron.core.distributed.distributed_data_parallel"
    ddp_hook.__qualname__ = "DistributedDataParallel._make_forward_pre_hook.<locals>.hook"
    handle = model.input_mix_weight_down.register_forward_pre_hook(ddp_hook)
    assert patch._supported(model, x, utils.ensure_params_ready)
    outputs = model._mix(x)
    sum(output.float().square().mean() for output in outputs if output is not None).backward()
    assert calls == ["ready"]  # Same callback shared by all four parameters.
    handle.remove()

    def change_input(module, args):
        calls.append("custom")
        return (args[0] * 0.5,)

    handle = model.input_mix_weight_down.register_forward_pre_hook(change_input)
    assert not patch._supported(model, x, utils.ensure_params_ready)
    expected = original(model, x)
    actual = model._mix(x)
    assert calls == ["ready", "custom", "custom"]
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    handle.remove()


@gpu
def test_hc_fusion_fp32_fallback_and_output_mixer(runtime):
    make, original = runtime
    model = make(dtype=torch.float32)
    x = torch.randn(7, 1, 512, device="cuda")
    assert not patch._supported(model, x, None)
    for actual, expected in zip(model._mix(x), original(model, x)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert hc.GatedResidualOutputMixer._mix is type(model)._mix


@gpu
@pytest.mark.parametrize(("hidden_size", "rank"), [(2560, 320), (2048, 256), (1536, 192), (4096, 384), (4100, 192)])
@pytest.mark.parametrize(("combine", "triton"), [(False, False), (False, True), (True, False), (True, True)])
def test_hc_fusion_production_width_dynamic_tokens(runtime, monkeypatch, combine, triton, hidden_size, rank):
    make, original = runtime
    monkeypatch.setenv("RELAX_QWEN38_HC_TRITON_MIX", "true" if triton else "0")
    if triton:
        from relax.models.qwen3_8.ops import hc_triton_mix

        triton_spy = Mock(wraps=hc_triton_mix.triton_mix)
        monkeypatch.setattr(hc_triton_mix, "triton_mix", triton_spy)
    torch.manual_seed(42)
    model = make(combine, hidden_size=hidden_size, rank=rank)
    # With 513 rows, the 256 RMSNorm splits must accumulate across rows.
    republished_rows = 513 if triton else 19
    for rows in (11, republished_rows):
        if rows == republished_rows:
            # FSDP can republish a Parameter at a one-element offset in a contiguous BF16 buffer.
            norm = model.hc_norm.weight
            flat = norm.new_empty(norm.numel() + 1)
            with torch.no_grad():
                norm.set_(flat[1:].copy_(norm))
            assert norm.data_ptr() % 16 == norm.element_size()
        x = torch.randn(rows, 1, 4 * hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        expected = tuple(t for t in original(model, x) if t is not None)
        outputs = (
            checkpoint(model._mix, x, use_reentrant=False) if triton and rows == republished_rows else model._mix(x)
        )
        actual = tuple(t for t in outputs if t is not None)
        assert tuple(t.dtype for t in actual) == tuple(t.dtype for t in expected)
        upstream = tuple(torch.randn_like(t) * 0.01 for t in expected)
        expected_grads = torch.autograd.grad(expected, [x, *model.parameters()], grad_outputs=upstream)
        actual_grads = torch.autograd.grad(actual, [x, *model.parameters()], grad_outputs=upstream)
        for a, b in zip((*actual, *actual_grads), (*expected, *expected_grads)):
            _close(a, b)
        if triton:
            if hidden_size <= 4096:
                triton_spy.assert_called()
            else:
                triton_spy.assert_not_called()
            triton_spy.reset_mock()


@gpu
@pytest.mark.parametrize("combine", [False, True])
def test_hc_projection_replay(runtime, monkeypatch, combine):
    from relax.models.qwen3_8.ops import hc_triton_mix

    monkeypatch.setenv("RELAX_QWEN38_HC_TRITON_MIX", "1")
    monkeypatch.setenv("RELAX_QWEN38_QSA_RECOMPUTE_REPLAY", "1")
    monkeypatch.setenv("RELAX_QWEN38_HC_RECOMPUTE", "0")
    make, _ = runtime
    model = make(combine, hidden_size=2048, rank=256)
    x = torch.randn(31, 1, 8192, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    linear = Mock(wraps=torch.nn.functional.linear)
    monkeypatch.setattr(hc_triton_mix, "F", SimpleNamespace(linear=linear))

    def loss(value):
        outputs = model._mix(value)
        return sum(out.float().square().mean() for out in outputs if out is not None)

    def run(enabled):
        monkeypatch.setenv("RELAX_QWEN38_HC_PROJECTION_REPLAY", str(int(enabled)))
        linear.reset_mock()
        result = tp_random.checkpoint(loss, False, x)
        result.backward()
        grads = [value.grad for value in (x, *model.parameters())]
        model.zero_grad(set_to_none=True)
        x.grad = None
        return result.detach(), grads

    reference, reference_grads = run(False)
    actual, grads = run(True)
    # Only the wide up projection runs twice.
    assert [call.args[1].shape[0] for call in linear.call_args_list] == [256, 8192] + ([4] if combine else []) + [8192]
    assert torch.equal(actual, reference)
    for grad, expected in zip(grads, reference_grads):
        _close(grad, expected)


@gpu
def test_hc_mixer_cache_limit_preserves_output_and_gradients(runtime):
    make, original = runtime
    # With one entry, the decoder and output-mixer signatures cannot both
    # compile. The second must still complete a real forward and backward.
    _dynamo.reset_code(patch._qwen38_mix.__code__)
    with _dynamo.config.patch(recompile_limit=1):
        for combine in (True, False):
            model = make(combine, hidden_size=2560, rank=320)
            x = torch.randn(13, 1, 10240, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            actual = tuple(t for t in patch.fused_mix(model, x) if t is not None)
            expected = tuple(t for t in original(model, x) if t is not None)
            upstream = tuple(torch.randn_like(t) * 0.01 for t in expected)
            inputs = (x, *model.parameters())
            actual_grad = torch.autograd.grad(actual, inputs, grad_outputs=upstream)
            expected_grad = torch.autograd.grad(expected, inputs, grad_outputs=upstream)
            for a, b in zip((*actual, *actual_grad), (*expected, *expected_grad)):
                _close(a, b)


@gpu
@pytest.mark.parametrize(
    "combine,rows,outer,enabled,method,hidden_size,expected_calls",
    [
        (True, 8, True, True, "uniform", 2560, 2),
        (True, 9, True, True, "uniform", 2560, 3),
        (False, 8, True, True, "uniform", 2560, 3),
        (True, 8, False, True, "uniform", 2560, 2),
        (True, 9, True, False, "uniform", 2560, 2),
        (True, 8, True, True, "block", 2560, 3),
        (True, 8, True, True, "uniform", 128, 3),
    ],
)
def test_hc_inner_recompute_matches_mcore_outer_gradients(
    runtime, monkeypatch, combine, rows, outer, enabled, method, hidden_size, expected_calls
):
    make, original = runtime
    torch.manual_seed(71)
    model = make(combine, hidden_size=hidden_size, rank=320 if hidden_size == 2560 else 32)
    model.config.recompute_granularity = "full"
    model.config.recompute_method = method
    params = list(model.parameters())
    for param in params:
        param.main_grad = torch.zeros_like(param, dtype=torch.float32)
    identity = [(id(p), p.data_ptr(), id(p.main_grad)) for p in params]
    schema = {name: (p.shape, p.dtype) for name, p in model.state_dict().items()}
    x = torch.randn(rows, 1, 4 * hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    block_grad = torch.randn(rows, 1, hidden_size, device="cuda", dtype=torch.bfloat16) * 0.01
    post_grad = torch.randn(rows, 1, 4, device="cuda") * 0.01

    def loss(value):
        block, post = patch.fused_mix(model, value)
        return (block * block_grad).sum() + (0 if post is None else (post * post_grad).sum())

    monkeypatch.setenv("RELAX_QWEN38_HC_RECOMPUTE", "0")
    reference_loss = loss(x)
    reference_loss.backward()
    expected = [value.grad.detach().clone() for value in [x, *params]]
    for value in [x, *params]:
        value.grad = None

    # MCore evaluates a reentrant checkpoint's first forward under no_grad.
    # Inductor can select a different FP32 reduction for that graph. Compare
    # each forward in its real mode and keep the grad-enabled backward oracle.
    expected_forward = reference_loss.detach()
    if outer:
        with torch.no_grad():
            block, post = patch.fused_mix(model, x)
            reference_block, reference_post = original(model, x)
            _close(block, reference_block)
            if reference_post is not None:
                _close(post, reference_post)
            expected_forward = (block * block_grad).sum() + (0 if post is None else (post * post_grad).sum())

    compiled = patch.compiled_mix(hidden_size == 2560)
    calls = []

    def observed(*args):
        calls.append(torch.is_grad_enabled())
        return compiled(*args)

    monkeypatch.setattr(patch, "compiled_mix", lambda fixed_width: observed)
    monkeypatch.setenv("RELAX_QWEN38_HC_RECOMPUTE", "1" if enabled else "0")
    monkeypatch.setenv("RELAX_QWEN38_HC_OUTER_BYPASS_MAX_LOCAL_ROWS", "8")
    result = tp_random.checkpoint(loss, False, x) if outer else loss(x)
    result.backward()
    torch.testing.assert_close(result, expected_forward, rtol=0, atol=0)
    for value, expected_grad in zip([x, *params], expected):
        torch.testing.assert_close(value.grad, expected_grad, rtol=0, atol=0)
    assert len(calls) == expected_calls
    assert not tp_random.is_checkpointing()
    assert identity == [(id(p), p.data_ptr(), id(p.main_grad)) for p in params]
    assert schema == {name: (p.shape, p.dtype) for name, p in model.state_dict().items()}


@gpu
@pytest.mark.parametrize("combine", [False, True])
def test_hc_inner_recompute_reduces_saved_activations(runtime, monkeypatch, record_property, combine):
    make, _ = runtime
    model = make(combine)
    x = torch.randn(128, 1, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    allocated_bytes = []
    for enabled in (False, True):
        monkeypatch.setenv("RELAX_QWEN38_HC_RECOMPUTE", "1" if enabled else "0")
        # Measure live allocator bytes after warming the compiled graph. An
        # extra saved_tensors_hooks observer changes Dynamo's graph selection
        # when checkpoint restores inputs, so it would perturb this workload.
        for warmup in (True, False):
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            outputs = patch.fused_mix(model, x)
            if not warmup:
                allocated_bytes.append(torch.cuda.memory_allocated() - before)
            sum(output.float().square().mean() for output in outputs if output is not None).backward()
            del outputs
            for value in [x, *model.parameters()]:
                value.grad = None
    record_property("allocated_bytes_without_recompute", allocated_bytes[0])
    record_property("allocated_bytes_with_recompute", allocated_bytes[1])
    assert allocated_bytes[1] < allocated_bytes[0] / 2, allocated_bytes
    # Inference must not construct checkpoint state even when opted in.
    with torch.no_grad():
        outputs = patch.fused_mix(model, x)
    assert all(not output.requires_grad for output in outputs if output is not None)
