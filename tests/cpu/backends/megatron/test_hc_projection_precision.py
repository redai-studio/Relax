# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU operator precision and gradient parity with image-built native HC."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from relax.models.qwen3_8.ops.hc_fused_mix import gated_residual_mix


def test_hc_projection_dtype_outputs_and_gradients_match_native(monkeypatch):
    native_module = pytest.importorskip("megatron.core.transformer.hyper_connection")
    if not hasattr(native_module, "GatedResidualHyperConnection"):
        pytest.skip("Requires image-built Qwen3.8 native HC")
    monkeypatch.setenv("RELAX_QWEN38_HC_FUSED_MIX", "0")
    torch.manual_seed(17)
    config = SimpleNamespace(
        num_residual_streams=4,
        hidden_size=8,
        mhc_gated_residual_rank=4,
        layernorm_epsilon=1e-5,
        params_dtype=torch.bfloat16,
        perform_initialization=True,
        init_method_std=0.2,
        sequence_parallel=False,
    )
    model = native_module.GatedResidualHyperConnection(config)
    x = torch.randn(7, 1, 32, dtype=torch.bfloat16, requires_grad=True)

    class Projections(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.dtypes = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.mm.default:
                self.dtypes.append(tuple(value.dtype for value in args))
            return func(*args, **(kwargs or {}))

    with Projections() as reference_ops:
        expected = model._mix(x)
    with Projections() as actual_ops:
        actual = gated_residual_mix(
            x,
            model.hc_norm.weight,
            model.input_mix_weight_down.weight,
            model.input_mix_weight_up.weight,
            model.block_inject_weight.weight,
            model.n,
            model.norm_eps,
        )
    # This observes the actual ATen boundary, including the write projection;
    # output casting alone would hide the old FP32 projection from parity checks.
    assert reference_ops.dtypes
    assert actual_ops.dtypes == reference_ops.dtypes
    for result, reference in zip(actual, expected, strict=True):
        assert result.dtype == reference.dtype
        torch.testing.assert_close(result, reference, rtol=0, atol=0)

    parameters = [x, *model.parameters()]
    actual_grads = torch.autograd.grad(sum(value.float().square().sum() for value in actual), parameters)
    expected_grads = torch.autograd.grad(sum(value.float().square().sum() for value in expected), parameters)
    for result, reference in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
