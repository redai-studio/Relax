# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check ownership of pre-MLP activations at the HC post-MLP boundary."""

import weakref
from types import SimpleNamespace

import pytest
import torch


def test_post_mlp_releases_manager_and_accepts_repeated_replay():
    layers = pytest.importorskip("megatron.core.transformer.transformer_layer")
    if not hasattr(layers, "HyperConnectionTransformerLayer"):
        pytest.skip("Requires the image-built HC layer")
    from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
        FineGrainedActivationOffloadingInterface,
    )

    aggregate = torch.randn(2, 4, requires_grad=True)
    ref = weakref.ref(aggregate)
    layer = SimpleNamespace(
        recompute_pre_mlp_layernorm=False,
        mlp_norm_manager=FineGrainedActivationOffloadingInterface(False, aggregate, "mlp_norm"),
        _forward_mhc_mlp_post_core=lambda output, *args: output[0],
    )
    del aggregate
    output = torch.randn(2, 4, requires_grad=True)
    post = layers.HyperConnectionTransformerLayer._forward_post_mlp_with_fused_hyper_connection
    for _ in range(2):
        result = post(layer, (output, None), None, None, None)
        torch.testing.assert_close(result, output)
        result.sum().backward()
        assert ref() is None
        assert layer.mlp_norm_manager is None
    torch.testing.assert_close(output.grad, torch.full_like(output, 2))
