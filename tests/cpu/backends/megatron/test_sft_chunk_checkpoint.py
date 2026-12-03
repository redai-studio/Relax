# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Checkpointed output-head state restoration without a Ray runtime."""

import pytest
import torch


@pytest.mark.parametrize("fail", [False, True])
def test_checkpointed_head_disables_fusion_and_restores_state(fail):
    model_module = pytest.importorskip("relax.backends.megatron.model")

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(3, 2))
            self.sequence_parallel = False
            self.gradient_accumulation_fusion = True
            self.tp_group = object()

        def forward(self, value, **kwargs):
            assert not self.gradient_accumulation_fusion
            if fail:
                raise ValueError("head failure")
            return value @ self.weight.T, None

    model = torch.nn.Module()
    model.output_layer = head = Head()
    value = torch.randn(2, 2, requires_grad=True)
    with model_module._bypass_output_layer(model, unfused_head_wgrad=True, recompute_chunks=True) as forward:
        head(value)
        if fail:
            with pytest.raises(ValueError, match="head failure"):
                forward(value)
        else:
            result, _ = forward(value)
            result.sum().backward()
            assert head.weight.grad is not None
        assert head.gradient_accumulation_fusion
    assert "forward" not in head.__dict__
