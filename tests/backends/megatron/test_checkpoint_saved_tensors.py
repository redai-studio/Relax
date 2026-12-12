# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from copy import deepcopy

import pytest
import torch
from torch import nn

from relax.backends.megatron.checkpoint_saved_tensors import CheckpointActivationOffload


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA activation transfer requires one GPU")


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.1, 0.9, 512, device="cuda"))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # A saved transpose with holes, a nonzero offset, and a broadcast weight view.
        view = (inputs * self.weight)[1:, 1:].T
        return view.square().T


def test_checkpoint_saved_tensors_restore_views_across_microbatches() -> None:
    reference = _Block()
    candidate = deepcopy(reference)
    manager = CheckpointActivationOffload(candidate, capacity_bytes=8 << 20, layers=[candidate])
    values = torch.linspace(-2, 2, 512 * 512, device="cuda").view(512, 512)
    expected_inputs = [v.clone().requires_grad_() for v in (values, -values)]
    actual_inputs = [v.detach().clone().requires_grad_() for v in expected_inputs]
    expected = [reference(x) for x in expected_inputs]
    outputs = [manager.run(candidate, (x,)) for x in actual_inputs]
    # Prefetch the first graph from a different graph before its own backward.
    assert all(handle is not None and handle() is not None for _, handle in outputs)
    manager.prefetch_after(outputs[1][0], outputs[0][1])
    for index in (1, 0):
        grad = torch.full_like(expected[index], index + 1)
        expected[index].backward(grad)
        actual = outputs[index][0]
        torch.testing.assert_close(actual, expected[index], rtol=0, atol=0)
        actual.backward(grad)
        torch.testing.assert_close(actual_inputs[index].grad, expected_inputs[index].grad, rtol=0, atol=0)
        if index == 1:
            assert outputs[0][1]().ready is not None
    assert manager.stats["d2h_bytes"] == manager.stats["h2d_bytes"] > 0
    torch.testing.assert_close(candidate.weight.grad, reference.weight.grad, rtol=0, atol=0)


def test_checkpoint_saved_tensors_detect_mutation_after_dma() -> None:
    layer = nn.Identity()
    manager = CheckpointActivationOffload(layer, capacity_bytes=2 << 20, layers=[])
    x = torch.ones(256 * 1024, device="cuda", requires_grad=True)
    output, handle = manager.run(torch.square, (x,))
    assert handle is not None
    with torch.no_grad():
        x.add_(1)
    with pytest.raises(RuntimeError, match="modified in-place"):
        output.sum().backward()
