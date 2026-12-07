# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Single-CUDA-GPU tests of the actual TE transfer/gradient path.

This isolates the adapter; it does not replace Qwen3.8 + CustomFSDP + CP/EP
integration validation in the training image.
"""

from copy import deepcopy
from importlib.metadata import version

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from relax.models.qwen3_8.activation_offload import _DecoderOffload


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires one CUDA GPU and TE 2.18")


class _CheckpointedBranch(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(512, 512, device="cuda", dtype=torch.bfloat16) / 512**0.5)
        self.calls = 0

    def forward(self, hidden):
        self.calls += 1
        return torch.sin(hidden @ self.weight)


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(512, 512, device="cuda", dtype=torch.bfloat16) / 512**0.5)
        self.branch = _CheckpointedBranch()
        self.checkpoint_branch = True
        self.calls = 0

    def forward(self, hidden):
        self.calls += 1
        # Ordinary contiguous weight views must remain under FSDP ownership.
        hidden = torch.sin(hidden @ self.weight.view_as(self.weight))
        branch = checkpoint(self.branch, hidden, use_reentrant=True) if self.checkpoint_branch else self.branch(hidden)
        hidden = hidden + branch
        return hidden, None


@pytest.mark.parametrize(
    "offload_layers,checkpoint_layers,resident_layers,layer_count",
    [(None, None, 2, 4), ({1, 3}, None, 2, 4), ({1, 3}, {0, 2}, 2, 4), (None, None, 4, 6)],
)
def test_activation_offload_transfers_and_preserves_gradients_across_microbatches(
    monkeypatch, offload_layers, checkpoint_layers, resident_layers, layer_count
):
    monkeypatch.setenv("RELAX_QWEN38_ACTIVATION_OFFLOAD_TRACE", "1")
    monkeypatch.setenv("RELAX_QWEN38_ACTIVATION_OFFLOAD_RESIDENT_LAYERS", str(resident_layers))
    te = pytest.importorskip("transformer_engine.pytorch.cpu_offload")
    if version("transformer-engine").split(".")[:2] != ["2", "18"] or te.NVTE_CPU_OFFLOAD_V1:
        pytest.skip("Adapter requires the TE 2.18 v2 offload engine")
    torch.manual_seed(812)
    reference = torch.nn.ModuleList([_Layer() for _ in range(layer_count)])
    actual = deepcopy(reference)
    if checkpoint_layers:
        pytest.importorskip("megatron.core.tensor_parallel")
        for index in checkpoint_layers:
            actual[index].checkpoint_branch = False
    adapter = _DecoderOffload(list(actual), offload_layers, checkpoint_layers)
    for iteration, rows in enumerate((1024, 1280), start=1):
        x = torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        expected, result = x, y
        for layer in reference:
            expected = layer(expected)[0]
        for layer in actual:
            result = layer(hidden=result)[0]
        assert adapter.synchronizer.get_offloaded_total_size_mb() > 0
        # Unselected/resident groups stay empty; weight views never become CPU saves.
        for index, state in adapter.synchronizer.layer_states.items():
            assert all(tensor.shape != (512, 512) for tensor in state.cpu_tensor_group.tensor_list)
            if index >= layer_count - resident_layers or (offload_layers is not None and index not in offload_layers):
                assert not state.cpu_tensor_group.tensor_list
        with pytest.raises(RuntimeError, match="completed backward"):
            actual[0](y)
        torch.testing.assert_close(result, expected)
        expected.square().mean().backward()
        result.square().mean().backward()
        torch.testing.assert_close(y.grad, x.grad)
        for parameter, expected_parameter in zip(actual.parameters(), reference.parameters()):
            torch.testing.assert_close(parameter.grad, expected_parameter.grad)
            parameter.grad = expected_parameter.grad = None
        assert not adapter.pending_backward
        assert adapter.synchronizer.get_offloaded_total_size_mb() == 0
        for index, layer in enumerate(actual):
            assert layer.calls == iteration * (2 if index in (checkpoint_layers or ()) else 1)
            assert layer.branch.calls == 2 * iteration
    with torch.no_grad():
        hidden = torch.randn(7, 512, device="cuda", dtype=torch.bfloat16)
        for layer in actual:
            hidden = layer(hidden)[0]
    assert adapter.next_layer == 0
