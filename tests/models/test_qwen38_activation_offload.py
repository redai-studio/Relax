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


class _MetadataDispatcher:
    """CUDA boundary with the native dispatcher's metadata-event contract.

    This exercises real D2H/event ordering, not MCore routing or collectives.
    """

    cuda_dtoh_point = "before_permutation_1"

    def __init__(self):
        self.stream = torch.cuda.Stream()
        self.source = torch.arange(64, device="cuda", dtype=torch.int64)
        self.target = torch.empty(64, pin_memory=True, dtype=torch.int64)

    def _maybe_dtoh_and_synchronize(self, point):
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.target.copy_(self.source, non_blocking=True)
            self.d2h_event = self.stream.record_event()
        self.d2h_event.synchronize()


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(512, 512, device="cuda", dtype=torch.bfloat16) / 512**0.5)
        self.branch = _CheckpointedBranch()
        self.checkpoint_branch = True
        self.metadata_dispatcher = None
        self.calls = 0

    def forward(self, hidden):
        self.calls += 1
        if self.metadata_dispatcher is not None:
            self.metadata_dispatcher._maybe_dtoh_and_synchronize("before_permutation_1")
        # Ordinary contiguous weight views must remain under FSDP ownership.
        hidden = torch.sin(hidden @ self.weight.view_as(self.weight))
        branch = checkpoint(self.branch, hidden, use_reentrant=True) if self.checkpoint_branch else self.branch(hidden)
        hidden = hidden + branch
        return hidden, None


@pytest.mark.parametrize(
    "offload_layers,checkpoint_layers,resident_layers,layer_count,metadata_first",
    [
        (None, None, 2, 4, False),
        ({1, 3}, None, 2, 4, False),
        ({1, 3}, {0, 2}, 2, 4, False),
        (None, None, 4, 6, False),
        (None, None, 2, 4, True),
    ],
)
def test_activation_offload_transfers_and_preserves_gradients_across_microbatches(
    monkeypatch, offload_layers, checkpoint_layers, resident_layers, layer_count, metadata_first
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
    dispatchers = []
    if metadata_first:
        for index, layer in enumerate(actual):
            layer.metadata_dispatcher = _MetadataDispatcher()
            dispatchers.append((index, layer.metadata_dispatcher))
    adapter = _DecoderOffload(list(actual), offload_layers, checkpoint_layers, dispatchers)
    for iteration, rows in enumerate((1024, 1280), start=1):
        x = torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        expected, result = x, y
        for layer in reference:
            expected = layer(expected)[0]
        for layer in actual:
            result = layer(hidden=result)[0]
        assert adapter.synchronizer.get_offloaded_total_size_mb() > 0
        for _, dispatcher in dispatchers:
            torch.testing.assert_close(dispatcher.target, torch.arange(64))
        if metadata_first:
            assert not adapter.metadata_gate.pending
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


class _StagedMoE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = _CheckpointedBranch()
        self.metadata_dispatcher = None

    def forward(self, hidden):
        if self.metadata_dispatcher is not None:
            self.metadata_dispatcher._maybe_dtoh_and_synchronize("before_permutation_1")
        return checkpoint(self.branch, hidden, use_reentrant=True)


class _StagedLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = _CheckpointedBranch()
        self.moe = _StagedMoE()

    def forward(self, hidden):
        attention = self.attention(hidden)
        return attention + self.moe(attention), None


@pytest.mark.parametrize("metadata_first", [False, True])
def test_activation_offload_prefix_transfers_before_moe_and_preserves_gradients(monkeypatch, metadata_first):
    te = pytest.importorskip("transformer_engine.pytorch.cpu_offload")
    if version("transformer-engine").split(".")[:2] != ["2", "18"] or te.NVTE_CPU_OFFLOAD_V1:
        pytest.skip("Adapter requires the TE 2.18 v2 offload engine")
    monkeypatch.setenv("RELAX_QWEN38_ACTIVATION_OFFLOAD_RESIDENT_LAYERS", "2")
    torch.manual_seed(812)
    reference = torch.nn.ModuleList([_StagedLayer() for _ in range(4)])
    actual = deepcopy(reference)
    dispatchers = []
    if metadata_first:
        for index, layer in enumerate(actual):
            layer.moe.metadata_dispatcher = _MetadataDispatcher()
            dispatchers.append((index, layer.moe.metadata_dispatcher))
    adapter = _DecoderOffload(
        list(actual),
        metadata_dispatchers=dispatchers,
        early_offload_modules={index: layer.moe for index, layer in enumerate(actual)},
    )
    starts = []
    # Observe the actual TE enqueue; it must occur inside the current layer,
    # before its MoE expert computation, not at the next layer boundary.
    for index in adapter.prefix_layers:
        actual[index].moe.branch.register_forward_pre_hook(
            lambda module, args, index=index: starts.append(
                (index, adapter.prefix.layer_states[index].state, adapter.pending_backward)
            )
        )
    first_buffer = None
    for rows in (1280, 1024):
        starts.clear()
        x = torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        expected, result = x, y
        for layer in reference:
            expected = layer(expected)[0]
        for layer in actual:
            result = layer(result)[0]
        assert starts == [(0, "offload_started", False), (1, "offload_started", False)]
        assert adapter.prefix.get_offloaded_total_size_mb() > 0
        saved = adapter.prefix.layer_states[0].cpu_tensor_group.tensor_list[0]
        assert saved.is_pinned() and not saved.requires_grad
        if first_buffer is None:
            first_buffer = saved.data_ptr()
        else:
            assert saved.data_ptr() == first_buffer
        del saved
        # This layer's tail is only an add; its sole potential large save is
        # the MoE checkpoint input, which must not enter the tail transfer group.
        assert adapter.synchronizer.get_offloaded_total_size_mb() == 0
        if metadata_first:
            assert not adapter.metadata_gate.pending
        torch.testing.assert_close(result, expected)
        expected.square().mean().backward()
        result.square().mean().backward()
        torch.testing.assert_close(y.grad, x.grad)
        for parameter, original in zip(actual.parameters(), reference.parameters()):
            torch.testing.assert_close(parameter.grad, original.grad)
            parameter.grad = original.grad = None
        assert adapter.prefix.get_offloaded_total_size_mb() == 0
        assert not adapter.pending_backward
        assert adapter.next_layer == 0
