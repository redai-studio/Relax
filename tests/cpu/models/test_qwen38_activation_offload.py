# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Policy rejection and live parameter-storage classification (no CUDA)."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from relax.models.qwen3_8.activation_offload import (
    _ActivationPool,
    _checkpoint_layer,
    _is_parameter_storage,
    configure_provider,
)


def test_activation_pool_reuses_storage_without_overwriting_live_mixed_dtype_saves():
    pool = _ActivationPool(pin_memory=False)
    # An odd byte count forces alignment before the next typed view.
    source = torch.arange(257, dtype=torch.int32).to(torch.uint8)
    first = pool.allocate_like(source)
    first.copy_(source)
    second = pool.allocate_like(torch.empty(1024, 512, dtype=torch.bfloat16))
    second.fill_(3)
    large = pool.allocate_like(torch.empty(8 << 20, dtype=torch.uint8))
    large.fill_(9)
    torch.testing.assert_close(first, source)
    torch.testing.assert_close(second, torch.full((1024, 512), 3, dtype=torch.bfloat16))
    assert pool.used_bytes == 257 + 1024 * 512 * 2 + (8 << 20)
    capacity = pool.reserved_bytes

    pool.reset()
    assert pool.used_bytes == 0
    smaller = pool.allocate_like(torch.empty(257, 512, dtype=torch.float32))
    assert smaller.data_ptr() == first.data_ptr()
    assert smaller.shape == (257, 512) and smaller.dtype == torch.float32
    assert pool.allocate_like(large).data_ptr() == large.data_ptr()
    assert pool.reserved_bytes == capacity


def _provider():
    return SimpleNamespace(
        qsa_indexer_n_heads=4,
        ple_layer_ids=[1, 2],
        bf16=True,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=2,
    )


@pytest.mark.parametrize("scope,modules", [("qsa", ["moe", "gdn"]), ("all_non_moe", ["moe"])])
def test_activation_offload_requires_opt_in_and_replaces_outer_replay(monkeypatch, scope, modules):
    monkeypatch.setenv("RELAX_QWEN38_ACTIVATION_OFFLOAD_SCOPE", scope)
    provider = _provider()
    original = deepcopy(vars(provider))
    monkeypatch.delenv("RELAX_QWEN38_ACTIVATION_OFFLOAD", raising=False)
    configure_provider(SimpleNamespace(loss_type="sft"), provider)
    assert vars(provider) == original
    monkeypatch.setenv("RELAX_QWEN38_ACTIVATION_OFFLOAD", "1")
    configure_provider(SimpleNamespace(loss_type="sft"), provider)
    # MCore rejects selective recomputation if full-replay chunk size survives.
    assert provider.recompute_granularity == "selective"
    assert provider.recompute_modules == modules
    assert provider.recompute_num_layers is None
    assert provider.recompute_method is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"pipeline_model_parallel_size": 2},
        {"cuda_graph_impl": "local"},
        {"fine_grained_activation_offloading": True},
        {"linear_cp_mode": "all_gather"},
    ],
)
def test_activation_offload_rejects_conflicts_before_policy_mutation(monkeypatch, overrides):
    monkeypatch.setenv("RELAX_QWEN38_ACTIVATION_OFFLOAD", "1")
    provider = _provider()
    vars(provider).update(overrides)
    original = deepcopy(vars(provider))
    with pytest.raises(ValueError):
        configure_provider(SimpleNamespace(loss_type="sft"), provider)
    assert vars(provider) == original


def test_activation_offload_recognizes_views_after_parameter_republication():
    layer = torch.nn.Linear(8, 8, bias=False)
    old_view = layer.weight.detach().view(4, 16)
    assert _is_parameter_storage(old_view, layer)
    assert not _is_parameter_storage(old_view.clone(), layer)
    # Model a child FSDP hook republishing a parameter into a new flat buffer.
    replacement = torch.empty(128)
    layer.weight.data = replacement[16:80].view(8, 8)
    assert not _is_parameter_storage(old_view, layer)
    assert _is_parameter_storage(layer.weight.detach().t(), layer)
    assert _is_parameter_storage(replacement[20:24], layer)


def test_activation_offload_preserves_parameter_gradients_with_frozen_inputs():
    weight = torch.nn.Parameter(torch.tensor([2.0, 3.0]))

    def forward(*, hidden_states):
        return hidden_states * weight

    output = _checkpoint_layer(forward, (), {"hidden_states": torch.tensor([5.0, 7.0])})
    output.sum().backward()
    torch.testing.assert_close(weight.grad, torch.tensor([5.0, 7.0]))


@pytest.mark.parametrize("with_prefix", [False, True])
def test_metadata_gate_orders_bulk_copy_after_metadata_without_changing_result(with_prefix):
    # CUDA/TE are boundaries here: verify enqueue order and ownership callbacks,
    # not GPU completion or performance. Real transfer/gradient checks need CUDA.
    from relax.models.qwen3_8.activation_offload import _MetadataFirstOffload

    calls = []
    event = object()
    result = object()
    state = SimpleNamespace(
        fwd_gpu_tensor_group=SimpleNamespace(tensor_list=[object()]),
        start_offload=lambda: calls.append("bulk"),
        release_activation_forward_gpu_memory=lambda: calls.append("release"),
    )
    prefix_state = SimpleNamespace(
        fwd_gpu_tensor_group=SimpleNamespace(tensor_list=[object()]),
        start_offload=lambda: calls.append("prefix_bulk"),
        release_activation_forward_gpu_memory=lambda: calls.append("prefix_release"),
    )
    dispatcher = SimpleNamespace(cuda_dtoh_point="before_permutation_1")

    def metadata(point, tokens_per_expert):
        assert tokens_per_expert is result
        calls.append("metadata")
        dispatcher.d2h_event = event
        return tokens_per_expert

    def wait(actual_event):
        assert actual_event is event
        calls.append("wait_metadata")

    dispatcher._maybe_dtoh_and_synchronize = metadata
    gate = _MetadataFirstOffload(
        SimpleNamespace(layer_states={0: state}, offload_stream=SimpleNamespace(wait_event=wait)),
        [(1, dispatcher)],
        {0: prefix_state} if with_prefix else None,
    )
    for _ in range(2):
        calls.clear()
        state.start_offload()
        if with_prefix:
            prefix_state.start_offload()
        assert calls == []
        assert dispatcher._maybe_dtoh_and_synchronize("before_permutation_1", result) is result
        state.release_activation_forward_gpu_memory()
        if with_prefix:
            prefix_state.release_activation_forward_gpu_memory()
            assert calls == ["metadata", "wait_metadata", "bulk", "prefix_bulk", "release", "prefix_release"]
        else:
            assert calls == ["metadata", "wait_metadata", "bulk", "release"]
        assert not gate.pending


def test_metadata_gate_honors_te_release_deadline_when_metadata_is_skipped():
    from relax.models.qwen3_8.activation_offload import _MetadataFirstOffload

    calls = []
    state = SimpleNamespace(
        fwd_gpu_tensor_group=SimpleNamespace(tensor_list=[object()]),
        start_offload=lambda: calls.append("bulk"),
        release_activation_forward_gpu_memory=lambda: calls.append("release"),
    )
    gate = _MetadataFirstOffload(SimpleNamespace(layer_states={0: state}, offload_stream=None), [])
    state.start_offload()
    state.release_activation_forward_gpu_memory()
    assert calls == ["bulk", "release"]
    assert not gate.pending
