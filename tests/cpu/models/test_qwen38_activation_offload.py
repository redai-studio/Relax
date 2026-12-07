# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Policy rejection and live parameter-storage classification (no CUDA)."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from relax.models.qwen3_8.activation_offload import _checkpoint_layer, _is_parameter_storage, configure_provider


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
