# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest
import torch

from relax.models.qwen4.static_expert_placement import install, place_weight


def test_static_placement_preserves_router_to_expert_pairing():
    router = torch.tensor([[2.0, 1.0], [1.0, -2.0], [0.0, 3.0]])
    experts = torch.tensor([[0.5, 1.0], [2.0, -0.5], [3.0, 2.0]])
    hidden = torch.tensor([1.0, 3.0])
    permutation = [2, 0, 1]
    physical_router = place_weight(router, permutation)
    physical_experts = torch.stack([place_weight(experts, permutation, slot) for slot in range(3)])
    expected = (router @ hidden).softmax(0) @ (experts @ hidden)
    actual = (physical_router @ hidden).softmax(0) @ (physical_experts @ hidden)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(("pp_size", "mtp_layers"), [(2, 1), (1, None)])
def test_static_placement_rejects_incomplete_layer_ownership_before_import(pp_size, mtp_layers):
    args = SimpleNamespace(pipeline_model_parallel_size=pp_size, mtp_num_layers=mtp_layers)
    with pytest.raises(ValueError, match="PP=1 and exactly one MTP layer"):
        install(args)
