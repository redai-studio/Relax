# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest
import torch


def test_grouped_export_merges_each_ep_ranks_own_expert(monkeypatch):
    bridge_module = pytest.importorskip("relax.models.qwen4.bridge")
    bridge = bridge_module.Qwen4MoeVLBridge()
    task = SimpleNamespace(
        param_name="decoder.layers.0.mlp.experts.linear_fc2.to_wrap.weight1",
        global_param_name="decoder.layers.0.mlp.experts.linear_fc2.to_wrap.weight1",
        mapping=SimpleNamespace(ep_size=2),
    )
    # Two EP ranks, two local experts each. Export local expert 1 (global IDs 1 and 3).
    a = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]], [[5.0, 6.0]], [[7.0, 8.0]]])
    b = torch.tensor([[[1.0]], [[2.0]], [[3.0]], [[4.0]]])
    adapter = SimpleNamespace(
        alpha=2,
        dim=1,
        adapter_key=None,
        linear_in_weight=SimpleNamespace(weight=a[:2]),
        linear_out_weight=SimpleNamespace(weight=b[:2]),
    )

    def gather(weight):
        # Model the remote EP rank at the collective boundary.
        remote = a[2:] if weight.shape[-1] == 2 else b[2:]
        return [weight, remote if weight.ndim == 3 else remote[1]]

    monkeypatch.setattr(bridge, "_gather_expert_adapter_weight", gather)
    bases = torch.tensor([[[10.0, 20.0]], [[30.0, 40.0]]])
    merged = bridge._merge_grouped_export_adapter_weights(task, {"down_proj": bases}, [adapter], 4)
    torch.testing.assert_close(merged["down_proj"], torch.tensor([[[22.0, 36.0]], [[86.0, 104.0]]]))
