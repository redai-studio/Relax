# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from relax.utils.env import Envs
from tests.cpu.backends.megatron.test_mtp_cp_layout_cpu import ROOT, load_functions


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("sp_size", [1, 2])
@pytest.mark.parametrize("empty_mask", [False, True])
def test_recomputed_mtp_head_retains_loss_metrics_and_gradients(dtype, sp_size, empty_mask):
    group = SimpleNamespace(size=lambda: sp_size)

    class Head(torch.nn.Module):
        sequence_parallel = sp_size > 1
        tp_group = group

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter((torch.arange(55).reshape(11, 5) % 13 - 6).to(dtype) / 8)
            self.projected_rows = []

        def forward(self, hidden, weight, runtime_gather_output):
            assert not weight.requires_grad
            # Simulate TP's contiguous sequence stripes with differentiable
            # peer inputs so loss depends on each stripe's hidden states.
            if self.sequence_parallel:
                hidden = torch.cat([hidden, hidden + 0.25], dim=0)
            self.projected_rows.append(hidden.shape[0])
            return F.linear(hidden, weight), None

    def token_ce(labels, logits):
        return F.cross_entropy(logits[:, 0].float(), labels[0], reduction="none").unsqueeze(0)

    def acceptance(logits, labels, mask, head, gather_output, tp_group):
        assert tp_group is group
        matches = (logits[:, 0].argmax(-1) == labels[0]) & mask[0]
        return matches.sum(), mask.sum()

    namespace = load_functions(
        ROOT / "relax/models/common/chunked_mtp_loss.py",
        ["_recomputed_mtp_head_ce"],
        {"torch": torch, "checkpoint": checkpoint, "_COMPUTE_MTP_ACCEPTANCE_COUNTS": acceptance},
    )
    head = Head()
    rows = 7
    hidden = (((torch.arange(rows * 5).reshape(rows, 1, 5) % 9) - 4).to(dtype) / 4).requires_grad_()
    reference_hidden = hidden.detach().clone().requires_grad_()
    labels = (torch.arange(rows * sp_size) % 11).unsqueeze(0)
    mask = torch.zeros_like(labels, dtype=torch.bool) if empty_mask else labels % 3 != 0
    weight = head.weight.detach()

    reference_logits, _ = head(reference_hidden, weight, None)
    reference = token_ce(labels, reference_logits)
    reference_counts = acceptance(reference_logits, labels, mask, head, None, group)
    saved_shapes = []

    def track_saved(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(track_saved, lambda tensor: tensor):
        actual, correct, total = namespace["_recomputed_mtp_head_ce"](
            hidden, labels, head, weight, None, token_ce, None, 4, group, mask
        )
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert (correct, total) == reference_counts
    assert all(11 not in shape for shape in saved_shapes), "No vocabulary-sized activations should survive forward"
    forward_projections = len(head.projected_rows)
    (0.2 * (actual * mask).sum()).backward()
    (0.2 * (reference * mask).sum()).backward()
    assert len(head.projected_rows) == 2 * forward_projections - 1
    assert max(head.projected_rows[1:]) <= 4
    assert head.weight.grad is None
    torch.testing.assert_close(hidden.grad, reference_hidden.grad, rtol=0, atol=0)


def test_grpo_chunked_gate_requires_opt_in_and_detached_native_head(monkeypatch):
    global_vars = ModuleType("megatron.training.global_vars")
    args = SimpleNamespace(
        enable_mtp_training=True,
        loss_type="policy_loss",
        advantage_estimator="grpo",
        task_type="causal_lm",
        mtp_detach_paths=["lm-head"],
    )
    global_vars.get_args = lambda: args
    monkeypatch.setitem(sys.modules, global_vars.__name__, global_vars)
    gate = load_functions(
        ROOT / "relax/models/common/chunked_mtp_loss.py",
        ["_grpo_chunked_mtp_enabled"],
        {"Envs": Envs},
    )["_grpo_chunked_mtp_enabled"]
    monkeypatch.delenv("RELAX_GRPO_CHUNKED_MTP_LOSS", raising=False)
    assert not gate()
    monkeypatch.setenv("RELAX_GRPO_CHUNKED_MTP_LOSS", "1")
    assert gate()
    args.cross_entropy_loss_fusion = True
    assert not gate()
    args.cross_entropy_loss_fusion = False
    args.mtp_detach_paths = ["backbone"]
    assert not gate()
    args.mtp_detach_paths = None
    assert not gate()
