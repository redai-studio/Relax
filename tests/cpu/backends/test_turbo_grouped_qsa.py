# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise grouped QSA dispatch with CPU tensors and native operator
doubles."""

import importlib.util
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from relax.backends.fsdp_turbo.performance_ops.context_parallel import _grouped_block_ids
from relax.backends.fsdp_turbo.performance_ops.qsa_grouped_local import qsa_grouped_local_forward


@pytest.mark.parametrize("validate", [False, True])
def test_grouped_indexer_only_receives_causal_mask_for_validation(validate):
    indexer = Mock(qsa_triton_validate_prefix_mask=validate)
    hidden = torch.zeros(1, 3, 2)
    validity = torch.tensor([[1, 1, 0, 0]])
    _grouped_block_ids(indexer, hidden, (), validity)
    assert indexer.call_args.kwargs["return_block_ids"]
    mask = indexer.call_args.args[2]
    if validate:
        expected = torch.tensor([[[[1, 0, 0], [1, 1, 0], [1, 1, 0]]]], dtype=torch.bool)
        allowed = mask if mask.dtype == torch.bool else mask >= 0
        torch.testing.assert_close(allowed, expected)
    else:
        assert mask is None


@pytest.fixture
def grouped_ops(monkeypatch):
    # Emulate a differentiable per-head native operation. The actual Relax
    # planner, KV slicing and autograd adapter run unchanged.
    def forward(q, k, v, *args):
        return q + 2 * k + 3 * v, q.new_empty(0)

    def backward(q, k, v, dout, *args):
        summed = dout.sum(1, keepdim=True)
        return dout, 2 * summed, 3 * summed

    plan = Mock(side_effect=lambda carrier, rows, descriptors, *args: (carrier, rows, descriptors))
    native = SimpleNamespace(plan=plan, forward_fp32=forward, backward=backward)
    monkeypatch.setitem(sys.modules, "qwen38_fused_train_ops.grouped_qsa", SimpleNamespace(binding=lambda: native))
    name = "relax.backends.fsdp_turbo.performance_ops.qsa_grouped_ascendc"
    spec = importlib.util.find_spec(name)
    ops = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ops)
    monkeypatch.setitem(sys.modules, name, ops)
    return ops


@pytest.mark.parametrize("length, capacity", [(1024, 256), (16384, 2112), (16385, 2112)])
def test_grouped_capacity_boundary(grouped_ops, length, capacity):
    for budget in (4, 2048):
        grouped_ops.validate_grouped_qsa(length, budget, 4, 256)
    for budget in (-4, 0, 2047, 2052, 4092, 4096):
        with pytest.raises(ValueError, match=rf"token_budget.*2048.*{budget}"):
            grouped_ops.validate_grouped_qsa(length, budget, 4, 256)

    offsets = (0, length)
    cfg = grouped_ops.layout(offsets, offsets, 512, 4, "cpu")
    assert cfg.capacity == capacity and not cfg.needs_capacity_check


@pytest.mark.parametrize("validate", [False, True])
def test_local_grouped_qsa_shares_plan_and_preserves_head_order_and_gradients(monkeypatch, grouped_ops, validate):
    monkeypatch.setitem(
        sys.modules,
        "transformers.models.qwen4_exp.modeling_qwen4_exp",
        SimpleNamespace(apply_rotary_pos_emb=lambda q, k, *args: (q, k)),
    )
    layer = nn.Module()
    layer.config = SimpleNamespace(num_attention_heads=4, num_key_value_heads=2)
    layer.head_dim, layer.scaling, layer.attention_dropout = 256, 1 / 16, 0
    layer.q_proj, layer.k_proj, layer.v_proj = nn.Linear(3, 2048), nn.Linear(3, 512), nn.Linear(3, 512)
    layer.q_norm, layer.k_norm, layer.o_proj = nn.Identity(), nn.Identity(), nn.Identity()
    layer.indexer = Mock(
        qsa_triton_validate_prefix_mask=validate,
        token_budget=8,
        compress_ratio=4,
        return_value=torch.empty(1, 0, 3, dtype=torch.int32),
    )
    x = torch.arange(12, dtype=torch.float32).reshape(1, 4, 3).requires_grad_()
    mask = torch.full((1, 1, 4, 4), -torch.inf).triu(1)
    out, _ = qsa_grouped_local_forward(layer, x, (), mask)
    assert layer.indexer.call_args.args[2] is (mask if validate else None)
    assert grouped_ops.binding().plan.call_count == 1
    q, gate = layer.q_proj(x).reshape(1, 4, 4, 512).chunk(2, -1)
    k, v = (proj(x).reshape(1, 4, 2, 256).repeat_interleave(2, dim=2) for proj in (layer.k_proj, layer.v_proj))
    expected = ((q + 2 * k + 3 * v) * gate.sigmoid()).flatten(2)
    torch.testing.assert_close(out, expected)
    params = (x, *layer.parameters())
    torch.testing.assert_close(torch.autograd.grad(out.sum(), params), torch.autograd.grad(expected.sum(), params))
