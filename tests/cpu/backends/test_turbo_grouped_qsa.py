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

from relax.backends.fsdp_turbo.performance_ops import context_parallel as cp
from relax.backends.fsdp_turbo.performance_ops import qhc_ascendc
from relax.backends.fsdp_turbo.performance_ops.qsa_grouped_local import (
    _validate_causal_mask,
    qsa_grouped_local_forward,
)


@pytest.fixture
def grouped_ops(monkeypatch):
    # Emulate a differentiable per-head native operation. The actual Relax
    # planner, KV slicing and autograd adapter run unchanged.
    def forward(q, k, v, *args, **kwargs):
        return q + 2 * k + 3 * v, q.new_empty(0)

    def backward(q, k, v, dout, *args, **kwargs):
        summed = dout.sum(1, keepdim=True)
        return dout, 2 * summed, 3 * summed

    plan = Mock(side_effect=lambda carrier, rows, descriptors, *args: (carrier, rows, descriptors))
    native = SimpleNamespace(
        qsa_group_plan=plan,
        qsa_grouped_attention_metadata=lambda *args, **kwargs: None,
        qsa_grouped_attention=forward,
        qsa_grouped_attention_grad=backward,
    )
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace(ops=native))
    name = "relax.backends.fsdp_turbo.performance_ops.qsa_grouped_ascendc"
    spec = importlib.util.find_spec(name)
    ops = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ops)
    monkeypatch.setitem(sys.modules, name, ops)
    return ops


@pytest.mark.parametrize("length, capacity", [(1024, 256), (16384, 2112), (16385, 2112)])
def test_grouped_capacity_boundary(grouped_ops, length, capacity):
    for budget in (4, 2048):
        grouped_ops.validate_grouped_qsa(budget, 4, 256, 4, 2)
    for budget in (-4, 0, 2047, 2052, 4092, 4096):
        with pytest.raises(ValueError, match=rf"token_budget.*2048.*{budget}"):
            grouped_ops.validate_grouped_qsa(budget, 4, 256, 4, 2)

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
    layer.double()
    x = torch.arange(12, dtype=torch.float64).reshape(1, 4, 3).requires_grad_()
    mask = torch.full((1, 1, 4, 4), -torch.inf).triu(1)
    with pytest.raises(ValueError, match="KV cache"):
        qsa_grouped_local_forward(layer, x, (), mask, past_key_values=object())
    with pytest.raises(ValueError, match="MBS=1"):
        qsa_grouped_local_forward(layer, x.expand(2, -1, -1), (), mask)
    with pytest.raises(ValueError, match="full causal mask"):
        qsa_grouped_local_forward(layer, x, (), None)
    layer.indexer.assert_not_called()
    out, _ = qsa_grouped_local_forward(layer, x, (), mask)
    assert layer.indexer.call_args.args[2] is None
    assert grouped_ops.binding().qsa_group_plan.call_count == 1
    q, gate = layer.q_proj(x).reshape(1, 4, 4, 512).chunk(2, -1)
    k, v = (proj(x).reshape(1, 4, 2, 256).repeat_interleave(2, dim=2) for proj in (layer.k_proj, layer.v_proj))
    expected = ((q + 2 * k + 3 * v) * gate.sigmoid()).flatten(2)
    torch.testing.assert_close(out, expected)
    params = (x, *layer.parameters())
    torch.testing.assert_close(torch.autograd.grad(out.sum(), params), torch.autograd.grad(expected.sum(), params))


@pytest.mark.parametrize("boolean", [True, False])
def test_grouped_mask_requires_single_unpadded_sequence(boolean):
    causal = torch.ones(1, 1, 257, 257, dtype=torch.bool).tril()

    def check(mask):
        _validate_causal_mask(
            mask if boolean else torch.zeros_like(mask, dtype=torch.float32).masked_fill(~mask, -torch.inf), 257
        )

    check(causal)
    for row, col in [(256, 256), (256, 0), (0, 256)]:
        invalid = causal.clone()
        invalid[..., row, col] = ~invalid[..., row, col]
        with pytest.raises(RuntimeError, match="unpadded"):
            check(invalid)


@pytest.mark.parametrize("kv_heads, cp_size", [(1, 1), (1, 2), (2, 1)])
def test_grouped_local_head_limit(grouped_ops, kv_heads, cp_size):
    partitions = max(kv_heads, cp_size)
    grouped_ops.validate_grouped_qsa(8, 4, 256, 16 * partitions, kv_heads, cp_size)
    for local_heads in (17, 32):
        with pytest.raises(ValueError, match="16 local"):
            grouped_ops.validate_grouped_qsa(8, 4, 256, local_heads * partitions, kv_heads, cp_size)


@pytest.mark.parametrize("rank", [0, 1])
def test_ulysses_partial_kv_groups(monkeypatch, grouped_ops, rank):
    monkeypatch.setattr(cp, "dist", SimpleNamespace(get_world_size=lambda group: 2, get_rank=lambda group: rank))
    monkeypatch.setitem(
        sys.modules,
        "transformers.models.qwen4_exp.modeling_qwen4_exp",
        SimpleNamespace(apply_rotary_pos_emb=lambda q, k, *args: (q, k)),
    )
    base = "fsdp_turbo.distributed.context_parallel."

    def gather(x, group=None, gather_dim=2):
        return torch.cat([x, x], dim=gather_dim)

    def exchange(x, group, scatter_dim, gather_dim):
        return gather(x.chunk(2, dim=scatter_dim)[rank], group, gather_dim=gather_dim)

    monkeypatch.setitem(sys.modules, base + "ulysses.utils", SimpleNamespace(ulysses_all_to_all=exchange))
    monkeypatch.setitem(sys.modules, base + "kv_allgather.utils", SimpleNamespace(kv_allgather=gather))
    monkeypatch.setitem(
        sys.modules,
        base + "ulysses.ulysses_attention",
        SimpleNamespace(_gather_sequence=lambda x, group: torch.cat([x, x], dim=1)),
    )
    layer = nn.Module()
    layer.config = SimpleNamespace(num_attention_heads=12, num_key_value_heads=3)
    layer.head_dim, layer.scaling, layer.attention_dropout = 256, 1 / 16, 0
    layer.indexer = Mock(
        token_budget=8,
        compress_ratio=4,
        qsa_triton_validate_prefix_mask=False,
        return_value=torch.empty(1, 0, 3, dtype=torch.int32),
    )
    # This checks head routing/autograd, not native low-precision numerics.
    # Use float64: grouped and expanded-reference backward reduce head
    # contributions differently, amplifying FP32 cancellation in x.grad.
    x = torch.randn(1, 3, 2, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0]])

    def run(validity):
        return cp.qsa_grouped_forward(layer, x, (), validity, ulysses_group=None, cp_sequence_length=4)[0]

    with pytest.raises(RuntimeError, match="unpadded"):
        run(torch.tensor([[1, 0, 1, 1, 0, 0]]))
    with pytest.raises(RuntimeError, match="unpadded"):
        run(torch.tensor([[1, 1, 2, 2, 0, 0]]))
    layer.attention_dropout = 0.1
    with pytest.raises(ValueError, match="dropout"):
        run(mask)
    layer.attention_dropout = 0
    layer.config.num_attention_heads = 9
    with pytest.raises(ValueError, match="divisible"):
        run(mask)
    layer.config.num_attention_heads = 12
    layer.q_proj = nn.Linear(2, 6144, dtype=x.dtype)
    layer.k_proj = nn.Linear(2, 768, dtype=x.dtype)
    layer.v_proj = nn.Linear(2, 768, dtype=x.dtype)
    layer.q_norm, layer.k_norm, layer.o_proj = nn.Identity(), nn.Identity(), nn.Identity()
    # Compare equivalent reductions in double precision to limit cancellation in input gradients.
    layer.double()
    x = x.detach().double().requires_grad_()
    out = run(mask)
    assert grouped_ops.binding().qsa_group_plan.call_count == 1
    assert layer.indexer.call_args.args[2] is None
    assert layer.indexer.call_args.kwargs["return_block_ids"]
    assert layer.indexer.call_args.args[0].shape[1] == 4
    q, gate = layer.q_proj(x).reshape(1, 3, 12, 512).chunk(2, -1)
    k, v = (proj(x).reshape(1, 3, 3, 256).repeat_interleave(4, dim=2) for proj in (layer.k_proj, layer.v_proj))
    local = (q + 2 * k + 3 * v).chunk(2, dim=2)[rank]
    full = torch.cat([local, local[:, :1], torch.zeros_like(local[:, :2])], dim=1)
    expected = (gather(full.chunk(2, dim=1)[rank]) * gate.sigmoid()).flatten(2)
    torch.testing.assert_close(out, expected)
    params = (x, *layer.parameters())
    torch.testing.assert_close(torch.autograd.grad(out.sum(), params), torch.autograd.grad(expected.sum(), params))


def test_qhc_checks_wheel_during_configuration(monkeypatch):
    from relax.backends.fsdp_turbo.performance import configure_model

    name = "cann_ops_transformer.ops"
    options = SimpleNamespace(attention_implementation="native", qhc_implementation="ascendc")
    config = SimpleNamespace(relax_performance=options, distributed=SimpleNamespace())
    monkeypatch.setitem(sys.modules, name, None)
    qhc_ascendc.load_qhc.cache_clear()
    with pytest.raises(RuntimeError, match="cann_ops_transformer.ops"):
        configure_model(config, None)
