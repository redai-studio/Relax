# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Packed Qwen attention contracts.

CPU doubles replace only device operators.
"""

import importlib.util
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from relax.backends.fsdp_turbo import packed_model
from relax.backends.fsdp_turbo.packed_sft import DocumentLayout
from relax.backends.fsdp_turbo.performance_ops.packed_attention import pack_rows, restore_rows


@pytest.mark.parametrize("cp", [1, 2, 4])
def test_rank_order_and_padding_gradients(cp):
    layout = DocumentLayout((1, 9, 3, 16), cp)
    x = torch.randn(1, 29, 3, requires_grad=True)
    physical = torch.cat([DocumentLayout(layout.lengths, cp, r).shard(x, fill=17) for r in range(cp)], 1)
    with torch.inference_mode():
        pack_rows(physical, layout)
    packed = pack_rows(physical.transpose(1, 2), layout, 2).transpose(1, 2)
    torch.testing.assert_close(packed, x)
    restored = restore_rows(packed, layout)
    torch.testing.assert_close(restored, physical.masked_fill(physical == 17, 0))
    restored.square().sum().backward()
    torch.testing.assert_close(x.grad, 2 * x)


def test_packed_gdn_replay(monkeypatch):
    ops = pytest.importorskip("fsdp_turbo.ops")

    calls = []

    def conv(x, weight, bias, cu_seqlens, **kwargs):
        calls.append(("conv", cu_seqlens.tolist()))
        y = torch.cat(
            [
                nn.functional.conv1d(part.transpose(1, 2), weight.T[:, None], bias, padding=2, groups=8)[:, :, :-2]
                for part in x.split(cu_seqlens.diff().tolist(), 1)
            ],
            2,
        )
        return nn.functional.silu(y.transpose(1, 2)), None

    def scan(q, k, v, g, beta, cu_seqlens, **kwargs):
        calls.append(("scan", cu_seqlens.tolist()))
        update = (q * k + v) * (g * beta).unsqueeze(-1)
        return torch.cat([part.cumsum(1) for part in update.split(cu_seqlens.diff().tolist(), 1)], 1), None

    monkeypatch.setattr(importlib.import_module("fsdp_turbo.ops.causal_conv1d"), "causal_conv1d", conv)
    monkeypatch.setattr(ops, "get_op", lambda name: scan)
    layer = nn.Module()
    layer.key_dim, layer.value_dim = 2, 4
    layer.head_v_dim = layer.head_k_dim = 2
    layer.activation, layer.causal_conv1d_implementation = "silu", "triton"
    layer.gdn_grouped_qk = layer._relax_varlen = True
    layer.in_proj_qkv, layer.in_proj_z = nn.Linear(3, 8), nn.Linear(3, 4)
    layer.in_proj_b, layer.in_proj_a = nn.Linear(3, 2), nn.Linear(3, 2)
    layer.A_log, layer.dt_bias = nn.Parameter(torch.zeros(2)), nn.Parameter(torch.randn(2))
    layer.conv1d, layer.out_proj = nn.Conv1d(8, 8, 3, groups=8), nn.Linear(4, 3)
    layer.norm = lambda h, z: h * z.sigmoid()

    def run(x, lengths):
        return packed_model._gdn_forward(layer, None, x, sft_packing_layout=DocumentLayout(lengths))

    lengths = (1, 5, 3)
    x = torch.randn(1, sum(lengths), 3, requires_grad=True)
    out = checkpoint(run, x, lengths, use_reentrant=False)
    params = (x, *layer.parameters())
    grads = torch.autograd.grad(out.sum(), params)
    assert calls == [("conv", [0, 1, 6, 9]), ("scan", [0, 1, 6, 9])] * 2
    ref = torch.cat([run(t, (t.size(1),)) for t in x.split(lengths, 1)], 1)
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(grads, torch.autograd.grad(ref.sum(), params))


def test_tnd_indexer_resets_blocks(monkeypatch):
    # Return the two most recent complete blocks for each sparse query.
    def select(q, k, weights, topk, **kwargs):
        assert kwargs["layout_k"] == kwargs["layout_q"] == "TND"
        assert kwargs["cu_seqlens_q"].tolist() == [0, 2, 8]
        assert kwargs["cu_seqlens_k"].tolist() == [0, 3, 7]
        assert kwargs["cmp_residual_k"].tolist() == [1, 1]
        torch.testing.assert_close(k[:, 0, 0], torch.tensor([2.5, 6.5, 10.5, 19.5, 23.5, 27.5, 31.5]))
        return torch.tensor([[2, 1]] * 6 + [[3, 2]] * 2, dtype=torch.int32)[:, None], None

    ops = SimpleNamespace(lightning_indexer=Mock(side_effect=select), lightning_indexer_metadata=Mock())
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", ops)
    spec = importlib.util.find_spec("relax.backends.fsdp_turbo.performance_ops.qsa_indexer")
    impl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impl)
    lengths = (1, 13, 4, 17)
    n = sum(lengths)
    indexer = SimpleNamespace(compress_ratio=4, token_budget=8, k_layernorm=nn.Identity())
    q = torch.zeros(1, n, 2, 128)
    k = torch.arange(n).float().view(1, n, 1).expand(1, n, 128)
    carrier = impl._packed_block_starts(indexer, q, k, torch.ones_like(k), torch.zeros_like(k), lengths)
    assert ops.lightning_indexer.call_count == 1
    assert ops.lightning_indexer_metadata.call_count == 1
    for start, length in zip(DocumentLayout(lengths).offsets, lengths):
        for pos in range(length):
            count, tail = divmod(pos + 1, 4)
            expected = list(range(max(0, count - 2), count)) + ([count] if tail else [])
            actual = sorted(i for i in carrier[start + pos].tolist() if i >= 0)
            assert actual == [start + 4 * i for i in expected]


def test_packed_grouped_qsa_matches_documents(monkeypatch):
    pytest.importorskip("fsdp_turbo")
    calls = []

    def grouped(q, k, v, carrier, rows, cu_q, cu_k, offsets, kv_offsets, scale):
        assert tuple(cu_q.tolist()) == tuple(cu_k.tolist()) == offsets == kv_offsets
        assert rows.tolist() == [list(range(q.size(0)))]
        calls.append(offsets)
        parts = []
        for a, b in zip(offsets, offsets[1:]):
            scores = torch.einsum("thd,shd->hts", q[a:b], k[a:b]) * scale
            weights = scores.masked_fill(torch.ones(b - a, b - a, dtype=torch.bool).triu(1), -torch.inf).softmax(-1)
            parts.append(torch.einsum("hts,shd->thd", weights, v[a:b]))
        return torch.cat(parts)

    monkeypatch.setitem(
        sys.modules,
        "transformers.models.qwen4_exp.modeling_qwen4_exp",
        SimpleNamespace(apply_rotary_pos_emb=lambda q, k, cos, sin: (q * cos[:, None], k * cos[:, None])),
    )
    monkeypatch.setitem(
        sys.modules,
        "relax.backends.fsdp_turbo.performance_ops.qsa_grouped_ascendc",
        SimpleNamespace(grouped_attention=grouped),
    )
    layer = nn.Module()
    layer.config = SimpleNamespace(num_attention_heads=2, num_key_value_heads=1)
    layer._relax_varlen, layer.head_dim, layer.scaling, layer.attention_dropout = True, 256, 1 / 16, 0
    layer.q_proj, layer.k_proj, layer.v_proj = nn.Linear(3, 1024), nn.Linear(3, 256), nn.Linear(3, 256)
    layer.o_proj = nn.Linear(512, 3)
    layer.q_norm, layer.k_norm = nn.Identity(), nn.Identity()
    layer.indexer = Mock(return_value=None)
    lengths = (3, 1, 7)
    x = torch.randn(1, sum(lengths), 3, requires_grad=True)
    pos = torch.randn(1, sum(lengths), 256)

    def run(x, pos, lengths):
        return packed_model._qsa_forward(layer, None, x, (pos, pos), sft_packing_layout=DocumentLayout(lengths))[0]

    out = run(x, pos, lengths)
    assert calls == [(0, 3, 4, 11)]
    assert layer.indexer.call_count == 1 and layer.indexer.call_args.kwargs["packed_lengths"] == lengths
    ref = torch.cat([run(h, p, (h.size(1),)) for h, p in zip(x.split(lengths, 1), pos.split(lengths, 1))], 1)
    torch.testing.assert_close(out, ref)
    params = (x, *layer.parameters())
    torch.testing.assert_close(torch.autograd.grad(out.sum(), params), torch.autograd.grad(ref.sum(), params))


@pytest.mark.parametrize("kind", ["gdn", "qsa"])
def test_other_backends_keep_per_document_fallback(kind):
    x = torch.randn(1, 7, 2)
    kwargs = {"sft_packing_layout": DocumentLayout((2, 5))}
    if kind == "gdn":
        original = Mock(side_effect=lambda h, **kw: h)
        out = packed_model._gdn_forward(nn.Module(), original, x, **kwargs)
    else:
        original = Mock(side_effect=lambda h, p, **kw: (h, None))
        out, _ = packed_model._qsa_forward(nn.Module(), original, x, (x, x), **kwargs)
    assert [call.args[0].size(1) for call in original.call_args_list] == [2, 5]
    torch.testing.assert_close(out, x)


@pytest.mark.parametrize("enabled", [False, True])
def test_install_selects_varlen_for_backbone_and_mtp(enabled):
    from relax.backends.fsdp_turbo.performance_config import PerformanceConfig

    def layer():
        module = nn.Module()
        module.linear_attn = nn.Identity()
        module.self_attn = nn.Identity()
        return module

    model = nn.Module()
    model.config = SimpleNamespace(model_type="qwen4_exp")
    model.enable_mtp = True
    model.model = nn.Module()
    model.model.language_model = nn.Module()
    model.model.language_model.layers = nn.ModuleList([layer()])
    model.mtp = nn.Module()
    model.mtp.layers = nn.ModuleList([layer()])
    settings = (
        dict(
            gdn_implementation="ascendc",
            causal_conv1d_implementation="ascendc",
            qsa_indexer_implementation="ascendc",
            attention_implementation="ascendc_grouped",
            skip_gdn_recompute=False,
        )
        if enabled
        else {}
    )
    config = SimpleNamespace(
        distributed=SimpleNamespace(tensor_parallel_size=1),
        memory=SimpleNamespace(chunk_loss=True),
        relax_performance=PerformanceConfig.from_dict(dict(use_packing=True, **settings)),
    )
    args = SimpleNamespace(loss_type="sft", micro_batch_size=1, calculate_per_token_loss=True)
    packed_model.prepare_packing(model)
    packed_model.install_packing(SimpleNamespace(model=model, config=config), args)
    for block in (model.model.language_model.layers[0], model.mtp.layers[0]):
        assert block.linear_attn._relax_varlen is enabled
        assert block.self_attn._relax_varlen is enabled
