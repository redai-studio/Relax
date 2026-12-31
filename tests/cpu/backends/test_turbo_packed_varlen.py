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

    from relax.backends.fsdp_turbo.performance_ops.qsa_grouped_local import qsa_grouped_local_forward

    plans = []

    def plan(carrier, rows, descriptors, group_size, capacity, max_blocks):
        assert rows.tolist() == [list(range(carrier.size(0)))]
        plans.append((carrier.tolist(), descriptors.tolist()))
        return carrier, rows, descriptors

    def attention(q, k, v, blocks, scale):
        # The test documents fit in two four-token blocks. Use the actual
        # planner input to select keys instead of rebuilding document slices.
        keys = torch.arange(k.size(0))
        delta = keys - blocks.unsqueeze(-1)
        chosen = ((blocks.unsqueeze(-1) >= 0) & (delta >= 0) & (delta < 4)).any(1)
        chosen &= keys <= torch.arange(q.size(0))[:, None]
        scores = torch.einsum("thd,shd->hts", q, k) * scale
        weights = scores.masked_fill(~chosen, -torch.inf).softmax(-1)
        return torch.einsum("hts,shd->thd", weights, v)

    def forward(q, k, v, blocks, rows, block_shape, **kwargs):
        cu_q, cu_k = kwargs["cu_seqlens_q"], kwargs["cu_seqlens_kv"]
        desc, used, scale = kwargs["attn_mask"], kwargs["seqused_q"], kwargs["softmax_scale"]
        assert cu_q.tolist() == cu_k.tolist() == [*desc[:, 0].tolist(), q.size(0)]
        assert used.tolist() == desc[:, 1].tolist()
        return attention(q, k, v, blocks, scale), q.new_empty(0)

    def backward(q, k, v, dout, out, lse, blocks, rows, block_shape, **kwargs):
        scale = kwargs["softmax_scale"]
        with torch.enable_grad():
            inputs = tuple(t.detach().requires_grad_() for t in (q, k, v))
            return torch.autograd.grad(attention(*inputs, blocks[0], scale), inputs, dout)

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

    monkeypatch.setitem(
        sys.modules,
        "transformers.models.qwen4_exp.modeling_qwen4_exp",
        SimpleNamespace(apply_rotary_pos_emb=lambda q, k, cos, sin: (q * cos[:, None], k * cos[:, None])),
    )
    layer = nn.Module()
    layer.config = SimpleNamespace(num_attention_heads=2, num_key_value_heads=1)
    layer._relax_varlen, layer.head_dim, layer.scaling, layer.attention_dropout = True, 256, 1 / 16, 0
    layer.q_proj, layer.k_proj, layer.v_proj = nn.Linear(3, 1024), nn.Linear(3, 256), nn.Linear(3, 256)
    layer.o_proj = nn.Linear(512, 3)
    layer.q_norm, layer.k_norm = nn.Identity(), nn.Identity()

    def index(hidden, positions, mask, *, packed_lengths=None, return_block_ids=False):
        if return_block_ids:
            return torch.empty(1, 0, 2, dtype=torch.int32)
        assert mask is None
        blocks = []
        start = 0
        for length in packed_lengths:
            blocks.extend([[start, start + 4 if row >= 4 else -1] for row in range(length)])
            start += length
        return torch.tensor(blocks, dtype=torch.int32)

    layer.indexer = Mock(side_effect=index)
    layer.indexer.token_budget, layer.indexer.compress_ratio = 4, 4
    layer.indexer.qsa_triton_validate_prefix_mask = True
    lengths = (3, 1, 7)
    x = torch.randn(1, sum(lengths), 3, requires_grad=True)
    pos = torch.randn(1, sum(lengths), 256)

    def run(x, pos, lengths):
        return packed_model._qsa_forward(layer, None, x, (pos, pos), sft_packing_layout=DocumentLayout(lengths))[0]

    out = run(x, pos, lengths)
    assert plans == [
        ([[0, -1]] * 3 + [[3, -1]] + [[4, -1]] * 4 + [[4, 8]] * 3, [[0, 3, 0, 1], [3, 1, 0, 1], [4, 7, 0, 2]])
    ]
    assert layer.indexer.call_count == 1 and layer.indexer.call_args.kwargs["packed_lengths"] == lengths
    parts = []
    for h, p in zip(x.split(lengths, 1), pos.split(lengths, 1)):
        causal = torch.ones(1, 1, h.size(1), h.size(1), dtype=torch.bool).tril()
        parts.append(qsa_grouped_local_forward(layer, h, (p, p), causal)[0])
    ref = torch.cat(parts, 1)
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
