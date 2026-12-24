# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Run the installed FSDPTurbo GDN adapters with deterministic device operators."""

from importlib import import_module
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from relax.backends.fsdp_turbo import packed_model
from relax.backends.fsdp_turbo.packed_sft import DocumentLayout


def test_unpacked_triton_convolution_omits_segment_argument(monkeypatch):
    from relax.backends.fsdp_turbo.performance_ops.context_parallel import conv_time_first

    def triton(*, x, weight, bias, activation):
        return x, None

    monkeypatch.setattr(import_module("fsdp_turbo.ops.triton.causal_conv1d"), "causal_conv1d_triton", triton)
    layer = SimpleNamespace(head_v_dim=2, causal_conv1d_implementation="triton_fp32")
    x = torch.ones(1, 4, 2)
    torch.testing.assert_close(conv_time_first(layer, x, torch.ones(2, 3), None, "silu"), x)


def test_packed_gdn_replay(monkeypatch):
    from fsdp_turbo import ops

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

    monkeypatch.setattr(import_module("fsdp_turbo.ops.causal_conv1d"), "causal_conv1d", conv)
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
