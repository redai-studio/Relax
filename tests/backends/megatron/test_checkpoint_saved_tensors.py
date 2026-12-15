# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CUDA tests for saved-tensor offload fast paths and zero-copy MoE metadata
transfer."""

from __future__ import annotations

import gc
import weakref

import pytest
import torch
from torch import nn

from relax.backends.megatron.checkpoint_saved_tensors import (
    _MIN_ELEMENTS,
    CheckpointActivationOffload,
    _Capture,
    _unpack,
)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA execution")


class _SaveMany(torch.autograd.Function):
    @staticmethod
    def forward(ctx, big, noncontig, aliased_big, small_alias, frozen_param, small_nonleaf, empty, inf_val):
        ctx.save_for_backward(big, noncontig, aliased_big, small_alias, frozen_param, small_nonleaf, empty, inf_val)
        return (big * 1.25).sum() + (noncontig * 0.5).sum() + aliased_big.sum() * 0.1 + small_nonleaf.sum()

    @staticmethod
    def backward(ctx, grad):
        big, noncontig, aliased_big, small_alias, frozen_param, small_nonleaf, empty, inf_val = ctx.saved_tensors
        assert empty.numel() == 0
        scale = inf_val[0].to(big.dtype)
        g_big = (grad * 1.25 + 0.01 * scale) * torch.ones_like(big) + 0.01 * frozen_param.mean()
        g_nc = grad * 0.5 * torch.ones_like(noncontig)
        g_ab = grad * 0.1 * torch.ones_like(aliased_big)
        g_sn = grad * torch.ones_like(small_nonleaf) + 0.001 * small_alias.mean()
        return g_big, g_nc, g_ab, None, None, g_sn, None, None


class _ToyLayer(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        self.frozen = nn.Parameter(torch.randn(hidden, dtype=torch.bfloat16) * 0.5, requires_grad=False)

    def forward(
        self,
        x: torch.Tensor,
        const_leaf: torch.Tensor,
        refs: list[weakref.ReferenceType] | None = None,
        *,
        mark_alias: bool = True,
    ):
        big = self.proj(x)
        noncontig = big.transpose(0, 1)
        backing = (x + 0.25).reshape(-1)
        small_alias = backing[:64].detach()
        if mark_alias:
            small_alias._TE_do_not_offload = True
        small_nonleaf = x[:4, :4] * 2.0
        if refs is not None:
            refs.append(weakref.ref(small_nonleaf))
        empty = torch.empty(0, device=x.device, dtype=x.dtype)
        scalar = _SaveMany.apply(big, noncontig, backing, small_alias, self.frozen, small_nonleaf, empty, const_leaf)
        return big + scalar * 1e-4


def test_checkpoint_saved_tensors_exact_gradients_and_fast_paths():
    torch.manual_seed(42)
    hidden = 512
    seq = (_MIN_ELEMENTS // hidden) + 64
    model = nn.ModuleList([_ToyLayer(hidden) for _ in range(2)]).cuda()
    x0 = torch.randn(seq, hidden, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x0)
    with torch.no_grad():
        const_leaf = torch.tensor([3.0], device="cuda", dtype=torch.bfloat16)

    def run(manager: CheckpointActivationOffload | None, *, mark_alias: bool = True):
        model.zero_grad(set_to_none=True)
        x = x0.detach().clone().requires_grad_(True)
        refs: list[weakref.ReferenceType] = []
        h = x
        prev = None
        for layer in model:
            if manager is None:
                h = layer(h, const_leaf, refs, mark_alias=mark_alias)
            else:
                h, prev = manager.run(lambda t, fn=layer: fn(t, const_leaf, refs, mark_alias=mark_alias), (h,), prev)
        h.backward(dy)
        out = [h.detach().clone(), x.grad.clone(), *(p.grad.clone() for p in model.parameters() if p.requires_grad)]
        del h, prev
        gc.collect()
        return out, refs

    expected, _ = run(None)
    manager = CheckpointActivationOffload(model, capacity_bytes=32 << 20, layers=model)
    actual, refs = run(manager, mark_alias=True)

    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert manager.stats["d2h_bytes"] > 0
    assert manager.stats["h2d_bytes"] == manager.stats["d2h_bytes"]
    assert all(ref() is None for ref in refs), "Non-leaf resident tensor leaked via autograd cycle"

    # A small _TE_do_not_offload view must exclude the entire aliased large storage from D2H.
    unmarked = CheckpointActivationOffload(model, capacity_bytes=32 << 20, layers=model)
    run(unmarked, mark_alias=False)
    assert manager.stats["d2h_bytes"] < unmarked.stats["d2h_bytes"]

    # Inference tensors bypass version-counter tuples on pack/unpack.
    with torch.inference_mode():
        inf_small = torch.tensor([1.0, 2.0], device="cuda", dtype=torch.bfloat16)
        inf_large = torch.zeros(seq, hidden, device="cuda", dtype=torch.bfloat16)
    capture = _Capture(manager, None)
    assert capture.pack(inf_small) is inf_small
    assert _unpack(capture.pack(inf_small)) is inf_small
    assert capture.pack(inf_large) is inf_large


class _SaveOne(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * 2.0

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad * x


@pytest.mark.parametrize("numel", [1024, _MIN_ELEMENTS + 1024])
def test_checkpoint_saved_tensors_detects_inplace_mutation(numel: int):
    layer = nn.Identity().cuda()
    model = nn.ModuleList([layer])
    manager = CheckpointActivationOffload(model, capacity_bytes=16 << 20, layers=model)
    x = torch.randn(numel, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = x.clone()
    out, _ = manager.run(lambda t: _SaveOne.apply(layer(t)), (y,), None)
    with torch.no_grad():
        y.add_(1.0)
    with pytest.raises(RuntimeError, match="modified in-place"):
        out.sum().backward()


def test_checkpoint_saved_tensors_multi_stream_unpack_and_reload():
    layer = nn.Linear(512, 512, bias=False, dtype=torch.bfloat16).cuda()
    model = nn.ModuleList([layer])
    manager = CheckpointActivationOffload(model, capacity_bytes=16 << 20, layers=model)
    rows = (_MIN_ELEMENTS // 512) + 64
    x = torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out, _ = manager.run(lambda t: layer(t) * 0.5, (x,), None)
    assert manager.stats["d2h_bytes"] > 0

    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        out.sum().backward()
    side.synchronize()

    layer.zero_grad(set_to_none=True)
    x_ref = x.detach().clone().requires_grad_(True)
    (layer(x_ref) * 0.5).sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=0, atol=0)
