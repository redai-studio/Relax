# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Forward and backward parity for packed HY4 kernels on one Blackwell GPU."""

import os

import pytest
import torch
from torch.utils.checkpoint import checkpoint


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Requires one SM10x GPU",
)


def _check_relative(actual, reference, limit):
    assert torch.isfinite(actual).all()
    assert (actual.float() - reference.float()).norm() <= limit * reference.float().norm()


@pytest.mark.parametrize("rows", [1, 137])
def test_packed_head_preserves_fp32_scores_and_gradients(rows):
    from relax.models.hy_v4_flash.model import OutputHead

    torch.manual_seed(419)
    head = OutputHead(3072, 8192, bias=False, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(rows, 1, 3072, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(8192, (len(x),), device="cuda")
    head.packed = True
    logits, _ = head(x)
    expected = torch.nn.functional.linear(x.float(), head.weight.float())
    assert logits.dtype == torch.float32
    _check_relative(logits, expected, 1e-5)

    def grads(z):
        return torch.autograd.grad(torch.nn.functional.cross_entropy(z.squeeze(1), labels), (x, head.weight))

    for got, ref in zip(grads(logits), grads(expected), strict=True):
        _check_relative(got, ref, 0.0 if rows == 1 else 0.001)


@pytest.mark.parametrize("post", [False, True])
def test_stream_mix_handles_four_streams_and_noncontiguous_gradients(post):
    from relax.models.hy_v4_flash.streams import StreamMix

    torch.manual_seed(756)
    x = torch.randn(87, 4, 3072, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(4, len(x), device="cuda").T.requires_grad_()
    v = torch.randn_like(x[:, 0], requires_grad=True) if post else None
    actual = StreamMix.apply(x, g, v)
    expected = x.float() + v[:, None].float() * g[..., None] if post else (x.float() * g[..., None]).sum(1)
    expected = expected.bfloat16()
    grad = torch.randn(*expected.shape, 2, device="cuda", dtype=torch.bfloat16)[..., 0]
    args = (x, g, v) if post else (x, g)
    _check_relative(actual, expected, 2e-4)
    for got, ref in zip(
        torch.autograd.grad(actual, args, grad), torch.autograd.grad(expected, args, grad), strict=True
    ):
        _check_relative(got, ref, 2e-4)


@pytest.mark.skipif(
    os.getenv("RELAX_RUN_BLACKWELL_GPU_TESTS") != "1",
    reason="Requires the Relax SM103 image with pinned FA4",
)
@pytest.mark.parametrize("indexed,t,halo", [(False, 2173, 0), (False, 2173, 511), (True, 2173, 0), (True, 4128, 0)])
def test_checkpoint_attention_respects_window_groups_and_learned_sink(indexed, t, halo):
    from relax.models.hy_v4_flash.fa4 import Flash4

    torch.manual_seed(43)
    h = 4
    q, k, v, grad = [torch.randn(t, h, 256, device="cuda", dtype=torch.bfloat16) for _ in range(4)]
    sink = torch.randn(h, device="cuda")
    pos = torch.arange(t, device="cuda")
    distance = pos[:, None] - pos[None, :]
    if indexed:
        mask = torch.rand(t, (t + 3) // 4, device="cuda") < 0.35
        mask[pos, pos // 4] = True
        keep = (distance >= 0) & mask[:, pos // 4]
    else:
        cu = torch.tensor([0, 105, 127, t], device="cuda", dtype=torch.int32)
        doc = torch.bucketize(pos, cu[1:], right=True)
        keep = (doc[:, None] == doc[None, :]) & (distance >= 0) & (distance < 512)
        if halo:
            # The last span keeps the left KV window but omits its queries.
            rows = torch.cat((pos[:127], pos[127 + halo :]))
            q, grad, keep = q[rows], grad[rows], keep[rows]
            cu = torch.tensor([0, 105, 127, len(q)], device="cuda", dtype=torch.int32), cu
    cache = {}

    def packed(q, k, v, sink):
        if indexed:
            return Flash4.apply(q, k, v, sink, None, t, None, mask, cache, 0)
        return Flash4.apply(q, k, v, sink, cu, t - 127, 512, None, cache, None)

    tensors = [a.requires_grad_() for a in (q, k, v, sink)]
    out = checkpoint(packed, *tensors, use_reentrant=True)
    out.backward(grad)
    a, b, c, s = [z.detach().float().requires_grad_() for z in tensors]
    scores = a.transpose(0, 1) @ b.permute(1, 2, 0) / 16
    logits = torch.cat((scores.masked_fill(~keep, -torch.inf), s[:, None, None].expand(-1, len(q), 1)), -1)
    expected = (logits.softmax(-1)[..., :-1] @ c.transpose(0, 1)).transpose(0, 1)
    expected.backward(grad.float())
    _check_relative(out, expected, 0.006)
    for got, ref in zip(tensors, (a, b, c, s), strict=True):
        _check_relative(got.grad, ref.grad, 0.02 if got is sink else 0.006)


def test_packed_qkv_preserves_interleaved_rotation_and_shared_key_gradient():
    from relax.models.hy_v4_flash.attention import rotate
    from relax.models.hy_v4_flash.qkv import PackedQKV

    torch.manual_seed(335)
    args = dict(dtype=torch.bfloat16, device="cuda", requires_grad=True)
    q = torch.randn(137, 32, 256, **args)
    kv = torch.randn(137, 32, 448, **args)
    shared = torch.randn(137, 64, **args)
    angles = torch.randn(137, 32, device="cuda")
    inputs = (q, kv, shared)
    expected = (
        rotate(q, angles[:, None]),
        torch.cat((kv[:, :, :192], shared[:, None, :].expand(-1, 32, -1)), dim=2),
        kv[:, :, 192:],
    )
    actual = PackedQKV.apply(*inputs, angles)
    grads = tuple(torch.randn_like(x) for x in expected)
    for x, y in zip(actual, expected, strict=True):
        torch.testing.assert_close(x, y, atol=0, rtol=0)
    for x, y in zip(
        torch.autograd.grad(actual, inputs, grads), torch.autograd.grad(expected, inputs, grads), strict=True
    ):
        torch.testing.assert_close(x, y, atol=0, rtol=0)


@pytest.mark.parametrize("branches", [4, 8])
def test_stream_projection_preserves_gate_logits_and_gradients(branches):
    from relax.models.hy_v4_flash.streams import StreamProjection

    torch.manual_seed(731)
    x = torch.randn(137, 4, 3072, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(branches, 12288, device="cuda", requires_grad=True)
    xf = x.flatten(1).float()
    expected = (xf @ w.T) * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-5)
    actual = StreamProjection.apply(x, w, 1e-5)
    grad = torch.randn_like(actual)
    _check_relative(actual, expected, 1e-6)
    for a, b in zip(
        torch.autograd.grad(actual, (x, w), grad), torch.autograd.grad(expected, (x, w), grad), strict=True
    ):
        _check_relative(a, b, 2e-4)


@pytest.mark.parametrize("dim", [512, 1024, 3072])
def test_norm_keeps_bf16_rounding_before_scale(dim):
    from relax.models.hy_v4_flash.attention import Norm

    torch.manual_seed(17)
    norm = Norm(dim, 1e-5, packed=True).cuda().bfloat16()
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    x = torch.randn(137, dim + 64, device="cuda", dtype=torch.bfloat16)[:, :dim].requires_grad_()
    xf = x.float()
    expected = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-5)).bfloat16() * norm.weight
    actual = norm(x)
    grad = torch.randn_like(actual)
    _check_relative(actual, expected, 2e-4)
    args = (x, norm.weight)
    for a, b in zip(torch.autograd.grad(actual, args, grad), torch.autograd.grad(expected, args, grad), strict=True):
        _check_relative(a, b, 3e-4)


def test_replayed_router_preserves_exact_logits_and_sparse_gradients():
    from relax.models.hy_v4_flash.model import _CachedRouter

    torch.manual_seed(473)
    x = torch.randn(1056, 3072, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(512, 3072, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    logits = torch.nn.functional.linear(x.float(), w.float())
    cached = _CachedRouter.apply(x, w, logits.detach())
    grad = torch.zeros_like(logits)
    indices = logits.topk(16, sorted=False).indices
    grad.scatter_(1, indices, torch.randn_like(indices, dtype=grad.dtype))
    assert torch.equal(cached, logits)
    for got, ref in zip(
        torch.autograd.grad(cached, (x, w), grad), torch.autograd.grad(logits, (x, w), grad), strict=True
    ):
        _check_relative(got, ref, 0.001)


def test_recomputed_output_gate_matches_bf16_and_releases_cache():
    from relax.models.hy_v4_flash.attention import _GatedOutput

    torch.manual_seed(127)

    def matrix(n, d):
        return (torch.randn(n, d, device="cuda", dtype=torch.bfloat16) * 0.02).requires_grad_()

    inputs = (matrix(227, 512), matrix(227, 2048), matrix(2048, 512), matrix(512, 2048))
    x, attended, gate, w = inputs
    cache = {}
    out = checkpoint(_GatedOutput.apply, *inputs, cache, use_reentrant=True, preserve_rng_state=False)
    assert "gated_output" in cache
    reference = (attended * (x @ gate.T).sigmoid()) @ w.T
    assert torch.equal(reference, out)
    grad = torch.randn_like(out)
    expected = torch.autograd.grad(reference, inputs, grad)
    out.backward(grad)
    assert not cache
    for t, ref in zip(inputs, expected, strict=True):
        assert torch.equal(t.grad, ref)


@pytest.mark.skipif(
    os.getenv("RELAX_RUN_BLACKWELL_GPU_TESTS") != "1",
    reason="Large-index regression requires space for more than 2**31 BF16 elements",
)
def test_expert_swiglu_large_offsets():
    from relax.models.hy_v4_flash.mix import Swi

    n = (1 << 31) // 3072 + 2
    x = torch.zeros(n, 3072, dtype=torch.bfloat16, device="cuda")
    x[-1].fill_(1)
    x.requires_grad_()
    small = x[-2:].detach().clone().requires_grad_()
    expected = Swi.apply(small, 10)
    expected.sum().backward()
    actual = Swi.apply(x, 10)
    actual.sum().backward()
    assert torch.equal(actual[-2:], expected)
    assert torch.equal(x.grad[-2:], small.grad)
    assert not actual[0].count_nonzero()


def test_sequence_index_preserves_causal_topk_and_exact_ties():
    """Compare fused selection with stable FP32 scoring, including signed zero
    ties."""
    from relax.models.hy_v4_flash.index_score import select_refined
    from relax.models.hy_v4_flash.sequence_cp import _order_closed, select_closed

    select = pytest.importorskip("flashinfer.topk").top_k_ragged_transform
    torch.manual_seed(2026)
    q = torch.randn(128, 16, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(32767, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(128, 16, device="cuda", dtype=torch.bfloat16).float()
    w[0].zero_()
    visible = len(k) - torch.arange(len(q), device="cuda", dtype=torch.int32)
    cols = torch.arange(len(k), device="cuda")
    scores, selected = select_refined(q, k, w, visible, k.float().norm(dim=-1).amax(), select)
    got = _order_closed(scores, selected, cols, visible, 511)
    torch.testing.assert_close(got, select_closed(scores, cols, visible, 511))
    expected = torch.bmm(w[:, None], (q.float() @ k.float().T).relu_()).squeeze(1)
    expected.masked_fill_(cols[None] >= visible[:, None], -torch.inf)
    ids = expected.argsort(dim=-1, descending=True, stable=True)[:, :511]
    torch.testing.assert_close(got.long().sort(1).values, ids.sort(1).values)


@pytest.mark.skipif(os.getenv("RELAX_RUN_BLACKWELL_GPU_TESTS") != "1", reason="Requires a large GPU allocation")
def test_stream_offsets_beyond_signed_int32():
    from relax.models.hy_v4_flash.streams import StreamMix, StreamProjection

    # Place the entire final token beyond the last signed 32-bit element.
    n = (1 << 31) // 12288 + 2
    x = torch.zeros((n, 4, 3072), device="cuda", dtype=torch.bfloat16)
    x[-1].normal_()
    x.requires_grad_()
    gate = torch.ones((n, 4), device="cuda")
    mixed = StreamMix.apply(x, gate, None)
    torch.testing.assert_close(mixed[-1], x[-1].float().sum(0).bfloat16())
    dx = torch.autograd.grad(mixed[-1].float().sum(), x)[0]
    torch.testing.assert_close(dx[-1], torch.ones_like(dx[-1]))
    del mixed, dx

    w = torch.randn((4, 12288), device="cuda")
    last = x[-1:].detach().clone().requires_grad_()
    expected = StreamProjection.apply(last, w, 1e-6)
    actual = StreamProjection.apply(x, w, 1e-6)[-1:]
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-4)
    dx = torch.autograd.grad(actual.sum(), x)[0]
    torch.testing.assert_close(dx[-1:], torch.autograd.grad(expected.sum(), last)[0])


def test_staged_checkpoint_preserves_overlapping_microbatch_gradients():
    from relax.models.hy_v4_flash.offload import StagedTensor

    torch.manual_seed(137)
    batches = []
    for n in (53, 97):
        x = torch.randn(n, 1, 64, device="cuda", requires_grad=True)
        h = x.expand(-1, 4, -1)
        copies = torch.cuda.Stream()
        previous = None
        for _ in range(3):
            previous = StagedTensor(h, copies, previous)
            with previous.hooks(h):
                h = checkpoint(torch.sin, h, use_reentrant=True)
        batches.append((x, h))
    for x, h in reversed(batches):
        grad = torch.randn_like(h)
        h.backward(grad)
        ref = x.detach().requires_grad_()
        ref.sin().sin().sin().expand_as(h).backward(grad)
        torch.testing.assert_close(x.grad, ref.grad)
