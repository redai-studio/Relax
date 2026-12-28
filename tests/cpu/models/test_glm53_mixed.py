# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import torch

from relax.models.glm53_mixed import split_documents


def test_glm53_mixed_preserves_causal_prefix_across_tp_shards() -> None:
    # Two pools and the tail cover five tokens. The sixth requires selection.
    # Our shard starts three tokens into the short document.
    route = split_documents([0, 5, 11], budget=4, pool_size=2, offset=3, rows=7, device=torch.device("cpu"))
    assert route is not None and not route.all_dense
    torch.testing.assert_close(route.sparse_rows, torch.arange(2, 7))
    rng = torch.Generator().manual_seed(33)
    q = torch.randn(7, 1, 3, 8, dtype=torch.float64, generator=rng, requires_grad=True)
    k = torch.randn(11, 1, 1, 8, dtype=torch.float64, generator=rng, requires_grad=True)
    sparse = torch.randn(5, 1, 3, 8, dtype=torch.float64, generator=rng, requires_grad=True)
    actual = route.combine(q, k, sparse, scale=0.25)
    dense = []
    for i, visible in enumerate((4, 5)):
        kv = k[:visible, 0, 0]
        dense.append((q[i] @ kv.T * 0.25).softmax(-1) @ kv)
    expected = torch.cat((torch.stack(dense), sparse))
    torch.testing.assert_close(actual, expected)
    for result, reference in zip(
        torch.autograd.grad(actual.square().sum(), (q, k, sparse)),
        torch.autograd.grad(expected.square().sum(), (q, k, sparse)),
        strict=True,
    ):
        torch.testing.assert_close(result, reference)
