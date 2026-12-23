# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest
import torch


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability()[0] < 8,
    reason="GLM-5.3 DoSA requires Ampere or newer CUDA GPUs",
)
def test_glm53_dosa_preserves_weighted_kpool_membership() -> None:
    from relax.models.glm53.ops.dosa_indexer import kpool_scores

    generator = torch.Generator(device="cuda").manual_seed(193)
    q = torch.randn(37, 1, 32, 128, device="cuda", generator=generator).to(torch.float8_e4m3fn).float()
    k = torch.randn(2048, 1, 128, device="cuda", generator=generator).to(torch.float8_e4m3fn).float()
    weights = torch.randn(37, 1, 32, device="cuda", generator=generator)
    k[-768:] = k[-1].clone()  # Duplicate keys can straddle the cutoff.
    weights[-1].zero_()  # All valid keys tie, including those beyond the top-k budget.
    rows = torch.arange(len(q), device="cuda")[:, None]
    cols = torch.arange(len(k), device="cuda")[None, :]
    valid = (cols >= rows) & (cols < rows * 64) & (cols % 13 != 0)

    heads = torch.einsum("sbhd,tbd->sbht", q, k)
    scores = (heads.relu() * weights.unsqueeze(-1)).sum(2).transpose(0, 1)
    expected = scores.masked_fill(~valid, -torch.inf).topk(512)
    actual = kpool_scores(q, k, weights, valid, 512).topk(512)
    # Interior scores may reorder selected pools. At a complete tie, topk sees the original column layout.
    torch.testing.assert_close(actual.indices.sort().values, expected.indices.sort().values)
    torch.testing.assert_close(actual.indices[:, -1], expected.indices[:, -1])
