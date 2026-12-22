# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GLM-5.3 DoSA requires CUDA")
def test_glm53_dosa_preserves_weighted_kpool_topk() -> None:
    from relax.models.glm53_dosa import kpool_scores

    generator = torch.Generator(device="cuda").manual_seed(193)
    q = torch.randn(37, 1, 32, 128, device="cuda", generator=generator).to(torch.float8_e4m3fn).float()
    k = torch.randn(2048, 1, 128, device="cuda", generator=generator).to(torch.float8_e4m3fn).float()
    weights = torch.randn(37, 1, 32, device="cuda", generator=generator)
    weights[-1].zero_()  # All valid keys tie, including those beyond the top-k budget.
    rows = torch.arange(len(q), device="cuda")[:, None]
    cols = torch.arange(len(k), device="cuda")[None, :]
    valid = (cols >= rows) & (cols < rows * 64) & (cols % 13 != 0)

    heads = torch.einsum("sbhd,tbd->sbht", q, k)
    scores = (heads.relu() * weights.unsqueeze(-1)).sum(2).transpose(0, 1)
    expected = scores.masked_fill(~valid, -torch.inf).topk(512)
    actual = kpool_scores(q, k, weights, valid, 512).topk(512)
    torch.testing.assert_close(actual.values, expected.values, rtol=0, atol=0)
    torch.testing.assert_close(actual.indices, expected.indices)
