# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CUDA Triton parity tests for DeepSeek V4.1 4-stream v41_aggregate."""

from __future__ import annotations

import pytest
import torch


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton PreAggregate tests")


def _eager_aggregate(hidden: torch.Tensor, pre: torch.Tensor | None, n: int = 4) -> torch.Tensor:
    s, b, width = hidden.shape
    streams = hidden.view(s, b, n, width // n)
    if pre is None:
        return streams[:, :, 0].to(hidden.dtype)
    return (pre.float().unsqueeze(-1) * streams.float()).sum(dim=2).to(hidden.dtype)


@pytest.mark.parametrize("shape", [(17, 2, 5120), (13, 1, 1536), (5, 1, 32), (0, 1, 5120)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_v41_aggregate_triton_matches_eager(shape: tuple[int, int, int], dtype: torch.dtype) -> None:
    pytest.importorskip("triton")
    from relax.models.deepseekv41.runtime import v41_aggregate

    seq, batch, width = shape
    torch.manual_seed(99)
    hidden_base = torch.randn((seq, batch, 4 * width), device="cuda", dtype=dtype)
    pre_base = torch.randn((seq, batch, 4), device="cuda", dtype=torch.float32)
    dy = torch.randn((seq, batch, width), device="cuda", dtype=dtype)

    hr, pr = hidden_base.clone().requires_grad_(), pre_base.clone().requires_grad_()
    yr = _eager_aggregate(hr, pr)
    dhr, dpr = torch.autograd.grad(yr, (hr, pr), dy)

    ho, po = hidden_base.clone().requires_grad_(), pre_base.clone().requires_grad_()
    yo = v41_aggregate(ho, po, 4)
    dho, dpo = torch.autograd.grad(yo, (ho, po), dy)

    atol = 5e-5 if dtype == torch.float32 else 0.02
    rtol = 5e-4 if dtype == torch.float32 else 0.02
    torch.testing.assert_close(yo, yr, atol=atol, rtol=rtol)
    torch.testing.assert_close(dho, dhr, atol=atol, rtol=rtol)
    torch.testing.assert_close(dpo, dpr, atol=0.1 if dtype == torch.bfloat16 else 1e-4, rtol=2e-3)


def test_v41_aggregate_edge_cases() -> None:
    pytest.importorskip("triton")
    from relax.models.deepseekv41.runtime import v41_aggregate

    device = torch.device("cuda")
    # Initial sublayer with pre=None
    h_init = torch.randn((4, 2, 128), device=device, dtype=torch.bfloat16)
    torch.testing.assert_close(v41_aggregate(h_init, None, 4), h_init.view(4, 2, 4, 32)[:, :, 0])

    # Non-contiguous hidden + strided upstream grad + frozen pre
    h_nc = torch.randn((8, 2, 256), device=device, dtype=torch.bfloat16).transpose(0, 1).requires_grad_()
    p_fr = torch.randn((2, 8, 4), device=device, dtype=torch.float32)
    dy_s = torch.randn((2, 8, 96), device=device, dtype=torch.bfloat16)[..., :64]
    y_nc = v41_aggregate(h_nc, p_fr, 4)
    (dh_nc,) = torch.autograd.grad(y_nc, (h_nc,), dy_s)
    assert dh_nc.shape == h_nc.shape
    torch.testing.assert_close(
        dh_nc, torch.autograd.grad(_eager_aggregate(h_nc, p_fr), (h_nc,), dy_s)[0], atol=1e-4, rtol=1e-4
    )

    # Non-4 stream count falls back to eager cleanly
    h_n2 = torch.randn((3, 1, 64), device=device, dtype=torch.bfloat16)
    p_n2 = torch.randn((3, 1, 2), device=device, dtype=torch.float32)
    torch.testing.assert_close(v41_aggregate(h_n2, p_n2, 2), _eager_aggregate(h_n2, p_n2, n=2))
