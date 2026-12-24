# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Compare native HY4 rollout kernels to the actor on low-RMS streams."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from relax.models.hy_v4_flash.routing import Engram, _engram_update


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and patched SGLang")


@pytest.mark.parametrize("fp8", [True, False])
def test_engram_table_load(monkeypatch, fp8):
    from sglang.srt.models import hunyuan_v4_flash as sg

    monkeypatch.setattr(sg, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(sg, "get_tensor_model_parallel_rank", lambda: 1)
    table = sg.FlashEngramEmbedding([7, 9], 96, fp8).cuda()
    weight = torch.randn(16, 96, device="cuda", dtype=torch.bfloat16)
    weight[-1].zero_()
    rows = torch.arange(7, 16, device="cuda")[:, None]
    actor = SimpleNamespace(
        cfg=SimpleNamespace(engram_fp8_embedding=fp8),
        table=weight,
        hash_ids=lambda ids, pos: rows,
        group=None,
        block=len(weight),
    )
    expected = Engram._lookup(actor, None, None, weight.dtype).squeeze(1)
    table.load("weight", weight)
    assert torch.equal(table.weight, expected)


def test_engram_gate():
    from sglang.kernels.ops.embeddings.hy4_flash_engram import hy4_flash_engram_combine
    from sglang.srt.models.hunyuan_v4_flash import FlashEngram

    gen = torch.Generator(device="cuda").manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=gen)

    n, hc, h = 32, 4, 2048
    hidden = rand(n, hc, h) * 0.05
    kv = rand(n, hc + 1, h)
    hashes = torch.zeros(n, 16, device="cuda", dtype=torch.long)
    hashes[0] = -1
    nk, nq, gamma, scales = rand(hc, h), rand(hc, h), rand(h), rand(hc, h) * 0.01

    def norm(x, weight):
        return Engram.norm(x, [SimpleNamespace(weight=w) for w in weight])

    value = F.rms_norm(kv[:, -1], (h,)) * gamma
    update = _engram_update(norm(kv[:, :-1], nk), norm(hidden, nq), value, scales)
    update[0].zero_()
    expected = hidden + update.to(hidden.dtype)
    module = SimpleNamespace(
        hc_mult=hc, hidden_size=h, norm_key=nk, norm_query=nq, unified_pre_gamma=gamma, unified_per_hc_scales=scales
    )
    kv = kv.flatten(1)
    eager = FlashEngram._combine_eager(module, kv, hidden, hashes)
    fused = hy4_flash_engram_combine(kv, hidden, hashes, nk, nq, gamma, scales)
    for actual in (eager, fused):
        assert torch.equal(actual[0], hidden[0])
        assert (actual.float() - expected.float()).norm() < 0.01 * expected.float().norm()
