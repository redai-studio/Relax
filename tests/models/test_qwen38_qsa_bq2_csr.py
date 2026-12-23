# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Unit and CUDA parity tests for Hopper QSA BQ=2 block-union attention and
zero-sync block-native CSR backward."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

from relax.utils.env import Envs


def test_qsa_bq2_env_defaults(monkeypatch):
    for key in (
        "RELAX_QWEN38_QSA_GROUPED_FORWARD_BQ",
        "RELAX_QWEN38_QSA_GROUPED_FORWARD_BLOCK_K",
        "RELAX_QWEN38_QSA_GROUPED_FORWARD_WARPS",
        "RELAX_QWEN38_QSA_GROUPED_FORWARD_STAGES",
        "RELAX_QWEN38_QSA_GROUPED_BF16_OUT",
        "RELAX_QWEN38_QSA_GROUPED_STRIDED_KV",
        "RELAX_QWEN38_QSA_GROUPED_CSR_DKV_BM",
        "RELAX_QWEN38_QSA_GROUPED_CSR_DKV_WARPS",
        "RELAX_QWEN38_QSA_GROUPED_CSR_TILE_KV",
    ):
        monkeypatch.delenv(key, raising=False)
    assert Envs.RELAX_QWEN38_QSA_GROUPED_FORWARD_BQ == 1
    assert Envs.RELAX_QWEN38_QSA_GROUPED_BF16_OUT is False
    assert Envs.RELAX_QWEN38_QSA_GROUPED_STRIDED_KV is False
    assert Envs.RELAX_QWEN38_QSA_GROUPED_CSR_TILE_KV == 32


def test_grouped_csr_bwd_zero_sync_source_guard():
    from relax.models.qwen3_8.ops.qsa_mixed_ops import grouped_csr_bwd as mod

    src = inspect.getsource(mod.build_token_kv_tile_csr)
    assert "tile_offsets[0] = 0" not in src
    assert "tile_offsets[:1].zero_()" in src


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("bq", "bounds_aligned_4", "tile_kv"),
    [
        (2, False, 32),
        (2, True, 32),
        (2, True, 64),
        (4, True, 64),
    ],
)
def test_qsa_bq_block_union_cuda_parity(monkeypatch, bq: int, bounds_aligned_4: bool, tile_kv: int):
    from relax.models.qwen3_8.ops.qsa_mixed_ops.grouped import attention_bf16
    from relax.models.qwen3_8.ops.qsa_mixed_ops.grouped_bq import attention_bq_from_selection
    from relax.models.qwen3_8.ops.qsa_mixed_ops.routes import token_routes

    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD", "1")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_TILE_KV", str(tile_kv))
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_BF16_OUT", "1")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_STRIDED_KV", "1")

    torch.manual_seed(2026 + bq + tile_kv)
    t_q, t_kv, hq, hk, d, s_blk = 64, 512, 16, 2, 256, 16
    q = torch.randn((t_q, hq, d), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kv = torch.randn((t_kv, 2 * hk, d), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k, v = kv.split(hk, dim=-2)

    q_ref = q.detach().clone().requires_grad_(True)
    kv_ref = kv.detach().clone().requires_grad_(True)
    k_ref, v_ref = kv_ref.split(hk, dim=-2)

    doc_start = 64 if bounds_aligned_4 else 65
    positions = torch.arange(t_q, device="cuda", dtype=torch.int32) + (s_blk * 4)
    q_pos = positions + doc_start
    sel_ids = torch.arange(s_blk, device="cuda", dtype=torch.int32).unsqueeze(0).expand(t_q, s_blk).contiguous()
    selection = SimpleNamespace(
        compress_ratio=4,
        selected_ids=sel_ids.unsqueeze(0),
        positions=positions.unsqueeze(0),
    )

    indices = token_routes(selection, 1, t_q, query_positions=q_pos)[0]
    out_ref = attention_bf16(q_ref, k_ref, v_ref, indices, d**-0.5, block_k=32, gradient_group=None)
    out_got = attention_bq_from_selection(
        q, k, v, selection, q_pos, d**-0.5, bq=bq, bf16_products=True, bounds_aligned_4=bounds_aligned_4
    )
    torch.testing.assert_close(out_got, out_ref, atol=2e-2, rtol=2e-2)

    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)
    out_got.backward(grad_out)
    torch.testing.assert_close(q.grad, q_ref.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(kv.grad, kv_ref.grad, atol=3e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qsa_bq2_recompute_replay_hook_cuda(monkeypatch):
    """Verify `_GroupedBQ` cooperates with `qsa_cp.replay_output` when present."""
    from relax.models.qwen3_8 import qsa_cp
    from relax.models.qwen3_8.ops.qsa_mixed_ops.grouped_bq import attention_bq_from_selection

    monkeypatch.setenv("RELAX_QWEN38_QSA_CP", "1")
    monkeypatch.setenv("RELAX_QWEN38_QSA_RECOMPUTE_REPLAY", "1")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD", "1")
    monkeypatch.setenv("RELAX_QWEN38_QSA_GROUPED_BF16_OUT", "1")

    cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    build_calls = 0

    def _fake_replay_output(kind, owner, build):
        nonlocal build_calls
        if kind not in cache:
            build_calls += 1
            cache[kind] = build()
        return cache[kind]

    monkeypatch.setattr(qsa_cp, "replay_output", _fake_replay_output, raising=False)

    torch.manual_seed(2099)
    t_q, t_kv, hq, hk, d, s_blk = 32, 256, 16, 2, 256, 16
    q = torch.randn((t_q, hq, d), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kv = torch.randn((t_kv, 2 * hk, d), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k, v = kv.split(hk, dim=-2)
    q_pos = torch.arange(t_q, device="cuda", dtype=torch.int32) + 64
    sel_ids = torch.arange(s_blk, device="cuda", dtype=torch.int32).unsqueeze(0).expand(t_q, s_blk).contiguous()
    selection = SimpleNamespace(compress_ratio=4, selected_ids=sel_ids.unsqueeze(0), positions=q_pos.unsqueeze(0))

    with torch.no_grad():
        out1 = attention_bq_from_selection(q, k, v, selection, q_pos, d**-0.5, bq=2, bounds_aligned_4=True)
    out2 = attention_bq_from_selection(q, k, v, selection, q_pos, d**-0.5, bq=2, bounds_aligned_4=True)
    assert build_calls == 1
    assert torch.equal(out1, out2)
    out2.sum().backward()
    assert q.grad is not None and kv.grad is not None
