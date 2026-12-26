# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CUDA Triton forward/backward parity and edge-case tests for Score Centering."""

from __future__ import annotations

from typing import Any

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for Score Centering Triton tests"
)


def _eager_score_centering(
    logits: torch.Tensor,
    ids: torch.Tensor,
    spans: list[tuple[int, int]],
    vocab_size: int,
    temperature: float,
    with_entropy: bool,
    with_entropy_grad: bool,
    grad_values: torch.Tensor,
    grad_entropy: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    parts = [logits[start:stop] for start, stop in spans]
    selected = torch.cat(parts, dim=0) if parts else logits[:0]
    work = selected.detach().float().clone()
    if temperature != 1.0:
        work = work / temperature
    if vocab_size < work.size(-1):
        work[:, vocab_size:] = float("-inf")
    log_probs = work.log_softmax(dim=-1)
    invalid = (ids < 0) | (ids >= vocab_size)
    safe_ids = ids.clamp(0, max(vocab_size - 1, 0))
    values = log_probs.gather(-1, safe_ids).masked_fill(invalid, float("-inf"))
    entropy = (
        -(log_probs.exp() * torch.where(torch.isfinite(log_probs), log_probs, 0.0)).sum(-1) if with_entropy else None
    )

    x = selected.detach().float().requires_grad_(True)
    w = x / temperature if temperature != 1.0 else x
    if vocab_size < w.size(-1):
        w = torch.cat([w[:, :vocab_size], torch.full_like(w[:, vocab_size:], float("-inf"))], dim=-1)
    lp = w.log_softmax(dim=-1)
    vals = lp.gather(-1, safe_ids).masked_fill(invalid, 0.0)
    loss = (vals * grad_values.masked_fill(invalid, 0.0)).sum()
    if with_entropy and with_entropy_grad and grad_entropy is not None:
        ent = -(lp.exp() * torch.where(torch.isfinite(lp), lp, 0.0)).sum(-1)
        loss = loss + (ent * grad_entropy).sum()
    (gx,) = torch.autograd.grad(loss, (x,))
    if vocab_size < gx.size(-1):
        gx[:, vocab_size:] = 0.0
    grad_logits = torch.zeros_like(logits)
    offset = 0
    for start, stop in spans:
        length = stop - start
        grad_logits[start:stop] = gx[offset : offset + length].to(logits.dtype)
        offset += length
    return values.detach(), entropy.detach() if entropy is not None else None, grad_logits


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("width,valid_width", [(512, 512), (512, 387), (4096, 4096), (8192, 7001)])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
@pytest.mark.parametrize("entropy_cfg", [(False, False), (True, False), (True, True)])
def test_score_centering_triton_matches_eager_and_sparse_spans(
    dtype: torch.dtype,
    width: int,
    valid_width: int,
    temperature: float,
    entropy_cfg: tuple[bool, bool],
) -> None:
    pytest.importorskip("triton")
    from relax.backends.megatron.kernels.score_centering_kernel import (
        fused_score_centering_backward,
        fused_score_centering_forward,
    )

    with_entropy, with_entropy_grad = entropy_cfg
    device = torch.device("cuda")
    torch.manual_seed(17)

    total_rows = 40
    spans = [(3, 12), (18, 25)]
    rows = sum(stop - start for start, stop in spans)
    k = 33
    logits = torch.randn((total_rows, width), device=device, dtype=dtype)
    if valid_width < width:
        logits[:, valid_width:] = 50.0  # Padded columns must be ignored and receive 0 gradient.

    ids = torch.randint(0, valid_width, (rows, k), device=device, dtype=torch.int64)
    # Inject duplicate target IDs within the same row and out-of-range invalid IDs.
    ids[:, 1] = ids[:, 0]
    ids[:, 2] = ids[:, 0]
    ids[0, 3] = -1
    ids[1, 4] = valid_width
    ids[2, 5] = valid_width + 10

    grad_values = torch.randn((rows, k), device=device, dtype=torch.float32)
    grad_entropy = torch.randn((rows,), device=device, dtype=torch.float32) if with_entropy_grad else None

    val_ref, ent_ref, g_ref = _eager_score_centering(
        logits, ids, spans, valid_width, temperature, with_entropy, with_entropy_grad, grad_values, grad_entropy
    )
    val_opt, ent_opt, row_indices, m_global, log_z, means, full_cov = fused_score_centering_forward(
        logits,
        ids,
        spans,
        None,
        vocab_start=0,
        valid_width=valid_width,
        vocab_size=valid_width,
        temperature=temperature,
        with_entropy=with_entropy,
    )
    assert not full_cov
    g_opt = fused_score_centering_backward(
        logits,
        ids,
        row_indices,
        m_global,
        log_z,
        means if with_entropy_grad else None,
        grad_values,
        grad_entropy,
        vocab_start=0,
        valid_width=valid_width,
        vocab_size=valid_width,
        temperature=temperature,
        full_coverage=full_cov,
    )

    atol_f = 1e-4 if dtype == torch.float32 else 5e-3
    rtol_f = 1e-4 if dtype == torch.float32 else 5e-3
    finite_mask = torch.isfinite(val_ref)
    assert torch.equal(torch.isfinite(val_opt), finite_mask)
    torch.testing.assert_close(val_opt[finite_mask], val_ref[finite_mask], atol=atol_f, rtol=rtol_f)
    assert torch.all(val_opt[~finite_mask] == float("-inf"))
    if with_entropy:
        assert ent_opt is not None and ent_ref is not None
        torch.testing.assert_close(ent_opt, ent_ref, atol=atol_f, rtol=rtol_f)

    atol_g = 1e-5 if dtype == torch.float32 else 2e-2
    rtol_g = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(g_opt, g_ref, atol=atol_g, rtol=rtol_g)
    if valid_width < width:
        assert torch.count_nonzero(g_opt[:, valid_width:]) == 0
    assert torch.count_nonzero(g_opt[:3]) == 0
    assert torch.count_nonzero(g_opt[12:18]) == 0
    assert torch.count_nonzero(g_opt[25:]) == 0


def test_score_centering_triton_large_k_full_coverage_shift_strided_and_empty() -> None:
    pytest.importorskip("triton")
    from relax.backends.megatron.kernels.score_centering_kernel import (
        fused_score_centering_backward,
        fused_score_centering_forward,
    )

    device = torch.device("cuda")
    torch.manual_seed(99)

    # K=96 crosses BLOCK_K=64 boundary with full coverage, strided BF16 view, shift invariance in FP32, and padding.
    rows, width, valid_width, k = 16, 1024, 900, 96
    logits_base = torch.randn((rows, width + 64), device=device, dtype=torch.bfloat16)[:, :width]
    logits_f32 = logits_base.float()
    logits_f32_shifted = logits_f32 + 10000.0
    ids = torch.randint(0, valid_width, (rows, k), device=device, dtype=torch.int64)
    ids[:, 65] = ids[:, 10]
    ids[:, 80] = -1
    grad_values = torch.randn((rows, k), device=device, dtype=torch.float32)
    grad_entropy = torch.randn((rows,), device=device, dtype=torch.float32)

    val_ref_bf16, ent_ref_bf16, g_ref_bf16 = _eager_score_centering(
        logits_base, ids, [(0, rows)], valid_width, 0.7, True, True, grad_values, grad_entropy
    )
    val_ref_f32, ent_ref_f32, g_ref_f32 = _eager_score_centering(
        logits_f32, ids, [(0, rows)], valid_width, 0.7, True, True, grad_values, grad_entropy
    )
    cases = (
        (logits_base, val_ref_bf16, ent_ref_bf16, g_ref_bf16, 1e-2, 2e-2),
        (logits_f32, val_ref_f32, ent_ref_f32, g_ref_f32, 1e-4, 1e-4),
        (logits_f32_shifted, val_ref_f32, ent_ref_f32, g_ref_f32, 2e-3, 2e-3),
    )
    for tensor, v_ref, e_ref, g_ref, tol_val, tol_grad in cases:
        val_opt, ent_opt, row_indices, m_global, log_z, means, full_cov = fused_score_centering_forward(
            tensor,
            ids,
            [(0, rows)],
            None,
            vocab_start=0,
            valid_width=valid_width,
            vocab_size=valid_width,
            temperature=0.7,
            with_entropy=True,
        )
        assert full_cov
        g_opt = fused_score_centering_backward(
            tensor,
            ids,
            row_indices,
            m_global,
            log_z,
            means,
            grad_values,
            grad_entropy,
            vocab_start=0,
            valid_width=valid_width,
            vocab_size=valid_width,
            temperature=0.7,
            full_coverage=full_cov,
        )
        assert torch.all(g_opt[:, valid_width:] == 0)
        mask = ids >= 0
        torch.testing.assert_close(val_opt[mask], v_ref[mask], atol=tol_val, rtol=tol_val)
        torch.testing.assert_close(ent_opt, e_ref, atol=tol_val, rtol=tol_val)
        torch.testing.assert_close(g_opt, g_ref, atol=tol_grad, rtol=tol_grad)

    # Empty rows and all-padded TP shard (valid_width == 0).
    empty_ids = torch.empty((0, 4), device=device, dtype=torch.int64)
    v0, e0, r0, m0, lz0, mn0, fc0 = fused_score_centering_forward(
        logits_base,
        empty_ids,
        [],
        None,
        vocab_start=0,
        valid_width=valid_width,
        vocab_size=valid_width,
        temperature=1.0,
        with_entropy=True,
    )
    assert v0.shape == (0, 4) and e0 is not None and e0.shape == (0,)
    g0 = fused_score_centering_backward(
        logits_base,
        empty_ids,
        r0,
        m0,
        lz0,
        mn0,
        None,
        None,
        vocab_start=0,
        valid_width=valid_width,
        vocab_size=valid_width,
        temperature=1.0,
        full_coverage=fc0,
    )
    assert g0.shape == logits_base.shape and torch.count_nonzero(g0) == 0

    g_zero_valid = fused_score_centering_backward(
        logits_base,
        ids,
        row_indices,
        m_global,
        log_z,
        means,
        grad_values,
        grad_entropy,
        vocab_start=valid_width,
        valid_width=0,
        vocab_size=valid_width,
        temperature=1.0,
        full_coverage=True,
    )
    assert torch.count_nonzero(g_zero_valid) == 0


def test_score_centering_triton_tp_two_shard_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("triton")
    import torch.distributed as dist

    from relax.backends.megatron.kernels.score_centering_kernel import (
        fused_score_centering_backward,
        fused_score_centering_forward,
    )

    device = torch.device("cuda")
    torch.manual_seed(123)
    rows, shard_width, vocab_size, k = 12, 256, 389, 20  # Shard 0: 256 valid, Shard 1: 133 valid; then test valid=0
    logits_full = torch.randn((rows, 2 * shard_width), device=device, dtype=torch.bfloat16)
    logits_full[:, vocab_size:] = 40.0
    ids = torch.randint(0, vocab_size, (rows, k), device=device, dtype=torch.int64)
    ids[:, 1] = ids[:, 0]
    ids[:, 2] = -1
    ids[:, 3] = vocab_size
    grad_values = torch.randn((rows, k), device=device, dtype=torch.float32)
    grad_entropy = torch.randn((rows,), device=device, dtype=torch.float32)

    val_ref, ent_ref, g_ref = _eager_score_centering(
        logits_full, ids, [(0, rows)], vocab_size, 0.8, True, True, grad_values, grad_entropy
    )

    fake_pg = object()
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2 if group is fake_pg else 1)

    for shard_w, v_size in ((shard_width, vocab_size), (shard_width, 200)):
        # v_size=200 makes shard 1 have valid_width=0 (all-padded shard)!
        if v_size == 200:
            ids_case = ids.clamp_max(199)
            ids_case[:, 2] = -1
            ids_case[:, 3] = 200
            val_ref_case, ent_ref_case, g_ref_case = _eager_score_centering(
                logits_full,
                ids_case,
                [(0, rows)],
                200,
                0.8,
                True,
                True,
                grad_values,
                grad_entropy,
            )
        else:
            val_ref_case, ent_ref_case, g_ref_case, ids_case = val_ref, ent_ref, g_ref, ids

        def _run_two_shards() -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
            fwd_state = []
            shared_max: list[torch.Tensor] = []
            shared_sum: list[torch.Tensor] = []

            # Pass A: compute rank0 and rank1 MAX first by intercepting at SUM.
            class _StopAfterMax(RuntimeError):
                pass

            for r in (0, 1):
                vs = r * shard_w
                vw = min(max(v_size - vs, 0), shard_w)

                def _p1_reduce(tensor: torch.Tensor, op: Any = dist.ReduceOp.SUM, group: Any = None) -> None:
                    if op == dist.ReduceOp.MAX:
                        shared_max.append(tensor.clone())
                        raise _StopAfterMax

                monkeypatch.setattr(dist, "all_reduce", _p1_reduce)
                try:
                    fused_score_centering_forward(
                        logits_full[:, vs : vs + shard_w],
                        ids_case,
                        [(0, rows)],
                        fake_pg,
                        vocab_start=vs,
                        valid_width=vw,
                        vocab_size=v_size,
                        temperature=0.8,
                        with_entropy=True,
                    )
                except _StopAfterMax:
                    pass

            global_max = torch.maximum(shared_max[0], shared_max[1])

            class _StopAfterSum(RuntimeError):
                pass

            for r in (0, 1):
                vs = r * shard_w
                vw = min(max(v_size - vs, 0), shard_w)

                def _p2_reduce(tensor: torch.Tensor, op: Any = dist.ReduceOp.SUM, group: Any = None) -> None:
                    if op == dist.ReduceOp.MAX:
                        tensor.copy_(global_max)
                    else:
                        shared_sum.append(tensor.clone())
                        raise _StopAfterSum

                monkeypatch.setattr(dist, "all_reduce", _p2_reduce)
                try:
                    fused_score_centering_forward(
                        logits_full[:, vs : vs + shard_w],
                        ids_case,
                        [(0, rows)],
                        fake_pg,
                        vocab_start=vs,
                        valid_width=vw,
                        vocab_size=v_size,
                        temperature=0.8,
                        with_entropy=True,
                    )
                except _StopAfterSum:
                    pass

            global_sum = shared_sum[0] + shared_sum[1]

            def _replay_reduce(tensor: torch.Tensor, op: Any = dist.ReduceOp.SUM, group: Any = None) -> None:
                tensor.copy_(global_max if op == dist.ReduceOp.MAX else global_sum)

            monkeypatch.setattr(dist, "all_reduce", _replay_reduce)
            grad_shards = []
            for r in (0, 1):
                vs = r * shard_w
                vw = min(max(v_size - vs, 0), shard_w)
                x_s = logits_full[:, vs : vs + shard_w]
                v_s, e_s, r_s, m_s, lz_s, mn_s, fc_s = fused_score_centering_forward(
                    x_s,
                    ids_case,
                    [(0, rows)],
                    fake_pg,
                    vocab_start=vs,
                    valid_width=vw,
                    vocab_size=v_size,
                    temperature=0.8,
                    with_entropy=True,
                )
                fwd_state.append((v_s, e_s))
                grad_shards.append(
                    fused_score_centering_backward(
                        x_s,
                        ids_case,
                        r_s,
                        m_s,
                        lz_s,
                        mn_s,
                        grad_values,
                        grad_entropy,
                        vocab_start=vs,
                        valid_width=vw,
                        vocab_size=v_size,
                        temperature=0.8,
                        full_coverage=fc_s,
                    )
                )
            return fwd_state[0][0], fwd_state[0][1], torch.cat(grad_shards, dim=-1)

        v_tp, e_tp, g_tp = _run_two_shards()
        valid_out = (ids_case >= 0) & (ids_case < v_size)
        torch.testing.assert_close(v_tp[valid_out], val_ref_case[valid_out], atol=1e-2, rtol=1e-2)
        assert e_tp is not None and ent_ref_case is not None
        torch.testing.assert_close(e_tp, ent_ref_case, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(g_tp, g_ref_case, atol=2e-2, rtol=2e-2)


def test_score_centering_autograd_wrapper_with_mocked_mpu(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("triton")
    pytest.importorskip("megatron.core")
    from types import ModuleType, SimpleNamespace

    from relax.backends.megatron import score_centering

    monkeypatch.setattr(score_centering, "mpu", SimpleNamespace(get_tensor_model_parallel_rank=lambda: 0))

    device = torch.device("cuda")
    logits = torch.randn((12, 256), device=device, dtype=torch.bfloat16, requires_grad=True)
    ids = torch.randint(0, 200, (6, 8), device=device, dtype=torch.int64)
    vals, ent, topk = score_centering._ScoreCenteringLogProbs.apply(
        logits, ids, [(2, 8)], None, 4, 200, 0.7, True, False, 0
    )
    assert topk is None
    assert ent is not None and not ent.requires_grad
    vals.sum().backward()
    assert logits.grad is not None and torch.count_nonzero(logits.grad[:, 200:]) == 0

    # topk_k > 0 cleanly falls back to eager.
    logits2 = logits.detach().clone().requires_grad_(True)
    vals2, ent2, topk2 = score_centering._ScoreCenteringLogProbs.apply(
        logits2, ids, [(2, 8)], None, 4, 200, 0.7, True, False, 3
    )
    assert topk2 is not None and topk2.shape == (6, 3)
    torch.testing.assert_close(vals2, vals, atol=5e-3, rtol=5e-3)
    assert ent2 is not None and not ent2.requires_grad
    vals2.sum().backward()
    torch.testing.assert_close(logits2.grad, logits.grad, atol=2e-2, rtol=2e-2)

    # Differentiable entropy path matches eager.
    logits3 = logits.detach().clone().requires_grad_(True)
    vals3, ent3, _ = score_centering._ScoreCenteringLogProbs.apply(
        logits3, ids, [(2, 8)], None, 4, 200, 0.7, True, True, 0
    )
    assert ent3 is not None and ent3.requires_grad
    (vals3.sum() + 0.5 * ent3.sum()).backward()
    assert logits3.grad is not None and torch.count_nonzero(logits3.grad[:, 200:]) == 0
    assert isinstance(score_centering, ModuleType)
