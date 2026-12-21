# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Single-GPU CUDA Triton parity tests for fused online-softmax log-prob and
entropy."""

from __future__ import annotations

import pytest
import torch

from relax.utils.training import fused_logprob_entropy as fle


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for Triton log-prob/entropy verification"
)


def _dense_reference(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    *,
    with_entropy: bool,
    with_entropy_grad: bool,
    lp_weights: torch.Tensor,
    ent_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    ref = logits.detach().float().clone().requires_grad_()
    log_probs_full = torch.log_softmax(ref, dim=-1)
    log_probs = log_probs_full.gather(-1, tokens[:, None])
    entropy = None
    if with_entropy:
        probs = torch.softmax(ref, dim=-1)
        entropy = -(probs * log_probs_full).sum(dim=-1)
    loss = (log_probs.squeeze(-1) * lp_weights).sum()
    if with_entropy and with_entropy_grad and entropy is not None:
        loss = loss + (entropy * ent_weights).sum()
    loss.backward()
    assert ref.grad is not None
    return log_probs.detach(), entropy.detach() if entropy is not None else None, ref.grad.detach()


@pytest.mark.parametrize("vocab", [17, 4097, 32768])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_entropy_grad", [False, True])
def test_fused_logprob_entropy_triton_cuda_parity(
    vocab: int,
    dtype: torch.dtype,
    with_entropy_grad: bool,
) -> None:
    torch.manual_seed(11)
    device = torch.device("cuda")
    seq_len = 16
    base = torch.randn(seq_len, vocab, device=device, dtype=dtype)
    tokens = torch.randint(0, vocab, (seq_len,), device=device, dtype=torch.long)
    lp_w = torch.randn(seq_len, device=device, dtype=torch.float32)
    ent_w = torch.randn(seq_len, device=device, dtype=torch.float32)

    ref_lp, ref_ent, ref_grad = _dense_reference(
        base,
        tokens,
        with_entropy=True,
        with_entropy_grad=with_entropy_grad,
        lp_weights=lp_w,
        ent_weights=ent_w,
    )

    logits = base.clone().requires_grad_()
    lp, ent = fle.fused_vocab_parallel_logprob_entropy(
        logits,
        tokens,
        process_group=None,
        with_entropy=True,
        with_entropy_grad=with_entropy_grad,
    )
    assert ent is not None
    torch.testing.assert_close(lp, ref_lp, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(ent, ref_ent, rtol=1e-4, atol=1e-4)

    loss = (lp.squeeze(-1) * lp_w).sum() + (ent * ent_w).sum() if with_entropy_grad else (lp.squeeze(-1) * lp_w).sum()
    loss.backward()
    assert logits.grad is not None
    assert logits.grad.dtype == dtype
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(logits.grad.float(), ref_grad, rtol=tol, atol=tol)


def test_fused_logprob_entropy_triton_cuda_handles_neg_inf() -> None:
    device = torch.device("cuda")
    logits = torch.tensor(
        [[1.0, float("-inf"), 2.0, 0.5], [float("-inf"), 0.0, -1.0, float("-inf")]],
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )
    tokens = torch.tensor([2, 1], device=device, dtype=torch.long)
    lp, ent = fle.fused_vocab_parallel_logprob_entropy(
        logits,
        tokens,
        process_group=None,
        with_entropy=True,
        with_entropy_grad=True,
    )
    assert ent is not None
    assert torch.isfinite(lp).all()
    assert torch.isfinite(ent).all()
    (lp.sum() + 0.5 * ent.sum()).backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, 1].item() == 0.0
    assert logits.grad[1, 0].item() == 0.0

    # Tile 0 filled with bf16.min causes delta_m * z_sum to overflow FP32 when tile 1 has 0.0.
    extreme = torch.full((1, 4097), torch.finfo(torch.bfloat16).min, device=device, dtype=torch.bfloat16)
    extreme[0, 4096] = 0.0
    extreme.requires_grad_()
    lp_e, ent_e = fle.fused_vocab_parallel_logprob_entropy(
        extreme,
        torch.tensor([4096], device=device, dtype=torch.long),
        process_group=None,
        with_entropy=True,
        with_entropy_grad=True,
    )
    assert ent_e is not None
    assert torch.isfinite(lp_e).all() and ent_e.item() == 0.0
    (lp_e.sum() + ent_e.sum()).backward()
    assert extreme.grad is not None and torch.isfinite(extreme.grad).all()


@pytest.mark.parametrize("with_entropy", [False, True], ids=["no_entropy", "with_entropy"])
def test_fused_logprob_entropy_triton_cuda_nonzero_vocab_start(
    monkeypatch: pytest.MonkeyPatch,
    with_entropy: bool,
) -> None:
    import torch.distributed as dist

    torch.manual_seed(19)
    device = torch.device("cuda")
    seq_len, v_local = 8, 4097
    full = torch.randn(seq_len, v_local * 2, device=device, dtype=torch.float32)
    tokens = torch.tensor(
        [0, v_local - 1, v_local, v_local + 17, 123, 2 * v_local - 1, 7, v_local + 4096], device=device
    )
    lp_w = torch.randn(seq_len, device=device, dtype=torch.float32)
    ent_w = torch.randn(seq_len, device=device, dtype=torch.float32)

    ref_lp, ref_ent, ref_grad = _dense_reference(
        full,
        tokens,
        with_entropy=with_entropy,
        with_entropy_grad=with_entropy,
        lp_weights=lp_w,
        ent_weights=ent_w,
    )

    full0 = full[:, :v_local]
    m0 = full0.max(dim=-1).values
    e0 = torch.exp(full0 - m0[:, None])
    z0 = e0.sum(dim=-1)
    sd0 = (e0 * (full0 - m0[:, None])).sum(dim=-1)
    rows = torch.arange(seq_len, device=device)
    t0_in = tokens < v_local
    t0_logit = torch.where(t0_in, full0[rows, tokens.clamp(max=v_local - 1)], torch.zeros_like(m0))
    state: dict[str, torch.Tensor] = {}

    def fake_all_reduce(tensor: torch.Tensor, op: dist.ReduceOp, group=None) -> None:
        if op == dist.ReduceOp.MAX:
            torch.maximum(tensor, m0, out=tensor)
            state["m_global"] = tensor.clone()
        else:
            assert op == dist.ReduceOp.SUM
            mg = state["m_global"]
            alpha0 = torch.exp(m0 - mg)
            z0_s = z0 * alpha0
            t0_s = torch.where(t0_in, t0_logit - mg, torch.zeros_like(t0_logit))
            if with_entropy:
                sd0_s = alpha0 * (sd0 + (m0 - mg) * z0)
                tensor.add_(torch.stack((z0_s, sd0_s, t0_s), dim=-1))
            else:
                tensor.add_(torch.stack((z0_s, t0_s), dim=-1))

    monkeypatch.setattr(fle, "_get_group_rank_world", lambda _pg: (1, 2))
    monkeypatch.setattr(fle.dist, "all_reduce", fake_all_reduce)

    local_logits = full[:, v_local:].clone().requires_grad_()
    lp, ent = fle.fused_vocab_parallel_logprob_entropy(
        local_logits,
        tokens,
        process_group=object(),
        with_entropy=with_entropy,
        with_entropy_grad=with_entropy,
    )
    torch.testing.assert_close(lp, ref_lp, rtol=1e-4, atol=1e-4)
    if with_entropy:
        assert ent is not None and ref_ent is not None
        torch.testing.assert_close(ent, ref_ent, rtol=1e-4, atol=1e-4)
        loss = (lp.squeeze(-1) * lp_w).sum() + (ent * ent_w).sum()
    else:
        assert ent is None
        loss = (lp.squeeze(-1) * lp_w).sum()
    loss.backward()
    assert local_logits.grad is not None
    torch.testing.assert_close(local_logits.grad, ref_grad[:, v_local:], rtol=1e-4, atol=1e-4)
