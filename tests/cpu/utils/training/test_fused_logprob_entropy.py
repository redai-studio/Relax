# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU tests for fused online-softmax log-prob and entropy."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from relax.utils.training import fused_logprob_entropy as fle
from relax.utils.training import ppo_utils


if TYPE_CHECKING:
    from pathlib import Path


NUM_GPUS = 0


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


@pytest.mark.parametrize("with_entropy", [False, True])
@pytest.mark.parametrize("with_entropy_grad", [False, True])
@pytest.mark.parametrize("shift", [0.0, 10000.0])
def test_fused_logprob_entropy_matches_dense_and_shift_invariant(
    with_entropy: bool,
    with_entropy_grad: bool,
    shift: float,
) -> None:
    torch.manual_seed(7)
    base = torch.randn(9, 2500, dtype=torch.float32) + shift
    tokens = torch.randint(0, 2500, (9,), dtype=torch.long)
    lp_weights = torch.linspace(-1.2, 0.9, 9, dtype=torch.float32)
    ent_weights = torch.linspace(0.3, -0.7, 9, dtype=torch.float32)

    ref_lp, ref_ent, ref_grad = _dense_reference(
        base,
        tokens,
        with_entropy=with_entropy,
        with_entropy_grad=with_entropy_grad,
        lp_weights=lp_weights,
        ent_weights=ent_weights,
    )

    logits = base.clone().requires_grad_()
    lp, ent = fle.fused_vocab_parallel_logprob_entropy(
        logits,
        tokens,
        process_group=None,
        with_entropy=with_entropy,
        with_entropy_grad=with_entropy_grad,
    )
    torch.testing.assert_close(lp, ref_lp, rtol=1e-5, atol=1e-5)
    if with_entropy:
        assert ent is not None
        assert ent.requires_grad == with_entropy_grad
        torch.testing.assert_close(ent, ref_ent, rtol=1e-5, atol=1e-5)
    else:
        assert ent is None

    loss = (lp.squeeze(-1) * lp_weights).sum()
    if with_entropy and with_entropy_grad and ent is not None:
        loss = loss + (ent * ent_weights).sum()
    loss.backward()
    assert logits.grad is not None
    torch.testing.assert_close(logits.grad, ref_grad, rtol=1e-5, atol=1e-5)


def test_fused_logprob_entropy_handles_neg_inf_and_empty() -> None:
    logits = torch.tensor([[1.0, float("-inf"), 2.0, 0.5], [float("-inf"), 0.0, -1.0, float("-inf")]])
    logits.requires_grad_()
    tokens = torch.tensor([2, 1], dtype=torch.long)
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
    # Masked -inf entries must have exact zero gradient.
    assert logits.grad[0, 1].item() == 0.0
    assert logits.grad[1, 0].item() == 0.0

    empty_logits = torch.empty((0, 8), dtype=torch.float32, requires_grad=True)
    empty_tokens = torch.empty((0,), dtype=torch.long)
    elp, eent = fle.fused_vocab_parallel_logprob_entropy(
        empty_logits, empty_tokens, process_group=None, with_entropy=True, with_entropy_grad=False
    )
    assert elp.shape == (0, 1)
    assert eent is not None and eent.shape == (0,)

    zero_vocab_logits = torch.empty((2, 0), dtype=torch.float32, requires_grad=True)
    zlp, zent = fle.fused_vocab_parallel_logprob_entropy(
        zero_vocab_logits, torch.zeros((2,), dtype=torch.long), process_group=None, with_entropy=True
    )
    assert zent is not None
    assert torch.equal(zlp, torch.zeros((2, 1), dtype=torch.float32))
    assert torch.equal(zent, torch.zeros((2,), dtype=torch.float32))

    # First tile (block_v=1024) filled with bf16.min must not yield 0 * (-inf) = NaN.
    extreme = torch.full((1, 1025), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16)
    extreme[0, 1024] = 0.0
    extreme.requires_grad_()
    lp_e, ent_e = fle.fused_vocab_parallel_logprob_entropy(
        extreme, torch.tensor([1024], dtype=torch.long), process_group=None, with_entropy=True, with_entropy_grad=True
    )
    assert ent_e is not None
    assert torch.isfinite(lp_e).all() and ent_e.item() == 0.0
    (lp_e.sum() + ent_e.sum()).backward()
    assert extreme.grad is not None and torch.isfinite(extreme.grad).all()

    # Out-of-range targets on world_size=1 match world_size>1 / _VocabParallelLogProbEntropy (-log_z).
    oor_logits = torch.tensor([[10.0, 10.0]], dtype=torch.float32)
    oor_lp, _ = fle.fused_vocab_parallel_logprob_entropy(
        oor_logits, torch.tensor([5], dtype=torch.long), process_group=None, with_entropy=False
    )
    torch.testing.assert_close(oor_lp, -torch.log(torch.tensor([[2.0]], dtype=torch.float32)))


def test_fused_logprob_entropy_saves_only_one_full_vocab_tensor() -> None:
    logits = torch.randn(5, 64, dtype=torch.float32, requires_grad=True)
    tokens = torch.tensor([0, 15, 31, 48, 63], dtype=torch.long)
    saved: list[torch.Tensor] = []

    def pack_hook(tensor: torch.Tensor) -> torch.Tensor:
        saved.append(tensor)
        return tensor

    for with_entropy_grad in (False, True):
        saved.clear()
        with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda t: t):
            lp, ent = fle.fused_vocab_parallel_logprob_entropy(
                logits,
                tokens,
                process_group=None,
                with_entropy=True,
                with_entropy_grad=with_entropy_grad,
            )
        assert ent is not None
        assert ent.requires_grad == with_entropy_grad
        full_vocab_saves = [t for t in saved if t.shape == logits.shape]
        assert len(full_vocab_saves) == 1
        loss = lp.sum() + (ent.sum() if with_entropy_grad else 0.0)
        loss.backward()


def test_fused_logprob_entropy_elides_single_rank_collectives(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(fle, "_get_group_rank_world", lambda _pg: (0, 1))

    def fail_all_reduce(*_args, **_kwargs):
        raise AssertionError("single-rank reduction must not invoke dist.all_reduce")

    monkeypatch.setattr(dist, "all_reduce", fail_all_reduce)
    logits = torch.randn(4, 32, dtype=torch.float32, requires_grad=True)
    tokens = torch.tensor([0, 7, 19, 31], dtype=torch.long)
    lp, ent = fle.fused_vocab_parallel_logprob_entropy(
        logits, tokens, process_group=object(), with_entropy=True, with_entropy_grad=True
    )
    assert ent is not None
    (lp.sum() + ent.sum()).backward()


def _tp_worker(rank: int, world: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
    group = dist.group.WORLD
    try:
        torch.manual_seed(23)
        full = torch.randn(6, 40, dtype=torch.float32) + 500.0
        tokens = torch.tensor([0, 19, 20, 39, 7, 28], dtype=torch.long)
        lp_w = torch.linspace(-0.8, 1.1, 6, dtype=torch.float32)
        ent_w = torch.linspace(0.4, -0.5, 6, dtype=torch.float32)
        v_local = full.size(-1) // world
        start, end = rank * v_local, (rank + 1) * v_local

        for with_entropy in (False, True):
            for with_entropy_grad in (False, True):
                ref_lp, ref_ent, ref_grad = _dense_reference(
                    full,
                    tokens,
                    with_entropy=with_entropy,
                    with_entropy_grad=with_entropy_grad,
                    lp_weights=lp_w,
                    ent_weights=ent_w,
                )
                local_logits = full[:, start:end].clone().requires_grad_()
                lp, ent = fle.fused_vocab_parallel_logprob_entropy(
                    local_logits,
                    tokens,
                    process_group=group,
                    with_entropy=with_entropy,
                    with_entropy_grad=with_entropy_grad,
                )
                torch.testing.assert_close(lp, ref_lp, rtol=1e-5, atol=1e-5)
                if with_entropy:
                    assert ent is not None
                    torch.testing.assert_close(ent, ref_ent, rtol=1e-5, atol=1e-5)
                else:
                    assert ent is None

                loss = (lp.squeeze(-1) * lp_w).sum()
                if with_entropy and with_entropy_grad and ent is not None:
                    loss = loss + (ent * ent_w).sum()
                loss.backward()
                assert local_logits.grad is not None
                torch.testing.assert_close(local_logits.grad, ref_grad[:, start:end], rtol=1e-5, atol=1e-5)
    finally:
        dist.destroy_process_group(group)


def test_fused_logprob_entropy_tp2_gloo(tmp_path: Path) -> None:
    mp.spawn(_tp_worker, args=(2, (tmp_path / "fle_tp2").as_uri()), nprocs=2, join=True)


def test_ppo_utils_dispatches_to_fused_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[bool] = []
    orig = fle.fused_vocab_parallel_logprob_entropy

    def spy(*args, **kwargs):
        called.append(True)
        return orig(*args, **kwargs)

    monkeypatch.setattr(fle, "is_fused_logprob_entropy_supported", lambda _l, mask: mask is None)
    monkeypatch.setattr(fle, "fused_vocab_parallel_logprob_entropy", spy)

    logits = torch.randn(4, 16, dtype=torch.float32, requires_grad=True)
    tokens = torch.tensor([1, 5, 9, 15], dtype=torch.long)

    monkeypatch.setenv("RELAX_FUSED_LOGPROB_ENTROPY", "0")
    ppo_utils.calculate_log_probs_and_entropy(logits, tokens, tp_group=None, with_entropy=True)
    assert called == []

    monkeypatch.setenv("RELAX_FUSED_LOGPROB_ENTROPY", "1")
    ppo_utils.calculate_log_probs_and_entropy(logits, tokens, tp_group=None, with_entropy=True)
    assert called == [True]

    # Masked path must bypass the unmasked fused kernel.
    called.clear()
    mask = torch.ones_like(logits, dtype=torch.bool)
    ppo_utils.calculate_log_probs_and_entropy(
        logits, tokens, tp_group=None, with_entropy=True, log_prob_keep_mask=mask
    )
    assert called == []
