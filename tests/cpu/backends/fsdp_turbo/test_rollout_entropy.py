# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""RL rollout entropy (--use-rollout-entropy) on the fsdp_turbo backend.

The entropy math is checked against ``torch.distributions.Categorical`` as an
independent reference; the capture plumbing (ContextVar activation, head
wrapper, stash wiring, metric aggregation) is exercised through the real
``_forward_token_nll`` / ``_forward_token_log_probs`` /
``grpo_microbatch_loss`` code paths with fake models that only stand in for the
HF forward.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from relax.backends.fsdp_turbo.model_utils import (
    _entropy_capture,
    _flat_logits_entropy,
    _forward_token_log_probs,
    _logits_entropy,
    grpo_microbatch_loss,
    install_entropy_head_capture,
)


def _categorical_entropy(logits: torch.Tensor) -> torch.Tensor:
    return torch.distributions.Categorical(logits=logits).entropy()


class _FakeHead(torch.nn.Module):
    """LM head stand-in: projects ``[rows, hidden]`` to ``[rows, vocab]``."""

    def __init__(self, hidden: int = 6, vocab: int = 5, seed: int = 7):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.weight = torch.nn.Parameter(torch.randn(vocab, hidden, generator=generator))

    def forward(self, hidden_states, targets=None, temperature=1.0):
        # The NLL payload is irrelevant to the capture; only its pass-through
        # behavior matters.
        return hidden_states @ self.weight.t()


class _FusedModel(torch.nn.Module):
    """Fused-path stand-in (sft_chunk_rows head contract).

    The real chunked model computes NLL inside the head; the stand-in calls the
    (wrapped) head the same way the fused path does, so the wrapper sees the
    ``targets`` kwarg it needs.
    """

    def __init__(self, head: torch.nn.Module):
        super().__init__()
        self.lm_head = head

    def forward(self, input_ids, attention_mask, sft_targets=None, **kwargs):
        hidden = torch.ones(*sft_targets.shape, self.lm_head.weight.shape[1])
        head_out = self.lm_head(hidden, targets=sft_targets)
        # Collapse the vocab axis so the stand-in returns an NLL-shaped
        # [B, T-1] tensor like the real fused head.
        return head_out.sum(dim=-1).view(*sft_targets.shape)


def test_logits_entropy_matches_categorical_reference():
    # A wrong logZ or prob contraction (e.g. sum over the wrong dim) diverges
    # from the reference; the uniform case pins the log(V) value exactly.
    generator = torch.Generator().manual_seed(3)
    logits = torch.randn(64, 9, generator=generator)
    torch.testing.assert_close(_logits_entropy(logits), _categorical_entropy(logits))
    torch.testing.assert_close(_logits_entropy(torch.zeros(3, 8)), torch.full((3,), torch.log(torch.tensor(8.0))))


def test_flat_logits_entropy_skips_unsupervised_rows_and_applies_temperature():
    # Ignored rows (-100) must stay zero and supervised rows must follow the
    # temperature-adjusted reference; skipping the division or the ignore
    # index fails either assertion.
    generator = torch.Generator().manual_seed(11)
    flat_logits = torch.randn(12, 7, generator=generator)
    flat_targets = torch.tensor([1, 4, -100, 0, 6, 2, -100, 3, 5, 2, 0, 1])
    temperature = 0.7
    entropy = _flat_logits_entropy(flat_logits, flat_targets, temperature)
    supervised = flat_targets.ne(-100).nonzero().squeeze(-1)
    expected = torch.zeros(12)
    expected[supervised] = _categorical_entropy(flat_logits[supervised] / temperature)
    torch.testing.assert_close(entropy, expected)


def test_install_entropy_head_capture_stashes_entropy_while_active():
    # Without the wrapper the stash stays empty; with it, the stash must hold
    # the supervised-row reference entropy computed from the head's logits.
    head = _FakeHead()
    model = SimpleNamespace(lm_head=head)
    install_entropy_head_capture(model)
    generator = torch.Generator().manual_seed(5)
    hidden = torch.randn(2, 5, 6, generator=generator)
    targets = torch.tensor([[1, 4, -100], [0, 2, 3]])
    capture = {}
    token = _entropy_capture.set(capture)
    try:
        output = model.lm_head(hidden, targets=targets)
    finally:
        _entropy_capture.reset(token)
    expected = torch.zeros_like(targets, dtype=torch.float32)
    flat_hidden = hidden[:, : targets.size(1)].reshape(-1, 6)
    flat_targets = targets.reshape(-1)
    supervised = flat_targets.ne(-100).nonzero().squeeze(-1)
    expected.reshape(-1)[supervised] = _categorical_entropy(head(flat_hidden[supervised]).detach() / 1.0).to(
        torch.float32
    )
    assert capture.get("entropy") is not None
    torch.testing.assert_close(capture["entropy"], expected)
    torch.testing.assert_close(output, hidden @ head.weight.t())


def test_install_entropy_head_capture_requires_activation_and_is_idempotent():
    # The wrapper must stay inert while no capture is active (ordinary SFT
    # and eval forwards), and a second install must not re-wrap.
    head = _FakeHead()
    model = SimpleNamespace(lm_head=head)
    install_entropy_head_capture(model)
    wrapped = model.lm_head.forward
    install_entropy_head_capture(model)
    assert model.lm_head.forward is wrapped
    hidden = torch.randn(1, 4, 6)
    targets = torch.tensor([[0, 1, 2, 3]])
    output = model.lm_head(hidden, targets=targets)
    torch.testing.assert_close(output, hidden @ head.weight.t())
    capture = _entropy_capture.get()
    assert capture is None


def test_forward_token_log_probs_stashes_entropy_on_dense_logits_path():
    # The dense (non-fused) forward must fill the stash with the reference
    # entropy shaped like the returned log-probs; dropping the stash wiring
    # leaves it empty and fails.
    generator = torch.Generator().manual_seed(13)
    ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    mask = torch.ones_like(ids)
    logits = torch.randn(2, 4, 5, generator=generator)
    model = Mock(spec=["model"], model=SimpleNamespace(), return_value=SimpleNamespace(logits=logits))
    stash = {}
    result = _forward_token_log_probs(model, ids, mask, temperature=0.61, entropy_stash=stash)
    expected = _categorical_entropy(logits[:, :-1] / 0.61).to(torch.float32)
    torch.testing.assert_close(stash["entropy"], expected)
    assert stash["entropy"].shape == result.shape


def test_forward_token_log_probs_fused_path_captures_head_entropy():
    # The fused forward must scope the ContextVar around the model call so
    # the head wrapper fires; missing set/reset leaves the stash without
    # entropy (the condition grpo_microbatch_loss raises on).
    ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 0]])
    mask = torch.ones_like(ids)
    head = _FakeHead(seed=17)
    model = _FusedModel(head)
    model.model = SimpleNamespace(sft_chunk_rows=2)
    install_entropy_head_capture(model)
    stash = {}
    result = _forward_token_log_probs(model, ids, mask, entropy_stash=stash)
    assert result.shape == (2, 3)
    targets = ids[:, 1:]
    expected = torch.zeros(2, 3)
    flat_targets = targets.reshape(-1)
    supervised = flat_targets.ne(-100).nonzero().squeeze(-1)
    expected.reshape(-1)[supervised] = _categorical_entropy(
        head(torch.ones(supervised.numel(), head.weight.shape[1])).detach()
    ).to(torch.float32)
    assert stash.get("entropy") is not None
    torch.testing.assert_close(stash["entropy"], expected)


def _grpo_args(use_rollout_entropy: bool) -> SimpleNamespace:
    return SimpleNamespace(
        use_rollout_entropy=use_rollout_entropy,
        use_rollout_logprobs=False,
        rollout_temperature=0.61,
        eps_clip=0.2,
        eps_clip_high=None,
        eps_clip_c=None,
        get_mismatch_metrics=False,
        advantage_estimator="grpo",
        calculate_per_token_loss=False,
    )


def _grpo_rollout_data():
    tokens = [torch.tensor([1, 2, 3, 4]), torch.tensor([4, 3, 2])]
    return {
        "tokens": tokens,
        "total_lengths": [4, 3],
        "response_lengths": [2, 1],
        "loss_masks": [torch.tensor([1.0, 1.0]), torch.tensor([1.0])],
        "advantages": [torch.tensor(0.3), torch.tensor(-0.2)],
        "log_probs": [torch.tensor([-0.5, -0.7]), torch.tensor([-0.4])],
    }


def _grpo_model_logits():
    generator = torch.Generator().manual_seed(19)
    logits = torch.randn(2, 4, 5, generator=generator)
    return logits, Mock(spec=["model"], model=SimpleNamespace(), return_value=SimpleNamespace(logits=logits))


@pytest.mark.parametrize("use_rollout_entropy", [True, False])
def test_grpo_microbatch_loss_reports_entropy_loss_metric(use_rollout_entropy, monkeypatch):
    # The metric must equal the mask-weighted mean of the reference response
    # entropies (averaged over samples) — a wrong slicing frame or mask
    # changes the value; with the flag off the key must be absent. The loss
    # helper runs in its eager form (the same object the NPU branch uses);
    # this host has no working Inductor toolchain.
    from relax.backends.fsdp_turbo import model_utils as _model_utils

    monkeypatch.setattr(
        _model_utils, "compute_policy_loss", _model_utils.compute_policy_loss._torchdynamo_orig_callable
    )
    logits, model = _grpo_model_logits()
    data = _grpo_rollout_data()
    _loss, metrics = grpo_microbatch_loss(model, _grpo_args(use_rollout_entropy), data, [0, 1], torch.device("cpu"))
    if not use_rollout_entropy:
        assert "entropy_loss" not in metrics
        return
    position_entropy = _categorical_entropy(logits[:, :-1] / 0.61).to(torch.float32)
    per_sample = []
    for sample_index, (total, response, mask) in enumerate(
        zip(data["total_lengths"], data["response_lengths"], data["loss_masks"])
    ):
        start = total - response
        row = position_entropy[sample_index, start - 1 : total - 1]
        per_sample.append(((row * mask).sum() / mask.sum().clamp(min=1.0)).item())
    assert metrics["entropy_loss"] == pytest.approx(sum(per_sample) / len(per_sample), rel=1e-5)


def test_grpo_microbatch_loss_raises_when_entropy_requested_but_not_captured():
    # A fused forward without the installed head capture must fail loudly
    # (the message names the fix) instead of silently dropping the metric.
    nll = torch.rand(2, 3)
    model = Mock(model=SimpleNamespace(sft_chunk_rows=2), return_value=nll)
    with pytest.raises(RuntimeError, match="install_entropy_head_capture"):
        grpo_microbatch_loss(model, _grpo_args(True), _grpo_rollout_data(), [0, 1], torch.device("cpu"))
