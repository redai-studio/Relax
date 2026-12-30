# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""RL rollout entropy (--use-rollout-entropy) on the fsdp_turbo backend.

The entropy math is checked against ``torch.distributions.Categorical`` as an
independent reference. The capture plumbing is exercised end-to-end through the
real ``_forward_token_log_probs`` / ``grpo_microbatch_loss`` code paths: fake
models stand in only for the HF forward, and the assertions target the
observable outputs (returned tensors, reported metrics) rather than the stash's
private layout.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from relax.backends.fsdp_turbo.model_utils import (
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

    Mirrors the real chunked model: the head receives ``targets`` and
    ``temperature`` kwargs (the model forward pops ``sft_temperature`` and
    forwards it), and per-position hidden states vary so response slicing is
    observable. The NLL-shaped return matches the fused head contract.
    """

    def __init__(self, head: torch.nn.Module):
        super().__init__()
        self.lm_head = head

    def forward(self, input_ids, attention_mask, sft_targets=None, sft_temperature=1.0, **kwargs):
        rows, positions = sft_targets.shape
        hidden = torch.ones(rows, positions, self.lm_head.weight.shape[1])
        hidden = hidden * torch.arange(positions, dtype=torch.float32).view(1, positions, 1)
        head_out = self.lm_head(hidden, targets=sft_targets, temperature=sft_temperature)
        # Collapse the vocab axis so the stand-in returns an NLL-shaped
        # [B, T-1] tensor like the real fused head.
        return head_out.sum(dim=-1).view(rows, positions)

    def _frame_entropy(self, row: int, frame: int, temperature: float) -> float:
        with torch.no_grad():
            hidden = torch.full((1, self.lm_head.weight.shape[1]), float(frame))
            logits = (hidden @ self.lm_head.weight.t()) / temperature
            return float(_categorical_entropy(logits))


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


def test_install_entropy_head_capture_requires_activation_and_is_idempotent():
    # The wrapper must stay inert while no capture is active (ordinary SFT
    # and eval forwards) and a second install must not re-wrap: the module
    # call count stays at one either way.
    head = _FakeHead()
    model = SimpleNamespace(lm_head=head)
    install_entropy_head_capture(model)
    wrapped = model.lm_head.forward
    install_entropy_head_capture(model)
    assert model.lm_head.forward is wrapped
    module_calls = []
    head.register_forward_pre_hook(lambda module, args: module_calls.append(args))
    hidden = torch.randn(1, 4, 6)
    targets = torch.tensor([[0, 1, 2, 3]])
    output = model.lm_head(hidden, targets=targets)
    torch.testing.assert_close(output, hidden @ head.weight.t())
    assert len(module_calls) == 1  # no capture active: exactly the user's call


def test_entropy_capture_does_not_reenter_head_module_call():
    # With a separately fully_shard-wrapped lm_head (chunk-loss configs), the
    # entropy chunks re-entering nn.Module.__call__ would re-run the FSDP2
    # pre/post hooks per chunk: ranks with different padded lengths would
    # issue different numbers of all_gathers and deadlock the step. The
    # chunks must call the bound head.forward instead, so the module (and
    # its hooks) is entered exactly once per forward.
    head = _FakeHead()
    module_calls = []
    head.register_forward_pre_hook(lambda module, args: module_calls.append(args))
    model = _FusedModel(head)
    model.model = SimpleNamespace(sft_chunk_rows=2)
    install_entropy_head_capture(model)
    generator = torch.Generator().manual_seed(23)
    ids = torch.randint(0, 5, (2, 260), generator=generator)  # > 256 supervised rows: multiple chunks
    mask = torch.ones_like(ids)
    stash = {}
    result = _forward_token_log_probs(model, ids, mask, temperature=0.61, entropy_stash=stash)
    assert result.shape == (2, 259)
    assert stash.get("entropy") is not None  # the capture really ran
    assert len(module_calls) == 1


def _grpo_args(**overrides) -> SimpleNamespace:
    defaults = dict(
        use_rollout_entropy=True,
        use_rollout_logprobs=False,
        rollout_temperature=0.61,
        eps_clip=0.2,
        eps_clip_high=None,
        eps_clip_c=None,
        get_mismatch_metrics=False,
        advantage_estimator="grpo",
        calculate_per_token_loss=False,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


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


@pytest.mark.parametrize("tokens,mean_tokens", [(2, 4.0), (6, 4.0), (1, 0.5)])
def test_packed_grpo_mtp_uses_step_token_mean(monkeypatch, tokens, mean_tokens):
    from relax.backends.fsdp_turbo import model_utils, packed_rl

    _patch_policy_loss_eager(monkeypatch)
    data = _grpo_rollout_data()
    data["tokens"] = [torch.arange(tokens + 1)]
    data["total_lengths"] = [tokens + 1]
    data["response_lengths"] = [tokens]
    data["loss_masks"] = [torch.ones(tokens)]
    data["log_probs"] = [torch.zeros(tokens)]
    data["advantages"] = [torch.zeros(tokens)]
    mtp = torch.tensor(1.0, requires_grad=True)
    model = SimpleNamespace(config=SimpleNamespace(relax_performance=SimpleNamespace(use_packing=True)))
    monkeypatch.setattr(packed_rl, "packed_response_log_probs", lambda *a, **kw: (data["log_probs"], None))
    monkeypatch.setattr(model_utils, "_take_mtp_loss", lambda model: mtp)
    loss, metrics = grpo_microbatch_loss(
        model,
        _grpo_args(use_rollout_entropy=False),
        data,
        [0],
        torch.device("cpu"),
        step_token_count=mean_tokens,
        mtp_loss_scaling=1.0,
    )
    loss.backward()
    assert mtp.grad.item() == tokens / mean_tokens
    assert metrics["mtp_denominator"] == tokens


def _dense_model_logits():
    generator = torch.Generator().manual_seed(19)
    logits = torch.randn(2, 4, 5, generator=generator)
    return logits, Mock(spec=["model"], model=SimpleNamespace(), return_value=SimpleNamespace(logits=logits))


def _patch_policy_loss_eager(monkeypatch):
    # This host has no working Inductor toolchain; run the loss helper in its
    # eager form (the same object the NPU branch uses).
    from relax.backends.fsdp_turbo import model_utils as _model_utils

    monkeypatch.setattr(
        _model_utils,
        "compute_policy_loss",
        getattr(_model_utils.compute_policy_loss, "_torchdynamo_orig_callable", _model_utils.compute_policy_loss),
    )


@pytest.mark.parametrize("use_rollout_entropy", [True, False])
def test_grpo_microbatch_loss_reports_sample_mean_entropy_metric(use_rollout_entropy, monkeypatch):
    # Dense path, sample-mean regime: the metric must equal the per-sample
    # mask-weighted mean of the reference response entropies averaged over
    # samples — a wrong slicing frame or mask changes the value; with the flag
    # off the key must be absent.
    _patch_policy_loss_eager(monkeypatch)
    logits, model = _dense_model_logits()
    data = _grpo_rollout_data()
    data["loss_masks"] = [torch.tensor([1.0, 0.0]), torch.tensor([1.0])]
    _loss, metrics = grpo_microbatch_loss(
        model, _grpo_args(use_rollout_entropy=use_rollout_entropy), data, [0, 1], torch.device("cpu")
    )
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


@pytest.mark.parametrize("calculate_per_token_loss", [True, False])
def test_grpo_microbatch_loss_entropy_metric_follows_loss_regime(calculate_per_token_loss, monkeypatch):
    # Under --calculate-per-token-loss the entropy aggregates like Megatron:
    # the supervised response token sum over the step's supervised token
    # count (same denominator as pg_loss); otherwise it stays the sample
    # mean. Unequal response lengths (2 vs 1) separate the two aggregates.
    _patch_policy_loss_eager(monkeypatch)
    logits, model = _dense_model_logits()
    data = _grpo_rollout_data()
    _loss, metrics = grpo_microbatch_loss(
        model, _grpo_args(calculate_per_token_loss=calculate_per_token_loss), data, [0, 1], torch.device("cpu")
    )
    position_entropy = _categorical_entropy(logits[:, :-1] / 0.61).to(torch.float32)
    frames = []
    masks = []
    for sample_index, (total, response, mask) in enumerate(
        zip(data["total_lengths"], data["response_lengths"], data["loss_masks"])
    ):
        start = total - response
        frames.append(position_entropy[sample_index, start - 1 : total - 1])
        masks.append(mask)
    if calculate_per_token_loss:
        expected = float(sum((frame * mask).sum() for frame, mask in zip(frames, masks))) / float(
            sum(mask.sum() for mask in masks)
        )
    else:
        expected = float(
            sum((frame * mask).sum() / mask.sum().clamp(min=1.0) for frame, mask in zip(frames, masks))
        ) / len(frames)
    assert metrics["entropy_loss"] == pytest.approx(expected, rel=1e-5)


def test_grpo_microbatch_loss_fused_path_reports_entropy_loss(monkeypatch):
    # End-to-end on the fused (sft_chunk_rows) path with the capture
    # installed: the metric must follow the temperature-adjusted reference
    # computed from the head's own logits, sliced at the response frames and
    # filtered by the loss mask (its first response token is masked out).
    _patch_policy_loss_eager(monkeypatch)
    head = _FakeHead(seed=29)
    model = _FusedModel(head)
    model.model = SimpleNamespace(sft_chunk_rows=2)
    install_entropy_head_capture(model)
    data = _grpo_rollout_data()
    data["loss_masks"] = [torch.tensor([1.0, 0.0]), torch.tensor([1.0])]
    _loss, metrics = grpo_microbatch_loss(model, _grpo_args(), data, [0, 1], torch.device("cpu"))
    # Sample 0: response frames [1, 2), first masked; sample 1: frame [1, 2).
    e0 = model._frame_entropy(0, 1, 0.61)
    e1 = model._frame_entropy(1, 1, 0.61)
    assert metrics["entropy_loss"] == pytest.approx((e0 + e1) / 2, rel=1e-5)


def test_grpo_microbatch_loss_raises_when_entropy_requested_but_not_captured(monkeypatch):
    # A fused forward without the installed head capture must fail loudly
    # (the message names the fix) instead of silently dropping the metric.
    _patch_policy_loss_eager(monkeypatch)
    nll = torch.rand(2, 3)
    model = Mock(config=None, model=SimpleNamespace(sft_chunk_rows=2), return_value=nll)
    with pytest.raises(RuntimeError, match="install_entropy_head_capture"):
        grpo_microbatch_loss(model, _grpo_args(), _grpo_rollout_data(), [0, 1], torch.device("cpu"))
