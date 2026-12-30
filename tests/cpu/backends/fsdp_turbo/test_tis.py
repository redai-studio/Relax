# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Truncated Importance Sampling (--use-tis) on the fsdp_turbo GRPO loss.

``--use-tis`` reweights the per-token clipped-surrogate loss by the
clamp-bounded ratio ``clamp(exp(train_logp - rollout_logp), tis_clip_low, tis_clip)`` between the
training engine's recomputed log-probs and the rollout engine's
generation-time log-probs (the Megatron ``vanilla_tis_function``
contract). The tests run the real ``grpo_microbatch_loss`` path with a
dense logits stand-in model; the reweighted loss and every reported
metric are checked against references derived from the published PPO-clip
and clamped-ratio formulas, never from the implementation under test.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from relax.backends.fsdp_turbo.model_utils import grpo_microbatch_loss
from relax.backends.fsdp_turbo.turbo_config_utils import validate_fsdp_turbo_args


TEMPERATURE = 0.61


def _patch_policy_loss_eager(monkeypatch):
    # This host has no working Inductor toolchain; run the loss helper in its
    # eager form (the same object the NPU branch uses).
    from relax.backends.fsdp_turbo import model_utils as _model_utils

    monkeypatch.setattr(
        _model_utils,
        "compute_policy_loss",
        getattr(_model_utils.compute_policy_loss, "_torchdynamo_orig_callable", _model_utils.compute_policy_loss),
    )


def _dense_model_logits():
    generator = torch.Generator().manual_seed(19)
    logits = torch.randn(2, 4, 5, generator=generator)
    return logits, Mock(spec=["model"], model=SimpleNamespace(), return_value=SimpleNamespace(logits=logits))


def _grpo_args(**overrides) -> SimpleNamespace:
    defaults = dict(
        use_tis=False,
        use_rollout_entropy=False,
        use_rollout_logprobs=False,
        rollout_temperature=TEMPERATURE,
        eps_clip=0.2,
        eps_clip_high=None,
        eps_clip_c=None,
        get_mismatch_metrics=False,
        advantage_estimator="grpo",
        calculate_per_token_loss=False,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _grpo_rollout_data(rollout_log_probs=None):
    data = {
        "tokens": [torch.tensor([1, 2, 3, 4]), torch.tensor([4, 3, 2])],
        "total_lengths": [4, 3],
        "response_lengths": [2, 1],
        "loss_masks": [torch.tensor([1.0, 1.0]), torch.tensor([1.0])],
        "advantages": [torch.tensor(0.3), torch.tensor(-0.2)],
        "log_probs": [torch.tensor([-0.5, -0.7]), torch.tensor([-0.4])],
    }
    if rollout_log_probs is not None:
        data["rollout_log_probs"] = rollout_log_probs
    return data


def _dense_new_logp(logits, data) -> list[torch.Tensor]:
    """Independent reference for the dense forward's response log-probs."""
    logprobs = torch.log_softmax(logits[:, :-1] / TEMPERATURE, dim=-1)
    outs = []
    for row, token_row in enumerate(data["tokens"]):
        total = int(data["total_lengths"][row])
        response = int(data["response_lengths"][row])
        start = total - response
        # Position p is predicted by the logits at p-1: slice [start-1, total-1).
        cols = logprobs[row, start - 1 : total - 1]  # [response, vocab]
        outs.append(cols.gather(1, token_row[start:total].unsqueeze(-1)).squeeze(-1))
    return outs


def _ppo_clip_per_token(new_logp, old_logp, adv, eps, high):
    """Independent PPO-clip reference: per-token loss and clipped flag."""
    ratio = (new_logp - old_logp).exp()
    loss1 = -ratio * adv
    loss2 = -ratio.clamp(1 - eps, 1 + high) * adv
    return torch.maximum(loss1, loss2), (loss2 > loss1).to(torch.float32)


def _masked_sample_mean(values, masks):
    per_sample = torch.stack([(v * m).sum() / m.sum().clamp(min=1.0) for v, m in zip(values, masks)])
    return float(per_sample.mean().item())


def test_grpo_microbatch_loss_tis_reweights_loss_with_clamped_ratio(monkeypatch):
    # Sample 0 hits the tis_clip_low bound on its second token (ratio
    # exp(-1.7) < 0.25) and keeps a mid-range ratio on the first; sample 1
    # exceeds tis_clip so the weight saturates. The loss and every metric are
    # hand-derived: forgetting the reweight, clamping at the wrong bound, or
    # aggregating over the wrong mask side changes them.
    _patch_policy_loss_eager(monkeypatch)
    logits, model = _dense_model_logits()
    data = _grpo_rollout_data(rollout_log_probs=[torch.tensor([-0.9, 1.0]), torch.tensor([-1.9])])
    args = _grpo_args(use_tis=True, tis_clip=2.0, tis_clip_low=0.25)
    loss, metrics = grpo_microbatch_loss(model, args, data, [0, 1], torch.device("cpu"))

    new_logps = _dense_new_logp(logits, data)
    old_logps = data["log_probs"]
    rollout = data["rollout_log_probs"]
    masks = data["loss_masks"]
    tis_weights = []
    tis_raw = []
    clipped_flags = []
    pg_tis = []
    for row in range(2):
        new, old, roll, adv = new_logps[row], old_logps[row], rollout[row], data["advantages"][row]
        pg, clipped = _ppo_clip_per_token(new, old, adv, 0.2, 0.2)
        log_ratio = old - roll
        raw = log_ratio.exp()
        tis_raw.append(raw)
        tis_weights.append(raw.clamp(0.25, 2.0))
        pg_tis.append(pg * raw.clamp(0.25, 2.0))
        clipped_flags.append(clipped)

    expected_loss = torch.stack([(pg * m).sum() / m.sum().clamp(min=1.0) for pg, m in zip(pg_tis, masks)]).sum() / 2.0
    torch.testing.assert_close(loss.detach(), expected_loss)

    expected_clipfrac = sum(((c * m).sum() / m.sum().clamp(min=1.0)).item() / 2 for c, m in zip(clipped_flags, masks))
    assert metrics["ratio_clipped_frac"] == pytest.approx(expected_clipfrac, abs=1e-6)
    assert metrics["sampled_nll"] == pytest.approx(_masked_sample_mean([-p for p in new_logps], masks), abs=1e-6)
    # "tis" reports the unclamped ratio (the drift monitor); the clamped
    # weights only enter the loss, and clipfrac reports their saturation.
    assert metrics["tis"] == pytest.approx(_masked_sample_mean(tis_raw, masks), abs=1e-6)
    assert metrics["tis_clipfrac"] == pytest.approx(
        _masked_sample_mean([(w != r).float() for w, r in zip(tis_weights, tis_raw)], masks), abs=1e-6
    )
    assert metrics["tis_abs"] == pytest.approx(_masked_sample_mean([(r - 1).abs() for r in tis_raw], masks), abs=1e-6)
    assert metrics["mismatch_kl"] == pytest.approx(
        _masked_sample_mean([-(o - r) for o, r in zip(old_logps, rollout)], masks), abs=1e-6
    )
    assert metrics["mismatch_k3_kl"] == pytest.approx(
        _masked_sample_mean([r - (o - roll) - 1 for r, o, roll in zip(tis_raw, old_logps, rollout)], masks), abs=1e-6
    )
    assert metrics["ois"] == pytest.approx(
        _masked_sample_mean([(n - o).exp() for n, o in zip(new_logps, old_logps)], masks), abs=1e-6
    )


def test_grpo_microbatch_loss_tis_identity_when_sides_match(monkeypatch):
    # train == rollout makes every TIS weight exactly 1: the TIS pass must
    # not change the loss beyond a multiply-by-one (a mask or split bug
    # shifts it).
    _patch_policy_loss_eager(monkeypatch)
    logits, model = _dense_model_logits()
    same = [torch.tensor([-0.5, -0.7]), torch.tensor([-0.4])]
    data = _grpo_rollout_data(rollout_log_probs=same)
    loss_tis, metrics_tis = grpo_microbatch_loss(
        model, _grpo_args(use_tis=True, tis_clip=2.0), data, [0, 1], torch.device("cpu")
    )
    loss_plain, metrics_plain = grpo_microbatch_loss(model, _grpo_args(), data, [0, 1], torch.device("cpu"))
    torch.testing.assert_close(loss_tis.detach(), loss_plain.detach())
    assert metrics_tis["pg_loss"] == pytest.approx(metrics_plain["pg_loss"])
    assert metrics_tis["sampled_nll"] == pytest.approx(metrics_plain["sampled_nll"])
    assert metrics_tis["tis"] == pytest.approx(1.0)
    assert metrics_tis["tis_clipfrac"] == pytest.approx(0.0)


def test_grpo_microbatch_loss_tis_requires_rollout_log_probs(monkeypatch):
    # TIS compares the two sides; without the engine-side log-probs the
    # configuration must fail loudly instead of silently reweighting by a
    # detached copy of the fresh forward.
    _patch_policy_loss_eager(monkeypatch)
    _logits, model = _dense_model_logits()
    data = _grpo_rollout_data()
    with pytest.raises(ValueError, match="rollout_log_probs"):
        grpo_microbatch_loss(model, _grpo_args(use_tis=True), data, [0, 1], torch.device("cpu"))


def _rejection_all_tis(*, args, pg_loss, train_log_probs, rollout_log_probs, loss_masks, **kwargs):
    """Rejection-sampling stand-in that also rewrites its inputs in place.

    The in-place writes mirror the Megatron custom-TIS callback contract: the
    caller must hand the callback isolated copies so they stay local to the
    callback instead of leaking into the diagnostics or the caller's tensors.
    """
    train_log_probs[0].sub_(8.0)
    rollout_log_probs[0].add_(8.0)
    loss_masks[0].fill_(0.0)
    zeroed = [torch.zeros_like(m) for m in loss_masks]
    return pg_loss, zeroed, {"custom_tis": torch.ones_like(pg_loss)}


def test_grpo_microbatch_loss_tis_custom_path_rejection_masks_drive_loss(monkeypatch):
    # --custom-tis-function-path loads a real module attribute (the 256-NPU
    # runbook points it at the backend's own vanilla handle). The custom
    # function may return modified masks (rejection sampling) and rewrite its
    # inputs in place: those masks must drive the loss reduction while its
    # metrics, the ois diagnostic, and the caller's rollout_data stay on the
    # pre-correction values.
    _patch_policy_loss_eager(monkeypatch)
    logits, model = _dense_model_logits()
    data = _grpo_rollout_data(rollout_log_probs=[torch.tensor([-0.9, -1.1]), torch.tensor([-1.9])])
    args = _grpo_args(
        use_tis=True, custom_tis_function_path="tests.cpu.backends.fsdp_turbo.test_tis._rejection_all_tis"
    )
    loss, metrics = grpo_microbatch_loss(model, args, data, [0, 1], torch.device("cpu"))
    assert float(loss.detach()) == pytest.approx(0.0)
    assert metrics["custom_tis"] == pytest.approx(1.0)
    assert metrics["ratio_clipped_frac"] == pytest.approx(0.0)
    new_logps = _dense_new_logp(logits, data)
    assert metrics["ois"] == pytest.approx(
        _masked_sample_mean([(n - o).exp() for n, o in zip(new_logps, data["log_probs"])], data["loss_masks"]),
        abs=1e-6,
    )
    # The callback rewrites its inputs in place; the caller's tensors must
    # keep the pre-correction values.
    torch.testing.assert_close(data["log_probs"][0], torch.tensor([-0.5, -0.7]))
    torch.testing.assert_close(data["rollout_log_probs"][0], torch.tensor([-0.9, -1.1]))
    torch.testing.assert_close(data["loss_masks"][0], torch.tensor([1.0, 1.0]))


def _rejection_first_sample_tis(*, args, pg_loss, train_log_probs, rollout_log_probs, loss_masks, **kwargs):
    """Rejection-sampling stand-in: drop one token of sample 0, keep sample
    1."""
    zeroed = [torch.zeros_like(m) for m in loss_masks]
    zeroed[0] = loss_masks[0].clone()
    zeroed[0][1] = 0.0
    zeroed[1] = loss_masks[1].clone()
    return pg_loss, zeroed, {}


def test_grpo_microbatch_loss_tis_per_token_regime_follows_modified_masks(monkeypatch):
    # Under --calculate-per-token-loss the per-sample means are weighted by
    # the loss-effective (TIS-modified) token counts, so the rejected token of
    # sample 0 drops out of both the numerator and the token count; sample 1
    # is untouched.
    _patch_policy_loss_eager(monkeypatch)
    logits, model = _dense_model_logits()
    data = _grpo_rollout_data(rollout_log_probs=[torch.tensor([-0.9, -1.1]), torch.tensor([-1.9])])
    args = _grpo_args(
        use_tis=True,
        calculate_per_token_loss=True,
        custom_tis_function_path="tests.cpu.backends.fsdp_turbo.test_tis._rejection_first_sample_tis",
    )
    loss, _metrics = grpo_microbatch_loss(model, args, data, [0, 1], torch.device("cpu"), step_token_count=3.0)

    new_logps = _dense_new_logp(logits, data)
    pg0, _ = _ppo_clip_per_token(new_logps[0], data["log_probs"][0], data["advantages"][0], 0.2, 0.2)
    pg1, _ = _ppo_clip_per_token(new_logps[1], data["log_probs"][1], data["advantages"][1], 0.2, 0.2)
    # The custom TIS function returns the per-token loss unchanged (it only
    # modifies masks), so the expected numerator is the surviving token's
    # clipped loss of each sample, normalized by the step token count.
    expected = (pg0[0] + (pg1 * data["loss_masks"][1]).sum()) / 3.0
    torch.testing.assert_close(loss.detach(), expected)


def _rl_args(**overrides):
    args = dict(
        loss_type="policy_loss",
        task_type="causal_lm",
        colocate=True,
        fully_async=False,
        hybrid=False,
        sft_predict_interval=None,
        kl_coef=0.0,
        use_kl_loss=False,
        advantage_estimator="grpo",
        rollout_external=False,
        sglang_pp_size=1,
        sglang_dp_size=1,
        sglang_attn_dp_size=1,
        rollout_batch_size=8,
        n_samples_per_prompt=8,
        global_batch_size=64,
        normalize_advantages=False,
        use_tis=False,
        use_opd=False,
        use_opsm=False,
        custom_pg_loss_reducer_function_path=None,
        entropy_coef=0.0,
        rollout_temperature=1.0,
        turbo_config="configs/turbo_config/qwen3_8_flash_next_rl.yaml",
        use_routing_replay=False,
        use_rollout_routing_replay=False,
        save_interval=100,
        max_actor_ckpt_to_keep=2,
    )
    args.update(overrides)
    return SimpleNamespace(**args)


def test_validate_fsdp_turbo_args_accepts_use_tis():
    validate_fsdp_turbo_args(_rl_args(use_tis=True))
