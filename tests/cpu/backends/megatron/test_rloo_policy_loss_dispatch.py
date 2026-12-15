# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Smoke coverage for RLOO dispatch through Megatron's policy loss."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest


torch = pytest.importorskip("torch")


def _load_loss_module():
    """Import the production loss module without requiring Megatron in CPU
    CI."""
    try:
        import megatron.core  # noqa: F401
    except ModuleNotFoundError:
        megatron = ModuleType("megatron")
        core = ModuleType("megatron.core")
        mpu = ModuleType("megatron.core.mpu")
        core.mpu = mpu
        sys.modules.update(
            {
                "megatron": megatron,
                "megatron.core": core,
                "megatron.core.mpu": mpu,
            }
        )
        try:
            return importlib.import_module("relax.backends.megatron.loss")
        finally:
            sys.modules.pop("megatron.core.mpu", None)
            sys.modules.pop("megatron.core", None)
            sys.modules.pop("megatron", None)
    return importlib.import_module("relax.backends.megatron.loss")


loss_module = _load_loss_module()


def _reject_in_place(*, pg_loss, loss_masks, **kwargs):
    """A custom callback may edit inputs as well as return replacement
    masks."""
    pg_loss.zero_()
    loss_masks[0].zero_()
    return pg_loss, [torch.zeros_like(mask) for mask in loss_masks], {"rejected": torch.ones_like(pg_loss)}


@pytest.mark.parametrize(
    ("use_tis", "get_mismatch_metrics", "callback"),
    [
        (True, False, None),
        (False, True, None),
        (True, True, "relax.backends.megatron.loss.vanilla_tis_function"),
        (False, True, f"{__name__}._reject_in_place"),
    ],
)
def test_streamed_grpo_inline_old_logprobs_match_frozen_pretrain_forward_with_tis(
    monkeypatch, use_tis, get_mismatch_metrics, callback
):
    """One update per partition retains the objective for mixed-version
    behavior tokens; observations remain masked and TIS stays detached."""
    pretrain = torch.tensor([-1.2, -2.0, -1.8, -3.0, -2.4, -2.2], dtype=torch.float64)
    behavior = pretrain + torch.tensor([0.2, -1.3, 0.4, -0.8, 1.2, -0.3], dtype=torch.float64)
    advantages = torch.tensor([1.0, 1.0, 1.0, -0.5, -0.5, -0.5], dtype=torch.float64)
    masks = [torch.tensor([1.0, 0.0]), torch.tensor([1.0, 1.0, 0.0, 1.0])]
    flat_mask = torch.cat(masks)
    monkeypatch.setattr(loss_module, "resolve_opd_gather_topk_token_ids", lambda *_a, **_kw: None)
    monkeypatch.setattr(loss_module, "compute_policy_opd_loss", lambda **_kw: (None, {}))
    results = []
    for inline in (False, True):
        current = pretrain.clone().requires_grad_()
        monkeypatch.setattr(
            loss_module,
            "get_log_probs_and_entropy",
            lambda *_a, **_kw: (
                None,
                {"log_probs": list(current.split([2, 4])), "entropy": [torch.zeros_like(current)]},
            ),
        )
        args = SimpleNamespace(
            advantage_estimator="grpo",
            task_type="causal_lm",
            true_on_policy_mode=inline,
            use_rollout_logprobs=False,
            use_opsm=False,
            get_mismatch_metrics=get_mismatch_metrics,
            use_tis=use_tis,
            tis_clip=2.0,
            tis_clip_low=0.5,
            custom_tis_function_path=callback,
            custom_pg_loss_reducer_function_path=None,
            calculate_per_token_loss=True,
            qkv_format="thd",
            entropy_coef=0.0,
            use_kl_loss=False,
            eps_clip=0.2,
            eps_clip_high=0.28,
            mtp_only_training=False,
        )
        batch = {
            "advantages": advantages,
            "rollout_log_probs": list(behavior.split([2, 4])),
            "response_lengths": [2, 4],
            "total_lengths": [3, 5],
            "unconcat_tokens": [torch.arange(3), torch.arange(5)],
            "loss_masks": masks,
            "dynamic_cp_size": 1,
            "dynamic_cp_rank": 0,
        }
        if not inline:
            batch["log_probs"] = list(pretrain.split([2, 4]))
        loss, metrics = loss_module.policy_loss_function(
            args, batch, torch.empty(1, 1, 1), lambda values: (values * flat_mask).sum()
        )
        loss.backward()
        results.append((loss.detach(), current.grad, metrics))
    expected_gradient = -advantages * flat_mask
    if use_tis:
        expected_gradient = expected_gradient * (pretrain - behavior).exp().clamp(0.5, 2.0)
    for loss, gradient, metrics in results:
        if callback and not use_tis:
            assert metrics["rejected"] == flat_mask.sum()
            assert torch.equal(torch.cat(masks), flat_mask)
        else:
            torch.testing.assert_close(metrics["mismatch_kl"], ((behavior - pretrain) * flat_mask).sum())
        torch.testing.assert_close(loss, expected_gradient.sum(), rtol=0, atol=0)
        torch.testing.assert_close(gradient, expected_gradient, rtol=0, atol=0)
        assert metrics["ppo_kl"] == 0
    for key in results[0][2]:
        torch.testing.assert_close(results[0][2][key], results[1][2][key], rtol=0, atol=0)


def test_policy_loss_function_dispatches_rloo_objective(monkeypatch):

    log_probs = torch.tensor([-0.7, -0.4, -0.2, -0.1], dtype=torch.float64, requires_grad=True)
    entropy = torch.zeros_like(log_probs)
    advantages = torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=torch.float64)

    monkeypatch.setattr(
        loss_module,
        "get_log_probs_and_entropy",
        lambda *_args, **_kwargs: (None, {"log_probs": [log_probs], "entropy": [entropy]}),
    )
    monkeypatch.setattr(loss_module, "resolve_opd_gather_topk_token_ids", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        loss_module,
        "compute_policy_opd_loss",
        lambda **_kwargs: (None, {}),
    )

    args = SimpleNamespace(
        task_type="causal_lm",
        advantage_estimator="rloo",
        true_on_policy_mode=False,
        use_rollout_logprobs=False,
        use_opsm=False,
        get_mismatch_metrics=False,
        use_tis=False,
        custom_pg_loss_reducer_function_path=None,
        entropy_coef=0.0,
        use_kl_loss=False,
        mtp_only_training=False,
    )
    batch = {
        "advantages": advantages,
        "log_probs": [torch.zeros_like(log_probs)],
        "response_lengths": [log_probs.numel()],
        "total_lengths": [log_probs.numel() + 1],
        "unconcat_tokens": [torch.arange(log_probs.numel() + 1)],
        "loss_masks": [torch.ones_like(log_probs)],
    }

    loss, metrics = loss_module.policy_loss_function(
        args,
        batch,
        logits=torch.empty(1, 1, 1),
        sum_of_sample_mean=lambda values: values.sum(),
    )

    expected = -(advantages * log_probs).sum()
    assert torch.allclose(loss, expected)
    assert torch.allclose(metrics["pg_loss"], expected.detach())
    assert metrics["pg_clipfrac"].item() == 0.0

    loss.backward()
    assert torch.allclose(log_probs.grad, -advantages)


@pytest.mark.parametrize(
    ("response_lengths", "masks"),
    [
        (
            [2, 4],
            [
                torch.tensor([1.0, 1.0], dtype=torch.float64),
                torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=torch.float64),
            ],
        ),
        (
            [2, 4],
            [
                torch.tensor([1.0, 0.0], dtype=torch.float64),
                torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float64),
            ],
        ),
        (
            [2, 0],
            [
                torch.tensor([1.0, 1.0], dtype=torch.float64),
                torch.empty(0, dtype=torch.float64),
            ],
        ),
        (
            [2, 4],
            [torch.zeros(2, dtype=torch.float64), torch.zeros(4, dtype=torch.float64)],
        ),
    ],
    ids=[
        "unequal-nonempty-responses",
        "unequal-with-fully-masked-response",
        "unequal-with-empty-response",
        "fully-masked-batch",
    ],
)
def test_rloo_unequal_lengths_use_global_token_scalar_and_gradient_oracle(monkeypatch, response_lengths, masks):
    """Exercise the production reducer and returned Megatron token
    normalizer."""
    num_tokens = sum(response_lengths)
    log_probs = torch.tensor(
        [-0.2, -0.4, -0.1, -0.3, -0.5, -0.7][:num_tokens],
        dtype=torch.float64,
        requires_grad=True,
    )
    advantages = torch.tensor(
        [2.0] * response_lengths[0] + [-1.0] * response_lengths[1],
        dtype=torch.float64,
    )

    monkeypatch.setattr(
        loss_module,
        "get_log_probs_and_entropy",
        lambda *_args, **_kwargs: (
            None,
            {"log_probs": [log_probs], "entropy": [torch.zeros_like(log_probs)]},
        ),
    )
    monkeypatch.setattr(loss_module, "resolve_opd_gather_topk_token_ids", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loss_module, "compute_policy_opd_loss", lambda **_kwargs: (None, {}))

    args = SimpleNamespace(
        loss_type="policy_loss",
        task_type="causal_lm",
        advantage_estimator="rloo",
        calculate_per_token_loss=True,
        qkv_format="thd",
        recompute_loss_function=False,
        allgather_cp=False,
        global_batch_size=2,
        true_on_policy_mode=False,
        use_rollout_logprobs=False,
        use_opsm=False,
        get_mismatch_metrics=False,
        use_tis=False,
        custom_pg_loss_reducer_function_path=None,
        entropy_coef=0.0,
        use_kl_loss=False,
        mtp_only_training=False,
    )
    batch = {
        "advantages": advantages,
        "log_probs": [torch.zeros_like(log_probs)],
        "response_lengths": response_lengths,
        "total_lengths": [length + 1 for length in response_lengths],
        "unconcat_tokens": [torch.arange(length + 1) for length in response_lengths],
        "loss_masks": masks,
        "dynamic_cp_size": 1,
        "dynamic_cp_rank": 0,
    }

    token_sum_loss, normalizer, logging = loss_module.loss_function(
        args,
        batch,
        num_microbatches=1,
        logits=torch.empty(1, 1, 1, dtype=torch.float64),
    )

    flat_mask = torch.cat(masks)
    expected_token_sum = -(advantages * log_probs * flat_mask).sum()
    expected_num_tokens = flat_mask.sum()

    assert torch.allclose(token_sum_loss, expected_token_sum)
    assert normalizer.dtype == torch.int
    assert torch.allclose(normalizer.to(expected_num_tokens.dtype), expected_num_tokens)

    if expected_num_tokens == 0:
        assert token_sum_loss.item() == 0.0
        assert normalizer.item() == 0.0
        assert torch.count_nonzero(logging["values"]).item() == 0
        token_sum_loss.backward()
        assert torch.equal(log_probs.grad, torch.zeros_like(log_probs))
        return

    expected_final_loss = expected_token_sum / expected_num_tokens
    final_loss = token_sum_loss / normalizer
    assert torch.allclose(final_loss, expected_final_loss)

    first_length = response_lengths[0]
    per_sample_token_mean = (
        -(
            (advantages[:first_length] * log_probs[:first_length] * masks[0]).sum()
            / torch.clamp_min(masks[0].sum(), 1)
            + (advantages[first_length:] * log_probs[first_length:] * masks[1]).sum()
            / torch.clamp_min(masks[1].sum(), 1)
        )
        / 2
    )
    assert not torch.allclose(final_loss, per_sample_token_mean)

    final_loss.backward()
    expected_gradient = -(advantages * flat_mask) / expected_num_tokens
    assert torch.allclose(log_probs.grad, expected_gradient)


def test_get_responses_cp1_returns_matching_empty_chunks_for_empty_response():
    args = SimpleNamespace(
        qkv_format="thd",
        true_on_policy_mode=False,
        allgather_cp=False,
        rollout_temperature=1.0,
        loss_type="policy_loss",
        task_type="causal_lm",
        advantage_estimator=None,
        mtp_only_training=False,
    )
    logits = torch.randn(1, 3, 11, dtype=torch.float32)
    tokens = torch.tensor([3, 5, 7])

    chunks = list(
        loss_module.get_responses(
            logits,
            args=args,
            unconcat_tokens=[tokens],
            total_lengths=[3],
            response_lengths=[0],
            dynamic_cp_size=1,
            dynamic_cp_rank=0,
        )
    )

    assert len(chunks) == 1
    logits_chunk, tokens_chunk = chunks[0]
    assert logits_chunk.shape == (0, 11)
    assert tokens_chunk.shape == (0,)


def test_zero_token_metrics_reject_nonzero_numerator():
    with pytest.raises(RuntimeError, match="nonzero numerator.*pg_loss"):
        loss_module.normalize_reduced_loss_metrics(["loss", "pg_loss"], [0.0, 0.0, 1.0])


@pytest.mark.parametrize("is_dummy", [False, True])
@pytest.mark.parametrize("calculate_per_token_loss", [False, True])
def test_loss_function_exports_effective_tokens_independent_of_metric_denominator(
    monkeypatch, is_dummy, calculate_per_token_loss
):
    monkeypatch.setattr(loss_module.mpu, "get_data_parallel_world_size", lambda **kwargs: 1, raising=False)
    args = SimpleNamespace(
        task_type="causal_lm",
        true_on_policy_mode=False,
        advantage_estimator=None,
        mtp_only_training=True,
        calculate_per_token_loss=calculate_per_token_loss,
        qkv_format="thd",
        recompute_loss_function=False,
        allgather_cp=False,
        global_batch_size=1,
    )
    batch = {
        "total_lengths": [4],
        "response_lengths": [3],
        "loss_masks": [torch.tensor([1.0, 0.0, 1.0])],
        "dynamic_cp_size": 1,
        "dynamic_cp_rank": 0,
        "__is_dummy__": is_dummy,
    }

    _, _, logging = loss_module.loss_function(args, batch, 1, torch.ones(1, requires_grad=True))

    assert logging["num_tokens"].item() == (0 if is_dummy else 2)
    assert logging["values"][0].item() == (2 if calculate_per_token_loss and not is_dummy else 0)


@pytest.mark.parametrize("kl_loss_type", ["low_var_kl", "k3"])
@pytest.mark.parametrize(("coefficient", "values"), [(0.0, [-100.0, -1.0]), (0.1, [-0.5, -1.0])])
def test_kl_coefficient_preserves_policy_gradient(monkeypatch, kl_loss_type, coefficient, values):
    log_probs = torch.tensor(values, requires_grad=True)
    monkeypatch.setattr(
        loss_module,
        "get_log_probs_and_entropy",
        lambda *_args, **_kwargs: (None, {"log_probs": [log_probs], "entropy": [torch.zeros_like(log_probs)]}),
    )
    monkeypatch.setattr(loss_module, "resolve_opd_gather_topk_token_ids", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loss_module, "compute_policy_opd_loss", lambda **_kwargs: (None, {}))
    args = SimpleNamespace(
        task_type="causal_lm",
        advantage_estimator="rloo",
        true_on_policy_mode=False,
        use_rollout_logprobs=False,
        use_opsm=False,
        get_mismatch_metrics=False,
        use_tis=False,
        custom_pg_loss_reducer_function_path=None,
        entropy_coef=0.0,
        use_kl_loss=True,
        kl_loss_coef=coefficient,
        kl_loss_type=kl_loss_type,
        use_unbiased_kl=False,
        mtp_only_training=False,
    )
    batch = {
        "advantages": torch.ones_like(log_probs),
        "log_probs": [log_probs.detach()],
        "ref_log_probs": [torch.zeros_like(log_probs)],
        "response_lengths": [2],
        "total_lengths": [3],
        "unconcat_tokens": [torch.arange(3)],
        "loss_masks": [torch.ones_like(log_probs)],
    }
    value, metrics = loss_module.policy_loss_function(args, batch, torch.empty(1, 1, 1), lambda values: values.sum())
    assert value.isfinite()
    assert "kl_loss" in metrics
    value.backward()
    expected = -torch.ones_like(log_probs)
    if coefficient:
        expected = expected + coefficient * (1 - (-log_probs.detach()).exp())
    torch.testing.assert_close(log_probs.grad, expected)
