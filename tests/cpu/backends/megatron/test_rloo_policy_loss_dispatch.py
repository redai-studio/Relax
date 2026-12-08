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


def test_streamed_grpo_inline_old_logprobs_match_frozen_pretrain_forward_with_tis(monkeypatch):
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
            get_mismatch_metrics=False,
            use_tis=True,
            tis_clip=2.0,
            tis_clip_low=0.5,
            custom_tis_function_path=None,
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
    expected_weights = (pretrain - behavior).exp().clamp(0.5, 2.0)
    expected_gradient = -advantages * expected_weights * flat_mask
    for loss, gradient, metrics in results:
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


def test_capture_records_opsm_whole_sequence_zeroing_as_final_loss_masks(monkeypatch, tmp_path):
    """OPSM multiplies the whole rejected sequence's mask by zero; the captured
    final_loss_masks payload must show that, while the input masks stay
    intact."""
    from relax.utils.replay.capture import (
        CaptureConfig,
        begin_step,
        current_step,
        disable,
        enable,
        end_step,
    )
    from relax.utils.replay.schema import ActorStepId, Identity, RecomputeConfig

    response_lengths = [2, 4]
    masks = [torch.tensor([1.0, 1.0]), torch.tensor([1.0, 1.0, 1.0, 1.0])]
    log_probs = torch.tensor([-0.5, -0.5, -0.5, -0.5, -0.5, -0.5], dtype=torch.float64, requires_grad=True)
    # Sample 1: positive advantage, untouched. Sample 2: negative advantage with
    # a large positive old-vs-current drift (mean seq_kl = 3 > opsm_delta), so
    # compute_opsm_mask rejects the whole sequence.
    advantages = torch.tensor([1.0, 1.0, -1.0, -1.0, -1.0, -1.0], dtype=torch.float64)
    old_log_probs = torch.tensor([-1.5, -1.5, 2.5, 2.5, 2.5, 2.5], dtype=torch.float64)

    monkeypatch.setattr(
        loss_module.mpu, "get_dynamic_data_context_parallel_groups", lambda group_size: None, raising=False
    )
    monkeypatch.setattr(loss_module.mpu, "get_context_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(
        loss_module,
        "all_gather_with_cp",
        lambda tensor, *args, **kwargs: tensor,
    )
    monkeypatch.setattr(
        loss_module,
        "get_log_probs_and_entropy",
        lambda *_args, **_kwargs: (
            None,
            {"log_probs": list(log_probs.split(response_lengths)), "entropy": [torch.zeros_like(log_probs)]},
        ),
    )
    monkeypatch.setattr(loss_module, "resolve_opd_gather_topk_token_ids", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loss_module, "compute_policy_opd_loss", lambda **_kwargs: (None, {}))

    args = SimpleNamespace(
        advantage_estimator="grpo",
        task_type="causal_lm",
        true_on_policy_mode=False,
        use_rollout_logprobs=False,
        use_opsm=True,
        opsm_delta=1e-4,
        get_mismatch_metrics=False,
        use_tis=False,
        custom_tis_function_path=None,
        custom_pg_loss_reducer_function_path=None,
        calculate_per_token_loss=True,
        qkv_format="thd",
        entropy_coef=0.0,
        use_kl_loss=False,
        eps_clip=0.2,
        eps_clip_high=0.28,
    )
    batch = {
        "advantages": list(advantages.split(response_lengths)),
        "log_probs": list(old_log_probs.split(response_lengths)),
        "response_lengths": response_lengths,
        "total_lengths": [3, 5],
        "unconcat_tokens": [torch.arange(3), torch.arange(5)],
        "loss_masks": masks,
        "dynamic_cp_size": 1,
        "dynamic_cp_rank": 0,
    }

    identity = Identity(
        actor_step_id=ActorStepId(rollout_id=120, step_id=0), rank={"dp": 0, "tp": 0, "pp": 0, "cp": 1}
    )
    config = RecomputeConfig(advantage_estimator="grpo")
    enable(CaptureConfig(enabled=True, output_dir=str(tmp_path)))
    begin_step((120, 0), identity=identity, config=config, bundle_id="b-opsm")
    try:
        loss, _metrics = loss_module.policy_loss_function(
            args, batch, torch.empty(1, 1, 1), lambda values: values.sum()
        )
        loss.backward()
    finally:
        step = current_step()
        end_step()
        disable()

    assert step is not None
    assert "final_loss_masks" in step.tensors
    # Input masks unchanged (all ones); OPSM zeroed the rejected sample's whole
    # response and kept the accepted sample's tokens.
    torch.testing.assert_close(
        step.tensors["final_loss_masks"], torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0]), rtol=0, atol=0
    )
    torch.testing.assert_close(step.loss_masks_tensor, torch.ones(6), rtol=0, atol=0)
    # The rejected sequence contributes no gradient even though its input mask
    # is all ones.
    torch.testing.assert_close(log_probs.grad[2:], torch.zeros(4, dtype=torch.float64), rtol=0, atol=0)
    torch.testing.assert_close(step.tensors["advantages"], advantages, rtol=0, atol=0)


def test_custom_tis_mask_rewrite_keeps_the_final_mask_unknown(monkeypatch, tmp_path):
    """A custom tis function owns its own mask contract, so no final evidence.

    A rejection-sampling tis_func rewrote the masks the reducer consumes — but
    the audit's final mask may only be derived for combinations whose
    membership semantics this module proves: the vanilla tis path keeps every
    token, while a custom tis function may drop them (ICEPOP zeroes out-of-band
    weights yet returns the input mask). A custom tis path therefore derives
    nothing: the bundle writes no final_loss_masks payload and the ordinary
    loss math still applies the rewritten masks.
    """

    from relax.utils.replay.capture import (
        CaptureConfig,
        begin_step,
        disable,
        enable,
        end_step,
    )
    from relax.utils.replay.schema import ActorStepId, Identity, RecomputeConfig

    response_lengths = [2, 4]
    masks = [torch.tensor([1.0, 1.0]), torch.tensor([1.0, 1.0, 1.0, 1.0])]
    log_probs = torch.tensor([-0.5, -0.5, -0.5, -0.5, -0.5, -0.5], dtype=torch.float64, requires_grad=True)
    advantages = torch.tensor([1.0, 1.0, -1.0, -1.0, -1.0, -1.0], dtype=torch.float64)

    def rejection_sampling_tis(args, *, pg_loss, loss_masks, response_lengths, **_kwargs):
        """Zero the second sample's tokens the way a RS tis_func would."""
        rewritten = [mask.clone() if index == 0 else torch.zeros_like(mask) for index, mask in enumerate(loss_masks)]
        return pg_loss, rewritten, {}

    monkeypatch.setattr(loss_module, "resolve_opd_gather_topk_token_ids", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loss_module, "compute_policy_opd_loss", lambda **_kwargs: (None, {}))
    monkeypatch.setattr(loss_module, "load_function", lambda _path: rejection_sampling_tis)
    monkeypatch.setattr(
        loss_module,
        "get_log_probs_and_entropy",
        lambda *_args, **_kwargs: (
            None,
            {"log_probs": list(log_probs.split(response_lengths)), "entropy": [torch.zeros_like(log_probs)]},
        ),
    )
    monkeypatch.setattr(loss_module.mpu, "get_tensor_model_parallel_group", lambda: None, raising=False)
    monkeypatch.setattr(loss_module.mpu, "get_context_parallel_world_size", lambda: 1, raising=False)

    args = SimpleNamespace(
        advantage_estimator="grpo",
        task_type="causal_lm",
        true_on_policy_mode=False,
        use_rollout_logprobs=False,
        use_opsm=False,
        get_mismatch_metrics=False,
        use_tis=True,
        tis_clip=2.0,
        tis_clip_low=0.5,
        custom_tis_function_path="tests.fixtures.rejection_tis",
        custom_pg_loss_reducer_function_path=None,
        calculate_per_token_loss=True,
        qkv_format="thd",
        entropy_coef=0.0,
        use_kl_loss=False,
        eps_clip=0.2,
        eps_clip_high=0.28,
        rollout_temperature=1.0,
        log_probs_chunk_size=-1,
        opd_log_prob_top_k=0,
        opd_token_selection="student_sampled",
        allgather_cp=False,
    )
    batch = {
        "advantages": advantages,
        "log_probs": list(log_probs.detach().split(response_lengths)),
        "rollout_log_probs": list(log_probs.detach().split(response_lengths)),
        "response_lengths": response_lengths,
        "total_lengths": [3, 5],
        "unconcat_tokens": [torch.arange(3), torch.arange(5)],
        "loss_masks": masks,
        "dynamic_cp_size": 1,
        "dynamic_cp_rank": 0,
    }

    identity = Identity(
        actor_step_id=ActorStepId(rollout_id=120, step_id=0), rank={"dp": 0, "tp": 0, "pp": 0, "cp": 1}
    )
    config = RecomputeConfig(advantage_estimator="grpo")
    enable(CaptureConfig(enabled=True, output_dir=str(tmp_path)))
    begin_step((120, 0), identity=identity, config=config, bundle_id="b-tis")
    try:
        loss, _metrics = loss_module.policy_loss_function(
            args, batch, torch.empty(1, 1, 1), lambda values: values.sum()
        )
        loss.backward()
    finally:
        end_step()
        disable()

    # Verified against the written bundle, not the in-memory accumulator: no
    # final_loss_masks payload may exist in either the tensors or the manifest.
    from relax.utils.replay.bundle import BundleReader

    loaded = BundleReader(tmp_path / "b-tis").load()
    assert "final_loss_masks" not in loaded.tensors
    assert "final_loss_masks" not in loaded.manifest.payloads
    # The index must carry exactly this fixture's two samples with their full
    # input masks — an empty sample list or an emptied mask would also satisfy
    # an all() check and hide a writer that dropped the masks entirely.
    assert [sample.loss_mask for sample in loaded.index.samples] == [[1, 1], [1, 1, 1, 1]]
    # The custom tis rewrite still drives the training objective: the rejected
    # sample's gradient is zero.
    torch.testing.assert_close(log_probs.grad[2:], torch.zeros(4, dtype=torch.float64), rtol=0, atol=0)


def test_final_loss_masks_reach_the_consumption_record(monkeypatch):
    """The staleness audit's consumption record receives the final mask.

    ``policy_loss_function`` must hand the same mask it captured for replay to
    ``train_hooks.record_final_loss_masks`` — that call is the only link
    between the loss side and the train stream the audit reads — and it must
    stay silent where the final pg-loss mask is not provable.
    """

    response_lengths = [2, 4]
    masks = [torch.tensor([1.0, 1.0]), torch.tensor([1.0, 1.0, 1.0, 1.0])]
    log_probs = torch.tensor([-0.5, -0.5, -0.5, -0.5, -0.5, -0.5], dtype=torch.float64, requires_grad=True)
    advantages = torch.tensor([1.0, 1.0, -1.0, -1.0, -1.0, -1.0], dtype=torch.float64)
    old_log_probs = torch.tensor([-1.5, -1.5, 2.5, 2.5, 2.5, 2.5], dtype=torch.float64)

    monkeypatch.setattr(
        loss_module.mpu, "get_dynamic_data_context_parallel_groups", lambda group_size: None, raising=False
    )
    monkeypatch.setattr(loss_module.mpu, "get_context_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(loss_module, "all_gather_with_cp", lambda tensor, *args, **kwargs: tensor)
    monkeypatch.setattr(
        loss_module,
        "get_log_probs_and_entropy",
        lambda *_args, **_kwargs: (
            None,
            {"log_probs": list(log_probs.split(response_lengths)), "entropy": [torch.zeros_like(log_probs)]},
        ),
    )
    monkeypatch.setattr(loss_module, "resolve_opd_gather_topk_token_ids", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loss_module, "compute_policy_opd_loss", lambda **_kwargs: (None, {}))

    def _args(**overrides):
        base = SimpleNamespace(
            advantage_estimator="grpo",
            task_type="causal_lm",
            true_on_policy_mode=False,
            use_rollout_logprobs=False,
            use_opsm=True,
            opsm_delta=1e-4,
            get_mismatch_metrics=False,
            use_tis=False,
            custom_tis_function_path=None,
            custom_pg_loss_reducer_function_path=None,
            calculate_per_token_loss=True,
            qkv_format="thd",
            entropy_coef=0.0,
            use_kl_loss=False,
            eps_clip=0.2,
            eps_clip_high=0.28,
        )
        for key, value in overrides.items():
            setattr(base, key, value)
        return base

    batch = {
        "advantages": list(advantages.split(response_lengths)),
        "log_probs": list(old_log_probs.split(response_lengths)),
        "response_lengths": response_lengths,
        "total_lengths": [3, 5],
        "unconcat_tokens": [torch.arange(3), torch.arange(5)],
        "loss_masks": masks,
        "dynamic_cp_size": 1,
        "dynamic_cp_rank": 0,
    }

    recorded = []

    def _spy(final_loss_masks, response_lengths_arg, micro_batch_index=None):
        recorded.append(([mask.clone() for mask in final_loss_masks], list(response_lengths_arg), micro_batch_index))

    # The record hook only fires when a consumer exists: an active agentic-obs
    # update declares itself here so the test exercises the dispatch, not the
    # gate (the gate-off case is the CP/dummy/off tests below and the
    # train_hooks suite).
    monkeypatch.setattr(
        "relax.utils.agentic_obs.train_hooks.final_mask_observation_active", lambda: True, raising=False
    )
    monkeypatch.setattr("relax.utils.agentic_obs.train_hooks.record_final_loss_masks", _spy, raising=False)
    loss, _metrics = loss_module.policy_loss_function(
        args=_args(), batch=batch, logits=torch.empty(1, 1, 1), sum_of_sample_mean=lambda values: values.sum()
    )
    # The OPSM-zeroed second sample reaches the consumption record's hook with
    # the same mask the replay payload carries.
    assert len(recorded) == 1
    final_masks, lengths, mb_index = recorded[0]
    torch.testing.assert_close(torch.cat(final_masks), torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0]), rtol=0, atol=0)
    assert lengths == response_lengths
    assert mb_index is None  # the fixture batch carries no micro_batch_index

    # A dummy micro-batch holds no input snapshot to pair with: the hook must
    # not fire for it.
    recorded.clear()
    loss, _metrics = loss_module.policy_loss_function(
        args=_args(),
        batch={**batch, "__is_dummy__": True},
        logits=torch.empty(1, 1, 1),
        sum_of_sample_mean=lambda values: values.sum(),
    )
    assert recorded == []

    # GSPO derives one sequence ratio from the pre-gate masks, so an OPSM gate
    # that drops a token couples the excluded log-prob into the retained
    # gradient (with a per-token OPD advantage the rejected token still shapes
    # the update through the shared ratio): the membership set cannot be
    # encoded as a response mask, so the hook must stay silent even though
    # every other gate condition passes.
    recorded.clear()
    loss, _metrics = loss_module.policy_loss_function(
        args=_args(advantage_estimator="gspo"),
        batch=batch,
        logits=torch.empty(1, 1, 1),
        sum_of_sample_mean=lambda values: values.sum(),
    )
    assert recorded == []

    # A top-level custom loss may nest a built-in policy loss behind its own
    # token-filtering reducer with both custom-path fields empty, so its
    # membership contract is unknown too.
    recorded.clear()
    loss, _metrics = loss_module.policy_loss_function(
        args=_args(loss_type="custom_loss"),
        batch=batch,
        logits=torch.empty(1, 1, 1),
        sum_of_sample_mean=lambda values: values.sum(),
    )
    assert recorded == []

    # The vanilla tis weight is clamp(exp(ratio), low, high): with the default
    # lower bound 0 a large train/rollout gap underflows exp to exactly 0 in
    # FP32, so a masked-in token can carry a zero PG coefficient while the
    # returned mask still says 1 — the TIS combination stays unknown there.
    tis_batch = {
        **batch,
        "rollout_log_probs": list(
            torch.full((sum(response_lengths),), -1.0, dtype=torch.float64).split(response_lengths)
        ),
    }
    recorded.clear()
    loss, _metrics = loss_module.policy_loss_function(
        args=_args(use_tis=True, tis_clip=2.0, tis_clip_low=0.0, use_opsm=False),
        batch=tis_batch,
        logits=torch.empty(1, 1, 1),
        sum_of_sample_mean=lambda values: values.sum(),
    )
    assert recorded == []

    # A positive lower bound is the owner-provided support guarantee: every
    # weight is clamped to at least that bound, so masked-in tokens provably
    # carry a nonzero coefficient and the mask stays derivable.
    recorded.clear()
    loss, _metrics = loss_module.policy_loss_function(
        args=_args(use_tis=True, tis_clip=2.0, tis_clip_low=0.5, use_opsm=False),
        batch=tis_batch,
        logits=torch.empty(1, 1, 1),
        sum_of_sample_mean=lambda values: values.sum(),
    )
    assert len(recorded) == 1


def _cp2_batch(advantages, old_local):
    """A CP=2 micro-batch: full-response lengths and masks, CP-local advantages
    and log-probs for a 4-token response split across two ranks."""

    return {
        "advantages": [advantages],
        "log_probs": [old_local],
        "response_lengths": [4],
        "total_lengths": [6],
        "unconcat_tokens": [torch.arange(6)],
        "loss_masks": [torch.tensor([1.0, 1.0, 1.0, 1.0])],
        "dynamic_cp_size": 2,
        "dynamic_cp_rank": 0,
    }


def _opsm_args():
    return SimpleNamespace(
        advantage_estimator="grpo",
        task_type="causal_lm",
        true_on_policy_mode=False,
        use_rollout_logprobs=False,
        use_opsm=True,
        opsm_delta=1e-4,
        get_mismatch_metrics=False,
        use_tis=False,
        custom_tis_function_path=None,
        custom_pg_loss_reducer_function_path=None,
        calculate_per_token_loss=True,
        qkv_format="thd",
        entropy_coef=0.0,
        use_kl_loss=False,
        eps_clip=0.2,
        eps_clip_high=0.28,
    )


def _cp2_fixtures(monkeypatch):
    """Wire the OPSM path for CP=2 with distinct gather results.

    The rank holds two local tokens of a 4-token response. The gathered
    sequence KL is 0.1 (old 0.1 above new per token), above ``opsm_delta`` and
    with a negative advantage, so OPSM masks the whole local shard; the local
    ratio ``exp(-0.1)`` stays inside the PPO clip band, where the gradient
    would be nonzero without OPSM — the zero-gradient assertion below is
    therefore attributable to the OPSM rejection, not to clipping. The two
    gathers must differ, or ``compute_opsm_mask`` would see ``seq_kl = 0`` and
    keep an all-one mask. The coordinate contract under test: local length 2,
    full length 4, and the local mask must never be split by full lengths.
    """

    local_log_probs = torch.tensor([-0.5, -0.5], dtype=torch.float64, requires_grad=True)
    advantages = torch.tensor([-1.0, -1.0], dtype=torch.float64)
    old_local = torch.tensor([-0.4, -0.4], dtype=torch.float64)
    full_new = torch.tensor([-0.5, -0.5, -0.5, -0.5], dtype=torch.float64)
    full_old = torch.tensor([-0.4, -0.4, -0.4, -0.4], dtype=torch.float64)

    monkeypatch.setattr(
        loss_module.mpu, "get_dynamic_data_context_parallel_groups", lambda group_size: None, raising=False
    )
    monkeypatch.setattr(loss_module.mpu, "get_context_parallel_world_size", lambda: 2, raising=False)

    def _gather(tensor, *args, **kwargs):
        # New log-probs gather to full_new; old log-probs gather to full_old so
        # the gathered sequence KL is the real 0.1, not 0.
        return full_old if tensor is old_local else full_new

    monkeypatch.setattr(loss_module, "all_gather_with_cp", _gather)
    monkeypatch.setattr(
        loss_module,
        "get_log_probs_and_entropy",
        lambda *_args, **_kwargs: (
            None,
            {"log_probs": [local_log_probs], "entropy": [torch.zeros_like(local_log_probs)]},
        ),
    )
    monkeypatch.setattr(loss_module, "resolve_opd_gather_topk_token_ids", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(loss_module, "compute_policy_opd_loss", lambda **_kwargs: (None, {}))
    return local_log_probs, advantages, old_local


def test_cp2_without_capture_survives_opsm_loss_and_backward(monkeypatch):
    """OPSM + CP=2 with every capture off must train as before.

    The audit-mask derivation sits behind its consumer gate, so a plain OPSM+CP
    step — replay capture off, agentic-obs update off — neither derives the
    unprovable mask nor touches the record hook: the loss and backward run
    exactly as the pre-audit baseline did. The fixture puts the local ratio
    inside the PPO clip band, so the zero gradient here is the OPSM rejection
    at work (without OPSM the same inputs backprop nonzero), not clipping.
    """

    from relax.utils.agentic_obs import train_hooks

    local_log_probs, advantages, old_local = _cp2_fixtures(monkeypatch)
    recorded = []
    monkeypatch.setattr(
        train_hooks, "record_final_loss_masks", lambda *call_args, **_kw: recorded.append(call_args), raising=False
    )
    loss, _metrics = loss_module.policy_loss_function(
        _opsm_args(), _cp2_batch(advantages, old_local), torch.empty(1, 1, 1), lambda values: values.sum()
    )
    loss.backward()
    # No final-mask consumer, no derivation, no record: the local pg-loss math
    # (which multiplies the CP-local opsm_mask) is untouched.
    assert recorded == []
    torch.testing.assert_close(local_log_probs.grad, torch.zeros(2, dtype=torch.float64), rtol=0, atol=0)


def test_cp2_with_active_observation_records_no_final_mask(monkeypatch):
    """CP=2 cannot prove the final mask in response coordinates.

    Even with an agentic-obs update waiting for the mask, a zig-zag shard holds
    only this rank's half of each response: deriving a mask here would mean
    pairing CP-local OPSM slices against full-response lengths, which is
    exactly the crash. The hook stays silent and the train record reports the
    tokens as unknown.
    """

    from relax.utils.agentic_obs import train_hooks

    _local_log_probs, advantages, old_local = _cp2_fixtures(monkeypatch)
    recorded = []
    monkeypatch.setattr(
        train_hooks, "record_final_loss_masks", lambda *call_args, **_kw: recorded.append(call_args), raising=False
    )
    monkeypatch.setattr(train_hooks, "final_mask_observation_active", lambda: True, raising=False)
    loss, _metrics = loss_module.policy_loss_function(
        _opsm_args(), _cp2_batch(advantages, old_local), torch.empty(1, 1, 1), lambda values: values.sum()
    )
    loss.backward()
    assert recorded == []


def test_cp2_with_capture_writes_no_final_loss_mask_payload(monkeypatch, tmp_path):
    """The replay payload carries no final_loss_masks under CP > 1.

    A CP-local final mask cannot be reordered into response coordinates offline
    either, so the bundle omits the tensor entirely instead of writing a shard
    the reader would misread as full-response. Verified against the on-disk
    bundle: no final_loss_masks payload, the input masks retained, and pg_loss
    still in the expected stage output.
    """

    from relax.utils.replay.bundle import BundleReader
    from relax.utils.replay.capture import (
        CaptureConfig,
        begin_step,
        disable,
        enable,
        end_step,
    )
    from relax.utils.replay.schema import ActorStepId, Identity, RecomputeConfig, StageId

    local_log_probs, advantages, old_local = _cp2_fixtures(monkeypatch)
    identity = Identity(
        actor_step_id=ActorStepId(rollout_id=130, step_id=0), rank={"dp": 0, "tp": 0, "pp": 0, "cp": 2}
    )
    config = RecomputeConfig(advantage_estimator="grpo")
    enable(CaptureConfig(enabled=True, output_dir=str(tmp_path)))
    begin_step((130, 0), identity=identity, config=config, bundle_id="b-cp2")
    try:
        loss, _metrics = loss_module.policy_loss_function(
            _opsm_args(), _cp2_batch(advantages, old_local), torch.empty(1, 1, 1), lambda values: values.sum()
        )
        loss.backward()
    finally:
        end_step()
        disable()

    loaded = BundleReader(tmp_path / "b-cp2").load()
    assert "final_loss_masks" not in loaded.tensors
    assert "final_loss_masks" not in loaded.manifest.payloads
    # The rest of the loss.policy stage is captured normally: the input mask
    # travels in the index samples and pg_loss stays in the expected stage
    # output.
    assert all(sample.loss_mask == [1, 1, 1, 1] for sample in loaded.index.samples)
    assert "pg_loss" in loaded.expected[StageId.LOSS_POLICY.value]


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
