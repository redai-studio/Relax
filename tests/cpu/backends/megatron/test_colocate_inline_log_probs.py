# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Safety gates and zero-KL inputs for single-update colocate GRPO."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from relax.utils.env import Envs
from relax.utils.training.inline_log_probs import (
    can_reuse_colocate_log_probs,
    colocate_custom_loss_inline_log_probs_blockers,
)


@pytest.fixture
def actor():
    args = SimpleNamespace(
        num_steps_per_rollout=None,
        data_pad_size_multiplier=128,
        colocate=True,
        true_on_policy_mode=True,
        fully_async=False,
        hybrid=False,
        advantage_estimator="grpo",
        loss_type="policy_loss",
        compute_advantages_and_returns=True,
        rollout_batch_size=32,
        n_samples_per_prompt=8,
        global_batch_size=256,
        num_iters_per_train_update=1,
        max_staleness=0,
        update_weights_interval=1,
        partial_rollout=False,
        use_dynamic_global_batch_size=False,
        context_parallel_size=1,
        pipeline_model_parallel_size=1,
        dynamic_context_parallel=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        moe_input_jitter_eps=None,
        bf16=True,
        fp16=False,
        fp8=None,
        fp4=None,
        fp8_param_gather=False,
        moe_router_enable_expert_bias=False,
        moe_aux_loss_coeff=0.0,
        moe_router_load_balancing_type=["none"],
        moe_router_force_load_balancing=False,
        moe_router_force_biased=None,
        moe_expert_capacity_factor=None,
        kl_coef=0.0,
        use_kl_loss=False,
        use_opd=False,
        use_critic=False,
        keep_old_actor=False,
        use_rollout_logprobs=False,
        use_routing_replay=True,
        use_rollout_routing_replay=True,
        use_rollout_indexer_replay=False,
        enable_mtp_training=False,
        use_opsm=False,
        use_tis=True,
        calculate_per_token_loss=True,
        entropy_coef=0.0,
        recompute_loss_function=False,
        custom_tis_function_path=None,
        custom_pg_loss_reducer_function_path=None,
        custom_loss_function_path=None,
        custom_model_provider_path=None,
        custom_megatron_before_log_prob_hook_path=None,
        custom_megatron_before_train_step_hook_path=None,
        opd_fkl_entropy_gate=False,
    )
    return SimpleNamespace(
        args=args, weights_backuper=SimpleNamespace(backup_tags=["actor"]), rollout_data_postprocess=None
    )


@pytest.fixture
def inline_guard():
    return lambda actor, batches: can_reuse_colocate_log_probs(
        actor.args,
        batches,
        backup_tags=actor.weights_backuper.backup_tags,
        rollout_data_postprocess=actor.rollout_data_postprocess,
    )


def test_grpo_without_tis_reuses_only_fixed_expert_bias(actor, inline_guard):
    actor.args.use_tis = False
    actor.args.moe_router_enable_expert_bias = True
    actor.args.moe_router_bias_update_rate = 0.0
    assert inline_guard(actor, [2])
    actor.args.moe_router_bias_update_rate = 0.001
    assert not inline_guard(actor, [2])


def test_single_fresh_grpo_update_is_eligible(actor, inline_guard):
    assert inline_guard(actor, [22])


@pytest.mark.parametrize(
    "name,value",
    [
        ("colocate", False),
        ("true_on_policy_mode", False),
        ("num_iters_per_train_update", 2),
        ("max_staleness", 1),
        ("update_weights_interval", 2),
        ("global_batch_size", 128),
        ("partial_rollout", True),
        ("use_dynamic_global_batch_size", True),
        ("context_parallel_size", 2),
        ("dynamic_context_parallel", True),
        ("hidden_dropout", 0.1),
        ("attention_dropout", 0.1),
        ("moe_input_jitter_eps", 0.01),
        ("fp8", "hybrid"),
        ("fp4", "nvfp4"),
        ("fp8_param_gather", True),
        ("moe_router_force_load_balancing", True),
        ("moe_router_force_biased", 0.1),
        ("moe_expert_capacity_factor", 1.0),
        ("custom_model_provider_path", "custom.stateful_model"),
        ("moe_router_enable_expert_bias", True),
        ("moe_router_load_balancing_type", ["aux_loss"]),
        ("kl_coef", 0.01),
        ("use_kl_loss", True),
        ("use_opd", True),
        ("use_critic", True),
        ("keep_old_actor", True),
        ("use_rollout_logprobs", True),
        ("use_rollout_routing_replay", False),
        ("enable_mtp_training", True),
        ("use_opsm", True),
        ("custom_tis_function_path", "custom.function"),
        ("custom_megatron_before_train_step_hook_path", "custom.mutate_weights"),
    ],
)
def test_unsafe_algorithm_or_state_is_rejected(actor, inline_guard, name, value):
    setattr(actor.args, name, value)
    assert not inline_guard(actor, [22])


def test_actual_multiple_updates_are_rejected(actor, inline_guard):
    assert not inline_guard(actor, [11, 11])


def test_extra_model_and_data_mutation_are_rejected(actor, inline_guard):
    actor.weights_backuper.backup_tags.append("ref")
    assert not inline_guard(actor, [22])
    actor.weights_backuper.backup_tags = ["actor"]
    actor.rollout_data_postprocess = lambda args: None
    assert not inline_guard(actor, [22])


def test_existing_modes_do_not_enter_colocate_optimization(actor, inline_guard):
    assert not inline_guard(actor, [11, 11])
    actor.args.true_on_policy_mode = False
    assert not inline_guard(actor, [11, 11])
    actor.args.true_on_policy_mode = True
    actor.args.colocate = False
    actor.args.fully_async = True
    assert not inline_guard(actor, [11, 11])


def test_zero_kl_uses_sampling_shape_without_sampling_values(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("megatron.core", reason="Loss tests require Megatron Core", exc_type=ImportError)
    calls = []

    def compute_impl(args, **kwargs):
        calls.append(kwargs["kl"])
        return kwargs["kl"], kwargs["kl"]

    from relax.backends.megatron import loss

    monkeypatch.setattr(loss.mpu, "is_pipeline_last_stage", lambda: True)
    monkeypatch.setattr(loss, "maybe_padded_total_lengths", lambda *args, **kwargs: None)
    monkeypatch.setattr(loss, "compute_advantages_and_returns_impl", compute_impl)
    compute = loss.compute_advantages_and_returns
    args = SimpleNamespace(
        advantage_estimator="grpo",
        kl_coef=0,
        num_steps_per_rollout=None,
        use_rollout_logprobs=False,
        qkv_format="thd",
        use_opd=False,
        normalize_advantages=False,
        opd_fkl_entropy_gate=False,
    )
    for value in (-0.1, -100):
        data = {
            "rollout_log_probs": [torch.full((3,), value, dtype=torch.float16), torch.full((2,), value)],
            "rewards": [1.0, -1.0],
            "response_lengths": [3, 2],
            "total_lengths": [5, 7],
            "loss_masks": [torch.ones(3), torch.ones(2)],
        }
        compute(args, data, inline_log_probs=True)
        assert "log_probs" not in data
        assert [tuple(x.shape) for x in data["advantages"]] == [(3,), (2,)]
        assert all(x.dtype == torch.float32 and torch.count_nonzero(x) == 0 for x in data["advantages"])
    assert all(torch.equal(a, b) for a, b in zip(*calls, strict=True))
    # When ref_log_probs is supplied (e.g. opt-in custom-loss inline GRPO with KL loss),
    # zero-KL shapes are taken from ref_log_probs without requiring rollout_log_probs or
    # exposing reference values.
    ref_calls = []
    monkeypatch.setattr(
        loss,
        "compute_advantages_and_returns_impl",
        lambda args, **kw: (ref_calls.append(kw["kl"]), (kw["kl"], kw["kl"]))[1],
    )
    for value in (-0.25, -50.0):
        ref_data = {
            "ref_log_probs": [torch.full((4,), value, dtype=torch.bfloat16)],
            "rewards": [1.0],
            "response_lengths": [4],
            "total_lengths": [6],
            "loss_masks": [torch.ones(4)],
        }
        compute(args, ref_data, inline_log_probs=True)
        assert "log_probs" not in ref_data
        assert [tuple(x.shape) for x in ref_data["advantages"]] == [(4,)]
        assert ref_data["advantages"][0].dtype == torch.float32
        assert torch.count_nonzero(ref_data["advantages"][0]) == 0
    assert torch.equal(ref_calls[0][0], ref_calls[1][0])
    with pytest.raises(ValueError, match="requires ref or rollout log-probs"):
        compute(args, {"response_lengths": [3], "total_lengths": [5]}, inline_log_probs=True)


@pytest.mark.parametrize("batch", [256, 512])
def test_auto_selection_uses_actual_batch_and_does_not_mutate_arguments(actor, inline_guard, batch):
    actor.args.global_batch_size = batch
    actor.args.rollout_batch_size = batch // 8
    before = vars(actor.args).copy()
    assert inline_guard(actor, [33])
    assert vars(actor.args) == before


def _custom_loss_actor():
    args = SimpleNamespace(
        colocate=True,
        true_on_policy_mode=False,
        fully_async=False,
        hybrid=False,
        use_routing_replay=False,
        use_rollout_indexer_replay=False,
        keep_old_actor=False,
        use_critic=False,
        use_opd=False,
        use_rollout_logprobs=False,
        partial_rollout=False,
        dynamic_context_parallel=False,
        use_dynamic_global_batch_size=False,
        get_mismatch_metrics=False,
        custom_megatron_before_log_prob_hook_path=None,
        custom_megatron_before_train_step_hook_path=None,
        advantage_estimator="grpo",
        loss_type="custom_loss",
        compute_advantages_and_returns=True,
        kl_coef=0.0,
        use_kl_loss=True,
        max_staleness=0,
        update_weights_interval=1,
        num_iters_per_train_update=1,
        num_steps_per_rollout=None,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        moe_router_enable_expert_bias=True,
        moe_router_bias_update_rate=0,
        moe_router_load_balancing_type="none",
        context_parallel_size=4,
        pipeline_model_parallel_size=4,
        rollout_batch_size=64,
        n_samples_per_prompt=4,
        global_batch_size=256,
    )
    return SimpleNamespace(
        args=args, weights_backuper=SimpleNamespace(backup_tags=["actor", "ref"]), rollout_data_postprocess=None
    )


def test_custom_loss_opt_in_allows_pp_cp_and_ref_backup(monkeypatch):
    actor = _custom_loss_actor()
    assert not can_reuse_colocate_log_probs(
        actor.args, [28], backup_tags=actor.weights_backuper.backup_tags, rollout_data_postprocess=None
    )
    assert (
        colocate_custom_loss_inline_log_probs_blockers(
            actor.args, [28], backup_tags=actor.weights_backuper.backup_tags, rollout_data_postprocess=None
        )
        == []
    )
    monkeypatch.delenv("RELAX_INLINE_OLD_LOG_PROBS", raising=False)
    assert Envs.RELAX_INLINE_OLD_LOG_PROBS is False
    monkeypatch.setenv("RELAX_INLINE_OLD_LOG_PROBS", "1")
    assert Envs.RELAX_INLINE_OLD_LOG_PROBS is True


@pytest.mark.parametrize(
    ("name", "value", "expected"),
    [
        ("colocate", False, "colocate"),
        ("fully_async", True, "not_fully_async"),
        ("use_routing_replay", True, "not_routing_replay"),
        ("use_rollout_logprobs", True, "not_use_rollout_logprobs"),
        ("use_rollout_entropy", True, "not_use_rollout_entropy"),
        ("custom_megatron_before_train_step_hook_path", "pkg.mutate", "no_before_train_step_hook"),
        ("loss_type", "policy_loss", "custom_loss"),
        ("kl_coef", 0.01, "kl_coef_0"),
        ("num_iters_per_train_update", 2, "iters_per_update_1"),
        ("hidden_dropout", 0.1, "hidden_dropout_0"),
        ("moe_input_jitter_eps", 0.01, "no_moe_input_jitter"),
        ("moe_router_force_load_balancing", True, "no_forced_load_balancing"),
        ("moe_router_force_biased", 0.1, "no_forced_biased_routing"),
        ("moe_expert_capacity_factor", 1.0, "no_expert_capacity"),
        ("fp8", "hybrid", "no_fp8"),
        ("fp4", "nvfp4", "no_fp4"),
        ("fp8_param_gather", True, "no_fp8_param_gather"),
        ("moe_router_bias_update_rate", 1e-3, "bias_rate_0"),
        ("moe_router_load_balancing_type", "aux_loss", "lb_none"),
        ("global_batch_size", 128, "full_rollout_gbs"),
    ],
)
def test_custom_loss_opt_in_rejects_unsafe_configs(name, value, expected):
    actor = _custom_loss_actor()
    setattr(actor.args, name, value)
    blockers = colocate_custom_loss_inline_log_probs_blockers(
        actor.args, [28], backup_tags=actor.weights_backuper.backup_tags, rollout_data_postprocess=None
    )
    assert blockers == [expected]


def test_custom_loss_opt_in_rejects_multi_step_extra_backups_and_postprocess():
    actor = _custom_loss_actor()
    actor.args.lora_rank = 16
    actor.args.lora_dropout = 0.1
    assert colocate_custom_loss_inline_log_probs_blockers(
        actor.args, [28], backup_tags=["actor", "ref"], rollout_data_postprocess=None
    ) == ["no_lora_dropout"]
    actor.args.lora_dropout = 0.0
    assert (
        colocate_custom_loss_inline_log_probs_blockers(
            actor.args, [28], backup_tags=["actor", "ref"], rollout_data_postprocess=None
        )
        == []
    )
    actor.args.lora_rank = 0
    actor.args.lora_dropout = 0.1
    assert (
        colocate_custom_loss_inline_log_probs_blockers(
            actor.args, [28], backup_tags=["actor", "ref"], rollout_data_postprocess=None
        )
        == []
    )
    actor = _custom_loss_actor()
    assert colocate_custom_loss_inline_log_probs_blockers(
        actor.args, [14, 14], backup_tags=["actor", "ref"], rollout_data_postprocess=None
    ) == ["one_step"]
    for extra in ("teacher", "old_actor"):
        assert colocate_custom_loss_inline_log_probs_blockers(
            actor.args, [28], backup_tags=["actor", extra], rollout_data_postprocess=None
        ) == ["only_actor_or_ref_backups"]
    assert colocate_custom_loss_inline_log_probs_blockers(
        actor.args, [28], backup_tags=["actor"], rollout_data_postprocess=lambda args: None
    ) == ["no_postprocess"]


@pytest.mark.parametrize(
    ("flag", "overrides", "inline"),
    [
        (None, {}, False),
        ("0", {}, False),
        ("1", {}, True),
        ("1", {"moe_input_jitter_eps": 0.01}, False),
        ("1", {"fp8": "hybrid"}, False),
        ("1", {"fp4": "nvfp4"}, False),
        # A malformed flag raises on access. Offline SFT must not read it.
        ("invalid", {"loss_type": "sft", "compute_advantages_and_returns": False}, None),
    ],
)
def test_train_actor_inline_old_log_probs(monkeypatch, flag, overrides, inline):
    pytest.importorskip("megatron.core", reason="Actor tests require Megatron Core", exc_type=ImportError)
    from relax.backends.megatron import actor as actor_module

    if flag is None:
        monkeypatch.delenv("RELAX_INLINE_OLD_LOG_PROBS", raising=False)
    else:
        monkeypatch.setenv("RELAX_INLINE_OLD_LOG_PROBS", flag)
    actor = _custom_loss_actor()
    vars(actor.args).update(use_dynamic_batch_size=False, use_rollout_routing_replay=False, **overrides)
    if actor.args.loss_type == "sft":
        del actor.weights_backuper
    actor.model = []
    actor._resident_sft_overlap_enabled = lambda: False
    actor._is_standard_dpo = lambda: False
    actor._active_model_tag = "actor"
    actor._switch_model = Mock()
    actor.compute_log_prob = Mock(return_value={})
    monkeypatch.setattr(actor_module, "get_data_iterator", Mock(return_value=([object()], [28])))
    monkeypatch.setattr(actor_module, "timer", lambda *_: nullcontext())
    monkeypatch.setattr(actor_module, "inverse_timer", lambda *_: nullcontext())
    monkeypatch.setattr(actor_module, "capture_hooks", Mock())

    class ReachedRolloutLog(Exception):
        pass

    advantages = Mock()
    monkeypatch.setattr(actor_module, "compute_advantages_and_returns", advantages)
    monkeypatch.setattr(actor_module, "log_rollout_data", Mock(side_effect=ReachedRolloutLog))
    with pytest.raises(ReachedRolloutLog):
        actor_module.MegatronTrainRayActor.train_actor(actor, 1, {})

    if inline is None:
        actor.compute_log_prob.assert_not_called()
        advantages.assert_not_called()
        return
    prefixes = [call.kwargs["store_prefix"] for call in actor.compute_log_prob.call_args_list]
    assert prefixes == (["ref_"] if inline else ["ref_", ""])
    assert advantages.call_args.kwargs["inline_log_probs"] is inline
