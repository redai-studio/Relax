# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Zero-token no-signal step handling for the shared Megatron trainer."""

from datetime import timedelta
from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("megatron.core")


def _zero_token_process_group_worker(rank: int, world_size: int, init_method: str, tp: int, pp: int) -> None:
    import torch.distributed as dist
    from megatron.core import parallel_state

    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        from relax.backends.megatron.model import _is_global_zero_token_step

        parallel_state.initialize_model_parallel(tensor_model_parallel_size=tp, pipeline_model_parallel_size=pp)
        # Gloo collectives need CPU tensors for the decision signal.
        torch.cuda.current_device = lambda: "cpu"
        is_last_stage = parallel_state.is_pipeline_last_stage(ignore_virtual=True)
        is_first_dp_rank = parallel_state.get_data_parallel_rank(with_context_parallel=True) == 0

        def losses(num_tokens: int) -> list[dict[str, object]]:
            return [{"num_tokens": torch.tensor(num_tokens, dtype=torch.int)}] if is_last_stage else []

        assert _is_global_zero_token_step(losses(0)) is True
        # Only one DP replica sees tokens: every rank of every pipeline must still train.
        assert _is_global_zero_token_step(losses(3 if is_first_dp_rank else 0)) is False
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.parametrize(("tp", "pp"), [(2, 2), (1, 2)], ids=["tp2-pp2", "dp2-pp2"])
def test_is_global_zero_token_step_real_process_groups_agree(tmp_path, tp, pp):
    """Real Gloo groups: with PP combined with TP/DP, pipeline-local stage
    indices differ from global ranks, so the broadcast source must be the
    pipeline group's global last rank."""
    import torch.multiprocessing as mp

    world_size = 4
    init_method = f"file://{tmp_path / 'gloo-init'}"
    mp.spawn(
        _zero_token_process_group_worker,
        args=(world_size, init_method, tp, pp),
        nprocs=world_size,
        join=True,
    )


@pytest.fixture()
def model_module(monkeypatch):
    from relax.backends.megatron import model as model_module

    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    return model_module


def _two_microbatch_losses(zero: bool) -> list[dict[str, object]]:
    """Two microbatches with explicit CP-local effective token counts."""
    return (
        [
            {"values": torch.tensor([0.0, 1.0, 2.0]), "num_tokens": torch.tensor(0.0)},
            {"values": torch.tensor([0.0, 3.0]), "num_tokens": torch.tensor(0.0)},
        ]
        if zero
        else [
            {"values": torch.tensor([4.0, 1.0, 2.0]), "num_tokens": torch.tensor(4.0)},
            {"values": torch.tensor([6.0, 3.0]), "num_tokens": torch.tensor(6.0)},
        ]
    )


def _patch_mpu(
    monkeypatch,
    model_module,
    *,
    pp_size: int,
    is_last_stage: bool,
    all_reduce_impl,
    broadcast_impl,
    pipeline_last_rank: int = 0,
):
    mpu = model_module.mpu
    dist = model_module.torch.distributed
    monkeypatch.setattr(mpu, "is_pipeline_last_stage", lambda ignore_virtual=False: is_last_stage)
    monkeypatch.setattr(mpu, "get_data_parallel_group", lambda with_context_parallel=False: object())
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_world_size", lambda: pp_size)
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_group", lambda: object())
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_last_rank", lambda: pipeline_last_rank)
    monkeypatch.setattr(dist, "all_reduce", all_reduce_impl)
    monkeypatch.setattr(dist, "broadcast", broadcast_impl)


def test_is_global_zero_token_step_true_pp1_no_broadcast(model_module, monkeypatch):
    """PP=1: every rank is the last stage, so the all-reduced count is already
    consistent locally and no pipeline broadcast is required."""
    calls = {"all_reduce": 0, "broadcast": 0}

    def all_reduce(tensor, group=None):
        calls["all_reduce"] += 1
        # Zero token count: leave the tensor as-is.

    def broadcast(tensor, src=0, group=None):
        calls["broadcast"] += 1

    _patch_mpu(
        monkeypatch,
        model_module,
        pp_size=1,
        is_last_stage=True,
        all_reduce_impl=all_reduce,
        broadcast_impl=broadcast,
    )
    assert model_module._is_global_zero_token_step(_two_microbatch_losses(zero=True)) is True
    assert calls == {"all_reduce": 1, "broadcast": 0}


def test_is_global_zero_token_step_false_pp1_no_broadcast(model_module, monkeypatch):
    """PP=1 with a nonzero token count: the local all-reduced count is
    nonzero."""
    calls = {"all_reduce": 0, "broadcast": 0}

    def all_reduce(tensor, group=None):
        calls["all_reduce"] += 1
        tensor.fill_(10)  # nonzero global token count

    def broadcast(tensor, src=0, group=None):
        calls["broadcast"] += 1

    _patch_mpu(
        monkeypatch,
        model_module,
        pp_size=1,
        is_last_stage=True,
        all_reduce_impl=all_reduce,
        broadcast_impl=broadcast,
    )
    assert model_module._is_global_zero_token_step(_two_microbatch_losses(zero=False)) is False
    assert calls == {"all_reduce": 1, "broadcast": 0}


def _make_args() -> SimpleNamespace:
    return SimpleNamespace(
        custom_megatron_before_train_step_hook_path=None,
        ci_test=False,
        enable_mtp_training=False,
        check_for_nan_in_loss_and_grad=True,
        global_batch_size=32,
        dynamic_context_parallel=False,
        use_dynamic_batch_size=False,
        fully_async=False,
        seq_length=512,
        micro_batch_size=1,
        decoder_seq_length=512,
        attention_backend="flash",
        task_type="causal_lm",
        loss_type="policy_loss",
        advantage_estimator=None,
        recompute_loss_function=False,
        use_rollout_indexer_replay=False,
        mtp_only_training=False,
    )


@pytest.mark.parametrize(
    ("zero_tokens", "calculate_per_token_loss", "reward_model", "is_last_stage"),
    [
        pytest.param(False, False, False, True, id="sample-mean"),
        pytest.param(True, False, False, True, id="sample-mean-zero-tokens"),
        pytest.param(False, True, False, True, id="token-mean"),
        pytest.param(True, True, False, True, id="token-mean-zero-tokens"),
        pytest.param(False, False, True, True, id="reward-model-pair-mean"),
        pytest.param(True, False, True, True, id="reward-model-pair-mean-zero-tokens"),
        pytest.param(True, False, False, False, id="non-last-stage-zero-tokens"),
    ],
)
def test_train_one_step_preserves_logical_batch_and_capture(
    model_module, monkeypatch, zero_tokens, calculate_per_token_loss, reward_model, is_last_stage
):
    from relax.utils.agentic_obs import train_hooks

    args = _make_args()
    args.calculate_per_token_loss = calculate_per_token_loss
    if reward_model:
        args.loss_type = "rm"
    calls = {"optimizer": 0, "scheduler": [], "capture_begin": 0, "capture_end": 0, "critic_update_successful": []}
    token_count = 0.0 if zero_tokens else 4.0
    numerator = 0.0 if zero_tokens else 12.0
    keys = ["loss"]
    metric_values = [numerator]
    if reward_model:
        keys += [
            "rm/score_chosen_mean",
            "rm/score_rejected_mean",
            "rm/_score_chosen_second_moment",
            "rm/_score_rejected_second_moment",
        ]
        # RM metrics are pair sums; logical GBS=2, distinct from the token count=4.
        pair_count = 0.0 if zero_tokens else 2.0
        metric_values += [pair_count * value for value in (3.0, 1.5, 10.0, 2.5)]
    losses = [
        {
            "keys": keys,
            "values": torch.tensor([token_count if calculate_per_token_loss else 0.0, *metric_values]),
            "num_tokens": torch.tensor(token_count),
        }
    ]
    optimizer = SimpleNamespace(
        step=lambda: calls.__setitem__("optimizer", calls["optimizer"] + 1) or (True, 1.0, 0),
        zero_grad=lambda: None,
        param_groups=[],
        mtp_only_training=False,
    )
    scheduler = SimpleNamespace(step=lambda increment: calls["scheduler"].append(increment))
    optimizer_observations = []
    monkeypatch.setattr(train_hooks, "record_optimizer_result", optimizer_observations.append)
    monkeypatch.setattr(model_module, "get_args", lambda: args)
    monkeypatch.setattr(
        model_module, "get_forward_backward_func", lambda: lambda **_kwargs: losses if is_last_stage else []
    )
    monkeypatch.setattr(
        model_module,
        "maybe_verify_critic_value_head_movement",
        lambda model, optimizer, update_successful: calls["critic_update_successful"].append(update_successful),
    )
    monkeypatch.setattr(model_module.mpu, "get_virtual_pipeline_model_parallel_world_size", lambda: None)

    def broadcast(tensor, src, group=None):
        if is_last_stage:
            pytest.fail("PP=1 must not broadcast")
        # Supply the last pipeline stage's decision to the real skip helper.
        tensor.fill_(int(zero_tokens))

    _patch_mpu(
        monkeypatch,
        model_module,
        pp_size=1 if is_last_stage else 2,
        is_last_stage=is_last_stage,
        all_reduce_impl=lambda tensor, group=None, op=None: None,
        broadcast_impl=broadcast,
    )
    monkeypatch.setattr(model_module.torch.distributed, "get_world_size", lambda _group: 1)
    monkeypatch.setattr(
        model_module.capture_hooks,
        "begin_step_for",
        lambda *a: calls.__setitem__("capture_begin", calls["capture_begin"] + 1),
    )
    monkeypatch.setattr(
        model_module.capture_hooks,
        "end_step_for",
        lambda: calls.__setitem__("capture_end", calls["capture_end"] + 1),
    )

    metrics, grad_norm = model_module.train_one_step(
        args=args,
        rollout_id=0,
        step_id=3,
        data_iterator=[[]],
        model=[SimpleNamespace(zero_grad_buffer=lambda: None)],
        optimizer=optimizer,
        opt_param_scheduler=scheduler,
        num_microbatches=1,
        step_global_batch_size=2,
    )

    assert calls["optimizer"] == (0 if zero_tokens else 1)
    assert calls["scheduler"] == ([] if zero_tokens else [2])
    assert calls["capture_begin"] == calls["capture_end"] == 1
    # A skipped zero-token step is not a successful update for critic movement checks.
    assert calls["critic_update_successful"] == [not zero_tokens]
    assert optimizer_observations == [not zero_tokens]
    expected_metrics = {
        "loss": 0.0 if zero_tokens else (3.0 if calculate_per_token_loss else 6.0),
        "num_microbatches_mean": 0.0,
        "pack_tokens_mean": 0.0,
        "pack_tokens_max": 0.0,
    }
    if reward_model:
        expected_metrics.update(
            {
                "rm/score_chosen_mean": 0.0 if zero_tokens else 3.0,
                "rm/score_rejected_mean": 0.0 if zero_tokens else 1.5,
                "rm/score_chosen_std": 0.0 if zero_tokens else 1.0,
                "rm/score_rejected_std": 0.0 if zero_tokens else 0.5,
            }
        )
    assert metrics == (expected_metrics if is_last_stage else {})
    assert grad_norm == (0.0 if zero_tokens else 1.0)


@pytest.mark.parametrize("per_token", [False, True], ids=["sample-mean", "token-mean"])
def test_mtp_only_step_skips_empty_draft_targets_without_changing_normalization(model_module, monkeypatch, per_token):
    from relax.backends.megatron.loss import loss_function
    from relax.utils.sft_utils import align_sample_mask

    args = _make_args()
    args.loss_type = "sft"
    args.mtp_only_training = args.enable_mtp_training = True
    args.calculate_per_token_loss = per_token
    args.allgather_cp = False
    args.qkv_format = "thd"
    monkeypatch.setattr(model_module.mpu, "get_data_parallel_world_size", lambda **kwargs: 1)
    _patch_mpu(
        monkeypatch,
        model_module,
        pp_size=1,
        is_last_stage=True,
        all_reduce_impl=lambda tensor, group=None: None,
        broadcast_impl=None,
    )

    def microbatch(targets, prompt=0, dummy=False, *, cp_size=1, cp_rank=0, local_tokens=None, draft_tokens=None):
        # Each row is a separate document. Positions are zero-based.
        masks = [
            align_sample_mask(torch.arange(prompt, 4).eq(target).int(), 4, 4 - prompt, False) for target in targets
        ]
        batch = {
            "total_lengths": [4] * len(masks),
            "response_lengths": [4 - prompt] * len(masks),
            "loss_masks": masks,
            "dynamic_cp_size": cp_size,
            "dynamic_cp_rank": cp_rank,
            "__is_dummy__": dummy,
        }
        if draft_tokens is not None:
            batch["mtp_loss_stats"] = {"num_tokens": torch.tensor(draft_tokens)}
        _, normalizer, metrics = loss_function(args, batch, 1, torch.ones(1, requires_grad=True))
        if local_tokens is None:
            local_tokens = 0 if dummy else len(masks)
        assert normalizer == (local_tokens if per_token else 1)
        assert metrics["values"][0] == (local_tokens if per_token else 0)
        return metrics

    def skipped(*microbatches):
        _, _, tokens = model_module._reduce_loss_metrics(list(microbatches), args)
        return model_module._is_global_zero_token_step(tokens)

    # The second token is a valid main target, but has no two-token predictor.
    assert skipped(microbatch([1, 1]), microbatch([2], dummy=True))
    assert skipped(microbatch([1], prompt=1))
    assert not skipped(microbatch([1, 2]))
    assert not skipped(microbatch([2]), microbatch([1]))
    assert not skipped(microbatch([2], prompt=2))

    # For length four, CP rank 0 owns predictors [0, 3] and rank 1 owns [1, 2].
    # Only the document start loses a target, not the start of rank 1's shard.
    for target, counts in ((1, (1, 0)), (2, (0, 1))):
        shards = [
            microbatch([target], cp_size=2, cp_rank=rank, local_tokens=count) for rank, count in enumerate(counts)
        ]
        assert skipped(*shards) is (target == 1)

    # A draft on rank 0 can predict a label whose main predictor is on rank 1.
    assert not skipped(
        microbatch([2], cp_size=2, cp_rank=0, local_tokens=0, draft_tokens=1),
        microbatch([2], cp_size=2, cp_rank=1, local_tokens=1, draft_tokens=0),
    )


def test_train_one_step_mtp_only_ci_checks_gradients_on_empty_and_valid_steps(model_module, monkeypatch):
    args = _make_args()
    args.loss_type = "sft"
    args.ci_test = args.enable_mtp_training = args.mtp_only_training = True
    args.calculate_per_token_loss = True
    args.use_opd = args.sft_chunked_logits = args.allgather_cp = False
    args.qkv_format = "thd"
    args.data_pad_size_multiplier = 1

    # The first next-token predictor has supervision, but no MTP row can predict its target.
    mask = torch.tensor([1, 0, 0])
    batch = {
        "tokens": torch.arange(3).unsqueeze(0),
        "packed_seq_params": None,
        "full_loss_masks": mask.unsqueeze(0),
        "loss_masks": [mask],
        "total_lengths": [3],
        "response_lengths": [3],
        "dynamic_cp_size": 1,
        "dynamic_cp_rank": 0,
    }

    class Chunk(torch.nn.Module):
        masked = False

        def __init__(self):
            super().__init__()
            self.decoder = torch.nn.Linear(1, 1, bias=False)
            self.decoder.mtp = torch.nn.Linear(1, 1, bias=False)

        def zero_grad_buffer(self):
            self.zero_grad()

        def forward(self, **kwargs):
            if self.masked:
                # The VL bridge copies the options and filters the sole draft target.
                options = dict(kwargs["mtp_kwargs"])
                options["mtp_loss_stats"]["num_tokens"] = torch.tensor(0)
            return self.decoder.mtp.weight

    chunk = Chunk()

    def schedule(forward_step_func, **kwargs):
        output, loss_callback = forward_step_func(None, chunk)
        loss, _, metrics = loss_callback(output)
        loss.backward()  # The zero-connected main loss supplies a zero MTP gradient.
        return [metrics]

    monkeypatch.setattr(model_module, "get_args", lambda: args)
    monkeypatch.setattr(model_module, "get_batch", lambda *a, **kw: batch)
    monkeypatch.setattr(model_module, "should_bypass_main_output_layer", lambda args: False)
    monkeypatch.setattr(model_module, "get_forward_backward_func", lambda: schedule)
    monkeypatch.setattr(model_module.mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(model_module.mpu, "get_data_parallel_world_size", lambda **kw: 1)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 1)
    _patch_mpu(
        monkeypatch,
        model_module,
        pp_size=1,
        is_last_stage=True,
        all_reduce_impl=lambda tensor, **kw: None,
        broadcast_impl=None,
    )

    def run_step():
        optimizer = SimpleNamespace(zero_grad=lambda: None, step=lambda: pytest.fail("unexpected update"))
        model_module.train_one_step(args, 0, 1, [[]], [chunk], optimizer, None, 1, 1)

    run_step()
    chunk.decoder.weight.main_grad = torch.ones_like(chunk.decoder.weight)
    with pytest.raises(AssertionError, match="Expected all non-MTP parameters to have zero gradients"):
        run_step()

    # Moving supervision to the third token makes the missing MTP gradient an error again.
    chunk.decoder.weight.main_grad.zero_()
    mask.copy_(torch.tensor([0, 1, 0]))
    with pytest.raises(AssertionError, match="Expected MTP parameters to have non-zero gradients"):
        run_step()

    # Model-side filtering overrides the same nonempty document mask for this step only.
    chunk.masked = True
    run_step()
    chunk.masked = False

    # A valid draft gradient must not hide a gradient on the frozen backbone.
    chunk.decoder.mtp.weight.main_grad = torch.ones_like(chunk.decoder.mtp.weight)
    chunk.decoder.weight.main_grad.fill_(1)
    with pytest.raises(AssertionError, match="Expected all non-MTP parameters to have zero gradients"):
        run_step()


def _make_opd_policy_args(clip: str, per_token: bool, use_tis: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        loss_type="policy_loss",
        task_type="causal_lm",
        advantage_estimator="grpo",
        calculate_per_token_loss=per_token,
        qkv_format="thd",
        recompute_loss_function=False,
        allgather_cp=False,
        global_batch_size=2,
        true_on_policy_mode=False,
        use_rollout_logprobs=False,
        use_opsm=False,
        get_mismatch_metrics=False,
        use_tis=use_tis,
        custom_tis_function_path=None,
        custom_pg_loss_reducer_function_path=None,
        entropy_coef=0.0,
        use_kl_loss=False,
        eps_clip=0.2,
        eps_clip_high=0.28,
        opd_loss_coef=1.0,
        opd_kl_type="reverse_kl",
        opd_jsd_alpha=0.5,
        opd_token_selection="student_sampled",
        opd_log_prob_top_k=0,
        opd_norm_mode="tail",
        opd_log_prob_min_clamp=None,
        opd_fkl_entropy_threshold=0.8,
        opd_per_token_clip=0.5 if clip == "per_token" else None,
        opd_is_clip=1.0 if clip == "is" else None,
        mtp_only_training=False,
    )


@pytest.mark.parametrize("clip", ["per_token", "is"])
@pytest.mark.parametrize("per_token", [True, False], ids=["token-mean", "sample-mean"])
@pytest.mark.parametrize(
    ("response_lengths", "mask_values", "token_fraction", "sample_fraction", "use_tis"),
    [
        pytest.param([2, 4], [[1, 1], [1, 1, 1, 1]], 0.5, 0.625, False, id="valid"),
        pytest.param([2, 4], [[1, 0], [1, 1, 0, 0]], 2 / 3, 0.75, False, id="partial-mask"),
        pytest.param([2, 4], [[0, 0], [0, 0, 0, 0]], 0.0, 0.0, False, id="fully-masked"),
        pytest.param([2, 0], [[1, 1], []], 1.0, 0.5, False, id="mixed-empty"),
        pytest.param([0, 0], [[], []], 0.0, 0.0, False, id="all-empty"),
        # TIS adds distinct coverage only when the original masks contain valid tokens.
        pytest.param([2, 4], [[1, 1], [1, 1, 1, 1]], 0.5, 0.625, True, id="tis-valid"),
        pytest.param([2, 4], [[1, 0], [1, 1, 0, 0]], 2 / 3, 0.75, True, id="tis-partial-mask"),
        pytest.param([2, 0], [[1, 1], []], 1.0, 0.5, True, id="tis-mixed-empty"),
    ],
)
def test_opd_clip_metrics_use_valid_tokens_and_original_masks(
    monkeypatch: pytest.MonkeyPatch,
    clip: str,
    per_token: bool,
    use_tis: bool,
    response_lengths: list[int],
    mask_values: list[list[int]],
    token_fraction: float,
    sample_fraction: float,
) -> None:
    from relax.backends.megatron import loss as loss_module

    args = _make_opd_policy_args(clip, per_token, use_tis)
    masks = [torch.tensor(mask, dtype=torch.float32) for mask in mask_values]
    n = sum(response_lengths)
    log_probs = torch.full((n,), -0.5, requires_grad=True)
    gaps = torch.tensor([2.0, 2.0, -2.0, 2.0, -2.0, -2.0][:n])
    old_log_probs = (log_probs.detach() - gaps).split(response_lengths)
    batch = {
        "total_lengths": [length + 3 for length in response_lengths],
        "response_lengths": response_lengths,
        "unconcat_tokens": [torch.arange(length + 3) for length in response_lengths],
        "loss_masks": masks,
        "log_probs": old_log_probs,
        "rollout_log_probs": old_log_probs,
        "teacher_log_probs": old_log_probs,
        "advantages": torch.ones(n),
        "dynamic_cp_size": 1,
        "dynamic_cp_rank": 0,
    }
    monkeypatch.setattr(loss_module.mpu, "get_data_parallel_world_size", lambda **_kwargs: 1)
    monkeypatch.setattr(
        loss_module,
        "get_log_probs_and_entropy",
        lambda *_args, **_kwargs: (
            None,
            {
                "log_probs": list(log_probs.split(response_lengths)),
                "entropy": list(torch.zeros_like(log_probs).split(response_lengths)),
            },
        ),
    )
    if use_tis:
        monkeypatch.setattr(
            loss_module,
            "vanilla_tis_function",
            lambda **kwargs: (kwargs["pg_loss"], [torch.zeros_like(mask) for mask in masks], {}),
        )

    loss, _, log = loss_module.loss_function(args, batch, 1, torch.zeros(1, 1, 1, requires_grad=True))
    values = log["values"].tolist()
    denominator = values[0] if per_token else args.global_batch_size
    metrics = loss_module.normalize_reduced_loss_metrics(log["keys"], [denominator, *values[1:]])
    expected = token_fraction if per_token else sample_fraction
    assert metrics[f"opd_{clip}_clip_frac"] == pytest.approx(expected)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(log_probs.grad).all()
    if not any(any(mask) for mask in mask_values):
        assert all(value == 0 for value in metrics.values())
        assert torch.count_nonzero(log_probs.grad) == 0


@pytest.mark.parametrize("clip", ["per_token", "is"])
@pytest.mark.parametrize("per_token", [True, False])
def test_opd_clip_metrics_cp_rank_without_valid_tokens_contributes_zero(
    monkeypatch: pytest.MonkeyPatch,
    clip: str,
    per_token: bool,
) -> None:
    from relax.backends.megatron.cp_utils import get_sum_of_sample_mean
    from relax.utils.opd import opd_utils

    # Isolate diagnostics from OPD loss's existing full-response reduction.
    monkeypatch.setattr(opd_utils, "reduce_opd_loss", lambda batch, values: values.sum() * 0)
    args = _make_opd_policy_args(clip, per_token)
    masks = [torch.tensor([1.0, 1.0, 1.0, 0.0])]
    numerators = []
    # Zigzag CP=2: rank 0 owns response token 3; rank 1 owns tokens 0, 1, 2.
    for rank, flags in enumerate(([1.0], [1.0, 0.0, 1.0])):
        log_probs = torch.full((len(flags),), -0.5)
        teacher_log_probs = log_probs - torch.tensor(flags) * 2
        reducer = get_sum_of_sample_mean(
            [8],
            [4],
            masks,
            per_token,
            dynamic_cp_size=2,
            dynamic_cp_rank=rank,
        )
        _, metrics = opd_utils.compute_policy_opd_loss(
            args=args,
            batch={"response_lengths": [4], "loss_masks": masks, "teacher_log_probs": [teacher_log_probs]},
            metric_reducer=reducer,
            log_probs=log_probs,
            old_log_probs=teacher_log_probs,
            log_probs_and_entropy={},
        )
        numerators.append(metrics[f"opd_{clip}_clip_frac"])
    assert numerators[0] == 0
    denominator = 3 if per_token else 1
    assert sum(numerators) / denominator == pytest.approx(2 / 3)
