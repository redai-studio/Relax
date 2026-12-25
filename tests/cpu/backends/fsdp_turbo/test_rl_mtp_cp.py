# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Unpacked GRPO MTP supervision and Ulysses-CP response reassembly.

The MTP label frame is checked against hand-built expected tensors (the
next-token contract: the first response token is supervised from the last
prompt position). The CP fragment reassembly is checked differentially: a
CP=2 run over the two per-rank shards must reproduce the CP=1 full-row
slices, with only the transport collective (``_gather_fragments``) replaced
by test plumbing that replays each rank's genuine fragment output. The
end-to-end MTP wiring runs the real ``grpo_microbatch_loss`` with a stand-in
model that records the forward kwargs.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from relax.backends.fsdp_turbo.model_utils import (
    _padded_response_log_probs,
    _rl_mtp_inputs,
    grpo_microbatch_loss,
)
from relax.backends.fsdp_turbo.sft_options import SFTModelOptions


def _patch_policy_loss_eager(monkeypatch):
    # This host has no working Inductor toolchain; run the loss helper in its
    # eager form (the same object the NPU branch uses).
    from relax.backends.fsdp_turbo import model_utils as _model_utils

    monkeypatch.setattr(
        _model_utils, "compute_policy_loss", _model_utils.compute_policy_loss._torchdynamo_orig_callable
    )


def _grpo_args(**overrides) -> SimpleNamespace:
    defaults = dict(
        use_rollout_entropy=False,
        use_rollout_logprobs=False,
        rollout_temperature=1.0,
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


def test_rl_mtp_inputs_marks_next_token_supervision_frame():
    # The mask must supervise position i's prediction of token i+1, so the
    # first response token is predicted from the last prompt position; the
    # labels carry -100 only on padded/attention-masked slots.
    input_ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.bool)
    data = _grpo_rollout_data()
    labels, mask = _rl_mtp_inputs(input_ids, attention_mask, data, [0, 1], torch.device("cpu"))
    torch.testing.assert_close(labels, torch.tensor([[1, 2, 3, 4], [4, 3, 2, -100]]))
    torch.testing.assert_close(mask, torch.tensor([[False, True, True, False], [False, True, False, False]]))


def test_rl_mtp_inputs_keeps_zero_supervision_mask_and_rejects_mismatched_masks():
    input_ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.bool)
    data = _grpo_rollout_data()
    # Zero supervision must keep the all-False mask instead of skipping the
    # pass: every rank of the shared FSDP/EP group has to enter the same MTP
    # collectives (packed_rl holds the same contract), and the zero loss
    # contributes no gradient while the communication stays aligned.
    data["loss_masks"] = [torch.tensor([0.0, 0.0]), torch.tensor([0.0])]
    labels, mask = _rl_mtp_inputs(input_ids, attention_mask, data, [0, 1], torch.device("cpu"))
    torch.testing.assert_close(labels, torch.tensor([[1, 2, 3, 4], [4, 3, 2, -100]]))
    torch.testing.assert_close(mask, torch.zeros_like(input_ids, dtype=torch.bool))
    # A loss mask whose length disagrees with the response must fail loudly
    # instead of silently mis-framing the supervision.
    data["loss_masks"] = [torch.tensor([1.0]), torch.tensor([1.0])]
    with pytest.raises(ValueError, match="loss_masks\\[0\\] has 1 entries"):
        _rl_mtp_inputs(input_ids, attention_mask, data, [0, 1], torch.device("cpu"))


def test_grpo_unpacked_mtp_labels_reach_forward_and_scale_loss(monkeypatch):
    # End-to-end on the unpacked path: the MTP labels and supervision mask
    # built by _rl_mtp_inputs must reach the model forward (mtp_only_labels
    # routing), and the stashed MTP loss must join the microbatch loss scaled
    # by mb_weight/step_token_count. Without a scaling, no labels may reach
    # the forward (the pre-MTP behavior for non-MTP runs).
    _patch_policy_loss_eager(monkeypatch)
    mtp = torch.tensor(1.0, requires_grad=True)
    logits = torch.randn(2, 4, 5, generator=torch.Generator().manual_seed(41))
    model = Mock(
        spec=["model"],
        model=SimpleNamespace(mtp=object(), _last_mtp_loss=mtp),
        return_value=SimpleNamespace(logits=logits),
    )
    loss, metrics = grpo_microbatch_loss(
        model,
        _grpo_args(),
        _grpo_rollout_data(),
        [0, 1],
        torch.device("cpu"),
        step_token_count=4.0,
        mtp_loss_scaling=0.5,
    )
    kwargs = model.call_args.kwargs
    torch.testing.assert_close(kwargs["labels"], torch.tensor([[1, 2, 3, 4], [4, 3, 2, -100]]))
    torch.testing.assert_close(
        kwargs["mtp_loss_mask"], torch.tensor([[False, True, True, False], [False, True, False, False]])
    )
    assert kwargs["mtp_only_labels"] is True
    loss.backward()
    # 0.5 * mtp * (supervised tokens 3 / step tokens 4)
    assert mtp.grad.item() == pytest.approx(0.375)
    assert metrics["mtp_numerator"] == pytest.approx(1.0 * 3)
    assert metrics["mtp_denominator"] == pytest.approx(3)

    model.reset_mock()
    grpo_microbatch_loss(model, _grpo_args(), _grpo_rollout_data(), [0, 1], torch.device("cpu"))
    assert "labels" not in model.call_args.kwargs
    assert "mtp_loss_mask" not in model.call_args.kwargs


def test_grpo_unpacked_zero_supervision_still_forwards_mtp_labels(monkeypatch):
    # A zero-supervision microbatch must still forward labels with the
    # all-False mask so every rank enters the same MTP collectives; the stashed
    # loss then joins with weight zero, so its gradient stays exactly zero and
    # the step metrics report a zero-weight observation.
    _patch_policy_loss_eager(monkeypatch)
    mtp = torch.tensor(1.0, requires_grad=True)
    logits = torch.randn(2, 4, 5, generator=torch.Generator().manual_seed(45))
    model = Mock(
        spec=["model"],
        model=SimpleNamespace(mtp=object(), _last_mtp_loss=mtp),
        return_value=SimpleNamespace(logits=logits),
    )
    data = _grpo_rollout_data()
    data["loss_masks"] = [torch.tensor([0.0, 0.0]), torch.tensor([0.0])]
    loss, metrics = grpo_microbatch_loss(model, _grpo_args(), data, [0, 1], torch.device("cpu"), mtp_loss_scaling=0.5)
    kwargs = model.call_args.kwargs
    torch.testing.assert_close(kwargs["labels"], torch.tensor([[1, 2, 3, 4], [4, 3, 2, -100]]))
    torch.testing.assert_close(kwargs["mtp_loss_mask"], torch.zeros(2, 4, dtype=torch.bool))
    loss.backward()
    assert mtp.grad is not None
    assert mtp.grad.item() == 0.0
    assert metrics["mtp_numerator"] == 0.0
    assert metrics["mtp_denominator"] == 0.0


def test_grpo_unpacked_mtp_reports_zero_weight_without_stashed_loss(monkeypatch):
    # A model whose forward never stashes an MTP loss (no MTP head wired up)
    # must still produce the metric keys so the step aggregation keeps a
    # uniform key set across microbatches.
    _patch_policy_loss_eager(monkeypatch)
    logits = torch.randn(2, 4, 5, generator=torch.Generator().manual_seed(43))
    model = Mock(
        spec=["model"],
        model=SimpleNamespace(mtp=object()),
        return_value=SimpleNamespace(logits=logits),
    )
    data = _grpo_rollout_data()
    _loss, metrics = grpo_microbatch_loss(model, _grpo_args(), data, [0, 1], torch.device("cpu"), mtp_loss_scaling=0.5)
    assert metrics["mtp_numerator"] == 0.0
    assert metrics["mtp_denominator"] == 0.0


def test_padded_response_log_probs_cp1_slices_response_frames():
    # CP=1 must keep the plain per-sample response views: sample 0 reads
    # positions [1, 3) of its next-token log-probs, sample 1 reads [1, 2).
    token_log_probs = torch.arange(12, dtype=torch.float32).view(2, 6)
    position_entropy = (torch.arange(12, dtype=torch.float32) + 100).view(2, 6)
    data = _grpo_rollout_data()
    with torch.no_grad():
        log_probs, entropies = _padded_response_log_probs(
            token_log_probs, [0, 1], data, None, 0, 1, position_entropy=position_entropy
        )
    torch.testing.assert_close(log_probs[0], token_log_probs[0, 1:3])
    torch.testing.assert_close(log_probs[1], token_log_probs[1, 1:2])
    torch.testing.assert_close(entropies[0], position_entropy[0, 1:3])
    torch.testing.assert_close(entropies[1], position_entropy[1, 1:2])
    with torch.no_grad():
        log_probs, entropies = _padded_response_log_probs(token_log_probs, [0, 1], data, None, 0, 1)
    assert entropies is None


def test_padded_response_log_probs_reassembles_cp_shards(monkeypatch):
    # Differential identity: the CP=2 run over the two per-rank shards must
    # reproduce the CP=1 full-row slices for every sample, from either CP
    # rank's perspective. A wrong shard window, fragment split or reassembly
    # order breaks the identity. The transport collective is replaced by
    # plumbing that records each simulated rank's genuine fragment output
    # and replays both ranks' fragments to each invocation.
    from relax.backends.fsdp_turbo import model_utils

    generator = torch.Generator().manual_seed(47)
    full = torch.randn(2, 12, generator=generator, requires_grad=True)
    data = {"total_lengths": [6, 12], "response_lengths": [4, 8]}
    reference, _ = _padded_response_log_probs(full, [0, 1], data, None, 0, 1)
    torch.testing.assert_close(reference[0], full[0, 1:5])
    torch.testing.assert_close(reference[1], full[1, 3:11])

    shards = [full[:, :6], full[:, 6:]]
    captured = []

    def record(local_flat, sizes_per_rank, group):
        captured.append(local_flat)
        # Shape-compatible placeholders keep the discarded output well-formed.
        return [local_flat.new_zeros(sum(sizes)) for sizes in sizes_per_rank]

    monkeypatch.setattr(model_utils, "_gather_fragments", record)
    for rank, shard in enumerate(shards):
        _padded_response_log_probs(shard, [0, 1], data, None, rank, 2)
    assert len(captured) == 2

    monkeypatch.setattr(model_utils, "_gather_fragments", lambda local_flat, sizes, group: list(captured))
    for rank, shard in enumerate(shards):
        log_probs, entropies = _padded_response_log_probs(shard, [0, 1], data, None, rank, 2)
        assert entropies is None
        for ref, out in zip(reference, log_probs):
            torch.testing.assert_close(out, ref)
        assert all(logp.requires_grad for logp in log_probs)


def test_padded_response_log_probs_reassembles_cp_entropy_shards(monkeypatch):
    # Same differential identity for the position-entropy channel: the CP=2
    # entropy fragments must reassemble into the CP=1 entropy slices (the
    # entropy transport runs under no_grad and is detached by contract).
    from relax.backends.fsdp_turbo import model_utils

    generator = torch.Generator().manual_seed(53)
    full = torch.randn(2, 12, generator=generator, requires_grad=True)
    entropy = torch.randn(2, 12, generator=generator)
    data = {"total_lengths": [6, 12], "response_lengths": [4, 8]}
    reference, reference_entropies = _padded_response_log_probs(
        full, [0, 1], data, None, 0, 1, position_entropy=entropy
    )
    torch.testing.assert_close(reference_entropies[0], entropy[0, 1:5])
    torch.testing.assert_close(reference_entropies[1], entropy[1, 3:11])

    shards = [full[:, :6], full[:, 6:]]
    entropy_shards = [entropy[:, :6], entropy[:, 6:]]
    captured_entropy = []

    def record(local_flat, sizes_per_rank, group):
        # The log-prob fragment gather runs with grad enabled; the entropy
        # gather runs inside the function's no_grad block.
        if not torch.is_grad_enabled():
            captured_entropy.append(local_flat)
        return [local_flat.new_zeros(sum(sizes)) for sizes in sizes_per_rank]

    monkeypatch.setattr(model_utils, "_gather_fragments", record)
    for rank, shard in enumerate(shards):
        _padded_response_log_probs(shard, [0, 1], data, None, rank, 2, position_entropy=entropy_shards[rank])
    assert len(captured_entropy) == 2

    monkeypatch.setattr(model_utils, "_gather_fragments", lambda local_flat, sizes, group: list(captured_entropy))
    for rank, shard in enumerate(shards):
        _log_probs, entropies = _padded_response_log_probs(
            shard, [0, 1], data, None, rank, 2, position_entropy=entropy_shards[rank]
        )
        for ref, out in zip(reference_entropies, entropies):
            torch.testing.assert_close(out, ref)
        assert all(not ent.requires_grad for ent in entropies)


def test_padded_response_log_probs_requires_attached_forward_output(monkeypatch):
    # A detached training forward must fail loudly under CP instead of
    # silently producing a gradient-less loss; the eval recompute
    # (compute_rollout_log_probs) runs under no_grad and must stay legal under
    # CP too — dropping the is_grad_enabled() clause of the guard would break
    # that path.
    from relax.backends.fsdp_turbo import model_utils

    token_log_probs = torch.rand(1, 5)
    data = {"total_lengths": [4], "response_lengths": [2]}
    with pytest.raises(RuntimeError, match="autograd graph"):
        _padded_response_log_probs(token_log_probs, [0], data, None, 0, 2)
    monkeypatch.setattr(
        model_utils,
        "_gather_fragments",
        lambda local_flat, sizes, group: [local_flat.new_zeros(sum(s)) for s in sizes],
    )
    with torch.no_grad():
        log_probs, _ = _padded_response_log_probs(token_log_probs, [0], data, None, 0, 2)
    assert log_probs[0].numel() == 2


def test_padded_response_log_probs_empty_cp_rank_keeps_graph_and_routes_zero_grad(monkeypatch):
    # A long prompt can leave a CP rank's window without any response token
    # (micro_batch_size=1 under CP): that rank's flat contribution is empty
    # and must still carry the autograd graph — the collective drops the whole
    # group's graph otherwise — while routing exactly zero gradient back.
    from relax.backends.fsdp_turbo import model_utils

    generator = torch.Generator().manual_seed(59)
    full = torch.randn(1, 12, generator=generator, requires_grad=True)
    data = {"total_lengths": [12], "response_lengths": [4]}
    reference, _ = _padded_response_log_probs(full, [0], data, None, 0, 1)
    torch.testing.assert_close(reference[0], full[0, 7:11])

    shards = [full[:, :6], full[:, 6:]]
    captured = []

    def record(local_flat, sizes_per_rank, group):
        captured.append(local_flat)
        # Shape-compatible placeholders keep the discarded output well-formed.
        return [local_flat.new_zeros(sum(sizes)) for sizes in sizes_per_rank]

    monkeypatch.setattr(model_utils, "_gather_fragments", record)
    for rank, shard in enumerate(shards):
        _padded_response_log_probs(shard, [0], data, None, rank, 2)
    assert captured[0].numel() == 0
    assert captured[0].requires_grad  # the empty rank stays attached

    monkeypatch.setattr(model_utils, "_gather_fragments", lambda local_flat, sizes, group: list(captured))
    for rank, shard in enumerate(shards):
        log_probs, _ = _padded_response_log_probs(shard, [0], data, None, rank, 2)
        torch.testing.assert_close(log_probs[0], reference[0])
    log_probs[0].sum().backward()
    torch.testing.assert_close(full.grad[0, 7:11], torch.ones(4))
    torch.testing.assert_close(full.grad[0, :7], torch.zeros(7))
    torch.testing.assert_close(full.grad[0, 11:], torch.zeros(1))


def test_grpo_microbatch_loss_flags_collective_graph_loss(monkeypatch):
    # Under CP the fragment collective must preserve the autograd graph: a
    # transport that detaches the gathered fragments (a torch/torch_npu build
    # without autograd collectives) must fail here instead of at backward.
    from relax.backends.fsdp_turbo import model_utils

    nll = torch.rand(2, 3, requires_grad=True)
    model = Mock(config=None, model=SimpleNamespace(sft_chunk_rows=2), return_value=nll)
    monkeypatch.setattr(model_utils, "_ulysses_cp_context", lambda: (None, 0, 2))

    def detached_transport(local_flat, sizes_per_rank, group):
        # Shape-compatible detached stand-ins: a torch build whose all-gather
        # autograd registration is missing returns gathered tensors this way.
        return [local_flat.new_zeros(sum(sizes)) for sizes in sizes_per_rank]

    monkeypatch.setattr(model_utils, "_gather_fragments", detached_transport)
    with pytest.raises(RuntimeError, match="all-gather"):
        grpo_microbatch_loss(model, _grpo_args(), _grpo_rollout_data(), [0, 1], torch.device("cpu"))


def test_unpacked_grouped_qsa_attention_caps_microbatches_to_single_row(monkeypatch):
    # The grouped QSA kernel accepts one sequence per forward even at CP=1: a
    # token budget alone lets build_microbatches pack both short samples
    # (2 x 4096 padded <= 16384) into one two-row microbatch, which the
    # kernel's row-parallel layout rejects mid-run. Other CP=1 attention
    # implementations keep budget-based batching, and Ulysses CP keeps the
    # single-row cap for every implementation.
    from relax.backends.fsdp_turbo import actor as actor_mod
    from relax.backends.fsdp_turbo.actor import FSDPTurboTrainRayActor

    monkeypatch.setattr(actor_mod.dist, "get_world_size", lambda *a, **k: 1)

    def _gather(out, obj, group=None):
        out[:] = [obj]

    monkeypatch.setattr(actor_mod.dist, "all_gather_object", _gather)
    monkeypatch.setattr(actor_mod, "get_gloo_group", lambda: None)

    def _actor(attention, cp):
        actor = object.__new__(FSDPTurboTrainRayActor)
        actor.args = SimpleNamespace(micro_batch_size=1, loss_type="policy_loss")
        actor._rl_train_packing = None
        # Main's _aligned_microbatches reads the model options (native NLL head,
        # pad multiple) before the RL single-row clamp; the defaults disable both.
        actor._sft_options = SFTModelOptions()
        actor.turbo = SimpleNamespace(
            config=SimpleNamespace(
                distributed=SimpleNamespace(ulysses_parallel_size=cp),
                relax_performance=SimpleNamespace(
                    use_packing=False,
                    sft_length_sorted_rounds=False,
                    attention_implementation=attention,
                ),
            )
        )
        return actor

    lengths = [2048, 4096]
    assert _actor("ascendc_grouped", 1)._aligned_microbatches(list(lengths), 16384) == [[0], [1]]
    assert _actor("native", 1)._aligned_microbatches(list(lengths), 16384) == [[0, 1]]
    assert _actor("native", 4)._aligned_microbatches(list(lengths), 16384) == [[0], [1]]
