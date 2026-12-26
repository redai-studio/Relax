# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from itertools import product
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.parametrize(
    "recompute,dtype,sp_size,empty_mask",
    [
        pytest.param(False, torch.float32, 1, False, id="sft-trainable-head"),
    ]
    + [
        (True, dtype, sp, empty)
        for dtype, sp, empty in product([torch.float32, torch.bfloat16], (1, 2), (False, True))
    ],
)
def test_chunked_mtp_head_matches_full_projection(monkeypatch, recompute, dtype, sp_size, empty_mask):
    mtp = pytest.importorskip("relax.models.common.chunked_mtp_loss", exc_type=ImportError)
    group = SimpleNamespace(size=lambda: sp_size)

    class Head(torch.nn.Module):
        sequence_parallel = sp_size > 1
        tp_group = group

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter((torch.arange(55).reshape(11, 5) % 13 - 6).to(dtype) / 8)
            self.projected_rows = []

        def forward(self, hidden, weight, runtime_gather_output):
            weight = self.weight if weight is None else weight
            assert weight.requires_grad != recompute
            # Simulate TP's contiguous sequence stripes with differentiable
            # peer inputs so loss depends on each stripe's hidden states.
            if self.sequence_parallel:
                hidden = torch.cat([hidden, hidden + 0.25], dim=0)
            self.projected_rows.append(hidden.shape[0])
            return F.linear(hidden, weight), None

    def token_ce(labels, logits):
        return F.cross_entropy(logits[:, 0].float(), labels[0], reduction="none").unsqueeze(0)

    acceptance_calls = 0

    def acceptance(logits, labels, mask, head, gather_output, tp_group):
        nonlocal acceptance_calls
        acceptance_calls += 1
        assert tp_group is group
        matches = (logits[:, 0].argmax(-1) == labels[0]) & mask[0]
        return matches.sum(), mask.sum()

    monkeypatch.setattr(mtp, "_COMPUTE_MTP_ACCEPTANCE_COUNTS", acceptance)
    head = Head()
    rows = 7
    hidden = (((torch.arange(rows * 5).reshape(rows, 1, 5) % 9) - 4).to(dtype) / 4).requires_grad_()
    reference_hidden = hidden.detach().clone().requires_grad_()
    labels = (torch.arange(rows * sp_size) % 11).unsqueeze(0)
    mask = torch.zeros_like(labels, dtype=torch.bool) if empty_mask else labels % 3 != 0
    weight = head.weight.detach() if recompute else None
    reference_weight = head.weight.detach().clone().requires_grad_(not recompute)
    reference_sequence = (
        torch.cat([reference_hidden, reference_hidden + 0.25], dim=0) if sp_size > 1 else reference_hidden
    )
    reference_logits = F.linear(reference_sequence, reference_weight)
    reference = F.cross_entropy(reference_logits.squeeze(1).float(), labels.flatten(), reduction="none").view_as(
        labels
    )
    reference_correct = (reference_logits.squeeze(1).argmax(-1).view_as(labels).eq(labels) & mask).sum()
    saved_shapes = []

    def track_saved(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(track_saved, lambda tensor: tensor):
        actual, correct, total = mtp._chunked_head_ce(
            hidden, labels, head, weight, None, token_ce, None, 4, group, mask, recompute=recompute
        )
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert (correct, total) == (reference_correct, mask.sum())
    forward_projections = len(head.projected_rows)
    assert max(head.projected_rows) <= 4
    (0.2 * (actual * mask).sum()).backward()
    (0.2 * (reference * mask).sum()).backward()
    torch.testing.assert_close(hidden.grad, reference_hidden.grad, rtol=0, atol=0)
    if recompute:
        assert all(11 not in shape for shape in saved_shapes), "No vocabulary-sized activations should survive forward"
        assert len(head.projected_rows) == 2 * forward_projections
        assert acceptance_calls == forward_projections
        assert head.weight.grad is None
    else:
        assert len(head.projected_rows) == forward_projections
        assert acceptance_calls == forward_projections
        # The reduction of weight gradients can sum in a different order.
        torch.testing.assert_close(head.weight.grad, reference_weight.grad)


@pytest.mark.parametrize("loss_type", ["sft", "policy_loss"])
def test_chunked_mtp_process_uses_rolled_supervision_and_head_gradient_policy(monkeypatch, loss_type):
    mtp = pytest.importorskip("relax.models.common.chunked_mtp_loss", exc_type=ImportError)
    global_vars = pytest.importorskip("megatron.training.global_vars", exc_type=ImportError)
    is_grpo = loss_type == "policy_loss"
    args = SimpleNamespace(
        loss_type=loss_type,
        advantage_estimator="grpo",
        task_type="causal_lm",
        enable_mtp_training=True,
        sft_chunked_logits=not is_grpo,
        sft_logits_chunk_size=3,
        log_probs_chunk_size=2,
        mtp_detach_paths=["lm-head"] if is_grpo else [],
    )
    config = SimpleNamespace(
        mtp_num_layers=1, mtp_loss_scaling_factor=0.3, calculate_per_token_loss=False, mtp_detach_lm_head=is_grpo
    )
    monkeypatch.setattr(global_vars, "get_args", lambda: args)
    monkeypatch.setenv("RELAX_GRPO_CHUNKED_MTP_LOSS", "1")
    monkeypatch.setattr(mtp, "ce_implementation", lambda _: "native")
    auxiliary_losses = []
    projected_rows = []
    monkeypatch.setattr(mtp.MTPLossAutoScaler, "apply", lambda hidden, loss: auxiliary_losses.append(loss) or hidden)

    class Head(torch.nn.Linear):
        def forward(self, hidden, weight=None, runtime_gather_output=None):
            projected_rows.append(hidden.size(0))
            return F.linear(hidden, self.weight if weight is None else weight), None

    def token_ce(labels, logits):
        return F.cross_entropy(logits.squeeze(1), labels.flatten(), reduction="none").view_as(labels)

    torch.manual_seed(17)
    head = Head(3, 7, bias=False, dtype=torch.float64)
    hidden = torch.randn(10, 1, 3, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[1, 5, 4, 3, 2]])
    mask = torch.tensor([[1, 1, 0, 1, 1]])
    actual_hidden = mtp.process_mtp_loss(hidden, labels, mask, head, None, None, False, token_ce, config)
    assert max(projected_rows) == (2 if is_grpo else 3)

    # After one future-token roll, only rows 0, 2 and 3 are supervised.
    reference_hidden = hidden.detach().clone().requires_grad_()
    reference_weight = head.weight.detach().clone().requires_grad_(not is_grpo)
    supervised = reference_hidden[[5, 7, 8], 0]
    reference = 0.3 * F.cross_entropy(F.linear(supervised, reference_weight), torch.tensor([5, 3, 2]))
    (actual_loss,) = auxiliary_losses
    torch.testing.assert_close(actual_hidden, hidden[:5])
    torch.testing.assert_close(actual_loss.sum(), reference)
    actual_loss.sum().backward()
    reference.backward()
    torch.testing.assert_close(hidden.grad, reference_hidden.grad)
    if is_grpo:
        assert head.weight.grad is None
    else:
        torch.testing.assert_close(head.weight.grad, reference_weight.grad)


def test_grpo_chunked_gate_requires_opt_in_and_detached_native_head(monkeypatch):
    mtp = pytest.importorskip("relax.models.common.chunked_mtp_loss", exc_type=ImportError)
    global_vars = pytest.importorskip("megatron.training.global_vars", exc_type=ImportError)
    args = SimpleNamespace(
        enable_mtp_training=True,
        loss_type="policy_loss",
        advantage_estimator="grpo",
        task_type="causal_lm",
        mtp_detach_paths=["lm-head"],
    )
    monkeypatch.setattr(global_vars, "get_args", lambda: args)
    config = SimpleNamespace(
        mtp_loss_type="ce",
        mtp_loss_early_backward=False,
        cross_entropy_loss_fusion=False,
        cross_entropy_fusion_impl="native",
    )

    def gate():
        return mtp.should_chunk_mtp_loss(config)

    monkeypatch.delenv("RELAX_GRPO_CHUNKED_MTP_LOSS", raising=False)
    assert not gate()
    monkeypatch.setenv("RELAX_GRPO_CHUNKED_MTP_LOSS", "1")
    assert gate()
    assert mtp.should_chunk_mtp_loss(config, args=args)
    config.mtp_loss_type = "e2e_tv"
    assert not gate()
    config.mtp_loss_type = "ce"
    config.mtp_loss_early_backward = True
    assert not gate()
    config.mtp_loss_early_backward = False
    config.cross_entropy_loss_fusion = True
    config.cross_entropy_fusion_impl = "linear"
    assert not gate()
    config.cross_entropy_loss_fusion = False
    config.cross_entropy_fusion_impl = "native"
    args.cross_entropy_loss_fusion = True
    assert not gate()
    args.cross_entropy_loss_fusion = False
    args.mtp_detach_paths = ["backbone"]
    assert not gate()
    args.mtp_detach_paths = None
    assert not gate()


@pytest.mark.parametrize("loss_type", ["sft", "policy_loss"])
def test_process_mtp_loss_records_multi_depth_gated_residual_ce_in_order(monkeypatch, loss_type):
    mtp = pytest.importorskip("relax.models.common.chunked_mtp_loss", exc_type=ImportError)
    global_vars = pytest.importorskip("megatron.training.global_vars", exc_type=ImportError)
    is_grpo = loss_type == "policy_loss"
    args = SimpleNamespace(
        loss_type=loss_type,
        advantage_estimator="grpo",
        task_type="causal_lm",
        enable_mtp_training=True,
        sft_chunked_logits=not is_grpo,
        sft_logits_chunk_size=2,
        log_probs_chunk_size=2,
        mtp_detach_paths=["lm-head"] if is_grpo else [],
    )
    config = SimpleNamespace(
        mhc_variant="gated_residual",
        mtp_num_layers=2,
        mtp_loss_scaling_factor=0.2,
        calculate_per_token_loss=False,
        mtp_detach_lm_head=is_grpo,
    )
    monkeypatch.setattr(global_vars, "get_args", lambda: args)
    monkeypatch.setenv("RELAX_GRPO_CHUNKED_MTP_LOSS", "1" if is_grpo else "0")
    monkeypatch.setattr(mtp, "ce_implementation", lambda _: "native")
    monkeypatch.setattr(mtp, "_COMPUTE_MTP_ACCEPTANCE_COUNTS", None)
    monkeypatch.setattr(mtp.MTPLossAutoScaler, "apply", lambda hidden, _loss: hidden)
    monkeypatch.setattr(mtp.parallel_state, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mtp.parallel_state, "get_data_parallel_group", lambda **_kw: "dp")
    monkeypatch.setattr(mtp.MTPLossLoggingHelper, "tracker", {})
    save_calls = []
    monkeypatch.setattr(mtp.MTPLossLoggingHelper, "save_loss_to_tracker", lambda *a, **kw: save_calls.append(a))

    class Head(torch.nn.Linear):
        def forward(self, hidden, weight=None, runtime_gather_output=None):
            return F.linear(hidden, self.weight if weight is None else weight), None

    def token_ce(labels, logits):
        return F.cross_entropy(logits.squeeze(1), labels.flatten(), reduction="none").view_as(labels)

    head = Head(2, 2, bias=False, dtype=torch.float32)
    with torch.no_grad():
        head.weight.copy_(torch.eye(2))
    # Depth 0 sees equal logits (CE = ln 2); depth 1 sees strong wrong logits (higher CE).
    main_h = torch.zeros(4, 1, 2)
    depth0_h = torch.zeros(4, 1, 2)
    depth1_h = torch.tensor([[[2.0, 0.0]], [[2.0, 0.0]], [[2.0, 0.0]], [[2.0, 0.0]]])
    hidden = torch.cat([main_h, depth0_h, depth1_h], dim=0)
    labels = torch.tensor([[1, 1, 1, 1]])
    mask = torch.tensor([[1, 1, 1, 1]])
    mtp.process_mtp_loss(hidden, labels, mask, head, None, None, True, token_ce, config)

    tracker = mtp.MTPLossLoggingHelper.tracker
    expected_depth0 = F.cross_entropy(torch.zeros(1, 2), torch.tensor([1])).item()
    expected_depth1 = F.cross_entropy(torch.tensor([[2.0, 0.0]]), torch.tensor([1])).item()
    assert expected_depth0 != pytest.approx(expected_depth1)
    token_weighted = (tracker["_relax_mtp_loss_sum"] / tracker["_relax_mtp_token_count"]).tolist()
    assert token_weighted == pytest.approx([expected_depth0, expected_depth1])
    assert len(save_calls) == 2
    if is_grpo:
        # GRPO must preserve native scaled train/mtp_loss rather than SFT's unscaled raw-CE override.
        assert "relax_mtp_microbatch_raw_ce" not in tracker
    else:
        assert tracker["relax_mtp_microbatch_raw_ce"].tolist() == pytest.approx([expected_depth0, expected_depth1])
