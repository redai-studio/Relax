# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check production MTP packing, supervision and CE gradients on CPU."""

from argparse import Namespace

import pytest
import torch
import torch.nn.functional as F

from relax.models.common.mtp_metrics import mtp_metric_scales


@pytest.fixture
def mtp_model():
    from relax.backends.megatron import model

    return model


@pytest.fixture
def mtp_loss(monkeypatch):
    from relax.models.common import chunked_mtp_loss

    # The CPU head computes complete logits and has no vocabulary-parallel group.
    monkeypatch.setattr(chunked_mtp_loss, "ce_implementation", lambda _: "native")
    monkeypatch.setattr(chunked_mtp_loss, "_COMPUTE_MTP_ACCEPTANCE_COUNTS", None)
    return chunked_mtp_loss


@pytest.fixture
def pack_batch(monkeypatch):
    from relax.backends.megatron import data

    monkeypatch.setattr(data, "get_args", lambda: Namespace(enable_mtp_training=True, qwen38_sft_mok_packing=False))
    monkeypatch.setattr(data.mpu, "get_tensor_model_parallel_world_size", lambda: 2)

    def pack(cp_size, rank, raw):
        monkeypatch.setattr(data.mpu, "get_context_parallel_world_size", lambda: cp_size)
        monkeypatch.setattr(data.mpu, "get_context_parallel_rank", lambda: rank)
        return data.get_batch(
            iter([(raw, None)]), tuple(raw), pad_multiplier=1024, is_vl_model=True, pack_device=torch.device("cpu")
        )

    return pack


def make_batch(pack_batch, cp_size, rank, lengths):
    tokens = [(torch.arange(length) + i) % 7 for i, length in enumerate(lengths)]
    masks = [(torch.arange(length) % 5 != 0).int() for length in lengths]
    raw = {"tokens": tokens, "loss_masks": masks, "total_lengths": lengths, "response_lengths": lengths}
    return pack_batch(cp_size, rank, raw)


@pytest.mark.parametrize("linear_cp_mode,expect_route", [(None, True), ("chunkwise", True), ("headwise", False)])
def test_static_cp_producer_prebuilds_both_physical_routes(monkeypatch, pack_batch, linear_cp_mode, expect_route):
    from megatron.core.context_parallel_layout.routes import build_thd_cp_partition_route
    from relax.backends.megatron import data

    args = Namespace(enable_mtp_training=True, qwen38_sft_mok_packing=False)
    if linear_cp_mode is not None:
        args.linear_cp_mode = linear_cp_mode
    monkeypatch.setattr(data, "get_args", lambda: args)
    batch = make_batch(pack_batch, 2, 0, [17, 25])
    for key in ("packed_seq_params", "vlm_packed_seq_params"):
        packed = batch[key]
        actual = getattr(packed, "cp_partition_route", None)
        if not expect_route:
            assert actual is None
            continue
        expected = build_thd_cp_partition_route(torch.tensor(packed.qsa_select_offsets_cpu), 2, 0)
        assert actual is not None
        assert actual.zigzag_split_sizes == expected.zigzag_split_sizes
        assert actual.contiguous_split_sizes == expected.contiguous_split_sizes
        torch.testing.assert_close(actual.zigzag_index, expected.zigzag_index)
        torch.testing.assert_close(actual.contiguous_index, expected.contiguous_index)
        assert getattr(packed, "local_cp_size", None) is None
        assert getattr(packed, "cp_group", None) is None
    assert batch["packed_seq_params"].qsa_select_offsets_cpu != batch["vlm_packed_seq_params"].qsa_select_offsets_cpu


def legacy_kwargs(batch):
    return {
        "input_ids": batch.get("unsplit_tokens", batch["tokens"]),
        "attention_mask": batch.get("unsplit_attention_mask"),
        "position_ids": None,
        "packed_seq_params": batch.get("vlm_packed_seq_params", batch["packed_seq_params"]),
        "loss_mask": None,
    }


class CPUHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(21, dtype=torch.float64).reshape(7, 3) / 21)
        self.sequence_parallel = False

    def forward(self, hidden, weight=None, runtime_gather_output=None):
        return F.linear(hidden, self.weight if weight is None else weight), None


def token_ce(labels, logits):
    return F.cross_entropy(logits.transpose(0, 1).reshape(-1, 7), labels.reshape(-1), reduction="none").reshape_as(
        labels
    )


@pytest.mark.parametrize("cp_size", [1, 2, 4])
@pytest.mark.parametrize("lengths", [[4425], [17, 25], [261981]])
def test_legacy_packing_mask_tokens_ce_and_gradients(pack_batch, mtp_model, mtp_loss, cp_size, lengths):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for rank in range(cp_size):
            batch = make_batch(pack_batch, cp_size, rank, lengths)
            kwargs = legacy_kwargs(batch)
            mtp_model._attach_mtp_forward_kwargs(
                Namespace(enable_mtp_training=True, qwen38_sft_mok_packing=False), batch, kwargs
            )
            labels = kwargs["mtp_kwargs"]["mtp_labels"]
            mask = kwargs["loss_mask"]
            if cp_size > 1:
                assert kwargs["mtp_kwargs"]["labels_are_shifted"] is True
                # Independent global-index oracle for per-sample zigzag packing.
                expected_tokens = []
                expected_masks = []
                for sample, pad_to in enumerate(batch["padded_total_lengths"]):
                    chunk = pad_to // (2 * cp_size)
                    index = torch.cat(
                        [
                            torch.arange(rank * chunk, (rank + 1) * chunk),
                            torch.arange((2 * cp_size - rank - 1) * chunk, (2 * cp_size - rank) * chunk),
                        ]
                    )
                    padded = batch["unsplit_tokens"][sample, :pad_to]
                    expected_tokens.append(F.pad(padded[1:], (0, 1))[index])
                    raw_mask = (torch.arange(lengths[sample]) % 5 != 0).int()
                    global_mask = F.pad(F.pad(raw_mask[1:], (0, 1)), (0, pad_to - lengths[sample]))
                    expected_masks.append(global_mask[index])
                assert torch.equal(labels, torch.cat(expected_tokens).unsqueeze(0))
                assert torch.equal(mask, torch.cat(expected_masks).unsqueeze(0))
            else:
                assert mask is batch["full_loss_masks"]
            assert labels.shape == mask.shape
            if lengths == [4425] and cp_size == 4:
                assert batch["unsplit_full_mtp_loss_mask"].shape == (1, 4432)
                assert labels.shape == mask.shape == (1, 1108)

            head = CPUHead()
            hidden = torch.sin(torch.arange(labels.numel() * 3, dtype=torch.float64)).reshape(-1, 1, 3)
            hidden.requires_grad_()
            reference = token_ce(labels, head(hidden)[0]) * mask
            expected_grad = torch.autograd.grad(reference.sum(), (hidden, head.weight), retain_graph=True)
            chunked, _, _ = mtp_loss._chunked_head_ce(
                hidden, labels, head, None, None, token_ce, None, 1024, loss_mask=mask
            )
            actual = chunked * mask
            actual_grad = torch.autograd.grad(actual.sum(), (hidden, head.weight))
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            for got, expected in zip(actual_grad, expected_grad, strict=True):
                torch.testing.assert_close(got, expected, rtol=1e-11, atol=1e-9)
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("position_kind", ["none", "2d", "mrope"])
@pytest.mark.parametrize("attention_mask_present", [False, True])
def test_single_sequence_mask_matches_bridge_input_mode(
    pack_batch, mtp_model, rank, position_kind, attention_mask_present
):
    batch = make_batch(pack_batch, 4, rank, [4425])
    kwargs = legacy_kwargs(batch)
    if not attention_mask_present:
        kwargs["attention_mask"] = None
    if position_kind == "2d":
        kwargs["position_ids"] = torch.arange(4432).unsqueeze(0)
    elif position_kind == "mrope":
        kwargs["position_ids"] = torch.arange(4432).reshape(1, 1, -1).expand(3, 1, -1)
    mtp_model._attach_mtp_forward_kwargs(
        Namespace(enable_mtp_training=True, qwen38_sft_mok_packing=False), batch, kwargs
    )
    legacy = attention_mask_present and position_kind != "mrope"
    expected = batch["unsplit_mtp_loss_mask"] if legacy else batch["unsplit_full_mtp_loss_mask"]
    assert kwargs["loss_mask"] is expected


def test_disabled_mtp_preserves_forward_and_existing_mask(pack_batch, mtp_model):
    batch = make_batch(pack_batch, 4, 0, [4425])
    kwargs = legacy_kwargs(batch)
    existing = object()
    kwargs["loss_mask"] = existing
    mtp_model._attach_mtp_forward_kwargs(
        Namespace(enable_mtp_training=False, qwen38_sft_mok_packing=False), batch, kwargs
    )
    assert "mtp_kwargs" not in kwargs
    mtp_model._attach_mtp_forward_kwargs(
        Namespace(enable_mtp_training=True, qwen38_sft_mok_packing=False), batch, kwargs
    )
    assert kwargs["loss_mask"] is existing


@pytest.mark.parametrize("bad_tensor", ["labels", "mask"])
def test_chunked_head_rejects_global_cp_supervision_before_head_calls(mtp_loss, bad_tensor):
    head = CPUHead()
    hidden = torch.zeros(1108, 1, 3, dtype=torch.float64)
    labels = torch.zeros(1, 4432 if bad_tensor == "labels" else 1108, dtype=torch.long)
    mask = torch.ones(1, 4432 if bad_tensor == "mask" else 1108)
    with pytest.raises(ValueError, match="CP-local head layout"):
        mtp_loss._chunked_head_ce(hidden, labels, head, None, None, token_ce, None, 1024, loss_mask=mask)


@pytest.mark.parametrize("mismatch", [False, True])
def test_tp2_sequence_parallel_gather_and_flag_restore(monkeypatch, mtp_loss, mismatch):
    from megatron.core.tensor_parallel import mappings

    gathered = []

    def gather(hidden, tensor_parallel_output_grad, group):
        gathered.append(group)
        return torch.cat([hidden, hidden])

    monkeypatch.setattr(mappings, "gather_from_sequence_parallel_region", gather)
    head = CPUHead()
    head.sequence_parallel = True
    head.tp_group = object()
    hidden = torch.zeros(554, 1, 3, dtype=torch.float64, requires_grad=True)
    labels = torch.zeros(1, 4432 if mismatch else 1108, dtype=torch.long)
    mask = torch.ones_like(labels)
    if mismatch:
        with pytest.raises(ValueError, match="CP-local head layout"):
            mtp_loss._chunked_head_ce(hidden, labels, head, None, None, token_ce, None, 1024, loss_mask=mask)
    else:
        loss, _, _ = mtp_loss._chunked_head_ce(hidden, labels, head, None, None, token_ce, None, 1024, loss_mask=mask)
        assert loss.shape == labels.shape
        loss.sum().backward()
        assert hidden.grad is not None
    assert gathered == [head.tp_group]
    assert head.sequence_parallel is True


def test_mtp_process_rejects_mismatch_before_distributed_roll(monkeypatch, mtp_loss):
    def forbidden_roll(*args, **kwargs):
        pytest.fail("Invalid mask reached a distributed roll")

    monkeypatch.setattr(mtp_loss, "_roll_mtp_labels_and_mask", forbidden_roll)
    config = Namespace(cross_entropy_loss_fusion=False, mtp_num_layers=1, megatron_to_hf_mode="raw")
    with pytest.raises(ValueError, match="same CP-local layout before rolling"):
        mtp_loss.process_mtp_loss(
            torch.zeros(2216, 1, 3),
            torch.zeros(1, 1108, dtype=torch.long),
            torch.ones(1, 4432),
            CPUHead(),
            None,
            None,
            False,
            token_ce,
            config,
        )


@pytest.mark.parametrize("rank", range(4))
def test_zero_supervision_singleton_keeps_local_mask_and_zero_gradient(pack_batch, mtp_model, mtp_loss, rank):
    raw = {
        "tokens": [torch.arange(4425) % 7],
        "loss_masks": [torch.zeros(4425, dtype=torch.int)],
        "total_lengths": [4425],
        "response_lengths": [4425],
    }
    batch = pack_batch(4, rank, raw)
    kwargs = legacy_kwargs(batch)
    mtp_model._attach_mtp_forward_kwargs(
        Namespace(enable_mtp_training=True, qwen38_sft_mok_packing=False), batch, kwargs
    )
    labels, mask = kwargs["mtp_kwargs"]["mtp_labels"], kwargs["loss_mask"]
    assert labels.shape == mask.shape == (1, 1108)
    head = CPUHead()
    hidden = torch.zeros(1108, 1, 3, dtype=torch.float64, requires_grad=True)
    loss, _, _ = mtp_loss._chunked_head_ce(hidden, labels, head, None, None, token_ce, None, 1024, loss_mask=mask)
    (loss * mask).sum().backward()
    assert not hidden.grad.any()
    assert not head.weight.grad.any()


@pytest.mark.parametrize("per_token,microbatches,values", [(True, 4, [0.2, 0.4]), (False, 4, [0.8, 1.6])])
def test_mtp_metrics_preserve_objective_and_recover_raw_ce(per_token, microbatches, values):
    args = Namespace(
        calculate_per_token_loss=per_token,
        mtp_num_layers=2,
        mtp_loss_scaling_factor=0.2,
        megatron_to_hf_mode="raw",
    )
    tracker = Namespace(tracker={}, save_loss_to_tracker=lambda loss, num_tokens: None)
    objective, raw = mtp_metric_scales(args, microbatches, tracker_helper=tracker)
    torch.testing.assert_close(torch.tensor(values) * objective, torch.tensor([0.2, 0.4]))
    torch.testing.assert_close(torch.tensor(values) * raw, torch.tensor([2.0, 4.0]))


def test_mtp_metrics_keep_legacy_normalization_and_handle_zero_scale():
    args = Namespace(
        calculate_per_token_loss=True,
        mtp_num_layers=2,
        mtp_loss_scaling_factor=0.2,
        megatron_to_hf_mode="raw",
    )
    tracker = Namespace(tracker={}, save_loss_to_tracker=lambda loss: None)
    assert mtp_metric_scales(args, 4, tracker_helper=tracker) == (0.25, None)
    args.mtp_loss_scaling_factor = 0
    tracker = Namespace(tracker={}, save_loss_to_tracker=lambda loss, num_tokens: None)
    assert mtp_metric_scales(args, 4, tracker_helper=tracker) == (1.0, None)


@pytest.mark.parametrize("factor", [0.1, 0.0])
def test_mtp_legacy_tracker_reports_scaled_objective_and_raw_ce(monkeypatch, mtp_loss, factor):
    from relax.backends.megatron.ci_utils import check_mtp_loss

    # Two microbatches. The unscaled mean would fail the CI limit of 1.
    config = Namespace(mtp_num_layers=1, mtp_loss_scaling_factor=factor, calculate_per_token_loss=True)
    helper = mtp_loss.MTPLossLoggingHelper
    tracker = {"values": torch.zeros(1)}

    def save(loss, layer_number, num_layers, **kwargs):
        tracker["values"][layer_number] += loss.detach()

    monkeypatch.setattr(helper, "tracker", tracker)
    monkeypatch.setattr(helper, "save_loss_to_tracker", staticmethod(save))
    monkeypatch.setattr(mtp_loss, "_MTP_TRACKER_PARAMETERS", {"loss", "layer_number", "num_layers"})
    for ce in (1.5, 2.5):
        mtp_loss._save_mtp_loss_to_tracker(torch.tensor([ce]), torch.tensor(1), 0, config, avg_group=object())
    objective, raw = mtp_metric_scales(config, 2, tracker_helper=helper)
    weighted = float(tracker["values"].sum() * objective)
    check_mtp_loss(weighted)
    assert weighted == pytest.approx(2.0 * factor)
    assert float(tracker["values"].mean() * raw) == pytest.approx(2.0)


def test_single_sequence_output_preserves_hidden_gradient_and_checks_mask(mtp_model):
    unwrap = mtp_model._unwrap_single_sequence_cp_output
    hidden = torch.ones(4, 1, 3, requires_grad=True)
    mask = torch.ones(1, 4)
    batch = {"unsplit_full_mtp_loss_mask": torch.ones(1, 16), "unsplit_mtp_loss_mask": mask}
    assert unwrap(hidden, batch) is hidden
    assert unwrap((hidden, mask), batch) is hidden
    unwrap((hidden, mask), batch).sum().backward()
    torch.testing.assert_close(hidden.grad, torch.ones_like(hidden))
    with pytest.raises(ValueError, match="CP-local"):
        unwrap((hidden, torch.ones(1, 16)), batch)
