# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU/Gloo regressions for native and chunked MTP normalization.

The roll adapter exchanges CPU tensors and removes known packed boundaries;
production loss, autograd, count collectives and tracker accumulation are used.
"""

import inspect
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn


pytest.importorskip("megatron.core")

from megatron.core.transformer import multi_token_prediction as _native_mtp_module


class _Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(5, 3))

    def forward(self, hidden, weight=None, runtime_gather_output=None):
        return hidden @ (self.weight if weight is None else weight).T, None


def _roll(tensors, *, cp_group=None, **kwargs):
    results = []
    for value in tensors:
        if cp_group is not None:
            parts = [torch.empty_like(value) for _ in range(cp_group.size())]
            dist.all_gather(parts, value, group=cp_group)
            value = torch.cat(parts, dim=-1)
        value = value.roll(-1, dims=-1)
        # Two independent packed sequences, each four tokens long.
        value[..., 3::4] = 0
        if cp_group is not None:
            value = value.chunk(cp_group.size(), dim=-1)[dist.get_rank(cp_group)].contiguous()
        results.append(value)
    return results


def _native_roll(tensor, **kwargs):
    [rolled] = _roll([tensor], **kwargs)
    return rolled, rolled.sum()


def _select_native_roll_adapter(roll_tensor_fn):
    """Pick the adapter matching the installed MCore roll_tensor API."""
    if "tensors" in inspect.signature(roll_tensor_fn).parameters:
        return _roll
    return _native_roll


_NATIVE_ROLL_ADAPTER = _select_native_roll_adapter(_native_mtp_module.roll_tensor)


def _inputs(mode):
    torch.manual_seed(23)
    head = _Head()
    depths = 1 if mode == "main_update_tokens" else 2
    full_hidden = torch.randn(1 + depths, 8, 1, 3)
    full_labels = torch.arange(8).remainder(5).view(1, -1)
    return head, full_hidden, full_labels


def _legacy_reference(mode, mask):
    """Compute full-sequence CE directly for two packed four-token sequences.

    MCore 0.18 normalizes each CP shard locally. Its tracker stores raw means,
    so even one empty rank makes a CP average an invalid reference.
    """
    head, hidden, labels = _inputs(mode)
    hidden.requires_grad_()
    depths = hidden.size(0) - 1
    means = []
    objectives = []
    for depth in range(1, depths + 1):
        # Pair each position with its future target within the same sequence.
        features = hidden[depth].reshape(2, 4, -1)[:, :-depth]
        targets = labels.reshape(2, 4)[:, depth:]
        weights = mask.reshape(2, 4)[:, depth:]
        logits = nn.functional.linear(features, head.weight)
        ce = nn.functional.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
        total = (ce * weights).sum()
        mean = total / weights.sum().clamp(min=1)
        means.append(mean.detach())
        objectives.append(total / mask.sum().clamp(min=1) if mode == "main_update_tokens" else mean)

    objective = 0.3 * torch.stack(objectives).mean()
    grad, hidden_grad = torch.autograd.grad(objective, (head.weight, hidden))
    return grad, hidden_grad[1:], torch.stack(means)


def _exercise(cp_group, *, chunked, mode, mask, teacher_mask, drop_native_normalization=False):
    from megatron.core import parallel_state as mpu
    from megatron.core.transformer import multi_token_prediction as native

    from relax.models.common import chunked_mtp_loss as chunked_loss

    head, full_hidden, full_labels = _inputs(mode)
    depths = full_hidden.size(0) - 1
    local = slice(None) if cp_group is None else slice(4 * dist.get_rank(cp_group), 4 * (dist.get_rank(cp_group) + 1))
    hidden = full_hidden[:, local].flatten(0, 1).clone().requires_grad_()
    labels = full_labels[:, local].contiguous()
    loss_mask = mask[:, local].contiguous()
    config = SimpleNamespace(
        mtp_num_layers=depths,
        megatron_to_hf_mode="raw",
        mtp_loss_scaling_factor=0.3,
        calculate_per_token_loss=mode != "microbatch",
        cross_entropy_loss_fusion=False,
        cross_entropy_fusion_impl="native",
        mtp_detach_lm_head=False,
    )
    native.roll_tensor = _NATIVE_ROLL_ADAPTER
    chunked_loss.roll_tensor = _NATIVE_ROLL_ADAPTER
    chunked_loss._chunked_mtp_enabled = lambda: chunked
    chunked_loss._main_update_token_normalization_enabled = lambda: mode == "main_update_tokens"
    chunked_loss._resolve_chunk_size = lambda: 3
    mpu.get_data_parallel_group = lambda with_context_parallel=False: cp_group
    # The native tracker allocates its accumulator on current_device; keep it
    # on CPU for this Gloo test without changing the production tracker logic.
    torch.cuda.current_device = lambda: "cpu"
    native.MTPLossLoggingHelper.tracker.clear()
    configure_acceptance = getattr(native.MTPLossLoggingHelper, "configure_acceptance_collection", None)
    if configure_acceptance is not None:
        configure_acceptance(False)
    native.MTPLossAutoScaler.set_loss_scale(torch.tensor(1.0))

    def cross_entropy(target, logits):
        return (
            torch.nn.functional.cross_entropy(logits.flatten(0, 1), target.T.flatten(), reduction="none")
            .view_as(target.T)
            .T
        )

    function = chunked_loss.process_mtp_loss if chunked else native.process_mtp_loss
    native_helper = getattr(native, "get_mtp_normalization_counts", None)
    if drop_native_normalization and native_helper is not None:
        delattr(native, "get_mtp_normalization_counts")
    call_kwargs = {"cp_group": cp_group}
    if "mtp_loss_stats" in inspect.signature(function).parameters:
        call_kwargs["mtp_loss_stats"] = {}
    if "mtp_input_mask" in inspect.signature(function).parameters:
        call_kwargs["mtp_input_mask"] = None if teacher_mask is None else teacher_mask[:, local].contiguous()
    else:
        assert teacher_mask is None, "Installed MCore does not support mtp_input_mask"
    try:
        result = function(
            hidden,
            labels,
            loss_mask,
            head,
            None,
            False,
            True,
            cross_entropy,
            config,
            **call_kwargs,
        )
    finally:
        if drop_native_normalization and native_helper is not None:
            native.get_mtp_normalization_counts = native_helper
    if "mtp_loss_stats" in call_kwargs:
        # In each four-token document only predictors 1, 2 and 3 have a
        # preceding draft row. Exclude any masked conditioning tokens.
        eligible = mask if teacher_mask is None else mask * teacher_mask
        expected = eligible[:, local].reshape(-1, 4)[:, 1:].sum()
        assert call_kwargs["mtp_loss_stats"]["num_tokens"] == expected
    # Backward through the genuine MTP auxiliary-loss autograd injection.
    result.sum().backward()
    gradient = head.weight.grad.clone()
    hidden_gradient = hidden.grad.view(1 + depths, 4 if cp_group is not None else 8, 1, 3)[1:]
    original_tokens = mask.sum().clamp(min=1)
    if cp_group is not None:
        dist.all_reduce(gradient, group=cp_group)
    divisor = original_tokens if mode != "microbatch" else (cp_group.size() if cp_group is not None else 1)
    gradient /= divisor
    hidden_gradient = hidden_gradient / divisor
    tracker = native.MTPLossLoggingHelper.tracker
    if "loss_sums" in tracker:
        losses = tracker["loss_sums"].clone()
        counts = tracker.get("num_tokens")
    else:
        # core_v0.18 stores one mean per depth, without a token count.
        losses = tracker["values"].clone()
        counts = None
    if cp_group is not None:
        dist.all_reduce(losses, group=cp_group)
    if counts is None:
        if cp_group is not None:
            losses /= cp_group.size()
    else:
        counts = counts.clone()
        if cp_group is not None:
            dist.all_reduce(counts, group=cp_group)
        losses /= counts.clamp(min=1)
    return gradient, hidden_gradient, losses


def _worker(rank, store):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    group = dist.group.WORLD
    from megatron.core.transformer import multi_token_prediction as native

    # Initialize the backend before _exercise pins tracker allocations to CPU.
    import relax.backends.megatron  # noqa: F401

    try:
        masks = [
            torch.tensor([[1, 1, 1, 1, 0, 1, 0, 1]], dtype=torch.float32),
            torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.float32),
            torch.zeros(1, 8),
        ]
        teaches_mtp_input_mask = "mtp_input_mask" in inspect.signature(native.process_mtp_loss).parameters
        teacher_masks = (
            [None, torch.tensor([[1, 0, 1, 1, 1, 1, 0, 1]], dtype=torch.bool)] if teaches_mtp_input_mask else [None]
        )
        native_cp = hasattr(native, "get_mtp_normalization_counts")
        for chunked in (False, True):
            modes = ("microbatch", "per_token", "main_update_tokens") if chunked else ("microbatch", "per_token")
            fallbacks = (False, True) if chunked and native_cp else (False,)
            for fallback in fallbacks:
                for mode in modes:
                    for mask in masks:
                        for teacher_mask in teacher_masks:
                            expected = _exercise(
                                None,
                                chunked=chunked,
                                mode=mode,
                                mask=mask,
                                teacher_mask=teacher_mask,
                                drop_native_normalization=fallback,
                            )
                            if not native_cp:
                                # Check the legacy unsharded path as well as the Relax CP fallback.
                                reference = _legacy_reference(mode, mask)
                                torch.testing.assert_close(expected, reference, rtol=2e-6, atol=2e-7)
                                if not chunked:
                                    # The old native implementation has no global CP normalization.
                                    continue
                                expected = reference
                            expected_weight, expected_hidden, expected_loss = expected
                            actual, actual_hidden, actual_loss = _exercise(
                                group,
                                chunked=chunked,
                                mode=mode,
                                mask=mask,
                                teacher_mask=teacher_mask,
                                drop_native_normalization=fallback,
                            )
                            torch.testing.assert_close(actual, expected_weight, rtol=2e-6, atol=2e-7)
                            torch.testing.assert_close(
                                actual_hidden, expected_hidden[:, 4 * rank : 4 * (rank + 1)], rtol=2e-6, atol=2e-7
                            )
                            torch.testing.assert_close(actual_loss, expected_loss, rtol=2e-6, atol=2e-7)
    finally:
        dist.destroy_process_group()


def test_native_and_chunked_cp2_match_unsharded_loss_and_gradients(tmp_path, monkeypatch):
    monkeypatch.setenv("RELAX_SFT_SELECTIVE_LOGITS", "0")
    monkeypatch.setenv("RELAX_SFT_MTP_ACCEPTANCE_METRICS", "0")
    mp.spawn(_worker, args=(str(tmp_path / "gloo"),), nprocs=2, join=True)


def test_native_roll_adapter_matches_mcore_api():
    def list_api(tensors, **kwargs):
        return tensors

    def scalar_api(tensor, **kwargs):
        return tensor

    assert _select_native_roll_adapter(list_api) is _roll
    assert _select_native_roll_adapter(scalar_api) is _native_roll


def test_chunked_cp_normalization_falls_back_without_native_helper(monkeypatch):
    from megatron.core.transformer import multi_token_prediction as native

    from relax.models.common import chunked_mtp_loss

    monkeypatch.delattr(native, "get_mtp_normalization_counts", raising=False)
    cp_group = SimpleNamespace(size=lambda: 2)
    reduced = []

    def all_reduce(counts, *, group):
        assert group is cp_group
        reduced.append(counts.clone())
        counts.mul_(2)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    counts = chunked_mtp_loss._normalization_counts(torch.tensor(1), torch.tensor(2), cp_group)
    assert tuple(int(value) for value in counts) == (2, 4, 2)
    assert len(reduced) == 1
    counts = chunked_mtp_loss._normalization_counts(torch.tensor(1), torch.tensor(2), None)
    assert tuple(int(value) for value in counts) == (1, 2, 1)
