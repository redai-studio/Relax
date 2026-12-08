# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Chunked SFT must bound saved vocab activations and preserve backward."""

from argparse import Namespace

import pytest
import torch
import torch.nn.functional as F

from relax.utils.training.packing_metrics import PackingMetrics


try:
    from relax.backends.megatron import loss as loss_module
except (ImportError, AttributeError) as exc:
    pytest.skip(f"Requires the pinned Megatron runtime: {exc}", allow_module_level=True)


class _MainGradLinear(torch.autograd.Function):
    """Exercise the fused weight-gradient accumulation contract on CPU."""

    @staticmethod
    def forward(ctx, hidden, weight):
        ctx.save_for_backward(hidden, weight)
        return F.linear(hidden, weight)

    @staticmethod
    def backward(ctx, grad):
        hidden, weight = ctx.saved_tensors
        weight.main_grad.add_(grad.flatten(0, -2).float().T @ hidden.flatten(0, -2).float())
        return grad @ weight, torch.zeros_like(weight)


def _setup(monkeypatch, chunk_size, temperature):
    monkeypatch.setattr(loss_module.mpu, "get_tensor_model_parallel_group", lambda: None)
    monkeypatch.setattr(loss_module.mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(loss_module, "validate_opd_topk_gather", lambda *_: None)
    return Namespace(
        recompute_loss_function_use_reentrant=True,
        qkv_format="thd",
        cross_entropy_backend="native",
        opd_log_prob_top_k=0,
        sft_logits_chunk_size=chunk_size,
        rollout_temperature=temperature,
        entropy_coef=0,
        advantage_estimator=None,
        allgather_cp=False,
        recompute_loss_function=True,
    )


def _run(args, hidden, weight, labels, *, main_grad=False):
    def head(values):
        output = _MainGradLinear.apply(values, weight) if main_grad else F.linear(values, weight)
        return output, None

    _, result = loss_module.get_log_probs_and_entropy(
        hidden.unsqueeze(0),
        args=args,
        unconcat_tokens=[labels],
        pre_shifted_labels=[labels],
        total_lengths=[len(labels)],
        response_lengths=[len(labels)],
        with_entropy=False,
        lm_head_forward=head,
    )
    return result["log_probs"][0]


@pytest.mark.parametrize("frozen_hidden", [False, True])
def test_sft_fused_ce_keeps_response_rows_temperature_without_duplicate_recompute(monkeypatch, frozen_hidden):
    torch.manual_seed(36)
    hidden = torch.randn(13, 9, requires_grad=not frozen_hidden)
    weight = torch.randn(31, 9, requires_grad=True)
    labels = torch.randint(0, 31, (13,))
    args = _setup(monkeypatch, 5, 0.7)
    args.cross_entropy_backend = "fused_linear_ce"
    calls = []

    def head(_):
        raise AssertionError("The dense head must not run when fused CE is supported")

    def fused(values, targets, temperature):
        calls.append((len(values), temperature))
        return F.cross_entropy(F.linear(values.squeeze(1), weight) / temperature, targets, reduction="none").unsqueeze(
            1
        )

    head._relax_fused_linear_ce = fused
    _, output = loss_module.get_log_probs_and_entropy(
        hidden.unsqueeze(0),
        args=args,
        unconcat_tokens=[labels],
        pre_shifted_labels=[labels],
        total_lengths=[13],
        response_lengths=[13],
        with_entropy=False,
        lm_head_forward=head,
    )
    actual = -output["log_probs"][0]
    expected = F.cross_entropy(F.linear(hidden, weight) / 0.7, labels, reduction="none")
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    params = (weight,) if frozen_hidden else (hidden, weight)
    reference = torch.autograd.grad(expected.sum(), params)
    for got, want in zip((p.grad for p in params), reference, strict=True):
        torch.testing.assert_close(got, want)
    assert calls[:3] == [(5, 0.7), (5, 0.7), (3, 0.7)]
    assert len(calls) == 3  # The fused Function handles its own recomputation.


@pytest.mark.parametrize("recompute", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 7, 32])
@pytest.mark.parametrize("temperature", [0.7, 1.0])
@pytest.mark.parametrize("frozen_hidden", [False, True])
def test_sft_chunk_checkpoint_loss_and_gradients(monkeypatch, chunk_size, temperature, frozen_hidden, recompute):
    torch.manual_seed(36)
    hidden = torch.randn(17, 9, requires_grad=not frozen_hidden)
    weight = torch.randn(31, 9, requires_grad=True)
    labels = torch.randint(0, 31, (17,))
    mask = (torch.arange(17) % 3 != 0).float()
    args = _setup(monkeypatch, chunk_size, temperature)
    args.recompute_loss_function = recompute
    labels_per_sample = list(labels.split([7, 10]))
    expected = F.cross_entropy(F.linear(hidden, weight) / temperature, labels, reduction="none")
    params = (weight,) if frozen_hidden else (hidden, weight)
    expected_grad = torch.autograd.grad((expected * mask).sum(), params)
    _, result = loss_module.get_log_probs_and_entropy(
        hidden.unsqueeze(0),
        args=args,
        unconcat_tokens=labels_per_sample,
        pre_shifted_labels=labels_per_sample,
        total_lengths=[7, 10],
        response_lengths=[7, 10],
        with_entropy=False,
        lm_head_forward=lambda values: (F.linear(values, weight), None),
    )
    assert [len(values) for values in result["log_probs"]] == [7, 10]
    actual = -torch.cat(result["log_probs"])
    (actual * mask).sum().backward()
    actual_grad = tuple(param.grad for param in params)
    torch.testing.assert_close(actual, expected)
    for got, want in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(got, want, atol=3e-6, rtol=3e-5)


def test_sft_chunk_checkpoint_bf16_loss_and_gradients(monkeypatch):
    torch.manual_seed(0)
    hidden = torch.randn(256, 32, dtype=torch.bfloat16).requires_grad_()
    weight = (torch.randn(64, 32, dtype=torch.bfloat16) * 0.02).requires_grad_()
    labels = torch.randint(0, 64, (256,))
    args = _setup(monkeypatch, 64, 1.0)
    expected = F.cross_entropy(F.linear(hidden, weight).float(), labels)
    expected_grads = torch.autograd.grad(expected, (hidden, weight))

    actual = -_run(args, hidden, weight, labels).mean()
    actual.backward()

    # BF16 gradient accumulation can round differently across chunk boundaries.
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
    for got, want in zip((hidden.grad, weight.grad), expected_grads, strict=True):
        torch.testing.assert_close(got.float(), want.float(), atol=5e-3, rtol=5e-3)


def test_sft_chunk_checkpoint_retains_no_vocab_activations(monkeypatch):
    torch.manual_seed(37)
    hidden = torch.randn(257, 9, requires_grad=True)
    weight = torch.randn(127, 9, requires_grad=True)
    labels = torch.randint(0, 127, (257,))
    args = _setup(monkeypatch, 16, 1.0)
    saved_shapes = []

    def pack(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        result = _run(args, hidden, weight, labels)
    # The old forward-only chunking retains a [chunk, vocab] softmax for
    # every chunk. Checkpoint inputs are only hidden states and token ids.
    assert not any(shape and shape[-1] == 127 for shape in saved_shapes), saved_shapes
    assert sum(torch.tensor(shape).prod().item() for shape in saved_shapes) <= hidden.numel() + labels.numel()
    result.sum().backward()
    assert torch.isfinite(hidden.grad).all() and torch.isfinite(weight.grad).all()


def test_sft_chunk_checkpoint_accumulates_main_grad_once(monkeypatch):
    torch.manual_seed(38)
    hidden = torch.randn(23, 9, requires_grad=True)
    weight = torch.randn(31, 9, requires_grad=True)
    weight.main_grad = torch.zeros_like(weight)
    labels = torch.randint(0, 31, (23,))
    args = _setup(monkeypatch, 7, 1.0)
    expected = F.cross_entropy(F.linear(hidden, weight), labels, reduction="sum")
    grad_hidden, grad_weight = torch.autograd.grad(expected, (hidden, weight))
    actual = -_run(args, hidden, weight, labels, main_grad=True).sum()
    actual.backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(hidden.grad, grad_hidden, atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(weight.main_grad, grad_weight, atol=3e-6, rtol=3e-5)


def test_sft_chunk_checkpoint_eval_needs_no_grad(monkeypatch):
    torch.manual_seed(39)
    hidden, weight = torch.randn(23, 9), torch.randn(31, 9)
    labels = torch.randint(0, 31, (23,))
    args = _setup(monkeypatch, 7, 1.0)
    with torch.no_grad():
        actual = -_run(args, hidden, weight, labels)
    expected = F.cross_entropy(F.linear(hidden, weight), labels, reduction="none")
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "flag,value",
    [
        ("recompute_loss_function_use_reentrant", False),
        ("overlap_grad_reduce", True),
        ("defer_embedding_wgrad_compute", True),
    ],
)
def test_sft_chunk_checkpoint_rejects_unsupported_backward_mode(monkeypatch, flag, value):
    labels = torch.zeros(3, dtype=torch.long)
    args = _setup(monkeypatch, 2, 1.0)
    setattr(args, flag, value)
    with pytest.raises(ValueError, match="Chunked SFT recomputation requires"):
        _run(args, torch.zeros(3, 4, requires_grad=True), torch.ones(7, 4, requires_grad=True), labels)


@pytest.mark.parametrize("mask_kind", ["sparse", "fractional", "all", "zero", "one"])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("frozen_hidden", [False, True])
def test_selective_logits_loss_main_grad_and_work(monkeypatch, mask_kind, enabled, frozen_hidden):
    # Isolate the distributed transport; real multi-rank reduction is covered
    # by test_packing_metrics. Assert the public metrics consumed by training.
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda _group: 1)
    torch.manual_seed(71)
    hidden = torch.randn(23, 9, requires_grad=not frozen_hidden)
    weight = torch.randn(31, 9, requires_grad=True)
    weight.main_grad = torch.zeros_like(weight)
    labels = torch.randint(0, 31, (23,))
    mask = (torch.arange(23) % 3 != 0).float()
    if mask_kind == "fractional":
        mask *= torch.linspace(0.1, 0.9, 23)
    elif mask_kind == "all":
        mask.fill_(1)
    elif mask_kind == "zero":
        mask.zero_()
    elif mask_kind == "one":
        mask.zero_()[7] = 1
    indices = mask.nonzero(as_tuple=True)[0]
    args = _setup(monkeypatch, 7, 0.7)
    args.sft_selective_logits = enabled
    expected = F.cross_entropy(F.linear(hidden, weight) / 0.7, labels, reduction="none")
    params = (weight,) if frozen_hidden else (hidden, weight)
    expected_grads = torch.autograd.grad((expected * mask).sum(), params)
    calls = []

    def head(values):
        calls.append(values.shape[0])
        return _MainGradLinear.apply(values, weight), None

    metrics = PackingMetrics()
    with metrics.collect_head_rows():
        _, result = loss_module.get_log_probs_and_entropy(
            hidden.unsqueeze(0),
            args=args,
            unconcat_tokens=[labels],
            pre_shifted_labels=[labels],
            total_lengths=[23],
            response_lengths=[23],
            with_entropy=False,
            lm_head_forward=head,
            selective_logit_rows=[(23, indices)],
        )
        actual = -result["log_probs"][0]
        torch.testing.assert_close(actual * mask, expected * mask)
        forward_rows = sum(calls)
        wanted_rows = max(indices.numel(), 1) if enabled else 23
        assert forward_rows == wanted_rows
        (actual * mask).sum().backward()
        assert sum(calls) == 2 * wanted_rows  # checkpoint recomputes exactly the selected head rows
    assert metrics.reduce(None, torch.device("cpu"))["lm_head_tokens"] == wanted_rows
    torch.testing.assert_close(weight.main_grad, expected_grads[-1], atol=3e-6, rtol=3e-5)
    if not frozen_hidden:
        torch.testing.assert_close(hidden.grad, expected_grads[0], atol=3e-6, rtol=3e-5)


def test_sft_projection_metrics_include_dense_and_selective_microbatches(monkeypatch):
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda _group: 1)
    args = _setup(monkeypatch, 2, 1.0)
    args.loss_type = "sft"
    args.task_type = "causal_lm"
    args.mtp_only_training = False
    args.calculate_per_token_loss = True
    args.global_batch_size = 4
    args.sft_chunked_logits = False
    args.sft_selective_logits = True
    args.batched_log_probs = True
    args.log_probs_chunk_size = 2

    labels = [torch.tensor([1, 0, 2, 0]), torch.tensor([3, 2, 0])]
    dense_batch = dict(
        unconcat_tokens=labels,
        unconcat_pre_shifted_labels=labels,
        total_lengths=[4, 3],
        response_lengths=[4, 3],
        loss_masks=[torch.ones(4), torch.ones(3)],
    )
    sparse_batch = dict(
        dense_batch,
        loss_masks=[torch.tensor([1, 0, 1, 0]), torch.zeros(3)],
        selective_logit_rows=[(4, torch.tensor([0, 2])), (3, torch.empty(0, dtype=torch.long))],
    )
    dense_logits = torch.zeros(1, 8, 5, requires_grad=True)  # Includes one projected padding row.
    sparse_hidden = torch.ones(1, 8, 3, requires_grad=True)
    weight = torch.ones(5, 3, requires_grad=True)

    def head(rows):
        return F.linear(rows, weight), None

    metrics = PackingMetrics()
    with metrics.collect_head_rows():
        dense_loss, _, _ = loss_module.loss_function(args, dense_batch, 2, dense_logits)
        sparse_loss, sparse_count, _ = loss_module.loss_function(
            args, sparse_batch, 2, sparse_hidden, lm_head_forward=head
        )
        (dense_loss + sparse_loss).backward()

    # The dense head projects eight physical rows and the selective head projects
    # two supervised rows plus one dummy, which must not count as a loss token.
    assert sparse_count == 2
    # Neither the backward CE replay nor the recomputed sparse head contributes to the estimate.
    assert metrics.reduce(None, torch.device("cpu"))["lm_head_tokens"] == 11


@pytest.mark.parametrize("batched", [False, True])
def test_selective_logits_empty_mask_fused_ce_runs_single_dummy_row_per_sample(monkeypatch, batched):
    torch.manual_seed(73)
    hidden = torch.randn(17, 9, requires_grad=True)
    weight = torch.randn(31, 9, requires_grad=True)
    lengths = [7, 10] if batched else [17]
    labels = [torch.full((length,), -100, dtype=torch.long) for length in lengths]
    args = _setup(monkeypatch, 7, 1.0)
    args.sft_selective_logits = True
    args.cross_entropy_backend = "fused_linear_ce"
    args.batched_log_probs = batched
    fused_calls = []

    def head(values):
        raise AssertionError("unfused lm_head_forward should not run when fused_ce is active")

    def fused_ce(h, targets, temperature):
        fused_calls.append((tuple(h.shape), targets.tolist(), temperature))
        logits = F.linear(h[:, 0], weight)
        return F.cross_entropy(logits, targets, reduction="none").unsqueeze(-1)

    head._relax_fused_linear_ce = fused_ce
    _, result = loss_module.get_log_probs_and_entropy(
        hidden.unsqueeze(0),
        args=args,
        unconcat_tokens=labels,
        pre_shifted_labels=labels,
        total_lengths=lengths,
        response_lengths=lengths,
        with_entropy=False,
        lm_head_forward=head,
        selective_logit_rows=[(length, torch.empty(0, dtype=torch.long)) for length in lengths],
    )
    assert [values.numel() for values in result["log_probs"]] == lengths
    log_probs = torch.cat(result["log_probs"])
    assert torch.count_nonzero(log_probs).item() == 0
    assert len(fused_calls) == 1
    hidden_shape, dummy_targets, temperature = fused_calls[0]
    assert hidden_shape == (len(lengths), 1, 9) and temperature == 1.0
    assert len(dummy_targets) == len(lengths)
    assert all(0 <= target < weight.shape[0] for target in dummy_targets)
    grads = torch.autograd.grad(log_probs.sum(), (hidden, weight))
    for g in grads:
        assert torch.count_nonzero(g).item() == 0
